"""Implicit Neural Representation (INR) operator model.

Architecture: Encoder → Latent Dynamics → Local-Modulated SIREN Decoder.

The encoder compresses a spatial input field into M latent tokens of dimension d,
arranged on a 2-D grid (gh x gw). A stack of transformer blocks evolves the latent
representation (dynamics). The decoder is a SIREN network whose hidden layers are
modulated via FiLM by a *local* code: for each query coordinate ``x_q`` a single
cross-attention over the M tokens extracts ``c(x_q) in R^d`` and per-layer scale/shift
vectors ``gamma_l(c)``, ``beta_l(c)`` — so the modulation varies with position
(Perceiver-style decoding). This lifts the capacity ceiling of global FiLM (a fixed
number K of modulation values per sample, independent of code size): decoder
expressiveness now scales with M*d.

Resolution invariance: the encoder downsamples by window count (window sizes adapt to
the input resolution), the dynamics operate on the fixed-size latent grid, and the
decoder queries normalized coordinates — the same model decodes at any spatial
resolution.

The model is a standard supervised operator ``forward(x, cond=None) -> field`` and is
trained end-to-end with the generic multi-step wrapper
(:class:`~pynop.training.lightning_model.MultiStepNOModel`); there are no training
phases or meta-learning loops.
"""

import math
from typing import Optional, Callable

import torch
import torch.nn as nn

from pynop.core.blocks import (
    TransformerBlock,
    PEBlock,
    SirenBlock,
    WindowCrossAttention,
)
from pynop.core.ops import Attention


class INREncoder(nn.Module):
    """Encoder that compresses a spatial field into M latent tokens on a 2-D grid.

    Two downsampling modes (both standard softmax attention — no Galerkin operators):

      - ``"window"``: MSSWINNO-style windowed cross-attention (the same mechanism as
        :class:`~pynop.models.SWIN.MultiscaleCAEncoder`). The input is partitioned into
        ``window_grid = (nw_h, nw_w)`` windows per axis; each window of
        ``(H//nw_h) x (W//nw_w)`` tokens is compressed by m^2 learnable queries
        (:class:`~pynop.core.blocks.WindowCrossAttention`). The latent grid is therefore
        ``(nw_h*m, nw_w*m)``, so ``num_latent = nw_h * nw_w * m**2``. With the default
        ``m=1`` each window yields exactly one token — MSSWINNO's downsampling itself.

      - ``"perceiver"``: Perceiver-style global cross-attention (the
        :class:`~pynop.core.ops.Attention` class). M learnable queries attend over all
        H*W spatial tokens; the query count defines the latent grid, so a
        ``latent_grid = (gh, gw)`` with ``gh * gw == num_latent`` must be provided
        (a perfect-square ``num_latent`` defaults to the square root).

    In both modes the output is ordered **row-major on the 2-D latent grid**, so
    downstream consumers (RoPE dynamics, per-token position embeddings in the decoder)
    can recover the (gh, gw) layout from :attr:`latent_grid`.

    Args:
        in_channels: Number of input channels (including any conditioning).
        latent_dim: Dimension d of each latent token.
        num_latent: Number M of latent tokens (= number of grid cells gh * gw).
        mode: Encoder type, "window" or "perceiver".
        latent_grid: For "perceiver": the 2-D query grid (gh, gw) with gh*gw == num_latent.
            For "window": ignored (the grid is derived from window_grid and window_queries).
        window_grid: For "window": number of windows per axis (nw_h, nw_w). The input
            resolution must be divisible by it.
        window_queries: For "window": side length m of the local query grid (m^2 tokens
            produced per window; 1 = MSSWINNO's one-token-per-window downsampling).
        num_heads: Number of attention heads.
        pe_method: Positional encoding method for the spatial tokens (None to disable).

    Raises:
        ValueError: If mode is unknown, if the grid/token counts are inconsistent, or at
            forward time if the input resolution is not divisible by the window grid.
    """

    def __init__(
        self,
        in_channels: int,
        latent_dim: int,
        num_latent: int,
        mode: str = "window",
        latent_grid: Optional[tuple[int, int]] = None,
        window_grid: tuple[int, int] = (8, 8),
        window_queries: int = 1,
        num_heads: int = 4,
        pe_method: Optional[str] = "adaptive",
    ) -> None:
        super().__init__()
        if mode not in ("window", "perceiver"):
            raise ValueError(f"Unknown encoder mode {mode!r}. Use 'window' or 'perceiver'.")

        self.mode = mode
        self.latent_dim = latent_dim
        self.num_latent = num_latent
        self.pe_method = pe_method

        # --- Resolve the 2-D latent grid (gh, gw) --------------------------
        if mode == "perceiver":
            if latent_grid is None:
                side = int(round(math.sqrt(num_latent)))
                if side * side != num_latent:
                    raise ValueError(
                        f"num_latent={num_latent} is not a perfect square; pass an explicit "
                        f"latent_grid=(gh, gw) with gh*gw == num_latent for mode='perceiver'."
                    )
                latent_grid = (side, side)
            gh, gw = int(latent_grid[0]), int(latent_grid[1])
            if gh * gw != num_latent:
                raise ValueError(
                    f"latent_grid {tuple(latent_grid)} has {gh * gw} cells but num_latent={num_latent}"
                )
        else:  # "window"
            nw_h, nw_w = int(window_grid[0]), int(window_grid[1])
            m = int(window_queries)
            if nw_h < 1 or nw_w < 1 or m < 1:
                raise ValueError(f"window_grid and window_queries must be positive, got {window_grid} / {m}")
            n_tokens = nw_h * nw_w * m * m
            if n_tokens != num_latent:
                raise ValueError(
                    f"window grid {(nw_h, nw_w)} with m={m} yields {n_tokens} tokens but "
                    f"num_latent={num_latent}; adjust window_grid / window_queries / num_latent."
                )
            gh, gw = nw_h * m, nw_w * m

        self.latent_grid: tuple[int, int] = (gh, gw)

        # --- Shared lifting: channels -> d + positional encoding -----------
        self.input_proj = nn.Linear(in_channels, latent_dim)
        self.input_norm = nn.RMSNorm(latent_dim)
        if pe_method is not None:
            self.pos_encoder = PEBlock(in_features=2, out_features=latent_dim, method=pe_method)
            self.pe_mixer = nn.Linear(2 * latent_dim, latent_dim)

        # --- Mode-specific downsampling -------------------------------------
        if mode == "perceiver":
            # M learnable queries attend over all spatial tokens (pure Perceiver: the
            # queries carry no positional embedding — they specialize by content).
            self.queries = nn.Parameter(torch.randn(1, num_latent, latent_dim) * 0.02)
            self.cross_attn = Attention(
                in_ch=latent_dim, out_ch=latent_dim, num_heads=num_heads, std_ini=1e-2
            )
        else:  # "window"
            self.window_grid = (nw_h, nw_w)
            self.window_queries = m
            self.win_cross_attn = WindowCrossAttention(
                in_ch=latent_dim, dim=latent_dim, num_heads=num_heads, m=m
            )

        self.out_norm = nn.RMSNorm(latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a spatial field into latent tokens.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Latent code of shape (B, M, d), ordered row-major on the 2-D latent grid
            :attr:`latent_grid`.

        Raises:
            ValueError: If the input resolution is not divisible by the window grid.
        """
        B, C, H, W = x.shape
        # Lift to token representation: (B, H*W, d)
        tokens = self.input_proj(x.permute(0, 2, 3, 1)).reshape(B, H * W, -1)
        tokens = self.input_norm(tokens)

        # Positional encoding of the spatial tokens.
        if self.pe_method is not None:
            h_coords = torch.linspace(-1, 1, H, device=x.device)
            w_coords = torch.linspace(-1, 1, W, device=x.device)
            grid_h, grid_w = torch.meshgrid(h_coords, w_coords, indexing="ij")
            coords = torch.stack([grid_h, grid_w], dim=-1).unsqueeze(0)  # (1, H, W, 2)
            pe = self.pos_encoder(coords).reshape(1, H * W, -1).expand(B, -1, -1)
            tokens = self.pe_mixer(torch.cat([tokens, pe], dim=-1))

        if self.mode == "perceiver":
            # Global cross-attention: M queries attend over all spatial tokens.
            z = self.cross_attn(Q=self.queries.expand(B, -1, -1), K=tokens, V=tokens)
        else:  # "window" — MSSWINNO-style partition + per-window compression
            nw_h, nw_w = self.window_grid
            win_h, win_w = H // nw_h, W // nw_w
            if win_h * nw_h != H or win_w * nw_w != W:
                raise ValueError(
                    f"Input resolution ({H}x{W}) not divisible by window grid {self.window_grid}"
                )
            m = self.window_queries

            # Partition into windows (MSSWINNO pattern): (B*nw_h*nw_w, win_h*win_w, d)
            tokens = tokens.reshape(B, nw_h, win_h, nw_w, win_w, -1)
            tokens = tokens.permute(0, 1, 3, 2, 4, 5).reshape(-1, win_h * win_w, self.latent_dim)

            # Absolute coordinates for the windowed keys ([-1, 1]^2), same partition.
            h_abs = torch.linspace(-1, 1, H, device=x.device)
            w_abs = torch.linspace(-1, 1, W, device=x.device)
            gh_c, gw_c = torch.meshgrid(h_abs, w_abs, indexing="ij")
            full_coords = torch.stack([gh_c, gw_c], dim=-1).reshape(1, nw_h, win_h, nw_w, win_w, 2)
            full_coords = full_coords.permute(0, 1, 3, 2, 4, 5).reshape(-1, win_h * win_w, 2)

            # Per-window compression: (B*nw_h*nw_w, m^2, d)
            local_tokens = self.win_cross_attn(tokens, full_coords)

            # Reorder to row-major on the global latent grid (nw_h*m x nw_w*m):
            # window row i + local row a -> grid row i*m + a; same for columns.
            local_tokens = local_tokens.reshape(B, nw_h, nw_w, m, m, -1)
            z = local_tokens.permute(0, 1, 3, 2, 4, 5).reshape(B, nw_h * m, nw_w * m, -1)
            z = z.reshape(B, -1, self.latent_dim)

        return self.out_norm(z)


class INR(nn.Module):
    """Implicit Neural Representation operator: Encoder → Latent Dynamics → Local-Modulated SIREN Decoder.

    The model maps an input field ``x`` of shape ``(B, C_in, H, W)`` to an output field
    of shape ``(B, C_out, H, W)`` through a resolution-invariant latent bottleneck:

      1. **Encoder** (:class:`INREncoder`): compresses the spatial field into M latent
         tokens of dimension d on a 2-D grid — windowed cross-attention downsampling
         (MSSWINNO-style, mode "window") or Perceiver-style global cross-attention with
         learnable queries (mode "perceiver").
      2. **Latent dynamics**: a stack of :class:`TransformerBlock` refines/evolves the
         latent tokens; optional RoPE on the fixed latent grid (``dynamics_rope``).
      3. **Decoder** (:class:`SirenBlock`, ``modulation="local"``): for each query
         coordinate a single cross-attention over the M tokens extracts a local code, and
         per-layer FiLM scale/shift vectors modulate the SIREN backbone — position-
         dependent modulation (Perceiver-style decoding).

    Because the decoder operates on normalized coordinates in [-1, 1]^2, the same model
    can decode at any spatial resolution without architectural changes.

    The model is a standard supervised operator: ``forward(x, cond=None)`` returns the
    predicted field and it is trained end-to-end (no phases, no meta-learning). It plugs
    directly into :class:`~pynop.training.lightning_model.MultiStepNOModel` — the input
    window ``(B, n_slices * C, H, W)`` is consumed by the encoder as ``in_channels =
    n_slices * C`` channels.

    Args:
        in_channels: Number of input channels (e.g. n_slices * C for multi-step windows).
        out_channels: Number of output channels.
        latent_dim: Dimension d of each latent token.
        num_latent: Number M of latent tokens (= number of latent grid cells gh * gw).
        encoder_mode: Encoder type: "window" (MSSWINNO-style) or "perceiver".
        latent_grid: For "perceiver": the 2-D query grid (gh, gw); None defaults to the
            square root when num_latent is a perfect square. Ignored for "window".
        window_grid: For "window" encoder: windows per axis (nw_h, nw_w).
        window_queries: For "window" encoder: local query grid side m (1 = MSSWINNO).
        num_blocks: Number of transformer blocks in the latent dynamics stack.
        num_heads: Number of attention heads (encoder + dynamics + decoder cross-attention).
        activation: Activation class for transformer blocks.
        mlp_factor: MLP expansion factor in transformer blocks.
        dropout: Dropout probability in transformer blocks.
        rmsnorm: Use RMSNorm (True) or LayerNorm (False) in transformer blocks.
        cond_dim: If set, a conditioning field with this many channels is concatenated to
            the input before encoding. The condition can be spatial (B, D, H, W) or scalar
            per sample (B, D), which is broadcast to all pixels.
        pe_method: Positional encoding method for encoder spatial tokens (None to disable).
        dynamics_rope: If True, the dynamics transformer blocks use RoPE on the fixed
            latent grid coordinates (requires latent_dim // num_heads % 4 == 0).
        siren_hidden_dim: Hidden width of the SIREN decoder backbone.
        siren_num_layers: Number of Linear→sin units in the SIREN decoder.
        siren_w0: Frequency scaling factor for sine activations (30.0 standard).
        film_hidden_dim: Hidden width of the FiLM modulation network.
        film_num_layers: Number of linear layers in the FiLM modulation network
            (1 = plain linear map from the local code, CORAL's default).
        modulate_scale: Enable per-neuron scale modulation (FiLM gamma).
        modulate_shift: Enable per-neuron shift modulation (FiLM beta).

    Raises:
        ValueError: If both modulation flags are False, on unknown encoder_mode values, or
            on inconsistent grid/token counts (see :class:`INREncoder`).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        latent_dim: int = 128,
        num_latent: int = 64,
        encoder_mode: str = "window",
        latent_grid: Optional[tuple[int, int]] = None,
        window_grid: tuple[int, int] = (8, 8),
        window_queries: int = 1,
        num_blocks: int = 4,
        num_heads: int = 4,
        activation: Callable = nn.GELU,
        mlp_factor: int = 4,
        dropout: float = 0.0,
        rmsnorm: bool = True,
        cond_dim: Optional[int] = None,
        pe_method: Optional[str] = "adaptive",
        dynamics_rope: bool = True,
        siren_hidden_dim: int = 256,
        siren_num_layers: int = 4,
        siren_w0: float = 30.0,
        film_hidden_dim: int = 128,
        film_num_layers: int = 1,
        modulate_scale: bool = True,
        modulate_shift: bool = True,
    ) -> None:
        super().__init__()

        if not (modulate_scale or modulate_shift):
            raise ValueError("At least one of modulate_scale / modulate_shift must be True.")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.latent_dim = latent_dim
        self.num_latent = num_latent
        self.encoder_mode = encoder_mode
        self.siren_w0 = siren_w0
        self.code_dim = num_latent * latent_dim

        # Total input channels (data + optional conditioning).
        total_in_ch = in_channels if cond_dim is None else in_channels + cond_dim

        # --- Encoder ---------------------------------------------------------
        self.encoder = INREncoder(
            in_channels=total_in_ch,
            latent_dim=latent_dim,
            num_latent=num_latent,
            mode=encoder_mode,
            latent_grid=latent_grid,
            window_grid=window_grid,
            window_queries=window_queries,
            num_heads=num_heads,
            pe_method=pe_method,
        )
        # 2-D layout of the M tokens (row-major) — used for dynamics RoPE coordinates.
        self.latent_grid: tuple[int, int] = self.encoder.latent_grid

        # --- Latent dynamics (transformer blocks on M grid tokens) -----------
        norm_layer = nn.RMSNorm if rmsnorm else nn.LayerNorm
        self.dynamics_rope = bool(dynamics_rope)
        self.dynamics_blocks = nn.ModuleList(
            [
                TransformerBlock(
                    dim=latent_dim,
                    n_heads=num_heads,
                    activation=activation,
                    mlp_dim=mlp_factor * latent_dim,
                    dropout=dropout,
                    rmsnorm=rmsnorm,
                    std_ini=1e-2,
                    scaling=num_blocks,
                    rope=self.dynamics_rope,
                )
                for _ in range(num_blocks)
            ]
        )
        self.dynamics_norm = norm_layer(latent_dim)

        # --- Decoder: SIREN + local FiLM (Perceiver-style decoding) ----------
        self.decoder = SirenBlock(
            in_ch=2,  # 2D coordinates
            out_ch=out_channels,
            hidden_dim=siren_hidden_dim,
            num_layers=siren_num_layers,
            w0=siren_w0,
            modulation="local",
            token_dim=latent_dim,
            num_latent_tokens=num_latent,
            num_heads=num_heads,
            modulate_scale=modulate_scale,
            modulate_shift=modulate_shift,
            film_hidden_dim=film_hidden_dim,
            film_num_layers=film_num_layers,
        )

    # ------------------------------------------------------------------
    # Coordinate helpers
    # ------------------------------------------------------------------

    def _build_coords(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """Build normalized 2-D coordinate grid in [-1, 1]^2.

        Args:
            H: Grid height.
            W: Grid width.
            device: Target device.

        Returns:
            Coordinate tensor of shape (H*W, 2).
        """
        h = torch.linspace(-1, 1, H, device=device)
        w = torch.linspace(-1, 1, W, device=device)
        gh, gw = torch.meshgrid(h, w, indexing="ij")
        return torch.stack([gh, gw], dim=-1).reshape(H * W, 2)

    def _latent_coords(self, device: torch.device) -> torch.Tensor:
        """Build normalized coordinates of the latent grid cells in [-1, 1]^2.

        Args:
            device: Target device.

        Returns:
            Coordinate tensor of shape (1, M, 2), row-major on :attr:`latent_grid`.
        """
        gh, gw = self.latent_grid
        h = torch.linspace(-1, 1, gh, device=device)
        w = torch.linspace(-1, 1, gw, device=device)
        grid_h, grid_w = torch.meshgrid(h, w, indexing="ij")
        return torch.stack([grid_h, grid_w], dim=-1).reshape(1, gh * gw, 2)

    # ------------------------------------------------------------------
    # Component access (used by tests / diagnostics)
    # ------------------------------------------------------------------

    def encode_only(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Encode a field to latent tokens without running dynamics or decoding.

        Args:
            x: Input field of shape (B, C_in, H, W).
            cond: Optional conditioning (same contract as :meth:`forward`).

        Returns:
            Latent tokens of shape (B, M, d), row-major on the latent grid.
        """
        B, C, H, W = x.shape
        if cond is not None:
            if cond.dim() == 2:
                cond = cond.unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)
            x = torch.cat([x, cond], dim=1)
        return self.encoder(x)

    def decode_only(self, tokens: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Decode latent tokens to field values at the given coordinates.

        Args:
            tokens: Latent tokens of shape (B, M, d).
            coords: Observation coordinates in [-1, 1]^2, shape (H*W, 2).

        Returns:
            Field values of shape (B, H*W, C_out).
        """
        B = tokens.shape[0]
        c = coords.unsqueeze(0).expand(B, -1, -1)
        return self.decoder(c, tokens=tokens)

    def apply_dynamics(self, tokens: torch.Tensor) -> torch.Tensor:
        """Run the latent dynamics stack on grid-ordered token codes.

        Args:
            tokens: Latent tokens of shape (B, M, d), row-major on the latent grid.

        Returns:
            Evolved tokens of shape (B, M, d).
        """
        z = tokens
        coords = None
        if self.dynamics_rope:
            B = z.shape[0]
            coords = self._latent_coords(z.device).expand(B, -1, -1)  # (B, M, 2)
        for block in self.dynamics_blocks:
            z = block(z, coords=coords)
        return self.dynamics_norm(z)

    # ------------------------------------------------------------------
    # Full forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass: encode → dynamics → decode.

        Args:
            x: Input field of shape (B, C_in, H, W). For multi-step training this is the
                flattened input window ``(B, n_slices * C, H, W)``.
            cond: Optional conditioning. Either a spatial field (B, D_cond, H, W) or
                per-sample scalars (B, D_cond), broadcast to all pixels. Must match
                ``cond_dim`` if the model was built with one.

        Returns:
            Output field of shape (B, C_out, H, W).

        Raises:
            ValueError: If cond is provided but the model has no conditioning, or vice versa.
        """
        B, C, H, W = x.shape

        # 1. Encode: (B, C_total, H, W) → (B, M, d)
        z = self.encode_only(x, cond)

        # 2. Latent dynamics: evolve the latent code on its grid.
        z = self.apply_dynamics(z)

        # 3. Decode: SIREN + local FiLM on coordinates.
        coords = self._build_coords(H, W, x.device)  # (H*W, 2)
        out = self.decode_only(z, coords)  # (B, H*W, C_out)
        return out.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
