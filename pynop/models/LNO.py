import math
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union, Sequence, Callable
from pynop.core.blocks import (
    MLPBlock,
    TransformerBlock,
    GalerkinTransformerBlock,
    SlicingBlock,
    DeslicingBlock,
    PEBlock,
)
from pynop.core.ops import GalerkinAttention, FiniteDifferenceLayer
from pynop.core.norm import LayerNorm2d
from pynop.core.utils import ChebyshevBasis, print_stats


class ITLNO(nn.Module):
    """Latent Nonlinear Operator using self-attention in transformed domain.

    This module performs a forward integral transform using learned bases,
    applies self-attention in the transformed domain, and then reconstructs the output
    in the original spatial domain. It uses real basis functions only.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        modes (Union[int, Sequence[int]]): Number of modes for the integral transform. If int, uses the same
            value for both dimensions. If sequence, uses modes[0] for m1 and modes[1] for m2.
        num_blocks (int): Number of transformer blocks in the latent domain. Default: 4.
        hidden_channels (int): Hidden channel dimension for the latent representation. Default: 256.
        num_heads (int): Number of attention heads in transformer blocks. Default: 4.
        kernel_context (bool): Hypernetwork-style global conditioning of the basis generator.
            When True (default) and ``basis_mode != "cheb"``, a pooled summary of the lifted
            input (+ cond, if present) is mapped by a small MLP to a context vector that is
            concatenated to every point's positional encoding before the trunk generator — so
            the learned basis adapts to the *global* state of the field (regime, coefficients)
            without depending on pointwise values (no quadratic term). The Chebyshev basis is a
            fixed function of coordinates and ignores this flag. Default: True.
        mlp_layers (int): Number of layers in the basis generator and auxiliary MLPs. Default: 2.
        mlp_dim (int): Hidden dimension for the basis generator and auxiliary MLPs. Default: 128.
        activation (Callable): Activation function used in transformer blocks. Default: nn.GELU.
        mlp_act (Callable): Activation function used in MLP embedding blocks. Default: nn.GELU.
        mlp_factor (int): Expansion factor for the MLP hidden dimension. Default: 4.
        dropout (float): Dropout probability. Default: 0.
        ndim (int): Spatial dimension of the input domain. Default: 2.
        orthogonal_init (bool): Whether to use orthogonal initialization for basis weights. Default: True.
        cond_dim (Union[int, None]): Number of channels of the optional static conditioning tensor
            passed as ``cond`` to :meth:`forward`. When set, ``cond`` is **concatenated to the input
            along the channel dimension** before the lifting layer (the lifting then takes
            ``in_channels + cond_dim`` channels), so it must be provided at every forward call.
            Accepted shapes: ``(B, D, H, W)`` spatial field or ``(B, D)`` per-sample vector
            (broadcast to a constant field). When None the model does not accept ``cond``. Default: None.
        basis_mode (str): Type of basis to use for the integral transform ("learned" or "cheb"). Default: "learned".
        rmsnorm (bool): Whether to use RMS normalization instead of layer norm. Default: True.
        verbose (bool): Whether to print additional model information. Default: False.
        std_init (float): Standard deviation used for initial weight scaling in the transformer blocks. Default: 2e-2.
        pe (str or None): Positional encoding method passed to PEBlock. When set, the encoded positions are also concatenated to the lifted features (through a 1-layer mixer MLP) so the signal path sees them; when None, raw coordinates feed the basis generator only and nothing is added to the signal path. Default: None.
        pe_param (float): Frequency scale forwarded to PEBlock as ``max_freq_val``, only for Fourier-family methods ("random_fourier"/"random_ipe": Gaussian sigma; "fourier"/"ipe": max frequency). Not used with "adaptive" (frequencies are derived from the grid resolution), "siren" or "mlp". Default: 10.
        transform_normalization (str): Extra forward-transform scaling on top of the built-in unit-norm basis. The kernel columns are always normalized to unit L2 norm and used in BOTH transforms ("mode" is therefore the built-in behavior); "glob" additionally multiplies the coefficients by N^e with a learnable exponent e. Default: "mode".
        n_local_conv (int): Number of differential conv layers in the local branch (0 = disabled). Default: 0.
        local_filters (Union[int, Sequence[int], None]): Number of filters per local conv layer. If int, all layers use this value; if sequence, one value per layer; if None, hidden_channels is used. Default: None.
        local_kernel_size (int): Spatial kernel size for the differential conv (odd int). Default: 3.
        grid_width (float): Physical domain width for the 1/h rescaling of the local branch (e.g. 2.0 for [-1, 1]). Default: 2.0.
        latent_rope (bool): Positional encoding of the ``m1 x m2`` latent mode grid inside the attention blocks. If True (default), each block uses a 2-D rotary embedding (:class:`~pynop.core.encoding.AdaptiveRoPE2D`) driven by the absolute mode coordinates — relative position between modes is encoded rotationally in q/k, and no additive PE is added to the latent tokens. If False, fall back to the legacy additive MLP positional encoding on the same grid (``latent_pe``). Default: True.
        latent_rope_kwargs (dict or None): Extra keyword arguments forwarded to ``AdaptiveRoPE2D`` for the latent blocks (e.g. ``{"base": 8.0}`` to narrow/widen the frequency band). Only used when ``latent_rope=True``. Default: None.

    Attributes:
        last_kernel (torch.Tensor or None): The effective integral-transform basis used by the most
            recent forward call — shape ``(B, H*W, m1*m2)``, the generator output normalized to
            **unit-norm columns** (the exact basis both transforms use), with gradient. Side output consumed by
            auxiliary regularizers (e.g. the orthogonality loss of the Lightning training wrapper) and
            by inspection tools; not part of the forward return value. Declared in ``__init__`` (as
            ``None``) so consumers can detect kernel-exposing models at construction time; set to a
            tensor during every forward call. Because the columns are unit-norm, losses computed on it
            (e.g. the off-diagonal Gram penalty) are invariant to the absolute scale of the generated
            kernel.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: Union[int, Sequence[int]],
        num_blocks: int = 4,
        hidden_channels: int = 256,
        num_heads: int = 4,
        kernel_context: bool = True,
        mlp_layers: int = 2,
        mlp_dim: int = 128,
        activation: Callable = nn.GELU,
        mlp_act=nn.GELU,
        mlp_factor: int = 4,
        dropout: float = 0,
        ndim: int = 2,
        orthogonal_init: bool = True,
        cond_dim: Union[int, None] = None,
        basis_mode: str = "learned",
        rmsnorm: bool = True,
        verbose: bool = False,
        std_init=2e-2,
        pe=None,
        pe_param=10,
        transform_normalization: str = "mode",
        n_local_conv: int = 0,
        local_filters: Union[int, Sequence[int], None] = None,
        local_kernel_size: int = 3,
        grid_width: float = 2.0,
        latent_rope: bool = True,
        latent_rope_kwargs: Union[dict, None] = None,
    ):

        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.m1 = modes if isinstance(modes, int) else modes[0]
        self.m2 = modes if isinstance(modes, int) else modes[1]
        self.ndim = ndim
        self.cond_dim = cond_dim
        self.basis_mode = basis_mode
        self.verbose = verbose
        self.pe = pe

        # Side output of forward(): the effective integral-transform basis used by the most recent
        # call (shape (B, H*W, m1*m2), unit-norm columns, with gradient). Declared here so consumers
        # can detect kernel-exposing models at construction time; None until the first forward.
        self.last_kernel = None

        norm_layer = nn.RMSNorm if rmsnorm else nn.LayerNorm

        # The optional conditioning tensor is concatenated to the input along the channel
        # dimension before lifting (see forward), so the lifting layer sees in_channels + cond_dim.
        cdim = cond_dim if cond_dim is not None else 0
        self.lifting = nn.Linear(in_channels + cdim, hidden_channels, bias=True)
        self.latent_projection = nn.Linear(hidden_channels, hidden_channels, bias=True)

        # Only Fourier-family methods consume a fixed frequency scale; "adaptive"
        # derives frequencies from the grid resolution (Nyquist), and "siren"/"mlp"
        # don't use one at all.
        pe_kwargs = {"max_freq_val": pe_param} if pe in ("random_fourier", "fourier", "ipe", "random_ipe") else {}
        self.pelayer = PEBlock(
            ndim,
            hidden_channels,
            method=pe,
            mlp_dim=hidden_channels,
            mlp_act=mlp_act,
            **pe_kwargs,
        )

        # Basis-generator input: a learned positional encoding (hidden_channels)
        # when `pe` is a method, or the raw coordinates (ndim) when `pe is None`.
        basis_in_ch = ndim if pe is None else hidden_channels

        # Hypernetwork-style global conditioning of the basis generator: a pooled summary of the
        # lifted input (+ cond) is mapped to a context vector concatenated to every point's PE.
        # The Chebyshev basis is a fixed function of coordinates and cannot be conditioned.
        self.kernel_context = kernel_context and self.basis_mode != "cheb"
        if self.kernel_context:
            self.context_mlp = MLPBlock(
                out_ch=hidden_channels,
                in_ch=hidden_channels,
                hidden_dim=mlp_dim,
                num_layers=1,
                activation=mlp_act,
            )
            basis_in_ch += hidden_channels

        # When a PE method is set, its output is also concatenated to the lifted
        # features (signal path); with pe=None nothing is added to the signal path.
        if pe is not None:
            self.mixer = MLPBlock(
                out_ch=hidden_channels,
                in_ch=2 * hidden_channels,
                hidden_dim=hidden_channels,
                num_layers=1,
                activation=mlp_act,
            )

        # self.norm1 = AdaRMSNorm(hidden_channels, hidden_channels)
        self.norm1 = norm_layer(hidden_channels)

        if self.basis_mode == "cheb":
            self.trunk_generator = ChebyshevBasis(self.m1, self.m2)
        else:
            self.trunk_generator = MLPBlock(
                out_ch=self.m1 * self.m2,
                in_ch=basis_in_ch,
                hidden_dim=mlp_dim,
                num_layers=mlp_layers,
                activation=mlp_act,
            )

        if orthogonal_init:
            self.ortho_init_weights(self.trunk_generator)

        # Learnable global gain of the inverse integral transform. The kernel columns are unit-norm
        # (see forward), so with an orthonormal basis s = 1 is exactly the orthogonal projection —
        # the parameter has a well-defined meaning and no scale degeneracy with the kernel.
        self.it_scale_inverse = nn.Parameter(torch.ones(1))

        # Extra forward-transform scaling on top of the built-in unit-norm columns:
        #   "mode" — none (unit-norm basis, default)
        #   "glob" — multiply coefficients by N^e with learnable exponent e
        if transform_normalization not in ("mode", "glob"):
            raise ValueError(f"transform_normalization must be 'mode' or 'glob', got {transform_normalization!r}")
        self.transform_normalization = transform_normalization
        if transform_normalization == "glob":
            # e=-0.5 gives 1/sqrt(N) (orthonormal basis case); model learns the optimal value
            self.it_scale_forward_exp = nn.Parameter(torch.tensor(-0.5))

        # Positional information of the m1 x m2 latent mode grid: rotary embedding
        # inside the attention blocks (default) or legacy additive MLP PE.
        self.latent_rope = latent_rope
        if not latent_rope:
            self.latent_pe = MLPBlock(2, hidden_channels, num_layers=1, activation=activation)

        # List of attention modules
        self.ops = nn.ModuleList()

        for i in range(num_blocks):
            self.ops.append(
                TransformerBlock(
                    dim=hidden_channels,
                    n_heads=num_heads,
                    activation=activation,
                    mlp_dim=mlp_factor * hidden_channels,
                    dropout=dropout,
                    rmsnorm=rmsnorm,
                    scaling=num_blocks,
                    std_ini=std_init,
                    rope=latent_rope,
                    rope_kwargs=latent_rope_kwargs,
                )
            )

        self.projection = nn.Linear(hidden_channels, out_channels, bias=True)

        # --- Local differential branch (NeuralOperator-style) ---
        self.n_local_conv = n_local_conv
        if n_local_conv > 0:
            if local_filters is None:
                filters = [hidden_channels] * n_local_conv
            elif isinstance(local_filters, int):
                filters = [local_filters] * n_local_conv
            else:
                filters = list(local_filters)
                assert (
                    len(filters) == n_local_conv
                ), f"local_filters has {len(filters)} entries but n_local_conv={n_local_conv}"
            self.local_conv = nn.ModuleList()
            for i in range(n_local_conv):
                in_ch = in_channels if i == 0 else filters[i - 1]
                out_ch = out_channels if i == n_local_conv - 1 else filters[i]
                is_last = i == n_local_conv - 1
                self.local_conv.append(
                    FiniteDifferenceLayer(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=local_kernel_size,
                        grid_width=grid_width,
                        use_bias=True,
                        norm=LayerNorm2d if not is_last else None,
                        activation=mlp_act if not is_last else None,
                    )
                )

    def _local_branch(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the stack of differential convolutions on the raw input.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, C_out, H, W).
        """
        for conv in self.local_conv:
            x = conv(x)
        return x

    def ortho_init_weights(self, module, gain=1.0):
        for m in module.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=gain)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, cond: Union[None, torch.Tensor] = None):
        """Forward pass: integral transform -> latent attention -> inverse transform (+ local branch).

        Args:
            x: Input tensor of shape ``(B, in_channels, H, W)``.
            cond: Optional static conditioning tensor — required when the model was built with
                ``cond_dim != None``. Shape ``(B, cond_dim, H, W)`` (spatial field) or
                ``(B, cond_dim)`` (per-sample vector, broadcast to a constant field). It is
                concatenated to ``x`` along the channel dimension before the lifting layer and
                therefore also feeds the global context of the basis generator.

        Returns:
            Output tensor of shape ``(B, out_channels, H, W)``. The effective integral-transform
            basis used by this call is cached in :attr:`last_kernel`.

        Raises:
            ValueError: If ``cond`` is missing although ``cond_dim`` was set at construction, if
                it is provided although the model has no ``cond_dim``, or if its shape is
                incompatible with the input and ``cond_dim``.
        """

        B, C, H, W = x.shape
        x_in = x  # save original (B, C, H, W) for local branch (no cond: spatial high-freq details only)

        if self.cond_dim is not None and cond is None:
            raise ValueError(
                f"{type(self).__name__} was built with cond_dim={self.cond_dim}: forward() must "
                "receive the conditioning tensor `cond`."
            )
        if cond is not None:
            if self.cond_dim is None:
                raise ValueError(f"{type(self).__name__}.forward received a conditioning tensor but the model was built without `cond_dim`.")
            if len(cond.shape) == 2:  # per-sample vector (B, D): broadcast to a constant spatial field
                if cond.shape[1] != self.cond_dim:
                    raise ValueError(f"cond has {cond.shape[1]} channels but the model expects cond_dim={self.cond_dim}.")
                cond = cond.unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)
            elif tuple(cond.shape[-3:]) != (self.cond_dim, H, W):
                raise ValueError(
                    f"cond shape {tuple(cond.shape)} is incompatible with input "
                    f"(B={B}, C={C}, H={H}, W={W}) and cond_dim={self.cond_dim}."
                )
            x = torch.cat([x, cond], dim=1)

        x = x.permute(0, 2, 3, 1)
        x = self.lifting(x)
        x = self.norm1(x)

        if self.verbose:
            print_stats(x.view(B, H * W, -1), -1, "after lifting:")

        h_coords = torch.linspace(-1, 1, H, device=x.device)
        w_coords = torch.linspace(-1, 1, W, device=x.device)
        grid_h, grid_w = torch.meshgrid(h_coords, w_coords, indexing="ij")
        coords = torch.stack([grid_h, grid_w], dim=-1).unsqueeze(0)
        pe = self.pelayer(coords)

        # A Chebyshev basis is a fixed function of the raw coordinates; a learned
        # basis consumes the positional encoding.
        trunk_input = coords if self.basis_mode == "cheb" else pe

        if self.kernel_context:
            # Hypernetwork-style global conditioning: a pooled summary of the lifted input
            # (cond already concatenated into it) is mapped to a per-sample context vector and
            # broadcast over space. The basis adapts to the *global* state of the field, not to
            # pointwise values — no quadratic term in the transform. Per-sample bases require
            # full-batch evaluation of the generator.
            ctx = self.context_mlp(x.mean(dim=(1, 2)))  # (B, hidden)
            trunk_input = torch.cat(
                [trunk_input.expand(B, -1, -1, -1), ctx.unsqueeze(1).unsqueeze(2).expand(B, H, W, -1)], dim=-1
            )
            kernel = self.trunk_generator(trunk_input).view(B, H * W, self.m1 * self.m2)  # (B, N, M)
        else:
            # Shared basis (function of position only): evaluate once on the batch-1 input and
            # broadcast — no per-sample work in the generator.
            kernel = self.trunk_generator(trunk_input).view(1, H * W, self.m1 * self.m2).expand(B, -1, -1)  # (B, N, M)

        if self.pe is not None:
            x = torch.cat([x, pe.expand(B, -1, -1, -1)], dim=-1)
            x = self.mixer(x)

        x = x.view(B, H * W, -1)

        if self.verbose:
            print_stats(kernel, -1, "kernel coord")

        # Effective basis: unit-norm columns used by BOTH transforms. The column normalization
        # makes the transform pair exactly invariant to any global scaling of the generated
        # kernel (phi(aK) = phi(K)), so no separate gauge fixing is needed; with an orthonormal kernel
        # this is exactly the orthogonal projection; in general it removes per-mode norm variation
        # so no uncontrolled per-mode gain leaks into the coefficients or the reconstruction.
        d = torch.norm(kernel, p=2, dim=1, keepdim=True)  # [B, 1, M]
        phi = kernel / (d + 1e-8)

        if self.verbose:
            print_stats(phi, -1, "effective basis:")

        # Cached as a side output so auxiliary regularizers (e.g. the orthogonality loss in the
        # Lightning wrapper) and inspection tools can access it without re-running forward.
        self.last_kernel = phi

        # Forward integral transform: project x onto the unit-norm basis modes.
        xhat = torch.einsum("bnc,bnm->bmc", x, phi)
        if self.transform_normalization == "glob":
            # Extra global scale N^e with learnable exponent e (on top of unit-norm columns).
            n_points = H * W
            fwd_scale = torch.pow(torch.tensor(n_points, dtype=x.dtype, device=x.device), self.it_scale_forward_exp)
            xhat = xhat * fwd_scale
        xhat = self.latent_projection(xhat)

        # Latent positional information on the m1 x m2 mode grid: gives the latent
        # modes an explicit order so the self-attention in the transformed domain is
        # not permutation-invariant.
        m1_coords = torch.linspace(-1, 1, steps=self.m1, device=xhat.device)
        m2_coords = torch.linspace(-1, 1, steps=self.m2, device=xhat.device)
        grid_m1, grid_m2 = torch.meshgrid(m1_coords, m2_coords, indexing="ij")

        if self.latent_rope:
            # Rotary embedding inside each block, driven by the absolute mode
            # coordinates. The 4-D form (B, m1, m2, 2) is passed so non-square
            # mode grids are unambiguous for the RoPE Nyquist-adaptive band.
            m_coords = torch.stack([grid_m1, grid_m2], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

            if self.verbose:
                print_stats(xhat, -1, "after IT:")

            # Multi-head attention in transformed domain (RoPE on mode coordinates)
            for i, op in enumerate(self.ops):
                xhat = op(xhat, coords=m_coords)
                if self.verbose:
                    print_stats(xhat, -1, f"after ATT: module {i}")
        else:
            # Legacy path: additive MLP positional encoding on the mode grid.
            m_coords = torch.stack([grid_m1, grid_m2], dim=-1).view(self.m1 * self.m2, 2)
            pe_latent = self.latent_pe(m_coords.unsqueeze(0).expand(B, -1, -1))  # [B, M, hidden]
            xhat = xhat + pe_latent

            if self.verbose:
                print_stats(xhat, -1, "after IT:")

            # Multi-head attention in transformed domain
            for i, op in enumerate(self.ops):
                xhat = op(xhat)
                if self.verbose:
                    print_stats(xhat, -1, f"after ATT: module {i}")

        # Go back to spatial domain (same unit-norm basis as the forward transform; with an
        # orthonormal basis and it_scale_inverse = 1 this is exactly the orthogonal projection).
        x_rec = torch.einsum("bmc,bnm->bnc", xhat, phi) * self.it_scale_inverse

        if self.verbose:
            print_stats(x_rec, -1, "after REC:")

        # Mixing channels
        x_rec = self.projection(x_rec)
        x_rec = x_rec.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()

        # Local differential branch (high-frequency spatial details)
        if self.n_local_conv > 0:
            x_rec = x_rec + self._local_branch(x_in)

        if self.verbose:
            print_stats(x_rec, 1, "Final:")

        return x_rec


class LatentGalerkin(nn.Module):
    """
    Projection using Galerkin Cross-Attention to M latent tokens.

    This module lifts the input field to a hidden space, projects spatial features onto a
    set of latent tokens using Galerkin cross-attention, refines the latent representation
    through transformer blocks, and decodes it back to the original spatial domain.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        modes (int): Number of latent modes / tokens used for Galerkin projection.
        num_blocks (int): Number of transformer blocks applied in latent space. Default: 4.
        hidden_channels (int): Hidden feature dimension for lifted and latent representations. Default: 256.
        num_heads (int): Number of attention heads in Galerkin/Transformer blocks. Default: 4.
        activation (Callable): Activation function used by Transformer blocks. Default: nn.GELU.
        mlp_act (Callable): Activation function used by MLP blocks. Default: nn.GELU.
        mlp_factor (int): Expansion factor for Transformer MLP hidden dimension. Default: 4.
        dropout (float): Dropout probability inside transformer blocks. Default: 0.
        dim (int): Spatial input dimensionality (typically 2 for 2D grids). Default: 2.
        cond_dim (Union[int, None]): Dimension of optional conditioning vector. If provided, a conditioning embedding is used. Default: None.
        latent_attention (str): Type of latent attention block to use, either "galerkin" or any standard transformer. Default: "galerkin".
        verbose (bool): If True, prints intermediate tensor statistics during forward pass. Default: False.
        galerkin_norm (bool): Whether to apply normalization inside Galerkin attention layers. Default: False.
        rmsnorm (bool): Whether to use RMS normalization instead of layer norm for the block norms. Default: True.
        pe (str or None): Positional encoding method passed to PEBlock; if None, no positional encoding is applied. Default: "adaptive".
        pe_param (float): Frequency scale forwarded to PEBlock as ``max_freq_val``, only for Fourier-family methods ("random_fourier"/"random_ipe": Gaussian sigma; "fourier"/"ipe": max frequency). Not used with "adaptive" (frequencies are derived from the grid resolution), "siren" or "mlp". Default: 10.
        std_init (float): Standard deviation for weight initialization in the Galerkin attention encoder/decoder. Default: 1e-2.
        n_local_conv (int): Number of differential conv layers in the local branch (0 = disabled). Default: 0.
        local_filters (Union[int, Sequence[int], None]): Number of filters per local conv layer. If int, all layers use this value; if sequence, one value per layer; if None, hidden_channels is used. Default: None.
        local_kernel_size (int): Spatial kernel size for the differential conv (odd int). Default: 3.
        grid_width (float): Physical domain width for the 1/h rescaling of the local branch (e.g. 2.0 for [-1, 1]). Default: 2.0.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int,
        num_blocks: int = 4,
        hidden_channels: int = 256,
        num_heads: int = 4,
        activation: Callable = nn.GELU,
        mlp_act=nn.GELU,
        mlp_factor: int = 4,
        dropout: float = 0,
        dim: int = 2,
        cond_dim: Union[int, None] = None,
        latent_attention="galerkin",
        verbose: bool = False,
        galerkin_norm=True,
        rmsnorm: bool = True,
        pe="adaptive",
        pe_param=10,
        std_init=1e-2,
        n_local_conv: int = 0,
        local_filters: Union[int, Sequence[int], None] = None,
        local_kernel_size: int = 3,
        grid_width: float = 2.0,
    ):

        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.dim = dim
        self.hidden_channels = hidden_channels
        self.pe_method = pe
        self.verbose = verbose
        self.pe = pe

        norm_layer = nn.RMSNorm if rmsnorm else nn.LayerNorm

        cdim = cond_dim if cond_dim is not None else 0
        self.lifting = nn.Linear(in_channels + cdim, hidden_channels, bias=True)

        if pe is not None:
            # Only Fourier-family methods consume a fixed frequency scale; "adaptive"
            # derives frequencies from the grid resolution (Nyquist), and "siren"/"mlp"
            # don't use one at all.
            pe_kwargs = {"max_freq_val": pe_param} if pe in ("random_fourier", "fourier", "ipe", "random_ipe") else {}
            self.pelayer = PEBlock(
                dim,
                hidden_channels,
                method=pe,
                mlp_dim=hidden_channels,
                mlp_act=mlp_act,
                **pe_kwargs,
            )

            self.mixer = MLPBlock(
                out_ch=hidden_channels,
                in_ch=2 * hidden_channels,
                hidden_dim=hidden_channels,
                num_layers=1,
                activation=mlp_act,
            )

        self.encoder = GalerkinAttention(
            dim=hidden_channels, heads=num_heads, kv_normalization=galerkin_norm, std_ini=std_init
        )
        self.decoder = GalerkinAttention(
            dim=hidden_channels, heads=num_heads, kv_normalization=galerkin_norm, std_ini=std_init
        )

        self.forward_queries = nn.Parameter(torch.randn(1, self.modes, self.hidden_channels))

        self.backward_queries_predictor = MLPBlock(
            out_ch=hidden_channels,
            in_ch=hidden_channels,
            hidden_dim=hidden_channels,
            num_layers=1,
            activation=mlp_act,
        )

        self.norm1 = norm_layer(hidden_channels)
        # self.norm2 = nn.RMSNorm(hidden_channels)

        # List of attention modules

        if latent_attention.lower() == "galerkin":
            block = partial(
                GalerkinTransformerBlock,
                dim=hidden_channels,
                heads=num_heads,
                mlp_dim=mlp_factor * hidden_channels,
                dropout=dropout,
                std_ini=1e-2,
                scaling=num_blocks,
            )
        else:
            block = partial(
                TransformerBlock,
                dim=hidden_channels,
                n_heads=num_heads,
                activation=activation,
                mlp_dim=mlp_factor * hidden_channels,
                dropout=dropout,
                rmsnorm=True,
                std_ini=1e-2,
                scaling=num_blocks,
            )

        self.ops = nn.ModuleList()

        for i in range(num_blocks):
            self.ops.append(block())

        self.projection = nn.Linear(hidden_channels, out_channels, bias=True)

        # --- Local differential branch (NeuralOperator-style) ---
        self.n_local_conv = n_local_conv
        if n_local_conv > 0:
            if local_filters is None:
                filters = [hidden_channels] * n_local_conv
            elif isinstance(local_filters, int):
                filters = [local_filters] * n_local_conv
            else:
                filters = list(local_filters)
                assert (
                    len(filters) == n_local_conv
                ), f"local_filters has {len(filters)} entries but n_local_conv={n_local_conv}"
            self.local_conv = nn.ModuleList()
            for i in range(n_local_conv):
                in_ch = in_channels if i == 0 else filters[i - 1]
                out_ch = out_channels if i == n_local_conv - 1 else filters[i]
                is_last = i == n_local_conv - 1
                self.local_conv.append(
                    FiniteDifferenceLayer(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=local_kernel_size,
                        grid_width=grid_width,
                        use_bias=True,
                        norm=LayerNorm2d if not is_last else None,
                        activation=mlp_act if not is_last else None,
                    )
                )

    def _local_branch(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the stack of differential convolutions on the raw input.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, C_out, H, W).
        """
        for conv in self.local_conv:
            x = conv(x)
        return x

    def encode(
        self,
        x: torch.Tensor,
        cond: Union[None, torch.Tensor] = None,
    ):

        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)

        if cond is not None:
            if len(cond.shape) == 2:
                cond = cond[:, None, None, :]
            x = torch.cat([x, cond], dim=-1)

        x = self.lifting(x).view(B, H * W, -1)
        x = self.norm1(x)

        if self.pe is not None:
            h_coords = torch.linspace(-1, 1, H, device=x.device)
            w_coords = torch.linspace(-1, 1, W, device=x.device)
            grid_h, grid_w = torch.meshgrid(h_coords, w_coords, indexing="ij")
            coords = torch.stack([grid_h, grid_w], dim=-1).unsqueeze(0)  # 1, H, W, 2
            pe = self.pelayer(coords).view(1, H * W, -1)
            pe = pe.expand(B, -1, -1)
            x = torch.cat([x, pe], dim=-1)
            x = self.mixer(x)

        # Galerkin Cross Attention -> Q [B, N, D] K^TV [B, D, D] -> [B, M, C]
        z = self.encoder(x=self.forward_queries.expand(B, -1, -1), context=x)

        if self.verbose:
            print_stats(z, -1, "after IT:")

        # Multi-head attention
        for i, op in enumerate(self.ops):
            z = op(z)
            if self.verbose:
                print_stats(z, -1, f"after ATT module {i+1}:")

        return z, x

    def decode(self, z, q, out_shape):
        B = z.size(0)
        x = self.decoder(x=self.backward_queries_predictor(q), context=z)  # [B, H*W, C]
        H, W = out_shape
        if self.verbose:
            print_stats(x.view(B, H * W, -1), -1, "after REC:")

        x = self.projection(x)
        x = x.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward(
        self,
        x: torch.Tensor,
        cond: Union[None, torch.Tensor] = None,
    ):
        B, C, H, W = x.shape
        z, q = self.encode(x, cond)
        x_rec = self.decode(z, q, (H, W))

        # Local differential branch (high-frequency spatial details)
        if self.n_local_conv > 0:
            x_rec = x_rec + self._local_branch(x)

        return x_rec


class LatentTransolver(nn.Module):
    """Latent Transolver: projects to a reduced latent space via Transolver3 slicing,
    applies self-attention blocks in the latent space, then reconstructs via deslicing.

    Unlike the full Transolver3 block (which does forward + inverse transform at every
    layer), this model performs the transform **once**, processes the latent
    representation with multiple attention blocks, and applies the inverse transform
    only at the end.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        modes: Number of latent slices M (Transolver3 slicing dimension).
        num_blocks: Number of transformer blocks in the latent space.
        hidden_channels: Hidden feature dimension (C = D in Transolver3).
        num_heads: Number of attention heads.
        mlp_layers: Number of layers in the conditioning embedding MLP.
        mlp_dim: Hidden dimension of the conditioning/preprocessing MLPs.
        activation: Activation class for transformer blocks.
        mlp_act: Activation class for auxiliary MLPs (cond embedding, preprocessing).
        mlp_factor: Expansion factor for the transformer MLP hidden dim.
        dropout: Dropout probability in transformer blocks.
        rmsnorm: Use RMSNorm (True) or LayerNorm (False).
        cond_dim: Optional conditioning dimension.
        latent_attention: "vanilla" (standard TransformerBlock) or "galerkin".
        std_init: Standard deviation for weight initialization in attention blocks.
        n_local_conv: Number of differential conv layers in the local branch (0 = disabled).
        local_filters: Number of filters per local conv layer. If int, all layers use
            this value. If sequence, one value per layer. Default: hidden_channels.
        local_kernel_size: Spatial kernel size for the differential conv (odd int).
        grid_width: Physical domain width for the 1/h rescaling (e.g. 2.0 for [-1, 1]).
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes: int,
        num_blocks: int = 4,
        hidden_channels: int = 256,
        num_heads: int = 4,
        mlp_layers: int = 2,
        mlp_dim: int = 128,
        activation: Callable = nn.GELU,
        mlp_act=nn.GELU,
        mlp_factor: int = 4,
        dropout: float = 0,
        rmsnorm: bool = True,
        cond_dim: Union[int, None] = None,
        latent_attention: str = "vanilla",
        std_init: float = 2e-2,
        n_local_conv: int = 0,
        local_filters: Union[int, Sequence[int], None] = None,
        local_kernel_size: int = 3,
        grid_width: float = 2.0,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.hidden_channels = hidden_channels

        self.lifting = nn.Linear(in_channels, hidden_channels, bias=True)

        self.encoder = SlicingBlock(hidden_channels, hidden_channels, modes)
        self.decoder = DeslicingBlock(hidden_channels, hidden_channels)

        self.pe = MLPBlock(2, hidden_channels, hidden_dim=hidden_channels)
        self.mixer = nn.Linear(2 * hidden_channels, hidden_channels)

        if cond_dim is not None:
            self.cond_embedding = MLPBlock(
                out_ch=hidden_channels,
                in_ch=cond_dim,
                hidden_dim=mlp_dim,
                num_layers=mlp_layers,
                activation=mlp_act,
            )

        norm_layer = nn.RMSNorm if rmsnorm else nn.LayerNorm

        self.norm = norm_layer(hidden_channels)
        self.post_norm = norm_layer(hidden_channels)

        # List of attention modules
        self.latent_preprocessing = MLPBlock(
            out_ch=hidden_channels,
            in_ch=hidden_channels,
            hidden_dim=mlp_dim,
            num_layers=1,
            activation=mlp_act,
            norm=norm_layer,
        )

        if latent_attention.lower() == "galerkin":
            block = partial(
                GalerkinTransformerBlock,
                dim=hidden_channels,
                heads=num_heads,
                mlp_dim=mlp_factor * hidden_channels,
                dropout=dropout,
                std_ini=std_init,
                scaling=num_blocks,
            )
        else:
            block = partial(
                TransformerBlock,
                dim=hidden_channels,
                n_heads=num_heads,
                activation=activation,
                mlp_dim=mlp_factor * hidden_channels,
                dropout=dropout,
                rmsnorm=rmsnorm,
                std_ini=std_init,
                scaling=num_blocks,
            )

        self.ops = nn.ModuleList()

        for i in range(num_blocks):
            self.ops.append(block())

        # self.projection = nn.Linear(hidden_channels, out_channels, bias=True)
        self.projection = MLPBlock(
            out_ch=out_channels,
            in_ch=hidden_channels,
            hidden_dim=mlp_dim,
            num_layers=2,
            activation=mlp_act,
            norm=norm_layer,
        )

        # --- Local differential branch (NeuralOperator-style) ---
        # Captures high-frequency spatial details that the global low-rank
        # latent path cannot represent. Rescaled by 1/h for resolution invariance.
        self.n_local_conv = n_local_conv
        if n_local_conv > 0:
            # Resolve filter widths per layer
            if local_filters is None:
                filters = [hidden_channels] * n_local_conv
            elif isinstance(local_filters, int):
                filters = [local_filters] * n_local_conv
            else:
                filters = list(local_filters)
                assert (
                    len(filters) == n_local_conv
                ), f"local_filters has {len(filters)} entries but n_local_conv={n_local_conv}"

            self.local_conv = nn.ModuleList()
            for i in range(n_local_conv):
                in_ch = in_channels if i == 0 else filters[i - 1]
                out_ch = out_channels if i == n_local_conv - 1 else filters[i]
                is_last = i == n_local_conv - 1
                self.local_conv.append(
                    FiniteDifferenceLayer(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=local_kernel_size,
                        grid_width=grid_width,
                        use_bias=True,
                        norm=LayerNorm2d if not is_last else None,
                        activation=mlp_act if not is_last else None,
                    )
                )

    def _local_branch(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the stack of differential convolutions.

        Args:
            x: Input tensor of shape (B, C_in, H, W).

        Returns:
            Output tensor of shape (B, C_out, H, W).
        """
        for conv in self.local_conv:
            x = conv(x)
        return x

    def encode(self, x, cond: Union[None, torch.Tensor] = None):

        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1)

        # PE original grid
        h_coords = torch.linspace(-1, 1, H, device=x.device)
        w_coords = torch.linspace(-1, 1, W, device=x.device)
        grid_h, grid_w = torch.meshgrid(h_coords, w_coords, indexing="ij")
        coords = torch.stack([grid_h, grid_w], dim=-1).unsqueeze(0)
        pe = self.pe(coords).expand(B, -1, -1, -1)

        # concat raw coords to input before lifting
        # print_stats(x, -1, "Input:")
        x = self.lifting(x)
        if cond is not None:
            cond = self.cond_embedding(cond)
            if len(cond.shape) == 2:
                cond = cond[:, None, None, :]
            x = x + cond
        x = self.norm(x)  # .view(B, H * W, -1)
        x = self.mixer(torch.cat([x, pe], dim=-1).view(B, H * W, -1))

        # print_stats(x, -1, "After Lifting:")

        z, slice_weights = self.encoder(x)
        # print_stats(x, -1, "After forward transform:")
        z = self.latent_preprocessing(z)
        # print_stats(z, -1, "preprocessed latent:")

        # Multi-head attention in latent space
        for i, op in enumerate(self.ops):
            z = op(z)
            # print_stats(z, -1, f"After attention block {i}:")

        return z, slice_weights

    def decode(self, z, slice_weights, out_shape):

        B = z.shape[0]
        # Deslicing
        x = self.decoder(z, slice_weights)
        # print_stats(x, -1, "After inverse transform")
        x = self.post_norm(x)
        # print_stats(x, -1, "After post_norm")
        x = self.projection(x)
        # print_stats(x, -1, "Final")
        H, W = out_shape
        x = x.view(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        return x

    def forward(
        self,
        x: torch.Tensor,
        cond: Union[None, torch.Tensor] = None,
    ):
        """Forward pass: global (latent) branch + optional local (differential conv) branch.

        Args:
            x: Input tensor of shape (B, C_in, H, W).
            cond: Optional conditioning tensor.

        Returns:
            Output tensor of shape (B, C_out, H, W).
        """
        # Global branch: slice → latent attention → deslice
        z, w = self.encode(x, cond)
        x_out = self.decode(z, w, x.shape[2:])

        # Local branch: differential convolutions (high-frequency spatial details)
        if self.n_local_conv > 0:
            x_out = x_out + self._local_branch(x)

        return x_out


class LatentNO(nn.Module):
    """Transformer-based Latent Neural Operator (TLNO) module.
    See https://github.com/L-I-M-I-T/LatentNeuralOperator/tree/main

    A neural operator architecture that combines transformer blocks with latent space
    projections for learning mappings between function spaces. The model uses attention
    mechanisms to learn relationships between spatial coordinates and input features,
    projecting them through a learned latent representation before decoding back to
    the output space.

    Args:
        in_channels (int): Number of input channels.
        out_channels (int): Number of output channels.
        d_model (int, optional): Dimension of the model representation. Defaults to 128.
        modes (int, optional): Number of tokens used to represent the latent space. Defaults to 256.
        num_heads (int, optional): Number of attention heads in transformer blocks. Defaults to 4.
        num_blocks (int, optional): Number of transformer blocks to stack. Defaults to 4.
        mlp_layers (int, optional): Number of layers in MLP blocks. Defaults to 1.
        mlp_dim (int, optional): Hidden dimension of MLP blocks. Defaults to 256.
        dropout (float, optional): Dropout rate. Defaults to 0.
        transformer_mlp_factor (int, optional): Multiplier for MLP dimension in transformer blocks. Defaults to 4.
        activation (Callable, optional): Activation function to use. Defaults to nn.GELU.
        dim (int, optional): Spatial dimension (2 for 2D, 3 for 3D, etc.). Defaults to 2.
        tau_ini (float, optional): Initial value of the learnable softmax temperatures (tau1/tau2) used in encode/decode. Defaults to 0.1.
        pe (str, optional): Positional encoding method passed to PEBlock (e.g. "random_fourier", "adaptive"). Defaults to "random_fourier".
        pe_param (float, optional): Frequency scale forwarded to PEBlock as ``max_freq_val``, only for Fourier-family methods ("random_fourier"/"random_ipe": Gaussian sigma; "fourier"/"ipe": max frequency). Not used with "adaptive" (frequencies are derived from the grid resolution), "siren" or "mlp". Defaults to 10.
        cond_dim (Union[int, None], optional): Dimension of optional conditioning vector added to the branch output. Defaults to None.
        std_init (float or None, optional): If not None, re-initializes all Linear/Embedding weights with this standard deviation. Defaults to None.
        rmsnorm (bool, optional): Whether to use RMS normalization instead of layer norm in the MLP blocks. Defaults to True.

    Attributes:
        trunk_projector (MLPBlock): Projects spatial coordinates to d_model dimension.
        branch_projector (MLPBlock): Projects input features to d_model dimension.
        attention_projector_forward (MLPBlock): Projects trunk output to latent dimension for attention scores.
        ops (nn.ModuleList): Stack of transformer blocks for latent space processing.
        out_mlp (MLPBlock): Projects decoded output to out_channels dimension."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        d_model: int = 128,
        modes: int = 256,
        num_heads: int = 4,
        num_blocks: int = 4,
        mlp_layers: int = 1,
        mlp_dim: int = 256,
        dropout: float = 0,
        transformer_mlp_factor: int = 4,
        activation: Callable = nn.GELU,
        dim: int = 2,
        tau_ini: float = 0.1,
        pe="random_fourier",
        pe_param=10,
        cond_dim=None,
        std_init=None,
        rmsnorm: bool = True,
    ):

        super().__init__()

        self.dim = dim
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.norm = nn.RMSNorm if rmsnorm else nn.LayerNorm
        self.modes = modes

        if cond_dim is not None:
            self.cond_embedding = MLPBlock(
                out_ch=d_model,
                in_ch=cond_dim,
                hidden_dim=mlp_dim,
                num_layers=1,
                activation=activation,
            )

        # Only Fourier-family methods consume a fixed frequency scale; "adaptive"
        # derives frequencies from the grid resolution (Nyquist), and "siren"/"mlp"
        # don't use one at all.
        pe_kwargs = {"max_freq_val": pe_param} if pe in ("random_fourier", "fourier", "ipe", "random_ipe") else {}
        self.pe = self.pelayer = PEBlock(
            dim,
            d_model,
            method=pe,
            mlp_dim=d_model,
            mlp_act=activation,
            **pe_kwargs,
        )

        self.trunk_projector = MLPBlock(
            in_ch=d_model,
            out_ch=d_model,
            hidden_dim=mlp_dim,
            num_layers=mlp_layers,
            activation=activation,
            norm=self.norm,
            dropout=dropout,
        )
        self.branch_projector = MLPBlock(
            in_ch=in_channels,
            out_ch=d_model,
            hidden_dim=mlp_dim,
            num_layers=mlp_layers,
            activation=activation,
            norm=self.norm,
            dropout=dropout,
        )

        self.tau1 = nn.Parameter(torch.ones(1, 1, modes) * tau_ini)
        self.tau2 = nn.Parameter(torch.ones(1, 1, modes) * tau_ini)

        self.attention_projector_forward = MLPBlock(
            in_ch=d_model,
            out_ch=modes,
            hidden_dim=d_model,
            num_layers=mlp_layers,
            activation=activation,
            norm=self.norm,
            dropout=dropout,
        )

        self.ops = nn.ModuleList()

        for i in range(num_blocks):
            self.ops.append(
                TransformerBlock(
                    dim=d_model,
                    n_heads=num_heads,
                    activation=activation,
                    mlp_dim=transformer_mlp_factor * d_model,
                    dropout=dropout,
                    scaling=1 / math.sqrt(2 * num_blocks),
                    std_ini=1e-2,
                )
            )

        self.out_mlp = MLPBlock(
            in_ch=d_model,
            out_ch=out_channels,
            hidden_dim=mlp_dim,
            num_layers=1,
            activation=activation,
            norm=None,
            dropout=dropout,
        )

        if std_init is not None:
            self.apply(partial(self._init_weights, std=std_init))

    def _init_weights(self, module, std=0.0002):
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            module.weight.data.normal_(mean=0.0, std=std)
            if isinstance(module, torch.nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, torch.nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()

    def encode(self, x: torch.Tensor, cond: Union[None, torch.Tensor] = None):
        # takes the last time step

        B, C, H, W = x.shape

        x = x.permute(0, 2, 3, 1).reshape(B, H * W, C).contiguous()

        h_coords = torch.linspace(-1, 1, H, device=x.device)
        w_coords = torch.linspace(-1, 1, W, device=x.device)
        grid_h, grid_w = torch.meshgrid(h_coords, w_coords, indexing="ij")

        coords = torch.stack([grid_h, grid_w], dim=-1)  # [H, W, 2]
        coords = coords.view(1, H * W, -1)
        # concatenate the raw grid coordinates to input signal

        # use PE to generate the projection matrix
        pe = self.pe(coords)
        trunk_output = self.trunk_projector(pe)  # -> [B, H*W, d_model]
        # score = self.trunk_projector(pe).expand(B, -1, -1)
        # print_stats(trunk_output, -1, "trunk")

        branch_output = self.branch_projector(x)
        # print_stats(branch_output, -1, "branch")
        if cond is not None:
            cond = self.cond_embedding(cond)
            if len(cond.shape) == 2:
                cond = cond[:, None, :]
            branch_output = branch_output + cond

        # Only one head. Maybe we can use a multi head prohjection ? also why not using a single MLP to compute score from pe?
        score = self.attention_projector_forward(trunk_output)  # / math.sqrt(trunk_output.size(-1))  # [B, H*W, modes]
        # print_stats(score, -1, "score")

        tau1 = F.relu(self.tau1) + 1e-6
        tau2 = F.relu(self.tau2) + 1e-6
        score_encode = torch.softmax(score / tau1, dim=1).expand(B, -1, -1)
        score_decode = torch.softmax(score / tau2, dim=-1).expand(B, -1, -1)
        z = torch.einsum("bnm,bnc->bmc", score_encode, branch_output)
        # print_stats(z, -1, "latent")

        for block in self.ops:
            z = block(z)
        # print_stats(z, -1, "latent final")

        return z, score_decode

    def decode(self, z, score_decode, out_coords):
        B, M, C = z.shape
        r = torch.einsum("bij,bjc->bic", score_decode, z)
        # print_stats(r, -1, "rec")
        r = self.out_mlp(r)
        # print_stats(r, -1, "out")
        H, W = out_coords
        r = r.permute(0, 2, 1).contiguous().reshape(B, self.out_channels, H, W)
        return r

    def forward(self, x: torch.Tensor, cond: Union[None, torch.Tensor] = None):
        B, C, H, W = x.shape
        z, score_decode = self.encode(x, cond)
        x = self.decode(z, score_decode, (H, W))
        return x
