"""Tests for ``CiaoSRUpsampler`` -- ``pynop.core.blocks``.

Covers the CiaoSR-style upsampler (drop-in replacement for
``BlockCrossAttentionUpsampler``): each output pixel attends to a K×K neighborhood of
latent tokens, with queries enriched by a fixed Fourier PE of the relative in-cell
position and the cell size:

* init validation: odd ``neighbor_k``, head divisibility;
* coordinate mapping (``_cell_coordinates``): regular-grid pixels map to the correct
  latent cell — regression guard for the old clamp upper bound (M-1-eps) that pushed
  every pixel of the last row/column into cell M-2 with relative position ~1;
  out-of-range coordinates pin to the border cell; cell-size encoding (scale invariance);
* neighborhood extraction (``_extract_patches``): one centered K×K patch per cell,
  replicate padding at boundaries, unfold offset ordering;
* attention: the fused ``F.scaled_dot_product_attention`` path matches an explicit
  matmul/softmax/matmul reference on identical weights; a CUDA guard proves a fused
  backend actually serves the call (the kernels reject 5-D layouts);
* layout dispatch: cell-grouped vs per-pixel gather — both layouts agree on regular
  integer-ratio grids, and the grouped path saves well over 100 MB of peak memory at
  128x128 / D=128 (no per-pixel neighborhood materialization);
* forward: output shape, non-divisible resolutions (no H % M1 == 0 requirement),
  arbitrary ``output_coords`` super-resolution, chunked vs unchunked equivalence,
  gradient flow to both inputs.

Run from the repository root::

    python -m pytest tests/test_ciao_sr_upsampler.py -v
"""

from __future__ import annotations

import pytest
import torch

from pynop.core.blocks import CiaoSRUpsampler


def _make_block(**overrides) -> CiaoSRUpsampler:
    """Build a small ``CiaoSRUpsampler`` for tests (D=32, C=16, K=3)."""
    params = dict(latent_dim=32, shortcut_dim=16, num_heads=4, neighbor_k=3, n_fourier_bands=8)
    params.update(overrides)
    return CiaoSRUpsampler(**params)


def _pixel_center_coords(B: int, H: int, W: int) -> torch.Tensor:
    """Regular pixel-center grid in [0, 1)^2, shape [B, H, W, 2] (x=col, y=row)."""
    gy = (torch.arange(H) + 0.5) / H
    gx = (torch.arange(W) + 0.5) / W
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    return torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)


# ── init validation ────────────────────────────────────────────────────────


def test_even_neighbor_k_rejected() -> None:
    with pytest.raises(ValueError, match="odd"):
        _make_block(neighbor_k=4)


def test_head_divisibility_rejected() -> None:
    with pytest.raises(ValueError, match="divisible"):
        CiaoSRUpsampler(latent_dim=30, shortcut_dim=16, num_heads=4)


# ── coordinate mapping ─────────────────────────────────────────────────────


def test_regular_grid_last_column_maps_to_last_cell() -> None:
    """Regression guard for the old clamp upper bound (M-1-eps).

    With W=64 and M2=8, output columns j >= 56 have continuous coordinate in
    [M2-1, M2): they must map to cell M2-1 with their true relative position, not to
    cell M2-2 with relative position ~1.
    """
    block = _make_block()
    B, H, W, M1, M2 = 1, 64, 64, 8, 8
    coords = _pixel_center_coords(B, H, W)

    flat_cell, coord4 = block._cell_coordinates(coords, M1, M2)

    # Last output column: lat_x in [7.06, 7.99] -> cell 7 for every row.
    assert torch.all(flat_cell[0, :, -1] % M2 == M2 - 1)
    # First output column: lat_x < 1 -> cell 0.
    assert torch.all(flat_cell[0, :, 0] % M2 == 0)
    # Relative positions stay in [0, 1).
    assert torch.all(coord4[..., :2] >= 0.0) and torch.all(coord4[..., :2] < 1.0)


def test_relative_position_inside_last_cell() -> None:
    block = _make_block()
    M1, M2 = 8, 8
    # Point at the center of the last cell: x = (M2 - 0.5) / M2.
    coords = torch.tensor([[[[(M2 - 0.5) / M2, (M1 - 0.5) / M1]]]])

    flat_cell, coord4 = block._cell_coordinates(coords, M1, M2)

    assert int(flat_cell[0, 0, 0]) == (M1 - 1) * M2 + (M2 - 1)
    assert abs(float(coord4[0, 0, 0, 0]) - 0.5) < 1e-6
    assert abs(float(coord4[0, 0, 0, 1]) - 0.5) < 1e-6


def test_out_of_range_clamps_to_border_cell() -> None:
    block = _make_block()
    M1, M2 = 8, 8

    # Exactly on the far corner (x = y = 1.0): last cell, no index out of bounds.
    flat_cell, coord4 = block._cell_coordinates(torch.tensor([[[[1.0, 1.0]]]]), M1, M2)
    assert int(flat_cell[0, 0, 0]) == (M1 - 1) * M2 + (M2 - 1)

    # Negative coordinates: first cell with relative position 0.
    flat_cell_neg, coord4_neg = block._cell_coordinates(torch.tensor([[[[-0.5, -0.5]]]]), M1, M2)
    assert int(flat_cell_neg[0, 0, 0]) == 0
    assert float(coord4_neg[0, 0, 0, 0]) == 0.0


def test_cell_size_encoding() -> None:
    block = _make_block()
    coords = torch.zeros(1, 4, 4, 2)

    _, coord4 = block._cell_coordinates(coords, M1=8, M2=16)

    assert torch.allclose(coord4[..., 2], torch.full_like(coord4[..., 2], 1.0 / 16))
    assert torch.allclose(coord4[..., 3], torch.full_like(coord4[..., 3], 1.0 / 8))


# ── neighborhood extraction ────────────────────────────────────────────────


def test_patch_shape() -> None:
    block = _make_block(neighbor_k=3)
    B, M1, M2, D = 1, 4, 5, 8

    patches = block._extract_patches(torch.randn(B, M1, M2, D))

    assert patches.shape == (B, M1 * M2, 9, D)


def test_center_token_is_the_cell_itself() -> None:
    """The center of the K×K patch must be the cell's own token.

    ``F.unfold`` orders patch offsets row-major over (dy, dx), so for odd K the center
    offset index is (K//2) * K + K//2 = K^2 // 2.
    """
    torch.manual_seed(0)
    block = _make_block(neighbor_k=3)
    B, M1, M2, D = 1, 4, 5, 8
    z = torch.randn(B, M1, M2, D)

    patches = block._extract_patches(z)
    center = patches[:, :, 9 // 2, :]  # [B, M1*M2, D]

    assert torch.allclose(center.reshape(B, -1), z.reshape(B, -1))


def test_boundary_replicate_padding() -> None:
    """Out-of-bounds offsets of edge cells must see replicated edge tokens, not zeros.

    For a corner cell the K×K neighborhood still contains its true interior neighbors;
    only the out-of-bounds rows/columns are filled by replicate padding (edge value
    repeated). Patch offset index = dy * K + dx for odd K.
    """
    block = _make_block(neighbor_k=3)
    B, M1, M2, D = 1, 2, 2, 4
    z = torch.arange(B * M1 * M2 * D, dtype=torch.float32).reshape(B, M1, M2, D)

    patches = block._extract_patches(z)

    # Top-left cell (0,0): dy=-1 replicates original row y=0; dx=-1 replicates column x=0.
    tl = patches[0, 0]  # [9, D]
    assert torch.allclose(tl[0], z[0, 0, 0])  # (dy=-1, dx=-1)
    assert torch.allclose(tl[1], z[0, 0, 0])  # (dy=-1, dx=0)
    assert torch.allclose(tl[2], z[0, 0, 1])  # (dy=-1, dx=+1): true neighbor
    assert torch.allclose(tl[3], z[0, 0, 0])  # (dy=0, dx=-1)
    assert torch.allclose(tl[6], z[0, 1, 0])  # (dy=+1, dx=-1): true neighbor

    # Bottom-right cell: dy=+1 replicates row y=1; dx=+1 replicates column x=1.
    br = patches[0, M1 * M2 - 1]  # [9, D]
    assert torch.allclose(br[6], z[0, 1, 0])  # (dy=+1, dx=-1)
    assert torch.allclose(br[7], z[0, 1, 1])  # (dy=+1, dx=0)
    assert torch.allclose(br[8], z[0, 1, 1])  # (dy=+1, dx=+1): corner replicated both ways


# ── attention (SDPA fidelity) ──────────────────────────────────────────────


def test_cross_attend_matches_manual_reference() -> None:
    """The fused SDPA path must match explicit matmul/softmax/matmul on the same weights."""
    torch.manual_seed(0)
    block = _make_block()
    Bp, Nq, K2, D = 34, 17, 9, 32  # e.g. B=2 x Nc=17 folded into the batch
    h, d = block.num_heads, D // block.num_heads

    q = torch.randn(Bp, Nq, D)
    kv_src = torch.randn(Bp, K2, D)

    out_sdpa = block._cross_attend(q, kv_src)

    # Reference: explicit per-batch-element attention.
    kv = block.kv_proj(kv_src)
    k, v = kv.chunk(2, dim=-1)
    qh = q.reshape(Bp, Nq, h, d).permute(0, 2, 1, 3)
    kh = k.reshape(Bp, K2, h, d).permute(0, 2, 1, 3)
    vh = v.reshape(Bp, K2, h, d).permute(0, 2, 1, 3)
    attn = (qh @ kh.transpose(-1, -2)) * block.scale
    ref = (attn.softmax(dim=-1) @ vh).permute(0, 2, 1, 3).reshape(Bp, Nq, D)

    assert torch.allclose(out_sdpa, ref, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cross_attend_uses_fused_backend_on_cuda() -> None:
    """The 4-D layout must let a fused backend serve the cross-attention.

    Regression guard: the fused flash / memory-efficient kernels reject 5-D inputs, so any
    ``[B, h, Nq, Lq, d]`` layout would silently fall back to the math kernel. Running the
    block under a flash-only SDPA context raises if (and only if) that happens.
    """
    import torch.nn.functional as F

    from torch.nn.attention import sdpa_kernel, SDPBackend

    # Skip if this build/GPU has no flash kernel for 4-D cross-attention at all.
    try:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            F.scaled_dot_product_attention(
                torch.randn(2, 2, 8, 8, device="cuda", dtype=torch.bfloat16),
                torch.randn(2, 2, 9, 8, device="cuda", dtype=torch.bfloat16),
                torch.randn(2, 2, 9, 8, device="cuda", dtype=torch.bfloat16),
            )
    except Exception:
        pytest.skip("flash attention unavailable for this build/GPU")

    block = _make_block().to(device="cuda", dtype=torch.bfloat16)
    Bp, Nq, K2, D = 64, 8, 9, 32
    q = torch.randn(Bp, Nq, D, device="cuda", dtype=torch.bfloat16)
    kv_src = torch.randn(Bp, K2, D, device="cuda", dtype=torch.bfloat16)

    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = block._cross_attend(q, kv_src)

    assert out.dtype == torch.bfloat16 and torch.isfinite(out).all()


def test_cell_grouped_matches_gather_path() -> None:
    """On a regular integer-ratio grid, both attention layouts must agree.

    Per-query independence: each pixel attends only to its own cell's K² keys, so grouping
    queries by cell (shared keys) and gathering per pixel (repeated keys) are identical.
    """
    torch.manual_seed(0)
    block = _make_block()
    B, M1, M2, H, W = 2, 8, 8, 64, 64
    z = torch.randn(B, M1, M2, 32)
    sc = torch.randn(B, H, W, 16)

    # Identical per-pixel queries and patches for both layouts.
    z_n = block.latent_norm(z)
    sc_n = block.q_norm(sc)
    gy = (torch.arange(H) + 0.5) / H
    gx = (torch.arange(W) + 0.5) / W
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    coords = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)
    flat_cell, coord4 = block._cell_coordinates(coords, M1, M2)
    q = block.q_proj(torch.cat([sc_n, block._fourier_pe(coord4)], dim=-1))  # [B,H,W,D]
    patches = block._extract_patches(z_n)

    out_grouped = block._attend_cell_grouped(q, patches, B, M1, M2, H, W)
    out_gathered = block._attend_gathered(q, flat_cell, patches, B, H, W)

    assert torch.allclose(out_grouped, out_gathered, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cell_grouped_path_uses_less_peak_memory() -> None:
    """The cell-grouped layout must avoid materializing per-pixel neighborhoods.

    At 128x128 output / 16x16 latent / D=128 the gather path allocates ~0.23 GB for the
    neighborhood + projected K/V; the grouped path projects keys once per cell (~few MB).
    """
    block = CiaoSRUpsampler(latent_dim=128, shortcut_dim=128, num_heads=4, neighbor_k=3)
    block = block.cuda().eval()
    B, M1, M2, H, W = 1, 16, 16, 128, 128
    z = torch.randn(B, M1, M2, 128, device="cuda")
    sc = torch.randn(B, H, W, 128, device="cuda")

    # Explicit pixel-center coordinates force the gather path (output_coords is not None).
    gy = (torch.arange(H, device="cuda") + 0.5) / H
    gx = (torch.arange(W, device="cuda") + 0.5) / W
    yy, xx = torch.meshgrid(gy, gx, indexing="ij")
    coords = torch.stack([xx, yy], dim=-1).unsqueeze(0).expand(B, -1, -1, -1)

    def peak(fn) -> int:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            fn()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated()

    peak_gathered = peak(lambda: block(z, sc, output_coords=coords))
    peak_grouped = peak(lambda: block(z, sc))

    assert peak_gathered - peak_grouped > 100 * 2**20  # grouped saves well over 100 MB


# ── forward ────────────────────────────────────────────────────────────────


def test_output_shape_regular_grid() -> None:
    block = _make_block()
    z = torch.randn(2, 8, 8, 32)
    shortcut = torch.randn(2, 64, 64, 16)

    out = block(z, shortcut)

    assert out.shape == (2, 64, 64, 16)


def test_non_divisible_resolution() -> None:
    """Coordinate-based mapping does not require H % M1 == 0 or W % M2 == 0."""
    block = _make_block()
    z = torch.randn(1, 8, 8, 32)
    shortcut = torch.randn(1, 57, 49, 16)

    out = block(z, shortcut)

    assert out.shape == (1, 57, 49, 16)


def test_arbitrary_output_coords_super_resolution() -> None:
    """Explicit normalized coordinates enable querying any output scale."""
    block = _make_block()
    z = torch.randn(2, 8, 8, 32)
    shortcut = torch.randn(2, 100, 120, 16)
    coords = torch.rand(2, 100, 120, 2)

    out = block(z, shortcut, output_coords=coords)

    assert out.shape == (2, 100, 120, 16)


def test_default_coords_equal_explicit_pixel_centers() -> None:
    """``output_coords=None`` must be exactly the regular pixel-center grid."""
    torch.manual_seed(0)
    block = _make_block()
    z = torch.randn(1, 8, 8, 32)
    H, W = 32, 40
    shortcut = torch.randn(1, H, W, 16)

    ref = block(z, shortcut)
    out = block(z, shortcut, output_coords=_pixel_center_coords(1, H, W))

    assert torch.allclose(ref, out, atol=1e-6)


def test_chunking_is_equivalent_to_unchunked() -> None:
    """Chunked gather/attend must reproduce the unchunked result (per-query independence)."""
    torch.manual_seed(0)
    block = _make_block()
    B, H, W = 2, 16, 24
    z = torch.randn(B, 8, 8, 32)
    shortcut = torch.randn(B, H, W, 16)

    # Explicit pixel-center coordinates force the gather path (chunk_size applies there).
    coords = _pixel_center_coords(B, H, W)
    ref = block(z, shortcut, output_coords=coords)
    block.chunk_size = 7  # not a divisor of H*W=384 -> exercises the partial last chunk
    out = block(z, shortcut, output_coords=coords)

    assert torch.allclose(ref, out, atol=1e-6)


def test_gradient_flow() -> None:
    block = _make_block()
    z = torch.randn(2, 8, 8, 32, requires_grad=True)
    shortcut = torch.randn(2, 64, 64, 16, requires_grad=True)

    loss = block(z, shortcut).pow(2).mean()
    loss.backward()

    assert z.grad is not None and torch.isfinite(z.grad).all()
    assert shortcut.grad is not None and torch.isfinite(shortcut.grad).all()


def test_gradient_flows_through_arbitrary_coords_path() -> None:
    """Gradients must reach the latent grid even when output_coords are explicit."""
    block = _make_block()
    z = torch.randn(1, 8, 8, 32, requires_grad=True)
    shortcut = torch.randn(1, 32, 32, 16)
    coords = torch.rand(1, 32, 32, 2)

    loss = block(z, shortcut, output_coords=coords).pow(2).mean()
    loss.backward()

    assert z.grad is not None and torch.isfinite(z.grad).all()
