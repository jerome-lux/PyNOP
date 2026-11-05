"""Tests for the feedforward INR operator — ``pynop.models.INR``.

Covers the Nov 2026 rewrite (encoder → latent dynamics → local-modulated SIREN
decoder; no auto-decoder, no training phases):

* :class:`INREncoder` — both downsampling modes ("window" MSSWINNO-style and
  "perceiver"), 2-D latent-grid resolution/validation, row-major grid ordering,
  resolution divisibility errors;
* :class:`INR` — construction (grid/token consistency), forward contract
  ``(B, C_in, H, W) -> (B, C_out, H, W)``, conditioning (spatial + scalar),
  component methods (encode_only / decode_only / apply_dynamics), resolution
  invariance, gradient flow through all three components;
* training integration — the model plugs into the generic
  :class:`~pynop.training.lightning_model.MultiStepNOModel` wrapper (window
  forward + cond auto-detection).

Run from the repository root::

    python -m pytest tests/test_inr_model.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from pynop.models.INR import INREncoder, INR


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encoder(**overrides) -> INREncoder:
    """Small window-mode encoder (8x8 grid of 1-token windows at 32x32 input)."""
    params = dict(in_channels=4, latent_dim=16, num_latent=64, mode="window",
                  window_grid=(8, 8), window_queries=1, num_heads=4)
    params.update(overrides)
    return INREncoder(**params)


def _model(**overrides) -> INR:
    """Small end-to-end model (32x32 fields, 64 tokens on an 8x8 grid)."""
    params = dict(in_channels=4, out_channels=2, latent_dim=16, num_latent=64,
                  encoder_mode="window", window_grid=(8, 8), window_queries=1,
                  num_blocks=2, num_heads=4)
    params.update(overrides)
    return INR(**params)


# ---------------------------------------------------------------------------
# INREncoder — "window" mode (MSSWINNO-style)
# ---------------------------------------------------------------------------

class TestINREncoderWindow:
    """MSSWINNO-style windowed cross-attention downsampling."""

    def test_shape_and_grid(self):
        enc = _encoder()
        assert enc.latent_grid == (8, 8)
        z = enc(torch.randn(3, 4, 32, 32))
        assert z.shape == (3, 64, 16)

    def test_multi_query_windows(self):
        # m=2: each window yields 4 tokens -> latent grid (16, 16), M = 256.
        enc = _encoder(window_grid=(8, 8), window_queries=2, num_latent=256)
        assert enc.latent_grid == (16, 16)
        z = enc(torch.randn(2, 4, 32, 32))
        assert z.shape == (2, 256, 16)

    def test_row_major_grid_ordering(self):
        """Flattened token (r*gw + c) must come from window (r // m, c // m).

        Deterministic structural probe: replace the per-window cross-attention with a
        stub that tags every output of window i (row-major) with the constant value
        i+1, then check where each tag lands in the flattened token sequence. The
        trailing RMSNorm is bypassed (it would erase the tag magnitudes).
        """
        enc = _encoder(window_grid=(4, 4), window_queries=2, num_latent=64)  # grid 8x8

        class _WindowTagger(nn.Module):
            """Returns a per-window constant tag: window i (row-major) -> value i+1."""

            def forward(self, x: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
                b_win = x.shape[0]
                tags = torch.arange(1, b_win + 1, dtype=x.dtype).view(b_win, 1, 1)
                return tags.expand(-1, x.shape[1], -1)

        enc.win_cross_attn = _WindowTagger()
        enc.out_norm = nn.Identity()

        z = enc(torch.zeros(1, 4, 32, 32))  # (1, 64, d), row-major on the 8x8 grid
        gh, gw = enc.latent_grid
        m = enc.window_queries
        for r in range(gh):
            for c in range(gw):
                expected_tag = float((r // m) * 4 + (c // m) + 1)  # window row-major index + 1
                assert torch.allclose(z[0, r * gw + c], torch.full_like(z[0, r * gw + c], expected_tag))

    def test_resolution_divisibility_error(self):
        enc = _encoder(window_grid=(8, 8))
        with pytest.raises(ValueError, match="not divisible"):
            enc(torch.randn(1, 4, 30, 32))

    def test_token_count_mismatch_raises(self):
        with pytest.raises(ValueError, match="num_latent"):
            _encoder(window_grid=(8, 8), window_queries=1, num_latent=63)


# ---------------------------------------------------------------------------
# INREncoder — "perceiver" mode
# ---------------------------------------------------------------------------

class TestINREncoderPerceiver:
    """Perceiver-style global cross-attention with learnable queries."""

    def test_shape_and_grid(self):
        enc = _encoder(mode="perceiver", latent_grid=(8, 8))
        assert enc.latent_grid == (8, 8)
        z = enc(torch.randn(2, 4, 32, 32))
        assert z.shape == (2, 64, 16)

    def test_square_default_grid(self):
        # num_latent a perfect square -> latent_grid defaults to the square root.
        enc = _encoder(mode="perceiver", latent_grid=None)
        assert enc.latent_grid == (8, 8)

    def test_rectangular_grid(self):
        enc = _encoder(mode="perceiver", latent_grid=(4, 16), num_latent=64)
        z = enc(torch.randn(2, 4, 32, 32))
        assert z.shape == (2, 64, 16)

    def test_non_square_requires_explicit_grid(self):
        with pytest.raises(ValueError, match="perfect square"):
            _encoder(mode="perceiver", latent_grid=None, num_latent=48)

    def test_grid_product_mismatch_raises(self):
        with pytest.raises(ValueError, match="cells but num_latent"):
            _encoder(mode="perceiver", latent_grid=(4, 8), num_latent=64)


# ---------------------------------------------------------------------------
# INREncoder — shared behavior
# ---------------------------------------------------------------------------

class TestINREncoderShared:
    """Behavior common to both modes."""

    def test_unknown_mode_raises(self):
        with pytest.raises(ValueError, match="Unknown encoder mode"):
            _encoder(mode="galerkin")

    def test_pe_disabled(self):
        enc = _encoder(pe_method=None)
        assert not hasattr(enc, "pos_encoder")
        z = enc(torch.randn(2, 4, 32, 32))
        assert z.shape == (2, 64, 16)

    def test_gradients_flow(self):
        for mode in ("window", "perceiver"):
            kwargs = dict(latent_grid=(8, 8)) if mode == "perceiver" else {}
            enc = _encoder(mode=mode, **kwargs)
            x = torch.randn(2, 4, 32, 32, requires_grad=True)
            enc(x).pow(2).mean().backward()
            assert x.grad is not None and x.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# INR — construction and forward contract
# ---------------------------------------------------------------------------

class TestINRConstruction:
    """Grid/token consistency and component wiring."""

    def test_basic_build(self):
        model = _model()
        assert model.latent_grid == (8, 8)
        assert model.code_dim == 64 * 16
        # Decoder is the local-modulation SIREN.
        assert model.decoder.modulation == "local"
        assert model.decoder.token_dim == 16
        assert model.decoder.num_latent_tokens == 64

    def test_perceiver_grid_propagates(self):
        model = _model(encoder_mode="perceiver", latent_grid=(8, 8))
        assert model.latent_grid == (8, 8)

    def test_no_modulation_raises(self):
        with pytest.raises(ValueError, match="modulate_scale / modulate_shift"):
            _model(modulate_scale=False, modulate_shift=False)


class TestINRForward:
    """forward(x, cond=None) -> (B, C_out, H, W)."""

    def test_forward_shape(self):
        model = _model()
        out = model(torch.randn(2, 4, 32, 32))
        assert out.shape == (2, 2, 32, 32)

    def test_cond_spatial(self):
        model = _model(cond_dim=1)
        x = torch.randn(2, 4, 32, 32)
        cond = torch.randn(2, 1, 32, 32)
        out = model(x, cond=cond)
        assert out.shape == (2, 2, 32, 32)

    def test_cond_scalar_broadcast(self):
        model = _model(cond_dim=3)
        x = torch.randn(2, 4, 32, 32)
        cond = torch.randn(2, 3)
        out = model(x, cond=cond)
        assert out.shape == (2, 2, 32, 32)

    def test_resolution_invariance(self):
        """Same weights decode at any resolution (window sizes adapt)."""
        model = _model()
        for H, W in ((32, 32), (64, 64), (16, 16)):
            out = model(torch.randn(1, 4, H, W))
            assert out.shape == (1, 2, H, W)

    def test_forward_matches_components(self):
        """forward == decode(dynamics(encode(x))) — the documented pipeline."""
        model = _model()
        x = torch.randn(2, 4, 32, 32)
        with torch.no_grad():
            z = model.encode_only(x)
            z = model.apply_dynamics(z)
            coords = model._build_coords(32, 32, x.device)
            expected = model.decode_only(z, coords).reshape(2, 32, 32, -1).permute(0, 3, 1, 2)
        assert torch.allclose(model(x), expected, atol=1e-6)


# ---------------------------------------------------------------------------
# INR — component methods and gradients
# ---------------------------------------------------------------------------

class TestINRComponents:
    """encode_only / decode_only / apply_dynamics contracts."""

    def test_encode_only_shape(self):
        model = _model()
        z = model.encode_only(torch.randn(2, 4, 32, 32))
        assert z.shape == (2, 64, 16)

    def test_apply_dynamics_shape_and_rope_coords(self):
        model = _model(dynamics_rope=True)
        z = torch.randn(2, 64, 16)
        out = model.apply_dynamics(z)
        assert out.shape == (2, 64, 16)

    def test_apply_dynamics_without_rope(self):
        model = _model(dynamics_rope=False)
        out = model.apply_dynamics(torch.randn(2, 64, 16))
        assert out.shape == (2, 64, 16)

    def test_decode_only_shape(self):
        model = _model()
        coords = model._build_coords(32, 32, torch.device("cpu"))
        out = model.decode_only(torch.randn(2, 64, 16), coords)
        assert out.shape == (2, 32 * 32, 2)

    def test_gradients_flow_to_all_components(self):
        model = _model()
        x = torch.randn(2, 4, 32, 32)
        model(x).pow(2).mean().backward()

        for name in ("encoder", "dynamics_blocks", "decoder"):
            sub = getattr(model, name)
            grads = [p.grad for p in sub.parameters() if p.grad is not None]
            assert any(g.abs().sum() > 0 for g in grads), f"no gradient in {name}"


# ---------------------------------------------------------------------------
# Training integration — generic MultiStepNOModel wrapper
# ---------------------------------------------------------------------------

class TestMultiStepWrapperIntegration:
    """The INR is a standard supervised operator: no dedicated Lightning wrapper."""

    def test_wrapper_accepts_cond_and_window_forward(self):
        from pynop.training.lightning_model import MultiStepNOModel, TrainingConfig

        model = _model(in_channels=8)  # e.g. 4 slices x 2 channels
        lm = MultiStepNOModel(model, train_config=TrainingConfig())
        assert lm._accepts_cond is True  # forward(x, cond=None) detected

        window = torch.randn(2, 8, 32, 32)  # (B, n_slices * C, H, W)
        out = lm.model(window)
        assert out.shape == (2, 2, 32, 32)

    def test_config_build_forward_backward(self):
        """The shipped config builds a model that trains (build + fwd + bwd)."""
        from pynop.training.train import build_model

        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "model_INR.json"
        model = build_model(json.loads(cfg_path.read_text()))
        x = torch.randn(2, 20, 32, 32)
        out = model(x)
        assert out.shape == (2, 2, 32, 32)
        out.pow(2).mean().backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert any(g.abs().sum() > 0 for g in grads)
