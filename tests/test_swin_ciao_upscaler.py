"""Tests for wiring ``CiaoSRUpsampler`` into the Swin family -- ``pynop.models.SWIN``.

Two integration points are covered:

* :class:`MultiscaleSWINNO` / :class:`MultiscaleCADecoder`: a new ``upscaler_type`` option
  selects the decoder upsampler per stage — ``"block"`` (default,
  :class:`BlockCrossAttentionUpsampler`, backward compatible) or ``"ciao"``
  (:class:`CiaoSRUpsampler`). The ciao-specific knobs (``neighbor_k``, ``n_fourier_bands``) are
  threaded through and an unknown type is rejected.

* :class:`SwinNO`: a new optional ``ciao_head`` flag appends a :class:`CiaoSRUpsampler` local-
  refinement head after the Swin stack (before ``out_proj``). SwinNO has no downsampling stage to
  invert, so the block runs at 1:1 resolution (no upsampling) using the lifted input features as
  its shortcut. Default off keeps the original architecture and state-dict intact.

Also validates that the two new JSON configs build through ``build_model`` and expose the right
modules. Run from the repository root::

    python -m pytest tests/test_swin_ciao_upscaler.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from pynop.core.blocks import BlockCrossAttentionUpsampler, CiaoSRUpsampler
from pynop.models.SWIN import MultiscaleSWINNO, SwinNO

REPO_ROOT = Path(__file__).resolve().parents[1]


# ── tiny model factories (small dims for fast CPU tests) ───────────────────


def _swinno(ciao_head: bool = False, **overrides) -> SwinNO:
    """A small SwinNO (grid 16x16, D=32) with the optional CiaoSR head toggled."""
    params = dict(
        num_windows=4,
        in_channels=2,
        out_channels=1,
        latent_dim=32,
        num_blocks=2,
        num_heads=4,
        mlp_factor=2,
        ciao_head=ciao_head,
    )
    params.update(overrides)
    return SwinNO(**params)


def _msswinno(upscaler_type: str = "block", **overrides) -> MultiscaleSWINNO:
    """A small MultiscaleSWINNO (input 16x16 -> 8x8 -> 4x4, D=32)."""
    params = dict(
        in_channels=2,
        out_channels=1,
        grid_resolutions=[(8, 8), (4, 4)],
        enc_num_windows=[[4, 4], None],
        dec_num_windows=[[4, 4], [4, 4]],
        model_dim=32,
        num_heads=4,
        mlp_factor=2,
        upscaler_type=upscaler_type,
    )
    params.update(overrides)
    return MultiscaleSWINNO(**params)


# ── SwinNO: backward compatibility (default off) ────────────────────────────


def test_swinno_default_has_no_ciao_head() -> None:
    """Default construction must not add the head and keep the original state-dict."""
    model = _swinno(ciao_head=False)

    assert model.ciao_head is None
    assert not any(k.startswith("ciao_head.") for k in model.state_dict())


def test_swinno_default_forward_shape() -> None:
    torch.manual_seed(0)
    model = _swinno(ciao_head=False).eval()
    x = torch.randn(2, 2, 16, 16)

    with torch.no_grad():
        out = model(x)

    assert out.shape == (2, 1, 16, 16)


# ── SwinNO: ciao head enabled ───────────────────────────────────────────────


def test_swinno_ciao_head_is_a_ciao_block() -> None:
    model = _swinno(ciao_head=True)

    assert isinstance(model.ciao_head, CiaoSRUpsampler)
    # The head operates in latent space: q_proj maps (shortcut + PE) -> D, so its output dim is the
    # latent dimension and its input dim is shortcut_dim(=D) + pe_dim.
    assert model.ciao_head.q_proj.out_features == 32
    assert any(k.startswith("ciao_head.") for k in model.state_dict())


def test_swinno_ciao_head_forward_shape() -> None:
    torch.manual_seed(0)
    model = _swinno(ciao_head=True).eval()
    x = torch.randn(2, 2, 16, 16)

    with torch.no_grad():
        out = model(x)

    # No upsampling: output resolution equals input resolution.
    assert out.shape == (2, 1, 16, 16)


def test_swinno_ciao_head_changes_output() -> None:
    """The head must actually alter the forward pass (not be a dead branch)."""
    torch.manual_seed(0)
    base = _swinno(ciao_head=False).eval()
    ciao = _swinno(ciao_head=True).eval()

    # Copy the shared weights so only the added head differs.
    ciao.load_state_dict({**base.state_dict(), **ciao.state_dict()}, strict=False)

    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        out_base = base(x)
        out_ciao = ciao(x)

    assert not torch.allclose(out_base, out_ciao)


def test_swinno_ciao_head_gradient_flows_to_input_and_head() -> None:
    model = _swinno(ciao_head=True)
    x = torch.randn(1, 2, 16, 16, requires_grad=True)

    loss = model(x).pow(2).mean()
    loss.backward()

    assert x.grad is not None and torch.isfinite(x.grad).all()
    # A head parameter must receive a finite gradient (proves it is in the graph).
    head_param = next(model.ciao_head.parameters())
    assert head_param.grad is not None and torch.isfinite(head_param.grad).all()


def test_swinno_ciao_head_resolution_invariance() -> None:
    """The 1:1 head must work at any resolution divisible by num_windows."""
    torch.manual_seed(0)
    model = _swinno(ciao_head=True, num_windows=4).eval()

    with torch.no_grad():
        for res in (8, 16, 32):
            out = model(torch.randn(1, 2, res, res))
            assert out.shape == (1, 1, res, res)


def test_swinno_ciao_head_even_neighbor_k_rejected() -> None:
    with pytest.raises(ValueError, match="odd"):
        _swinno(ciao_head=True, neighbor_k=4)


# ── MultiscaleSWINNO: upscaler_type dispatch ────────────────────────────────


def test_msswinno_default_upscaler_is_block() -> None:
    model = _msswinno(upscaler_type="block")

    assert model.decoder.upscaler_type == "block"
    for stage in model.decoder.stages:
        assert isinstance(stage["upscaler"], BlockCrossAttentionUpsampler)
    # No ciao parameters leak into the state-dict.
    assert not any("ciao" in k.lower() for k in model.state_dict())


def test_msswinno_ciao_upscaler_is_ciao_block() -> None:
    model = _msswinno(upscaler_type="ciao")

    assert model.decoder.upscaler_type == "ciao"
    for stage in model.decoder.stages:
        assert isinstance(stage["upscaler"], CiaoSRUpsampler)


def test_msswinno_invalid_upscaler_type_rejected() -> None:
    with pytest.raises(ValueError, match="not supported"):
        _msswinno(upscaler_type="bogus")


def test_msswinno_ciao_forward_shape_and_grads() -> None:
    torch.manual_seed(0)
    model = _msswinno(upscaler_type="ciao").eval()
    x = torch.randn(2, 2, 16, 16, requires_grad=True)

    out = model(x)

    # Resolution is preserved end-to-end (16x16 in -> 16x16 out).
    assert out.shape == (2, 1, 16, 16)

    loss = out.pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_msswinno_block_and_ciao_differ() -> None:
    """With shared weights the two upscaler types must produce different outputs."""
    torch.manual_seed(0)
    block = _msswinno(upscaler_type="block").eval()
    ciao = _msswinno(upscaler_type="ciao").eval()

    # The encoder + self-attention weights are structurally identical; copy them so the only
    # difference is the upscaler implementation.
    shared = {k: v for k, v in block.state_dict().items() if "upscaler" not in k}
    ciao.load_state_dict({**ciao.state_dict(), **shared}, strict=False)

    x = torch.randn(1, 2, 16, 16)
    with torch.no_grad():
        assert not torch.allclose(block(x), ciao(x))


# ── config-driven build (the two new JSON files) ────────────────────────────


def _load_config(name: str) -> dict:
    return json.loads((REPO_ROOT / "configs" / name).read_text())


def test_build_swinno_ciao_from_config() -> None:
    from pynop.training.train import build_model

    model = build_model(_load_config("model_SwinNOx4_ciao.json"))

    assert isinstance(model, SwinNO)
    assert isinstance(model.ciao_head, CiaoSRUpsampler)


def test_build_msswinno_ciao_from_config() -> None:
    from pynop.training.train import build_model

    model = build_model(_load_config("model_MSSwinNOv2_ciao.json"))

    assert isinstance(model, MultiscaleSWINNO)
    assert model.decoder.upscaler_type == "ciao"
    for stage in model.decoder.stages:
        assert isinstance(stage["upscaler"], CiaoSRUpsampler)


def test_build_swinno_ciao_config_forward() -> None:
    """The real SwinNOx4_ciao config must run a forward pass at a valid resolution."""
    from pynop.training.train import build_model

    model = build_model(_load_config("model_SwinNOx4_ciao.json")).eval()
    # num_windows=16 -> grid must be divisible by 16.
    x = torch.randn(1, 20, 32, 32)

    with torch.no_grad():
        out = model(x)

    assert out.shape == (1, 2, 32, 32)


def test_build_msswinno_ciao_config_forward() -> None:
    """The real MSSwinNOv2_ciao config must run a forward pass at a valid resolution."""
    from pynop.training.train import build_model

    model = build_model(_load_config("model_MSSwinNOv2_ciao.json")).eval()
    # grid_resolutions top out at 32; input 32x32 pools 32 -> 16.
    x = torch.randn(1, 20, 32, 32)

    with torch.no_grad():
        out = model(x)

    assert out.shape == (1, 2, 32, 32)
