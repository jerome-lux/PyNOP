"""Tests for ``SirenBlock`` (and its FiLM modulation) -- ``pynop.core.blocks``.

Covers the SIREN backbone and the CORAL-style modulated variant added in Nov 2026
(reference: github.com/LouisSerrano/coral, ``coral/siren.py``, based on
github.com/EmilienDupont/coin):

* structure: ``num_layers + 1`` linear layers, no activation after the last one;
* reference initialization (Sitzmann et al., 2020 / official vsitzmann/siren and
  CORAL): first layer U(-1/n_in, 1/n_in), **all other layers including the final
  projection** U(-sqrt(6/n_in)/w0, sqrt(6/n_in)/w0) -- regression guard against the
  old Xavier init on the last layer (~4x larger initial output scale);
* state-dict backward compatibility: an unmodulated block loads a legacy checkpoint
  bit-exactly; a modulated block keeps the same backbone keys and only adds
  ``modulation_net.*`` entries;
* modulation contract: latent (B, d) + x (B, *, in_ch) -> (B, *, out_ch); zeroed
  FiLM head => output exactly equals the unmodulated SIREN (scale = raw + 1, shift
  applied before sin, last layer never modulated); gradients flow to both the
  modulation net and the backbone; scale-only / shift-only variants;
* local modulation (Perceiver-style decoding): x (B, N, in_ch) + tokens (B, M, d) ->
  (B, N, out_ch); position-dependent local codes via one cross-attention per query
  point; bias-free FiLM head => zero local code gives exact identity modulation and
  zero tokens give an approximately unmodulated output; gradients flow to tokens,
  cross-attention, FiLM head and backbone.

Run from the repository root::

    python -m pytest tests/test_siren_block.py -v
"""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn

from pynop.core.activations import Sine
from pynop.core.blocks import LatentToModulation, SirenBlock


def _legacy_siren(in_ch: int, out_ch: int, hidden_dim: int, num_layers: int, w0: float) -> nn.Module:
    """Rebuild the pre-modulation ``SirenBlock`` structure (state-dict layout reference)."""

    class _LegacySiren(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            layers: list[nn.Module] = [nn.Linear(in_ch, hidden_dim), Sine(w0=w0)]
            for _ in range(num_layers - 1):
                layers += [nn.Linear(hidden_dim, hidden_dim), Sine(w0=w0)]
            layers.append(nn.Linear(hidden_dim, out_ch))
            self.siren = nn.Sequential(*layers)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.siren(x)

    return _LegacySiren()


def test_unmodulated_structure_and_shapes() -> None:
    """num_layers + 1 linears, no sine after the last one; arbitrary leading dims."""
    block = SirenBlock(in_ch=2, out_ch=3, hidden_dim=16, num_layers=4, w0=30.0)

    linears = [m for m in block.siren if isinstance(m, nn.Linear)]
    sines = [m for m in block.siren if type(m) is Sine]
    assert len(linears) == 5  # num_layers + 1
    assert len(sines) == 4  # one after every layer except the last
    assert not isinstance(block.siren[-1], Sine)

    x3 = torch.randn(2, 7, 2)  # (B, N, C)
    x4 = torch.randn(2, 5, 6, 2)  # (B, H, W, C)
    assert block(x3).shape == (2, 7, 3)
    assert block(x4).shape == (2, 5, 6, 3)


def test_reference_init_bounds() -> None:
    """First layer U(+-1/n_in); every other layer incl. the last U(+-sqrt(6/n)/w0); zero biases."""
    in_ch, hidden_dim, out_ch, num_layers, w0 = 2, 64, 1, 3, 30.0
    block = SirenBlock(in_ch=in_ch, out_ch=out_ch, hidden_dim=hidden_dim, num_layers=num_layers, w0=w0)

    linears = [m for m in block.siren if isinstance(m, nn.Linear)]
    first_limit = 1.0 / in_ch
    sine_limit = math.sqrt(6.0 / hidden_dim) / w0

    assert linears[0].weight.abs().max() <= first_limit * (1 + 1e-6)
    for m in linears[1:]:
        limit = first_limit if m.in_features == in_ch else sine_limit
        assert m.weight.abs().max() <= limit * (1 + 1e-6)

    # Regression guard: the final layer must use the SIREN scheme, not Xavier.
    # For hidden_dim=64 -> out_ch=1, Xavier would give a bound of sqrt(6/65) ~ 0.30
    # while the reference bound is sqrt(6/64)/30 ~ 0.083.
    assert linears[-1].weight.abs().max() < 0.1

    for m in linears:
        assert m.bias.abs().max() == 0.0


def test_legacy_state_dict_compatibility() -> None:
    """Unmodulated block loads a legacy checkpoint bit-exactly; modulated keeps backbone keys."""
    kwargs = dict(in_ch=2, out_ch=1, hidden_dim=32, num_layers=3, w0=30.0)

    legacy = _legacy_siren(**kwargs)
    new_block = SirenBlock(**kwargs)  # latent_dim=None
    new_block.load_state_dict(legacy.state_dict(), strict=True)

    x = torch.randn(4, 9, 2)
    assert torch.equal(new_block(x), legacy(x))

    # Modulated variant: identical backbone keys + modulation_net.* additions.
    mod_block = SirenBlock(latent_dim=16, **kwargs)
    sd = mod_block.state_dict()
    legacy_keys = set(legacy.state_dict().keys())
    assert {k for k in sd if k.startswith("siren.")} == legacy_keys
    assert any(k.startswith("modulation_net.") for k in sd)


def test_modulation_shapes() -> None:
    """latent (B, d) + x (B, *, in_ch) -> (B, *, out_ch)."""
    block = SirenBlock(in_ch=2, out_ch=1, hidden_dim=32, num_layers=3, latent_dim=16)

    x4 = torch.randn(5, 8, 9, 2)
    z = torch.randn(5, 16)
    assert block(x4, z).shape == (5, 8, 9, 1)

    x3 = torch.randn(5, 72, 2)
    assert block(x3, z).shape == (5, 72, 1)


def test_zeroed_film_is_identity() -> None:
    """With a zeroed FiLM head the modulated forward equals the unmodulated SIREN exactly."""
    torch.manual_seed(0)
    block = SirenBlock(in_ch=2, out_ch=1, hidden_dim=32, num_layers=3, latent_dim=16, film_num_layers=2)

    # Zero the last linear of the modulation net => all modulations are exactly 0
    # for any latent => scale = 1.0 and shift = 0.0 at every layer.
    last_linear = [m for m in block.modulation_net.modules() if isinstance(m, nn.Linear)][-1]
    with torch.no_grad():
        last_linear.weight.zero_()
        last_linear.bias.zero_()

    x = torch.randn(4, 6, 7, 2)
    z = torch.randn(4, 16) * 5.0  # large latent: must not matter once the head is zeroed
    modulated = block(x, z)
    plain = SirenBlock(in_ch=2, out_ch=1, hidden_dim=32, num_layers=3, w0=block.w0)
    plain.load_state_dict({k: v for k, v in block.state_dict().items() if k.startswith("siren.")}, strict=True)
    assert torch.allclose(modulated, plain(x), atol=1e-6)


def test_latent_actually_modulates_and_gradients_flow() -> None:
    """Different latents give different outputs; backward reaches FiLM and backbone params."""
    block = SirenBlock(in_ch=2, out_ch=1, hidden_dim=32, num_layers=3, latent_dim=16)
    x = torch.randn(4, 8, 2)

    z_a = torch.randn(4, 16)
    z_b = torch.randn(4, 16)
    assert not torch.allclose(block(x, z_a), block(x, z_b))

    out = block(x, z_a).pow(2).mean()
    out.backward()

    film_params = list(block.modulation_net.parameters())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in film_params)

    first_linear = next(m for m in block.siren if isinstance(m, nn.Linear))
    last_linear = [m for m in block.siren if isinstance(m, nn.Linear)][-1]
    assert first_linear.weight.grad is not None and first_linear.weight.grad.abs().sum() > 0
    assert last_linear.weight.grad is not None


def test_scale_shift_variants() -> None:
    """num_modulations bookkeeping for scale-only / shift-only / both."""
    hidden_dim, num_layers = 32, 3  # n_modulated_layers == num_layers here

    both = SirenBlock(in_ch=2, out_ch=1, hidden_dim=hidden_dim, num_layers=num_layers, latent_dim=8)
    assert both.num_modulations == 2 * hidden_dim * num_layers

    scale_only = SirenBlock(
        in_ch=2, out_ch=1, hidden_dim=hidden_dim, num_layers=num_layers,
        latent_dim=8, modulate_scale=True, modulate_shift=False,
    )
    assert scale_only.num_modulations == hidden_dim * num_layers

    shift_only = SirenBlock(
        in_ch=2, out_ch=1, hidden_dim=hidden_dim, num_layers=num_layers,
        latent_dim=8, modulate_scale=False, modulate_shift=True,
    )
    assert shift_only.num_modulations == hidden_dim * num_layers

    x = torch.randn(3, 5, 2)
    z = torch.randn(3, 8)
    for b in (both, scale_only, shift_only):
        assert b(x, z).shape == (3, 5, 1)


def test_latent_to_modulation_depths() -> None:
    """film_num_layers=1 is a plain linear; deeper nets add SiLU-activated hidden layers."""
    flat = LatentToModulation(latent_dim=8, num_modulations=24, num_layers=1)
    assert isinstance(flat.net, nn.Linear)

    deep = LatentToModulation(latent_dim=8, num_modulations=24, hidden_dim=16, num_layers=3)
    modules = list(deep.net.children())
    linears = [m for m in modules if isinstance(m, nn.Linear)]
    silus = [m for m in modules if type(m) is nn.SiLU]
    assert len(linears) == 3 and len(silus) == 2

    z = torch.randn(4, 8)
    assert flat(z).shape == (4, 24)
    assert deep(z).shape == (4, 24)


def test_error_handling() -> None:
    """Loud failures for mis-wired modulation."""
    plain = SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2)
    with pytest.raises(ValueError, match="without modulation"):
        plain(torch.randn(2, 4, 2), torch.randn(2, 8))

    mod = SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2, latent_dim=8)
    with pytest.raises(ValueError, match="batch mismatch"):
        mod(torch.randn(3, 4, 2), torch.randn(2, 8))

    with pytest.raises(ValueError, match="modulate_scale / modulate_shift"):
        SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2, latent_dim=8,
                   modulate_scale=False, modulate_shift=False)


# ---------------------------------------------------------------------------
# Local modulation (Perceiver-style decoding) — added Nov 2026
# ---------------------------------------------------------------------------

_LOCAL_KW = dict(in_ch=2, out_ch=3, hidden_dim=16, num_layers=4, w0=30.0,
                 modulation="local", token_dim=8, num_latent_tokens=4)


def _coords(B: int, N: int) -> torch.Tensor:
    """Random query coordinates in [-1, 1]^2 of shape (B, N, 2)."""
    return torch.rand(B, N, 2) * 2 - 1


def test_local_structure() -> None:
    """Local block owns a query PE, token PE, cross-attention and d-input FiLM net."""
    block = SirenBlock(**_LOCAL_KW)

    assert block.token_pe.shape == (1, 4, 8)
    assert block.cross_attn.wq.in_features == 8 and block.cross_attn.wq.out_features == 8
    # Same modulation count as the global mode; input dim is d, not M*d.
    n_groups = 2  # scale + shift defaults
    assert block.num_modulations == 16 * 4 * n_groups
    first_linear = next(m for m in block.modulation_net.net.modules() if isinstance(m, nn.Linear))
    assert first_linear.in_features == 8

    # FiLM head init: small random weights + zero biases (identity at zero code).
    for m in block.modulation_net.net.modules():
        if isinstance(m, nn.Linear) and m.bias is not None:
            assert torch.equal(m.bias, torch.zeros_like(m.bias))


def test_local_shapes_and_position_dependence() -> None:
    """x (B,N,2) + tokens (B,M,d) -> (B,N,out_ch); modulations vary with position."""
    block = SirenBlock(**_LOCAL_KW)
    B, N, M, d = 2, 7, 4, 8
    x = _coords(B, N)
    tokens = torch.randn(B, M, d)

    out = block(x, tokens=tokens)
    assert out.shape == (B, N, 3)

    # The local code c(x_q) must depend on the query position: two different points
    # attend differently over the same tokens.
    q1 = block.query_pe(_coords(1, 1))
    k = tokens[:1] + block.token_pe
    c1 = block.cross_attn(Q=q1, K=k, V=k)
    x2 = _coords(1, 1) * -1  # mirrored point (almost surely different coordinates)
    q2 = block.query_pe(x2)
    c2 = block.cross_attn(Q=q2, K=k, V=k)
    assert not torch.allclose(c1, c2)


def test_local_zero_code_identity_modulation() -> None:
    """The FiLM head is bias-free with small weights: a zero local code gives an exact
    identity modulation (gamma = 1, beta = 0), while the decoder stays sensitive to the
    code from the first step (nonzero random weights)."""
    block = SirenBlock(**_LOCAL_KW)

    mods = block.modulation_net(torch.zeros(2, 8))
    assert torch.equal(mods, torch.zeros_like(mods))

    # Sensitivity: a small nonzero local code produces a nonzero modulation.
    c = torch.randn(2, 8) * 0.1
    assert block.modulation_net(c).abs().sum() > 0


def test_local_zero_tokens_approx_plain_siren() -> None:
    """Zero tokens give a near-zero local code (zero-init K/V biases + small token PE),
    so the output is close to — but not bit-identical with — the plain SIREN backbone."""
    block = SirenBlock(**_LOCAL_KW)
    x = _coords(2, 5)

    out_local = block(x, tokens=torch.zeros(2, 4, 8))
    out_plain = block.siren(x)
    assert torch.allclose(out_local, out_plain, atol=1e-2)


def test_local_gradients_flow_everywhere() -> None:
    """Gradients reach the tokens, cross-attention, FiLM head and SIREN backbone."""
    block = SirenBlock(**_LOCAL_KW)
    x = _coords(2, 6)
    tokens = torch.randn(2, 4, 8, requires_grad=True)

    out = block(x, tokens=tokens)
    out.pow(2).mean().backward()

    assert tokens.grad is not None and tokens.grad.abs().sum() > 0
    for name in ("cross_attn", "modulation_net"):
        sub = getattr(block, name)
        grads = [p.grad for p in sub.parameters() if p.grad is not None]
        assert any(g.abs().sum() > 0 for g in grads), f"no gradient in {name}"
    backbone_grads = [p.grad for m in block.siren for p in m.parameters() if p.grad is not None]
    assert any(g.abs().sum() > 0 for g in backbone_grads)


def test_local_error_handling() -> None:
    """Loud failures for mis-wired local modulation."""
    block = SirenBlock(**_LOCAL_KW)
    x = _coords(2, 4)

    with pytest.raises(ValueError, match="requires `tokens`"):
        block(x)
    with pytest.raises(ValueError, match="batch mismatch"):
        block(_coords(3, 4), tokens=torch.randn(2, 4, 8))

    global_block = SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2, latent_dim=8)
    with pytest.raises(ValueError, match="global modulation"):
        global_block(torch.randn(2, 4, 2), tokens=torch.randn(2, 3, 8))

    with pytest.raises(ValueError, match="token_dim"):
        SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2, modulation="local",
                   token_dim=8, num_latent_tokens=None)
    with pytest.raises(ValueError, match="latent_dim must be None"):
        SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2, modulation="local",
                   latent_dim=8, token_dim=8, num_latent_tokens=4)
    with pytest.raises(ValueError, match=r"divisible by 2\*in_ch"):
        SirenBlock(in_ch=2, out_ch=1, hidden_dim=16, num_layers=2, modulation="local",
                   token_dim=10, num_latent_tokens=4)
