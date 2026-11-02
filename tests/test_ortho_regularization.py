"""Tests for the basis-orthogonality regularization of integral-transform models.

Covers:

- ``orthogonality_loss`` / ``orthogonality_loss_soft`` math (exact values);
- ``orthogonality_loss_sampled`` — exact equality with the full loss when the
  sample covers all rows, unbiasedness/noise behavior of the Gram estimate,
  off-diagonal-only mode, gradient flow;
- the annealed weight schedule (linear ramp from exactly 0 at epoch 0 up to
  ``ortho_loss_weight``, then constant);
- ``ITLNO.last_kernel`` side output (declared at construction, shape, context
  conditioning of the basis, unit-norm columns, gradient flow);
- ``ITLNO`` optional conditioning input (``cond_dim``): concatenation to the
  input channels before lifting, 2-D per-sample broadcast, error handling;
- integration into ``MultiStepLightningBase.training_step`` /
  ``validation_step`` (term added with the annealed weight and logged
  separately; no effect when disabled; capability detected once at wrapper
  construction — warning + auto-disable for models that expose no kernel);
- ``init_kernel_from_data`` PCA initialization (orthonormality, dominant-mode
  energy capture, rank completion, error handling) — preparation for a future
  explicit-kernel ITLNO variant.
"""

import pytest
import torch
from torch import nn

from pynop.core.loss import (
    orthogonality_loss,
    orthogonality_loss_sampled,
    orthogonality_loss_soft,
)
from pynop.core.utils import init_kernel_from_data
from pynop.models.LNO import ITLNO
from pynop.training.lightning_model import MultiStepNOModel, TrainingConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

B, T, C, H, W = 2, 4, 1, 8, 8
N_SLICES = 2
M_MODES = 16  # modes=4 -> m1*m2 latent modes


def make_batch():
    inputs = torch.randn(B, T, C, H, W)
    time_idx = torch.zeros(B)
    return inputs, time_idx


def make_itlno(**kwargs):
    """Small ITLNO for fast tests (raw coordinates as basis input)."""
    params = dict(
        in_channels=N_SLICES * C,
        out_channels=C,
        modes=4,  # m1 = m2 = 4 -> M = 16 latent modes
        num_blocks=1,
        hidden_channels=16,
        num_heads=2,
        pe=None,
    )
    params.update(kwargs)
    return ITLNO(**params)


def make_config(**kwargs):
    defaults = dict(dt=0.1, n_slices=N_SLICES, loss_fn=nn.MSELoss(), derivative_loss_weight=0.0)
    defaults.update(kwargs)
    return TrainingConfig(**defaults)


def make_multistep(model, **config_kwargs):
    return MultiStepNOModel(model, torch.optim.AdamW(model.parameters(), lr=1e-3), make_config(**config_kwargs))


def random_orthonormal_kernel(batch: int, n: int, m: int) -> torch.Tensor:
    """A (batch, n, m) kernel with orthonormal columns (QR of a Gaussian)."""
    Q, _ = torch.linalg.qr(torch.randn(n, m))
    return Q.unsqueeze(0).expand(batch, -1, -1).contiguous()


# ---------------------------------------------------------------------------
# Orthogonality losses — exact math
# ---------------------------------------------------------------------------


def test_orthogonality_loss_hard_zero_on_orthonormal():
    K = random_orthonormal_kernel(3, 16, 4)
    assert orthogonality_loss(K).item() < 1e-8


def test_orthogonality_loss_hard_exact_value_scaled_column():
    # Scaling one orthonormal column by 2 makes Gram[0,0] = 4: the only
    # deviation is (4 - 1)^2 = 9 per batch element; the hard loss sums over
    # the Gram entries and averages over the batch.
    K = random_orthonormal_kernel(2, 16, 3)
    K[:, :, 0] *= 2.0
    assert torch.allclose(orthogonality_loss(K), torch.tensor(9.0), atol=1e-5)


def test_orthogonality_loss_hard_exact_value_shear():
    # Adding alpha * col1 to col0: Gram deviations [0,0]=alpha^2,
    # [0,1]=[1,0]=alpha -> per-batch sum of squares = alpha^4 + 2*alpha^2.
    K = random_orthonormal_kernel(2, 16, 3)
    K[:, :, 0] += 0.5 * K[:, :, 1]
    expected = 0.5**4 + 2 * 0.5**2  # 0.5625 per batch element
    assert torch.allclose(orthogonality_loss(K), torch.tensor(expected), atol=1e-5)


def test_orthogonality_loss_soft_separates_diag_and_offdiag():
    K = random_orthonormal_kernel(2, 16, 3)

    # Diagonal deviation only (column scaled by 2): the off-diagonal term must
    # stay zero and the diagonal term averages (4-1)^2 over the M slots.
    Kd = K.clone()
    Kd[:, :, 0] *= 2.0
    assert orthogonality_loss_soft(Kd, lambda_diag=0.0, lambda_offdiag=1.0).item() < 1e-8
    assert torch.allclose(
        orthogonality_loss_soft(Kd, lambda_diag=1.0, lambda_offdiag=0.0), torch.tensor(9.0 / 3.0), atol=1e-5
    )

    # Off-diagonal deviation only: tilt col1 toward col0 and re-normalize —
    # both columns stay unit-norm (zero diagonal deviation) but are no longer
    # orthogonal, with Gram[0,1] = Gram[1,0] = beta / sqrt(1 + beta^2).
    Ko = K.clone()
    beta = 1.0
    tilt = Ko[:, :, 1] + beta * Ko[:, :, 0]
    Ko[:, :, 1] = tilt / torch.norm(tilt, dim=1, keepdim=True)
    g = beta / (1.0 + beta**2) ** 0.5
    assert orthogonality_loss_soft(Ko, lambda_diag=1.0, lambda_offdiag=0.0).item() < 1e-8
    expected_off = (2 * g**2) / (3 * 2)  # per-batch sum / slots per batch
    assert torch.allclose(
        orthogonality_loss_soft(Ko, lambda_diag=0.0, lambda_offdiag=1.0), torch.tensor(expected_off), atol=1e-5
    )


# ---------------------------------------------------------------------------
# Sampled orthogonality loss — estimator properties
# ---------------------------------------------------------------------------


def test_sampled_equals_full_when_covering_all_rows():
    """With n_samples >= N the clamp must make the sampled loss exactly the full one."""
    torch.manual_seed(0)
    K = torch.randn(3, 64, 8)
    full = orthogonality_loss(K)

    assert torch.allclose(orthogonality_loss_sampled(K, n_samples=64), full, atol=1e-5)
    # Requesting more rows than available must clamp (no rescale artifact).
    assert torch.allclose(orthogonality_loss_sampled(K, n_samples=1024), full, atol=1e-5)


def test_sampled_zero_on_disjoint_support_columns_offdiag_only():
    """Columns with disjoint row supports stay orthogonal under ANY row restriction, so the off-diagonal-only sampled loss must be exactly zero.

    (Note: for a *random* orthonormal kernel this is NOT true — orthogonality
    comes from cancellation over all rows, which partial sums do not preserve;
    the sampled loss then has an irreducible positive noise floor.)
    """
    N, M = 32, 4
    K = torch.zeros(N, M)
    block = N // M
    for i in range(M):
        K[i * block : (i + 1) * block, i] = 1.0 / block**0.5  # unit-norm columns

    K = K.unsqueeze(0).expand(2, -1, -1).contiguous()
    for _ in range(10):
        loss = orthogonality_loss_sampled(K, n_samples=8, lambda_diag=0.0, lambda_offdiag=1.0)
        assert loss.item() < 1e-12


def test_sampled_orthonormal_kernel_has_positive_noise_floor():
    """For a random orthonormal kernel the exact hard loss is 0 but the sampled one has an irreducible variance floor that shrinks with n_samples."""
    torch.manual_seed(0)
    K = random_orthonormal_kernel(2, 512, 8)

    def mean(n, count=60):
        return float(torch.stack([orthogonality_loss_sampled(K, n_samples=n) for _ in range(count)]).mean())

    m_small, m_large = mean(32), mean(256)
    assert 0.0 < m_large < m_small  # positive floor, shrinking with the sample size


def test_sampled_tracks_full_and_noise_shrinks_with_n():
    """The Gram estimate is unbiased, so E[L_sampled] = L_full + sum of slot variances (a positive noise floor that scales like N / n_samples and shrinks with the sample size)."""
    torch.manual_seed(0)
    K = torch.randn(4, 512, 32)
    full = orthogonality_loss(K).item()

    def draws(n, count=100):
        return [orthogonality_loss_sampled(K, n_samples=n).item() for _ in range(count)]

    small, large = draws(32), draws(256)
    mean_small, mean_large = sum(small) / len(small), sum(large) / len(large)
    std_small = (sum((v - mean_small) ** 2 for v in small) / len(small)) ** 0.5
    std_large = (sum((v - mean_large) ** 2 for v in large) / len(large)) ** 0.5

    # The noise floor is positive and dominates the excess over the exact loss;
    # it shrinks as more rows are sampled (theory: per-slot variance ~ N / n).
    assert mean_small > full and mean_large > full
    assert mean_small - full > mean_large - full
    assert std_large < 0.7 * std_small

    # Unbiasedness of the Gram estimate itself: many draws average to the exact
    # Gram matrix (Frobenius-relative error).
    G_full = torch.bmm(K.transpose(-1, -2), K)  # (B, M, M)
    s = 64
    idxs = [torch.randperm(512)[:s] for _ in range(200)]
    G_hat = torch.stack([torch.bmm(K[:, i].transpose(-1, -2), K[:, i]) * (512 / s) for i in idxs]).mean(dim=0)
    rel_err = (G_hat - G_full).norm() / G_full.norm()
    assert rel_err < 0.05


def test_sampled_rejects_bad_n():
    with pytest.raises(ValueError, match="n_samples"):
        orthogonality_loss_sampled(torch.randn(2, 8, 4), n_samples=0)


def test_sampled_gradient_flow():
    K = torch.randn(2, 64, 8, requires_grad=True)
    loss = orthogonality_loss_sampled(K, n_samples=16, lambda_diag=0.0, lambda_offdiag=1.0)
    loss.backward()
    assert K.grad is not None and torch.isfinite(K.grad).all()


# ---------------------------------------------------------------------------
# Annealed weight schedule
# ---------------------------------------------------------------------------


def test_ortho_weight_linear_ramp():
    lm = make_multistep(make_itlno(), ortho_loss_weight=2.0, ortho_warmup_epochs=10)
    assert lm._ortho_weight(epoch=0) == 0.0  # starts at exactly zero
    assert lm._ortho_weight(epoch=4) == pytest.approx(2.0 * 4 / 9)
    assert lm._ortho_weight(epoch=9) == pytest.approx(2.0)  # ramp complete
    assert lm._ortho_weight(epoch=50) == pytest.approx(2.0)  # constant afterwards


def test_ortho_weight_disabled_and_no_warmup():
    lm = make_multistep(make_itlno(), ortho_loss_weight=0.0, ortho_warmup_epochs=10)
    assert all(lm._ortho_weight(epoch=e) == 0.0 for e in range(20))

    lm_const = make_multistep(make_itlno(), ortho_loss_weight=3.0, ortho_warmup_epochs=1)
    assert all(lm_const._ortho_weight(epoch=e) == 3.0 for e in range(5))


def test_ortho_invalid_type_rejected():
    model = make_itlno()
    with pytest.raises(ValueError, match="ortho_loss_type"):
        MultiStepNOModel(model, torch.optim.AdamW(model.parameters()), make_config(ortho_loss_weight=1.0, ortho_loss_type="bogus"))


# ---------------------------------------------------------------------------
# ITLNO.last_kernel side output
# ---------------------------------------------------------------------------


def test_itlno_exposes_last_kernel_at_construction():
    """ITLNO declares ``last_kernel`` in __init__ (None until the first forward), so the wrapper can detect kernel-exposing models at build time."""
    model = make_itlno()
    assert hasattr(model, "last_kernel") and model.last_kernel is None

    # The wrapper therefore enables the regularizer at construction when a weight is set.
    lm = make_multistep(model, ortho_loss_weight=1.0)
    assert lm._ortho_enabled


def test_itlno_caches_last_kernel_positional_only():
    """With context conditioning off, the basis is a function of coordinates only."""
    model = make_itlno(kernel_context=False)
    x1 = torch.randn(B, N_SLICES * C, H, W)
    x2 = torch.randn_like(x1)

    model(x1)
    K1 = model.last_kernel.detach().clone()
    assert K1.shape == (B, H * W, M_MODES)
    assert model.last_kernel.requires_grad and torch.isfinite(model.last_kernel).all()

    # No context: the basis is a function of coordinates only.
    model(x2)
    assert torch.allclose(K1, model.last_kernel.detach(), atol=1e-6)


def test_itlno_basis_reads_only_the_global_summary():
    """Context conditioning feeds the generator one pooled vector per sample: an equal-magnitude zero-mean pointwise perturbation must perturb the basis far less than a global shift.

    (Not exactly invariant — norm1 rescales each point by its own magnitude before pooling, so a
    weak O(eps) leakage remains; measured ~1-2 % relative kernel change vs 7-30 % for the same
    global shift.)
    """
    torch.manual_seed(0)
    model = make_itlno()  # kernel_context defaults to True
    x1 = torch.randn(B, N_SLICES * C, H, W)

    noise = torch.randn_like(x1)
    noise -= noise.mean(dim=(2, 3), keepdim=True)  # zero spatial mean per sample/channel

    model(x1)
    K1 = model.last_kernel.detach()
    model(x1 + 0.1 * noise)
    d_pointwise = (K1 - model.last_kernel).norm().item() / K1.norm().item()
    model(x1 + 0.1)  # global shift of the same magnitude
    d_global = (K1 - model.last_kernel).norm().item() / K1.norm().item()

    assert d_pointwise < 0.05, f"pointwise perturbation moved the basis too much: {d_pointwise:.3f}"
    assert d_pointwise < 0.5 * d_global, (
        f"basis must react to the global state, not pointwise values "
        f"(pointwise={d_pointwise:.3f}, global={d_global:.3f})"
    )


def test_itlno_basis_per_sample_independent():
    """Each sample's basis depends only on its own context vector: changing other batch samples must leave it untouched."""
    torch.manual_seed(0)
    model = make_itlno()  # kernel_context defaults to True
    x1 = torch.randn(B, N_SLICES * C, H, W)
    x2 = torch.cat([x1[:1], torch.randn(1, N_SLICES * C, H, W)], dim=0)

    model(x1)
    K1_0 = model.last_kernel[0].detach().clone()
    model(x2)
    assert torch.allclose(K1_0, model.last_kernel[0], atol=1e-5), (
        "sample 0's basis must not depend on the other batch samples"
    )


def test_itlno_last_kernel_gradient_flow():
    model = make_itlno()
    x = torch.randn(B, N_SLICES * C, H, W)
    model(x)
    model.last_kernel.sum().backward()

    with_grad = {n for n, p in model.named_parameters() if p.grad is not None}
    assert any(n.startswith("trunk_generator") for n in with_grad)
    # Context conditioning (default on): the context MLP feeds the trunk generator.
    assert any(n.startswith("context_mlp") for n in with_grad)


def test_itlno_last_kernel_unit_norm_columns():
    """The cached basis has unit-norm columns (used by both transforms)."""
    model = make_itlno()
    x = torch.randn(B, N_SLICES * C, H, W)
    model(x)
    norms = torch.norm(model.last_kernel, p=2, dim=1)  # (B, M)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_itlno_context_conditioning():
    """Hypernetwork-style conditioning: the basis adapts to the global input state."""
    model = make_itlno()  # kernel_context defaults to True
    assert model.kernel_context and hasattr(model, "context_mlp")

    x1 = torch.randn(B, N_SLICES * C, H, W)
    x2 = x1 + 3.0  # same shape, different global state
    model(x1)
    K1 = model.last_kernel.detach().clone()
    model(x2)
    assert not torch.allclose(K1, model.last_kernel.detach(), atol=1e-6), (
        "context-conditioned basis must depend on the input's global summary"
    )

    # Disabled: no context MLP and a purely positional basis.
    model_off = make_itlno(kernel_context=False)
    assert not model_off.kernel_context and not hasattr(model_off, "context_mlp")


def test_itlno_cheb_basis_ignores_context():
    """The Chebyshev basis is a fixed function of coordinates: context conditioning is off."""
    model = make_itlno(kernel_context=True, basis_mode="cheb", pe=None)
    assert not model.kernel_context and not hasattr(model, "context_mlp")


# ---------------------------------------------------------------------------
# ITLNO optional conditioning input (cond_dim -> channel concatenation)
# ---------------------------------------------------------------------------


def test_itlno_cond_concatenated_to_input():
    """With cond_dim set, the lifting layer takes in_channels + cond_dim channels and the output reacts to cond."""
    D = 3
    model = make_itlno(cond_dim=D)
    assert model.lifting.in_features == N_SLICES * C + D

    x = torch.randn(B, N_SLICES * C, H, W)
    c1 = torch.randn(B, D, H, W)
    out1 = model(x, cond=c1).detach()
    c2 = c1 + 1.0
    out2 = model(x, cond=c2).detach()
    assert out1.shape == (B, C, H, W) and torch.isfinite(out1).all()
    assert not torch.allclose(out1, out2), "output must depend on the conditioning tensor"

    # Gradients flow into the lifting layer through the concatenated cond channels.
    model(x, cond=c1).sum().backward()
    assert model.lifting.weight.grad is not None and torch.isfinite(model.lifting.weight.grad).all()


def test_itlno_cond_2d_broadcast_matches_explicit_field():
    """A per-sample (B, D) vector must be equivalent to the same constant spatial field."""
    torch.manual_seed(0)
    D = 3
    model = make_itlno(cond_dim=D)
    x = torch.randn(B, N_SLICES * C, H, W)
    c_vec = torch.randn(B, D)

    out_vec = model(x, cond=c_vec).detach()
    out_field = model(x, cond=c_vec.unsqueeze(-1).unsqueeze(-1).expand(B, -1, H, W)).detach()
    assert torch.allclose(out_vec, out_field, atol=1e-6)


def test_itlno_cond_errors():
    """Missing / unexpected / mismatched conditioning tensors raise clear errors."""
    D = 3
    x = torch.randn(B, N_SLICES * C, H, W)

    # cond_dim set but cond missing at forward time.
    model = make_itlno(cond_dim=D)
    with pytest.raises(ValueError, match="cond"):
        model(x)

    # cond provided although the model has no cond_dim.
    model_plain = make_itlno()
    with pytest.raises(ValueError, match="cond_dim"):
        model_plain(x, cond=torch.randn(B, D, H, W))

    # Wrong number of cond channels (4-D and 2-D forms).
    with pytest.raises(ValueError, match="channels|incompatible"):
        model(x, cond=torch.randn(B, D + 1, H, W))
    with pytest.raises(ValueError, match="channels|incompatible"):
        model(x, cond=torch.randn(B, D + 1))

    # Wrong spatial extent.
    with pytest.raises(ValueError, match="incompatible"):
        model(x, cond=torch.randn(B, D, H // 2, W))


# ---------------------------------------------------------------------------
# Lightning integration — training / validation steps
# ---------------------------------------------------------------------------


def test_training_step_ortho_term_exact(monkeypatch):
    """The total loss is base + lambda(epoch) * raw Gram deviation."""
    torch.manual_seed(0)
    model = make_itlno()
    batch = make_batch()
    lm = make_multistep(model, ortho_loss_weight=2.0, ortho_warmup_epochs=10)

    # Epoch 0 (the value without a trainer): the weight is exactly 0 -> total
    # loss equals the base loss.
    loss0 = lm.training_step(batch, 0).detach()
    lm._ortho_enabled = False
    base = lm.training_step(batch, 0).detach()
    assert torch.allclose(loss0, base, atol=1e-6)

    # Epoch 4: weight = 2 * 4/9 -> total = base + w * raw (soft, off-diag only).
    # ``current_epoch`` is a read-only property without a trainer — shadow it.
    lm._ortho_enabled = True
    monkeypatch.setattr(type(lm), "current_epoch", 4)
    loss4 = lm.training_step(batch, 0).detach()
    raw = orthogonality_loss_soft(model.last_kernel, lambda_diag=0.0, lambda_offdiag=1.0).detach()
    expected = base + (2.0 * 4 / 9) * raw
    assert torch.allclose(loss4, expected, atol=1e-5)


def test_training_step_ortho_gradients():
    model = make_itlno()
    lm = make_multistep(model, ortho_loss_weight=1.0, ortho_warmup_epochs=1)
    loss = lm.training_step(make_batch(), 0)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)


def test_training_step_sampled_ortho_term():
    """Sampled type: finite loss, gradients flow through the sampled Gram."""
    model = make_itlno()
    lm = make_multistep(
        model,
        ortho_loss_weight=1.0,
        ortho_warmup_epochs=1,
        ortho_loss_type="sampled",
        ortho_n_samples=8,
        ortho_lambda_diag=0.0,
    )
    loss = lm.training_step(make_batch(), 0)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads, "no parameter received a gradient"
    assert all(torch.isfinite(g).all() for g in grads)


def test_training_step_sampled_exact_contribution(monkeypatch):
    """Total loss = base + lambda(epoch) * sampled raw (with deterministic sampling)."""
    torch.manual_seed(0)
    model = make_itlno()
    batch = make_batch()
    lm = make_multistep(
        model,
        ortho_loss_weight=2.0,
        ortho_warmup_epochs=10,
        ortho_loss_type="sampled",
        ortho_n_samples=8,
        ortho_lambda_diag=0.0,
    )

    # Deterministic "random" row selection (first n rows) so the exact same draw
    # can be recomputed outside training_step.
    monkeypatch.setattr(torch, "randperm", lambda n, device=None: torch.arange(n, device=device))

    lm._ortho_enabled = False
    base = lm.training_step(batch, 0).detach()

    lm._ortho_enabled = True
    monkeypatch.setattr(type(lm), "current_epoch", 4)
    loss4 = lm.training_step(batch, 0).detach()
    raw = orthogonality_loss_sampled(model.last_kernel, n_samples=8, lambda_diag=0.0, lambda_offdiag=1.0).detach()
    expected = base + (2.0 * 4 / 9) * raw
    assert torch.allclose(loss4, expected, atol=1e-5)


def test_no_kernel_warns_at_construction():
    """A model without ``last_kernel`` warns once at wrapper construction and then trains as if disabled (no per-step check)."""
    from pynop.models import FNO

    model = FNO(in_channels=N_SLICES * C, out_channels=C, modes=4, hidden_channels=(8, 8), blocks="FNO")
    with pytest.warns(UserWarning, match="last_kernel"):
        lm = make_multistep(model, ortho_loss_weight=1.0)
    assert not lm._ortho_enabled

    # No warning at step time; the term is simply absent from the loss.
    import warnings as _warnings

    with _warnings.catch_warnings(record=True) as caught:
        _warnings.simplefilter("always")
        loss = lm.training_step(make_batch(), 0)
    assert not any("last_kernel" in str(w.message) for w in caught)
    assert torch.isfinite(loss)


def test_validation_logs_ortho(monkeypatch):
    model = make_itlno()
    lm = make_multistep(model, ortho_loss_weight=1.0)

    logged = {}
    orig_log = lm.log

    def spy(name, *args, **kwargs):
        if str(name).startswith("val_ortho"):
            logged[str(name)] = args[0]
        return orig_log(name, *args, **kwargs)

    monkeypatch.setattr(lm, "log", spy)
    lm.validation_step(make_batch(), 0)
    assert "val_ortho_loss" in logged
    assert torch.isfinite(logged["val_ortho_loss"])


def test_disabled_ortho_changes_nothing():
    """With the default config (weight 0) the steps behave exactly as before."""
    model = make_itlno()
    batch = make_batch()
    lm = make_multistep(model)
    assert not lm._ortho_enabled
    loss = lm.training_step(batch, 0)
    vloss = lm.validation_step(batch, 0)
    assert torch.isfinite(loss) and torch.isfinite(vloss)


# ---------------------------------------------------------------------------
# init_kernel_from_data (PCA initialization — explicit-kernel variant prep)
# ---------------------------------------------------------------------------


def test_init_kernel_shape_and_orthonormality():
    torch.manual_seed(0)
    x = torch.randn(4, 32, 3)
    K = init_kernel_from_data(x, M=8)
    assert K.shape == (32, 8)
    assert torch.allclose(K.T @ K, torch.eye(8), atol=1e-5)


def test_init_kernel_captures_dominant_modes():
    """PCA modes must capture more data energy than a random orthonormal basis."""
    torch.manual_seed(0)
    N = 64
    patterns = torch.randn(3, N)
    coeffs = torch.randn(8, 3)
    fields = (coeffs @ patterns).unsqueeze(-1).expand(-1, -1, 2).reshape(8, N, 2) + 0.01 * torch.randn(8, N, 2)

    K_pca = init_kernel_from_data(fields, M=6)
    Q, _ = torch.linalg.qr(torch.randn(N, 6))

    x_flat = fields.permute(1, 0, 2).reshape(N, -1)

    def captured_energy(K):
        P = K @ K.T  # projector onto the span of the basis columns
        return float((x_flat * (P @ x_flat)).sum() / (x_flat**2).sum())

    assert captured_energy(K_pca) > captured_energy(Q) + 0.1


def test_init_kernel_rank_completion():
    """M above the data rank: completed with random vectors, still orthonormal."""
    torch.manual_seed(0)
    x = torch.randn(2, 16, 2)  # numerical rank <= B*C = 4 < M = 8
    K = init_kernel_from_data(x, M=8)
    assert K.shape == (16, 8)
    assert torch.allclose(K.T @ K, torch.eye(8), atol=1e-5)


def test_init_kernel_errors():
    with pytest.raises(ValueError):
        init_kernel_from_data(torch.randn(4, 32), M=4)  # not 3-D
    with pytest.raises(ValueError):
        init_kernel_from_data(torch.randn(2, 8, 2), M=9)  # M > N
    with pytest.raises(ValueError):
        init_kernel_from_data(torch.randn(2, 8, 2), M=0)


# ---------------------------------------------------------------------------
# Config plumbing (train.py -> TrainingConfig)
# ---------------------------------------------------------------------------


def test_build_training_config_ortho_plumbing():
    from pynop.training.train import build_training_config

    shared = {
        "timestep": 0.1,
        "loss_weights": [1.0],
        "ortho_loss_weight": 2.5,
        "ortho_warmup_epochs": 40,
        "ortho_loss_type": "hard",
        "ortho_lambda_diag": 0.5,
        "ortho_lambda_offdiag": 2.0,
    }
    cfg = build_training_config(shared, [nn.MSELoss()], input_steps=10, phase_cfg={"max_AR_steps": 4})
    assert cfg.ortho_loss_weight == 2.5
    assert cfg.ortho_warmup_epochs == 40
    assert cfg.ortho_loss_type == "hard"
    assert cfg.ortho_lambda_diag == 0.5
    assert cfg.ortho_lambda_offdiag == 2.0

    # Absent keys -> defaults (regularizer disabled).
    cfg2 = build_training_config({"timestep": 0.1}, [nn.MSELoss()], input_steps=10, phase_cfg={"max_AR_steps": 4})
    assert cfg2.ortho_loss_weight == 0.0
    assert cfg2.ortho_warmup_epochs == 1


def test_build_training_config_sampled_plumbing():
    from pynop.training.train import build_training_config

    shared = {
        "timestep": 0.1,
        "loss_weights": [1.0],
        "ortho_loss_weight": 1e-2,
        "ortho_warmup_epochs": 50,
        "ortho_loss_type": "sampled",
        "ortho_n_samples": 2048,
        "ortho_lambda_diag": 0.0,
    }
    cfg = build_training_config(shared, [nn.MSELoss()], input_steps=10, phase_cfg={"max_AR_steps": 4})
    assert cfg.ortho_loss_type == "sampled"
    assert cfg.ortho_n_samples == 2048
    assert cfg.ortho_lambda_diag == 0.0

    # Absent key -> default n_samples.
    cfg2 = build_training_config(
        {"timestep": 0.1, "ortho_loss_weight": 1.0}, [nn.MSELoss()], input_steps=10, phase_cfg={"max_AR_steps": 4}
    )
    assert cfg2.ortho_n_samples == 1024
