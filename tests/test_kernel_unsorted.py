"""Accuracy, edge-case, and parity tests for the L1-tiled NEON unsorted-points kernel."""
import numpy as np
import pytest
import torch

from diffwarp import CPAWarp
from diffwarp.functional import cpa_flow, increasing_knots


def _ulp_diff_f32(a: np.ndarray, ref_f64: np.ndarray) -> np.ndarray:
    a32 = np.asarray(a, dtype=np.float32)
    r32 = np.asarray(ref_f64, dtype=np.float32)
    ai = a32.view(np.int32).astype(np.int64)
    ri = r32.view(np.int32).astype(np.int64)
    ai = np.where(ai < 0, 0x80000000 - ai, ai)
    ri = np.where(ri < 0, 0x80000000 - ri, ri)
    return np.abs(ai - ri)


@pytest.mark.parametrize("nc", [2, 10, 50])
@pytest.mark.parametrize("log_d", [False, True])
@pytest.mark.parametrize("uniform", [True, False])
def test_unsorted_neon_matches_autograd_and_float64(nc, log_d, uniform):
    """Unsorted random float32 points (fwd + bwd, uniform & non-uniform, with/without log_d) match autograd & float64."""
    torch.manual_seed(1234 + nc)
    B, N = 8, 2051  # deliberately non-multiple of 4 and 256 to exercise tile/tail paths
    verts64 = None if uniform else increasing_knots(0.5 * torch.randn(nc, dtype=torch.float64), min_step=0.1)
    verts32 = None if uniform else verts64.float()

    w_k = CPAWarp(nc, vertices=verts32, gradient="kernel")
    w_a = CPAWarp(nc, vertices=verts32, gradient="autograd")
    w_64 = CPAWarp(nc, vertices=verts64, gradient="autograd")

    x64 = torch.rand(B, N, dtype=torch.float64)
    th64 = 0.5 * torch.randn(B, w_64.n_params, dtype=torch.float64)
    gy64 = torch.randn(B, N, dtype=torch.float64)
    gl64 = torch.randn(B, N, dtype=torch.float64)

    xk = x64.float().clone().requires_grad_(True)
    tk = th64.float().clone().requires_grad_(True)
    xa = x64.float().clone().requires_grad_(True)
    ta = th64.float().clone().requires_grad_(True)
    x6 = x64.clone().requires_grad_(True)
    t6 = th64.clone().requires_grad_(True)

    if log_d:
        yk, lk = w_k.forward_with_log_derivative(xk, tk)
        ya, la = w_a.forward_with_log_derivative(xa, ta)
        y6, l6 = w_64.forward_with_log_derivative(x6, t6)
        (yk * gy64.float() + lk * gl64.float()).sum().backward()
        (ya * gy64.float() + la * gl64.float()).sum().backward()
        (y6 * gy64 + l6 * gl64).sum().backward()
        torch.testing.assert_close(lk, la, atol=2e-5, rtol=2e-5)
    else:
        yk = w_k(xk, tk)
        ya = w_a(xa, ta)
        y6 = w_64(x6, t6)
        (yk * gy64.float()).sum().backward()
        (ya * gy64.float()).sum().backward()
        (y6 * gy64).sum().backward()

    torch.testing.assert_close(yk, ya, atol=5e-6, rtol=5e-6)
    torch.testing.assert_close(tk.grad, ta.grad, atol=5e-3, rtol=5e-3)
    torch.testing.assert_close(xk.grad, xa.grad, atol=5e-3, rtol=5e-3)

    # Interior-point ULP error vs float64 must not exceed autograd float32's by more than 2 ULP or 30%.
    # With 50 non-uniform cells the error is amplified along the trajectory (autograd itself is ~189 ULP
    # off), so a different rounding of the same exp/expm1 moves it by a share of that, not by a fixed count.
    # The NEON and scalar paths give the same 189.6 ULP on the Mac (DIFFWARP_NO_NEON=1); the scalar path on
    # x86 (T4 run of 3dc8d57) gave 236, which differs from ARM in libm, not in NEON.
    interior = y6.detach().abs().numpy() > 1e-2
    ulp_k = _ulp_diff_f32(yk.detach().numpy()[interior], y6.detach().numpy()[interior])
    ulp_a = _ulp_diff_f32(ya.detach().numpy()[interior], y6.detach().numpy()[interior])
    assert float(np.percentile(ulp_k, 99.9)) <= max(float(np.percentile(ulp_a, 99.9)) + 2.0, 1.3 * float(np.percentile(ulp_a, 99.9)))


def test_unsorted_neon_extreme_fields_and_negative_time():
    """Strong fields, negative times, zero velocities, and out-of-domain points on unsorted float32 arrays."""
    torch.manual_seed(99)
    B, N, nc = 4, 1029, 20
    x = torch.cat([torch.rand(B, N - 4) * 1.4 - 0.2, torch.tensor([[0.0, 1.0, -0.5, 1.5]]).expand(B, 4)], dim=1).float()
    V = torch.randn(B, nc + 1, dtype=torch.float32) * 1.2
    V[:, 0] = 0.0; V[:, -1] = 0.0
    t = torch.tensor([-1.5, 0.0, 0.7, 2.0], dtype=torch.float32)

    xk, Vk, tk = x.clone().requires_grad_(True), V.clone().requires_grad_(True), t.clone().requires_grad_(True)
    xa, Va, ta = x.clone().requires_grad_(True), V.clone().requires_grad_(True), t.clone().requires_grad_(True)

    yk, lk = cpa_flow(xk, Vk, t=tk, log_derivative=True, gradient="kernel")
    ya, la = cpa_flow(xa, Va, t=ta, log_derivative=True, gradient="autograd")
    assert torch.isfinite(yk).all() and torch.isfinite(lk).all()
    torch.testing.assert_close(yk, ya, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(lk, la, atol=5e-5, rtol=5e-5)

    gy = torch.randn_like(yk)
    gl = torch.randn_like(lk)
    (yk * gy + lk * gl).sum().backward()
    (ya * gy + la * gl).sum().backward()
    assert torch.isfinite(Vk.grad).all() and torch.isfinite(xk.grad).all() and torch.isfinite(tk.grad).all()
    torch.testing.assert_close(Vk.grad, Va.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(tk.grad, ta.grad, atol=2e-2, rtol=2e-2)
