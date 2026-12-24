"""Hardened verification suite for diffwarp (F2-Verify).

Covers:
1. Property tests across gradient modes ("autograd", "closed_form", "kernel"),
   uniform and non-uniform vertices, fixed ends, free ends, periodic domains,
   and float32 / float64:
   - Group law: phi^{s+t}(x) = phi^s(phi^t(x)) and log-derivative chain rule.
   - Exact inverse: phi^{-t}(phi^t(x)) = x and phi^t(phi^{-t}(y)) = y.
   - Strict monotonicity (up to floating-point contraction underflow limit).
   - Exact fixed endpoints and domain invariance when zero_boundary=True.
   - Exact gradients vs central finite differences in float64 and directly
     against the Lean-proved closed-form formulas of `cpa-lean`
     (`CpaFlow/Sensitivity.lean`, `CpaFlow/MultiCell.lean`,
     `numerics/paper_formula.py`), including all four paper examples plus
     left-crossing and non-uniform zero-slope cases.
2. Targeted deterministic adversarial fuzzing:
   - Near-zero slopes straddling the exact float32 (0.05, 0.1) and float64
     (0.01) series/closed-form branch thresholds in both forward and backward.
   - Zeros of v strictly inside a cell (attracting and repelling equilibria)
     and at interior vertices (both smooth and kinked).
   - Points lying *exactly* on an interior vertex where v = 0 and the slope
     changes (`tentData` of `CpaFlow/Nodal.lean`): verifies that the returned
     derivative equals one of the two exact one-sided derivatives E(a_-, t) or
     E(a_+, t) (documented as one-sided non-differentiability, not a bug).
   - Extreme cell-width ratios (h ~ 1e-6 adjacent to h ~ 0.5).
   - Long integration times (t in [10, 100]).
   - Huge expansions beyond float32 (a*t > 80) and float64 (a*t > 700)
     exponent limits (verifying no NaN/Inf in forward or backward).
   - Deterministic multi-regime fuzzing loop.
3. CPU / MPS / CUDA coherence tests across CPAWarp, BoxWarp, TriangleWarp,
   SimplexWarp, RationalQuadraticWarp, and PiecewiseLinearWarp, with explicit
   mathematically derived FMA-contraction and transcendental-ULP tolerances.
"""
import math

import numpy as np
import pytest
import torch

from diffwarp import (
    BoxWarp,
    CPAWarp,
    PiecewiseLinearWarp,
    RationalQuadraticWarp,
    SimplexWarp,
    TriangleWarp,
)
from diffwarp import functional as F
from families import kernel_missing, random_params

GRADIENTS = ["autograd", "closed_form", "kernel"]
LAYOUTS = ["uniform", "non_uniform_shared", "non_uniform_per_map"]
BOUNDARIES = ["fixed_ends", "free_ends", "periodic"]
DTYPES = [torch.float32, torch.float64]

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(40)


def _skip_if_no_kernel(gradient):
    if gradient == "kernel" and kernel_missing():
        pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())


def _E(a, t):
    """Exact integral int_0^t exp(a * s) ds = t * phi1(a * t)."""
    return float(t) if a == 0.0 else math.expm1(a * t) / a


# ---------------------------------------------------------------- Lean-proved formulas
# Mirrors `cpa-lean/numerics/paper_formula.py` (CpaFlow/Sensitivity.lean and
# CpaFlow/MultiCell.lean) so verification is self-contained and exact.


def _lean_cells(xs, vals):
    a = np.diff(vals) / np.diff(xs)
    b = vals[:-1] - a * xs[:-1]
    return a, b


def _lean_phi1(z):
    return math.expm1(z) / z if z != 0.0 else 1.0


def _lean_walk(xs, th, x, t):
    a, b = _lean_cells(xs, th)
    c = min(max(int(np.searchsorted(xs, x, side="right") - 1), 0), len(xs) - 2)
    y, rem, pieces = float(x), float(t), []
    while True:
        v = a[c] * y + b[c]
        end = y + v * rem * _lean_phi1(a[c] * rem)
        if xs[c] <= end <= xs[c + 1]:
            pieces.append((c, y, rem))
            return pieces
        xc = xs[c + 1] if v > 0 else xs[c]
        u = a[c] * (xc - y) / v
        thit = (xc - y) / v * (math.log1p(u) / u if u != 0.0 else 1.0)
        pieces.append((c, y, thit))
        y, rem, c = float(xc), rem - thit, c + (1 if v > 0 else -1)


def _lean_flow(xs, th, x, t):
    a, b = _lean_cells(xs, th)
    c, y, s = _lean_walk(xs, th, x, t)[-1]
    return y + (a[c] * y + b[c]) * s * _lean_phi1(a[c] * s)


def _lean_cell_integral(a, b, ak, bk, p, q):
    """Exact integral of (ak z + bk) / (a z + b)^2 from p to q (`cellIntegral` in MultiCell.lean)."""
    if a == 0.0:
        return (q - p) * (bk + ak * (p + q) / 2.0) / (b * b)
    return (
        ak / (a * a) * math.log((a * q + b) / (a * p + b))
        + (q - p) * (bk * a - ak * b) / (a * (a * p + b) * (a * q + b))
    )


def _lean_cell_sum(xs, th, u, x, t):
    """v(y_t) * sum over crossed cells of `cellIntegral` (`MultiCell.lean`)."""
    xs, th, u = (np.asarray(z, dtype=np.float64) for z in (xs, th, u))
    a, b = _lean_cells(xs, th)
    ak, bk = _lean_cells(xs, u)
    y = _lean_flow(xs, th, x, t)
    k = min(max(int(np.searchsorted(xs, x, side="right") - 1), 0), len(xs) - 2)
    l = min(max(int(np.searchsorted(xs, y, side="right") - 1), 0), len(xs) - 2)

    def term(i, p, q):
        return _lean_cell_integral(a[i], b[i], ak[i], bk[i], p, q)

    if k == l:
        total = term(k, x, y)
    elif k < l:
        total = term(k, x, xs[k + 1]) + term(l, xs[l], y)
        total += sum(term(i, xs[i], xs[i + 1]) for i in range(k + 1, l))
    else:
        total = term(k, x, xs[k]) + term(l, xs[l + 1], y)
        total += sum(term(i, xs[i + 1], xs[i]) for i in range(l + 1, k))
    return float(np.interp(y, xs, th) * total)


def _lean_quadrature(xs, th, u, x, t):
    """v(y_t) * int_0^t w(y_s) / v(y_s) ds by 40-pt Gauss-Legendre (`Sensitivity.lean`)."""
    xs, th, u = (np.asarray(z, dtype=np.float64) for z in (xs, th, u))
    a, b = _lean_cells(xs, th)
    total = 0.0
    for c, y, s in _lean_walk(xs, th, x, t):
        times = s * (_GL_NODES + 1.0) / 2.0
        ys = np.array([y + (a[c] * y + b[c]) * r * _lean_phi1(a[c] * r) for r in times])
        total += s / 2.0 * float(np.sum(_GL_WEIGHTS * np.interp(ys, xs, u) / np.interp(ys, xs, th)))
    return float(np.interp(_lean_flow(xs, th, x, t), xs, th) * total)


# ---------------------------------------------------------------- problem builders


def _make_problem(layout, boundary, dtype, n_batch=3, n_cells=7, n_points=64, seed=101, scale=0.45):
    rng = np.random.default_rng(seed)
    V_np = scale * rng.normal(size=(n_batch, n_cells + 1))
    if boundary == "fixed_ends":
        V_np[:, 0] = 0.0
        V_np[:, -1] = 0.0
    elif boundary == "periodic":
        V_np[:, -1] = V_np[:, 0]
        # Give row 0 a strictly positive no-zero field (rotates the circle) and row 1 mixed signs
        V_np[0] = np.abs(V_np[0]) + 0.35
        V_np[0, -1] = V_np[0, 0]
    V = torch.tensor(V_np, dtype=dtype)

    if layout == "uniform":
        verts = None
    elif layout == "non_uniform_shared":
        w = rng.uniform(0.15, 1.5, size=n_cells)
        v = np.concatenate([[0.0], np.cumsum(w) / np.sum(w)])
        v[-1] = 1.0
        verts = torch.tensor(v, dtype=dtype)
    else:
        w = rng.uniform(0.15, 1.5, size=(n_batch, n_cells))
        v = np.concatenate([np.zeros((n_batch, 1)), np.cumsum(w, axis=1) / np.sum(w, axis=1, keepdims=True)], axis=1)
        v[:, -1] = 1.0
        verts = torch.tensor(v, dtype=dtype)

    if boundary == "periodic":
        x = torch.linspace(0.013, 0.987, n_points, dtype=dtype).expand(n_batch, -1).contiguous()
    elif boundary == "fixed_ends":
        x = torch.linspace(0.0, 1.0, n_points, dtype=dtype).expand(n_batch, -1).contiguous()
    else:
        x = torch.linspace(-0.15, 1.15, n_points, dtype=dtype).expand(n_batch, -1).contiguous()

    return x, V, verts, (boundary == "periodic")


def _flow_kw(gradient, verts, periodic):
    kw = dict(vertices=verts, periodic=periodic, gradient=gradient)
    if gradient == "closed_form":
        kw["block_size"] = 19  # exercise multi-block paths too
    return kw


# ==============================================================================
# 1. PROPERTY TESTS
# ==============================================================================


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_group_law(gradient, layout, boundary, dtype):
    """Group law: phi^{s+t}(x) = phi^s(phi^t(x)) and log-derivative chain rule."""
    _skip_if_no_kernel(gradient)
    x, V, verts, periodic = _make_problem(layout, boundary, dtype, seed=11, scale=0.25)
    kw = _flow_kw(gradient, verts, periodic)
    tol_y = 1e-11 if dtype == torch.float64 else 5e-5
    tol_l = 1e-10 if dtype == torch.float64 else 3e-4

    for s, t in ((0.35, 0.55), (0.8, -0.3), (-0.6, 0.9), (-0.4, -0.5), (0.0, 0.7)):
        y_t, l_t = F.cpa_flow(x, V, t=t, log_derivative=True, **kw)
        y_st, l_s = F.cpa_flow(y_t, V, t=s, log_derivative=True, **kw)
        y_direct, l_direct = F.cpa_flow(x, V, t=s + t, log_derivative=True, **kw)
        torch.testing.assert_close(y_st, y_direct, rtol=tol_y, atol=tol_y)
        torch.testing.assert_close(l_t + l_s, l_direct, rtol=tol_l, atol=tol_l)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_exact_inverse(gradient, layout, boundary, dtype):
    """Exact inverse: phi^{-t}(phi^t(x)) = x and phi^t(phi^{-t}(y)) = y."""
    _skip_if_no_kernel(gradient)
    x, V, verts, periodic = _make_problem(layout, boundary, dtype, seed=22, scale=0.25)
    kw = _flow_kw(gradient, verts, periodic)
    eps = torch.finfo(dtype).eps

    for t in (0.9, -0.7, 1.5):
        y, ly = F.cpa_flow(x, V, t=t, log_derivative=True, **kw)
        x_back, l_back = F.cpa_flow(y, V, t=-t, log_derivative=True, **kw)
        # Condition number of inverting phi^t is exp(max |log dy/dx|): bound error by O(eps * cond)
        cond = math.exp(min(float(ly.abs().max()), 15.0))
        tol_y = max(1e-11 if dtype == torch.float64 else 3e-5, 16.0 * eps * cond)
        tol_l = max(1e-10 if dtype == torch.float64 else 3e-4, 32.0 * eps * cond)
        torch.testing.assert_close(x_back, x, rtol=tol_y, atol=tol_y)
        torch.testing.assert_close(ly + l_back, torch.zeros_like(ly), rtol=tol_l, atol=tol_l)

        pre, l_pre = F.cpa_flow(x, V, t=-t, log_derivative=True, **kw)
        y_back, l_fwd = F.cpa_flow(pre, V, t=t, log_derivative=True, **kw)
        cond_inv = math.exp(min(float(l_pre.abs().max()), 15.0))
        tol_y2 = max(1e-11 if dtype == torch.float64 else 3e-5, 16.0 * eps * cond_inv)
        tol_l2 = max(1e-10 if dtype == torch.float64 else 3e-4, 32.0 * eps * cond_inv)
        torch.testing.assert_close(y_back, x, rtol=tol_y2, atol=tol_y2)
        torch.testing.assert_close(l_pre + l_fwd, torch.zeros_like(l_pre), rtol=tol_l2, atol=tol_l2)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_strict_monotonicity(gradient, layout, boundary, dtype):
    """x1 < x2 => phi^t(x1) < phi^t(x2) (and non-decreasing up to underflow under extreme contraction)."""
    _skip_if_no_kernel(gradient)
    x, V, verts, periodic = _make_problem(layout, boundary, dtype, n_points=257, seed=33, scale=0.35)
    kw = _flow_kw(gradient, verts, periodic)
    for t in (1.0, -0.8):
        y = F.cpa_flow(x, V, t=t, **kw)
        assert (y[:, 1:] > y[:, :-1]).all(), "strict monotonicity violated for %s/%s/%s/%s" % (gradient, layout, boundary, dtype)

    # Strong contraction regime: spacing can collapse below float eps, so allow at most 2 ulp rounding
    V_strong = 15.0 * V
    eps = torch.finfo(dtype).eps
    y_strong = F.cpa_flow(x, V_strong, t=2.0, **kw)
    assert torch.isfinite(y_strong).all()
    scale_floor = 2.0 * torch.maximum(y_strong.abs().amax(dim=1, keepdim=True), torch.ones(1, 1, dtype=dtype)) * eps
    assert (y_strong[:, 1:] - y_strong[:, :-1] >= -scale_floor).all()


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_fixed_endpoints_zero_boundary(gradient, layout, dtype):
    """When zero_boundary=True, endpoints stay exact and [xmin, xmax] maps into itself."""
    _skip_if_no_kernel(gradient)
    x, V, verts, _ = _make_problem(layout, "fixed_ends", dtype, n_points=201, seed=44, scale=2.5)
    kw = _flow_kw(gradient, verts, periodic=False)
    for t in (-3.0, -1.0, 0.5, 1.0, 5.0):
        y = F.cpa_flow(x, V, t=t, **kw)
        assert (y[:, 0] == 0.0).all() and (y[:, -1] == 1.0).all()
        assert (y >= 0.0).all() and (y <= 1.0).all()

    # Also through CPAWarp(..., zero_boundary=True)
    if layout != "non_uniform_per_map":
        warp = CPAWarp(
            n_cells=None if verts is not None else 7,
            vertices=verts.tolist() if verts is not None else None,
            zero_boundary=True,
            gradient=gradient,
        )
        theta = random_params(warp, n_batch=3, seed=45, dtype=dtype)
        grid = warp.grid(101, dtype=dtype)
        for t in (1.0, -1.5, 4.0):
            y = warp(grid, theta, t=t)
            assert (y[:, 0] == 0.0).all() and (y[:, -1] == 1.0).all()
            assert (y >= 0.0).all() and (y <= 1.0).all()


@pytest.mark.parametrize("boundary", BOUNDARIES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_exact_gradients_vs_central_finite_differences(gradient, layout, boundary):
    """Exact gradients of y and log_derivative wrt (x, V, t) vs central FD in float64."""
    _skip_if_no_kernel(gradient)
    x0, V0, verts, periodic = _make_problem(layout, boundary, torch.float64, n_batch=2, n_cells=5, n_points=13, seed=55, scale=0.25)
    # Keep points strictly inside cells (away from vertices) for smooth FD
    if boundary == "fixed_ends":
        x0 = torch.linspace(0.031, 0.969, 13, dtype=torch.float64).expand(2, -1).contiguous()
    t0 = torch.tensor([0.85, -0.65], dtype=torch.float64)
    kw = _flow_kw(gradient, verts, periodic)

    rng = np.random.default_rng(56)
    wy = torch.tensor(rng.normal(size=x0.shape), dtype=torch.float64)
    wl = torch.tensor(rng.normal(size=x0.shape), dtype=torch.float64)

    for use_y, use_l in ((True, False), (False, True), (True, True)):
        x = x0.clone().requires_grad_(True)
        V = V0.clone().requires_grad_(True)
        t = t0.clone().requires_grad_(True)
        y, ld = F.cpa_flow(x, V, t=t, log_derivative=True, **kw)
        loss = (y * wy).sum() * float(use_y) + (ld * wl).sum() * float(use_l)
        gx, gV, gt = torch.autograd.grad(loss, (x, V, t))

        h = 1e-6

        def eval_loss(x_in, V_in, t_in):
            with torch.no_grad():
                yy, ll = F.cpa_flow(x_in, V_in, t=t_in, log_derivative=True, **kw)
                return float((yy * wy).sum() * float(use_y) + (ll * wl).sum() * float(use_l))

        # Central FD for V
        fd_V = torch.zeros_like(V0)
        for b in range(V0.shape[0]):
            for j in range(V0.shape[1]):
                Vp, Vm = V0.clone(), V0.clone()
                Vp[b, j] += h
                Vm[b, j] -= h
                fd_V[b, j] = (eval_loss(x0, Vp, t0) - eval_loss(x0, Vm, t0)) / (2.0 * h)

        # Central FD for t
        fd_t = torch.zeros_like(t0)
        for b in range(t0.shape[0]):
            tp, tm = t0.clone(), t0.clone()
            tp[b] += h
            tm[b] -= h
            fd_t[b] = (eval_loss(x0, V0, tp) - eval_loss(x0, V0, tm)) / (2.0 * h)

        # Central FD for x (sample a subset of points for speed)
        fd_x = torch.zeros_like(x0)
        for b in range(x0.shape[0]):
            for p in range(x0.shape[1]):
                xp, xm = x0.clone(), x0.clone()
                xp[b, p] += h
                xm[b, p] -= h
                fd_x[b, p] = (eval_loss(xp, V0, t0) - eval_loss(xm, V0, t0)) / (2.0 * h)

        torch.testing.assert_close(gV, fd_V, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(gt, fd_t, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(gx, fd_x, rtol=1e-6, atol=1e-7)


# All 4 examples from `cpa-lean/numerics/paper_formula.py` plus zero-slope left crossing,
# zero-slope final cell after crossing, and non-uniform zero-slope crossing.
_LEAN_EXAMPLES = [
    pytest.param(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [0.3, 0.9, 0.5, 0.8, 0.2],
        [0.2, 1.0, -0.5, 0.3, 0.1],
        0.1,
        0.6,
        None,
        id="paper_ex1_right_3_cells",
    ),
    pytest.param(
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [-0.3, -0.9, -0.5, -0.8, -0.2],
        [0.2, 1.0, -0.5, 0.3, 0.1],
        0.9,
        0.7,
        None,
        id="paper_ex1b_left_3_cells",
    ),
    pytest.param(
        [0.0, 1.0, 2.0],
        [0.5, 0.5, 0.9],
        [0.0, 1.0, 0.0],
        0.2,
        1.0,
        0.2,  # buggy Appendix F value that MUST NOT match
        id="paper_ex2_last_cell_zero_slope",
    ),
    pytest.param(
        [0.0, 1.0, 2.0],
        [0.5, 0.5, 0.9],
        [0.0, 1.0, 0.0],
        0.8,
        1.0,
        0.5723396078,  # buggy Appendix F value that MUST NOT match
        id="paper_ex3_zero_slope_crossed_right",
    ),
    pytest.param(
        [0.0, 1.0, 2.0],
        [-0.9, -0.5, -0.5],
        [0.0, 1.0, 0.0],
        1.2,
        1.0,
        None,
        id="zero_slope_crossed_left",
    ),
    pytest.param(
        [0.0, 1.0, 2.0],
        [0.9, 0.5, 0.5],
        [0.0, 0.0, 1.0],
        0.8,
        1.0,
        None,
        id="nonzero_then_zero_slope_last_cell",
    ),
    pytest.param(
        [0.0, 0.15, 0.55, 0.8, 1.0],
        [0.4, 0.7, 0.7, 0.3, 0.6],
        [0.1, -0.4, 0.8, -0.2, 0.5],
        0.05,
        1.2,
        None,
        id="non_uniform_zero_slope_crossed",
    ),
]


@pytest.mark.parametrize("xs,th,u,x,t,wrong_appf", _LEAN_EXAMPLES)
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_exact_gradients_against_lean_paper_formula(gradient, xs, th, u, x, t, wrong_appf):
    """Compare autograd, closed_form, and kernel directly against the Lean-proved formulas
    in `cpa-lean/numerics/paper_formula.py` (`MultiCell.lean` & `Sensitivity.lean`)."""
    _skip_if_no_kernel(gradient)
    xs_arr = np.asarray(xs, dtype=np.float64)
    uniform = np.allclose(np.diff(xs_arr), xs_arr[1] - xs_arr[0], rtol=0, atol=1e-14)

    V = torch.tensor([th], dtype=torch.float64, requires_grad=True)
    pt = torch.tensor([x], dtype=torch.float64)
    kw = dict(t=t, gradient=gradient)
    if uniform:
        kw.update(xmin=float(xs_arr[0]), xmax=float(xs_arr[-1]))
    else:
        kw.update(vertices=torch.tensor(xs_arr, dtype=torch.float64))

    y = F.cpa_flow(pt, V, **kw)
    y.sum().backward()
    grad_V = V.grad[0].detach().numpy()

    # Forward position matches Lean closed-form walk
    y_lean = _lean_flow(xs, th, x, t)
    np.testing.assert_allclose(float(y[0, 0].detach()), y_lean, rtol=1e-13, atol=1e-13)

    # Directional derivative along u matches Lean cell sum, Lean quadrature, and central FD
    got_dir = float(grad_V @ np.asarray(u, dtype=np.float64))
    lean_sum = _lean_cell_sum(xs, th, u, x, t)
    lean_quad = _lean_quadrature(xs, th, u, x, t)
    h = 1e-6
    fd = (_lean_flow(xs, np.asarray(th) + h * np.asarray(u), x, t) - _lean_flow(xs, np.asarray(th) - h * np.asarray(u), x, t)) / (2.0 * h)

    np.testing.assert_allclose(got_dir, lean_sum, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_dir, lean_quad, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(got_dir, fd, rtol=1e-7, atol=1e-8)

    if wrong_appf is not None:
        assert abs(got_dir - wrong_appf) > 0.1, "Returned buggy Appendix F formula!"

    # Every individual vertex partial derivative matches Lean `cellIntegral` sum
    n = len(th)
    lean_grad = np.array([_lean_cell_sum(xs, th, np.eye(n)[j], x, t) for j in range(n)])
    np.testing.assert_allclose(grad_V, lean_grad, rtol=1e-11, atol=1e-12)


# ==============================================================================
# 2. TARGETED ADVERSARIAL FUZZING (DETERMINISTIC SEEDS)
# ==============================================================================


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
def test_series_branch_threshold_continuity_primitives(dtype):
    """_phi1, _lam, _psi, _alpha, _beta must be smooth across their exact branch thresholds."""
    thresholds = {
        "_phi1": (F._phi1, 0.1 if dtype == torch.float32 else 0.01),
        "_lam": (F._lam, 0.05 if dtype == torch.float32 else 0.01),
        "_psi": (F._psi, 0.1 if dtype == torch.float32 else 0.01),
        "_alpha": (F._alpha, 0.05 if dtype == torch.float32 else 0.01),
        "_beta": (F._beta, 0.05 if dtype == torch.float32 else 0.01),
    }
    eps = torch.finfo(dtype).eps
    delta = 1e-4 if dtype == torch.float32 else 1e-8
    val_tol = 1e-5 if dtype == torch.float32 else 1e-12
    grad_tol = 1e-4 if dtype == torch.float32 else 1e-10

    for name, (fn, thr) in thresholds.items():
        for sign in (-1.0, 1.0):
            z_in = torch.tensor(sign * thr * (1.0 - delta), dtype=dtype, requires_grad=True)
            z_out = torch.tensor(sign * thr * (1.0 + delta), dtype=dtype, requires_grad=True)
            v_in, v_out = fn(z_in), fn(z_out)
            (g_in,) = torch.autograd.grad(v_in, z_in)
            (g_out,) = torch.autograd.grad(v_out, z_out)
            # Value jump across 2 * delta * thr should match slope * step up to eps
            step = float(z_out.detach() - z_in.detach())
            expected_jump = 0.5 * float(g_in + g_out) * step
            assert abs(float(v_out.detach() - v_in.detach()) - expected_jump) < max(val_tol, 16 * eps), name
            # Derivative must also be continuous across the branch switch
            assert abs(float(g_out - g_in)) < max(grad_tol, 10.0 * abs(step)), name


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_near_zero_slopes_straddling_thresholds_end_to_end(gradient, dtype):
    """Near-zero slopes |a| in [1e-14, 1e-1] straddling f32 (0.05, 0.1) and f64 (0.01) thresholds
    must be smooth in forward and backward across all gradient modes."""
    _skip_if_no_kernel(gradient)
    t_val = 1.0
    # 1) Logarithmic sweep of tiny slopes from 0 and 1e-14 up to 1e-1 (positive and negative)
    exps = np.array([0.0, 1e-14, 1e-12, 1e-9, 1e-6, 1e-4, 5e-3, 1e-2, 5e-2, 1e-1])
    slopes = np.concatenate([-exps[::-1], exps])
    n_cells = 4
    h_cell = 1.0 / n_cells
    rows = []
    for a in slopes:
        # Field v(x) = 0.5 + a * (x - 0.5): crosses cells with slope a
        verts_np = np.linspace(0.0, 1.0, n_cells + 1)
        rows.append(0.5 + a * (verts_np - 0.5))
    V = torch.tensor(np.array(rows), dtype=dtype, requires_grad=True)
    x = torch.linspace(0.05, 0.65, 25, dtype=dtype).expand(len(rows), -1).clone().requires_grad_(True)
    t = torch.tensor(t_val, dtype=dtype, requires_grad=True)

    y, ld = F.cpa_flow(x, V, t=t, log_derivative=True, gradient=gradient)
    assert torch.isfinite(y).all() and torch.isfinite(ld).all()
    loss = (y.square() + 0.5 * ld).sum()
    gx, gV, gt = torch.autograd.grad(loss, (x, V, t))
    assert torch.isfinite(gx).all() and torch.isfinite(gV).all() and torch.isfinite(gt).all()

    # Compare against autograd float64 ground truth
    V64 = V.detach().double().requires_grad_(True)
    x64 = x.detach().double().requires_grad_(True)
    t64 = t.detach().double().requires_grad_(True)
    y64, ld64 = F.cpa_flow(x64, V64, t=t64, log_derivative=True, gradient="autograd")
    gx64, gV64, gt64 = torch.autograd.grad((y64.square() + 0.5 * ld64).sum(), (x64, V64, t64))

    tol_y = 1e-12 if dtype == torch.float64 else 1e-5
    tol_g = 1e-10 if dtype == torch.float64 else 2e-3
    torch.testing.assert_close(y.detach().double(), y64.detach(), rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(ld.detach().double(), ld64.detach(), rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(gx.double(), gx64, rtol=tol_g, atol=tol_g)
    torch.testing.assert_close(gV.double(), gV64, rtol=tol_g, atol=tol_g)
    torch.testing.assert_close(gt.double(), gt64, rtol=tol_g, atol=tol_g)

    # 2) Explicit threshold-straddling continuity check:
    #    - z = a * t straddling +/- 0.1 (f32) and +/- 0.01 (f64)
    #    - u_cell = (v_right - v_left) / v_left straddling +/- 0.05 (f32) and +/- 0.01 (f64)
    thr_z = 0.1 if dtype == torch.float32 else 0.01
    thr_u = 0.05 if dtype == torch.float32 else 0.01
    delta = 1e-4 if dtype == torch.float32 else 1e-7
    jump_y_tol = 2e-4 if dtype == torch.float32 else 1e-6
    jump_g_tol = 5e-3 if dtype == torch.float32 else 1e-5

    # Straddle u_cell in a whole-crossed interior cell (both ref_left=True and ref_left=False)
    for sign in (-1.0, 1.0):
        outs = []
        for mult in (1.0 - delta, 1.0 + delta):
            u_target = sign * thr_u * mult
            # 4 cells on [0, 1]: cell 1 (crossed whole) has v1 = 0.5, v2 = 0.5 * (1 + u_target)
            # cell 2 has z = a * t straddling thr_z
            v1 = 0.5
            v2 = v1 * (1.0 + u_target)
            v3 = v2 + sign * thr_z * mult * h_cell
            Vb = torch.tensor([[0.5, v1, v2, v3, v3]], dtype=dtype, requires_grad=True)
            xb = torch.tensor([[0.05, 0.18, 0.30, 0.55]], dtype=dtype, requires_grad=True)
            tb = torch.tensor(1.0, dtype=dtype, requires_grad=True)
            yb, ldb = F.cpa_flow(xb, Vb, t=tb, log_derivative=True, gradient=gradient)
            gxb, gVb, gtb = torch.autograd.grad((yb.square() + ldb).sum(), (xb, Vb, tb))
            outs.append((yb.detach(), ldb.detach(), gxb, gVb, gtb))
        for a_val, b_val, tol in (
            (outs[0][0], outs[1][0], jump_y_tol),
            (outs[0][1], outs[1][1], jump_y_tol),
            (outs[0][2], outs[1][2], jump_g_tol),
            (outs[0][3], outs[1][3], jump_g_tol),
            (outs[0][4], outs[1][4], jump_g_tol),
        ):
            assert float((b_val - a_val).abs().max()) < tol


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_zeros_strictly_inside_cell_attracting_and_repelling(gradient, dtype):
    """Attracting (v_L > 0 > v_R) and repelling (v_L < 0 < v_R) zeros strictly inside a cell."""
    _skip_if_no_kernel(gradient)
    # 3 cells on [0, 1]; middle cell [1/3, 2/3] has exact zero at x* = 1/3 + (1/3) * 0.6 / (0.6 + 0.4) = 0.5333...
    x_star = 1.0 / 3.0 + (1.0 / 3.0) * (0.6 / 1.0)
    V_att = torch.tensor([[0.4, 0.6, -0.4, -0.3]], dtype=dtype)
    V_rep = -V_att

    x_left = torch.tensor([[0.1, 0.35, 0.48]], dtype=dtype)
    x_right = torch.tensor([[0.58, 0.72, 0.9]], dtype=dtype)
    x_eq = torch.tensor([[x_star]], dtype=dtype)
    x_all = torch.cat([x_left, x_eq, x_right], dim=1)

    tol = 1e-12 if dtype == torch.float64 else 1e-5
    for name, V_base in (("attracting", V_att), ("repelling", V_rep)):
        slope_mid = float((V_base[0, 2] - V_base[0, 1]) / (1.0 / 3.0))
        V = V_base.clone().requires_grad_(True)
        x = x_all.clone().requires_grad_(True)
        t = torch.tensor(1.5, dtype=dtype, requires_grad=True)
        y, ld = F.cpa_flow(x, V, t=t, log_derivative=True, gradient=gradient)

        # Equilibrium stays fixed and points never cross it
        torch.testing.assert_close(y[0, 3], x_eq[0, 0], rtol=tol, atol=tol)
        torch.testing.assert_close(ld[0, 3], torch.tensor(slope_mid * 1.5, dtype=dtype), rtol=tol, atol=tol)
        assert (y[0, :3] < x_star).all() and (y[0, 4:] > x_star).all()

        # Gradients finite and match autograd
        gx, gV, gt = torch.autograd.grad((y.square() + 0.3 * ld).sum(), (x, V, t))
        assert torch.isfinite(gx).all() and torch.isfinite(gV).all() and torch.isfinite(gt).all()

        if gradient != "autograd":
            Vr = V_base.clone().requires_grad_(True)
            xr = x_all.clone().requires_grad_(True)
            tr = torch.tensor(1.5, dtype=dtype, requires_grad=True)
            yr, ldr = F.cpa_flow(xr, Vr, t=tr, log_derivative=True, gradient="autograd")
            gxr, gVr, gtr = torch.autograd.grad((yr.square() + 0.3 * ldr).sum(), (xr, Vr, tr))
            gtol = 1e-10 if dtype == torch.float64 else 2e-3
            torch.testing.assert_close(gx, gxr, rtol=gtol, atol=gtol, msg=name)
            torch.testing.assert_close(gV, gVr, rtol=gtol, atol=gtol, msg=name)
            torch.testing.assert_close(gt, gtr, rtol=gtol, atol=gtol, msg=name)


@pytest.mark.parametrize("gradient", GRADIENTS)
def test_trajectory_ending_exactly_on_vertex_preserves_gradient(gradient):
    """Regression test: when a trajectory crosses cells and lands *exactly* on a vertex
    (clock == Q_entry => since_entry == 0.0), or completes an exact integer number of turns on
    a circle (t == n_turns * period), all gradients (x, V, t) must be preserved and exact.
    (Using `.clamp(min=0)` at 0.0 in PyTorch zeroes the autograd subgradient.)"""
    _skip_if_no_kernel(gradient)
    # 1) Non-periodic: constant velocity 0.5 on 4 cells of width 0.25, x=0.25, t=1.0 => y=0.75 (vertex 3)
    V = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5]], dtype=torch.float64, requires_grad=True)
    x = torch.tensor([[0.25]], dtype=torch.float64, requires_grad=True)
    t = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    y = F.cpa_flow(x, V, t=t, gradient=gradient)
    gx, gV, gt = torch.autograd.grad(y.sum(), (x, V, t))
    np.testing.assert_allclose(float(y[0, 0].detach()), 0.75, rtol=0, atol=1e-14)
    np.testing.assert_allclose(float(gx[0, 0]), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(gt), 0.5, rtol=1e-12, atol=1e-12)
    # Integral of each hat basis function from x=0.25 to y=0.75 divided by v=0.5:
    # vertex 0: 0; vertex 1: (0.25/2)/0.5 = 0.25; vertex 2: 0.25/0.5 = 0.5; vertex 3: 0.25; vertex 4: 0
    np.testing.assert_allclose(gV[0].detach().numpy(), [0.0, 0.25, 0.5, 0.25, 0.0], rtol=1e-12, atol=1e-12)

    # 2) Periodic: constant velocity 0.5, period = 2.0, t = 2.0 (exact 1 full turn)
    Vp = torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.5]], dtype=torch.float64, requires_grad=True)
    xp = torch.tensor([[0.3]], dtype=torch.float64, requires_grad=True)
    tp = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    yp = F.cpa_flow(xp, Vp, t=tp, periodic=True, gradient=gradient)
    gxp, gVp, gtp = torch.autograd.grad(yp.sum(), (xp, Vp, tp))
    np.testing.assert_allclose(float(yp[0, 0].detach()), 1.3, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(gxp[0, 0]), 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(gtp), 0.5, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(gVp[0, :-1].sum()), 2.0, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("gradient", GRADIENTS)
def test_extreme_velocity_ratio_cell_crossing(gradient):
    """Mutation-hardening test (kills `ref_left` slower-vertex flip in functional.py & point.h).

    When an interior cell has velocities of the same sign with ratio > 1 / eps_f32 (~8e6), e.g.
    v_left = 1e-9 and v_right = 1.0 (or vice versa), measuring the crossing time from the
    *faster* vertex computes u = (v_slow - v_fast) / v_fast == -1.0 in float32, making
    log1p(u) = -inf and wrongly marking the cell uncrossable. Measuring from the slower vertex
    keeps u >= 0 and crosses the cell accurately.
    """
    _skip_if_no_kernel(gradient)
    # 4 cells on [0, 1] (h = 0.25): cell 0 has constant v = +/-1.0 so x exits cell 0 cleanly;
    # cell 1 has (1.0, 1e-9) [ref_left=False] and cell 2 has (1e-9, 1.0) [ref_left=True].
    # Each interior extreme cell takes h * log(1e9) / (1.0 - 1e-9) ~= 5.1808 to cross, so at
    # t = 11.0 (> 0.1 + 5.18 + 5.18 = 10.46) the point MUST cross BOTH cells and enter cell 3!
    for v_row, x_start, t_val, must_pass, moving_right in (
        ([1.0, 1.0, 1e-9, 1.0, 1.0], 0.15, 11.0, 0.75, True),
        ([-1.0, -1.0, -1e-9, -1.0, -1.0], 0.85, 11.0, 0.25, False),
    ):
        V32 = torch.tensor([v_row], dtype=torch.float32)
        x32 = torch.tensor([[x_start]], dtype=torch.float32)
        y32 = F.cpa_flow(x32, V32, t=t_val, gradient=gradient)
        y64 = F.cpa_flow(x32.double(), V32.double(), t=t_val, gradient="autograd")
        if moving_right:
            assert float(y32[0, 0]) > must_pass
        else:
            assert float(y32[0, 0]) < must_pass
        torch.testing.assert_close(y32.double(), y64, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("gradient", GRADIENTS)
def test_non_uniform_vertex_ownership_and_clock_tie_breaking(gradient):
    """Mutation-hardening test (kills `right=True -> right=False` in `_Cells.of` and
    `<= -> <` in `point.h:count_not_above`).

    1. Every cell [verts[k], verts[k+1]) owns its left vertex on non-uniform grids, matching
       uniform grids: a point placed at verts[1] with v > 0 and short t stays in cell 1, so
       log_derivative(x) = a_1 * t is locally constant on [verts[1], verts[1]+eps) and
       d(log_derivative)/dx == 0 (not (a_1 - a_0)/v).
    2. When a trajectory moving left hits a vertex adjacent to an uncrossable cell (a plateau
       Q[k] == Q[k-1] in the clock), `count_not_above` with `<=` keeps `m` in the crossed cell
       rather than spilling into the uncrossable cell with the wrong slope `a0`.
    """
    _skip_if_no_kernel(gradient)
    # Part 1: exact interior vertex on non-uniform grid, v > 0, stays in right-hand cell
    verts = torch.tensor([0.0, 0.3, 0.7, 1.0], dtype=torch.float64)
    V = torch.tensor([[0.2, 0.5, 1.5, 0.4]], dtype=torch.float64)
    x = torch.tensor([[0.3]], dtype=torch.float64, requires_grad=True)
    y, ld = F.cpa_flow(x, V, t=0.05, vertices=verts, log_derivative=True, gradient=gradient)
    (gx_ld,) = torch.autograd.grad(ld.sum(), x)
    np.testing.assert_allclose(float(gx_ld[0, 0]), 0.0, rtol=0, atol=1e-12)

    # Part 2: exact dyadic coordinates (no float64 representation error):
    # 4 uniform cells on [0, 1] => h = 0.25. Cell 1 has V[1]=0.5, V[2]=-0.5 (uncrossable => Q[1]=Q[2]=0).
    # Cell 2 has V[2]=-0.5, V[3]=-0.5 (T[2] = 0.25 / 0.5 = 0.5 => Q[3] = 0.5).
    # Point at x = 0.875 (cell 3): tau to vertex 3 (0.75) is 0.125 / 0.5 = 0.25.
    # Total time t = 0.25 + 0.5 = 0.75 => arrives at vertex 2 (0.5) with clock == Q[2] == Q[1] == 0.0 exactly.
    V2 = torch.tensor([[0.5, 0.5, -0.5, -0.5, -0.5]], dtype=torch.float64)
    x2 = torch.tensor([[0.875]], dtype=torch.float64)
    t2 = torch.tensor(0.75, dtype=torch.float64, requires_grad=True)
    y2, ld2 = F.cpa_flow(x2, V2, t=t2, log_derivative=True, gradient=gradient)
    (gt_ld2,) = torch.autograd.grad(ld2.sum(), t2)
    np.testing.assert_allclose(float(y2[0, 0].detach()), 0.5, rtol=0, atol=1e-13)
    # Slope in cell 2 is 0.0 (whereas slope in uncrossable cell 1 is (-0.5 - 0.5)/0.25 = -4.0!)
    np.testing.assert_allclose(float(gt_ld2), 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("gradient", GRADIENTS)
def test_zero_at_interior_vertex_without_slope_change_is_c1(gradient):
    """By Lean `CPAData.differentiableAt_warp_shiftVelocity_iff`, at an interior vertex x_j with
    v(x_j) = 0 and EQUAL adjacent slopes a_- = a_+ = a, the map IS differentiable with
    d phi^t(x_j) / d V_j = E(a, t) and d phi^t(x_j) / dx = exp(a * t)."""
    _skip_if_no_kernel(gradient)
    for slope in (1.0, -1.5):
        # Vertices [0, 1, 2, 3, 4], v(2) = 0, slope on [1, 2] and [2, 3] both equal to `slope`
        V0 = torch.tensor([[0.0, -slope, 0.0, slope, 0.0]], dtype=torch.float64)
        for t_val in (1.0, -0.7):
            V = V0.clone().requires_grad_(True)
            x = torch.tensor([[2.0]], dtype=torch.float64, requires_grad=True)
            y = F.cpa_flow(x, V, t=t_val, xmin=0.0, xmax=4.0, gradient=gradient)
            gx, gV = torch.autograd.grad(y.sum(), (x, V))

            expected_dV2 = _E(slope, t_val)
            expected_dx = math.exp(slope * t_val)
            np.testing.assert_allclose(float(gV[0, 2]), expected_dV2, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(float(gx[0, 0]), expected_dx, rtol=1e-12, atol=1e-12)

            # Central finite difference agrees on BOTH sides
            h = 1e-6
            Vp, Vm = V0.clone(), V0.clone()
            Vp[0, 2] += h
            Vm[0, 2] -= h
            fd = float(F.cpa_flow(x.detach(), Vp, t=t_val, xmin=0.0, xmax=4.0) - F.cpa_flow(x.detach(), Vm, t=t_val, xmin=0.0, xmax=4.0)) / (2.0 * h)
            np.testing.assert_allclose(float(gV[0, 2]), fd, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("gradient", GRADIENTS)
def test_zero_at_interior_vertex_with_slope_change_returns_one_sided_derivative(gradient):
    """Point lying *exactly* on an interior vertex where v = 0 and slope changes (a_- != a_+).

    IMPORTANT MATHEMATICAL NOTE (proved in `cpa-lean/CpaFlow/Nodal.lean`,
    `CPAData.differentiableAt_warp_shiftVelocity_iff`, and Aflalo & Freifeld 2026):
    At an interior vertex x_j with V_j = 0 and a_- != a_+, phi^t(x_j) is NOT differentiable
    with respect to V_j (nor in x): only two distinct one-sided derivatives exist:
        d_+ / dV_j = E(a_+, t)   (moving into the right cell)
        d_- / dV_j = E(a_-, t)   (moving into the left cell)
    with E(a, t) = (exp(a t) - 1) / a, and spatial one-sided derivatives exp(a_- t), exp(a_+ t).
    Therefore, returning EITHER E(a_-, t) or E(a_+, t) (depending on which adjacent cell holds
    the vertex under floating-point rounding, analogous to ReLU at 0) is mathematically exact
    and is NOT an error.
    """
    _skip_if_no_kernel(gradient)
    # 1) `tentData` from `cpa-lean/CpaFlow/Nodal.lean`: verts [0,1,2,3,4], V = [0,1,0,1,0], x=2
    cases = [
        # (xmin, xmax, V, vertex_idx, x_val, t_val, a_left, a_right)
        (0.0, 4.0, [0.0, 1.0, 0.0, 1.0, 0.0], 2, 2.0, 1.0, -1.0, 1.0),
        (0.0, 4.0, [0.0, 1.0, 0.0, 1.0, 0.0], 2, 2.0, -0.6, -1.0, 1.0),
        (0.0, 4.0, [0.0, 2.5, 0.0, 0.7, 0.0], 2, 2.0, 0.8, -2.5, 0.7),
        (0.0, 4.0, [0.0, -1.2, 0.0, -0.3, 0.0], 2, 2.0, 1.1, 1.2, -0.3),
    ]
    for xmin, xmax, v_list, j, x_val, t_val, a_left, a_right in cases:
        V = torch.tensor([v_list], dtype=torch.float64, requires_grad=True)
        x = torch.tensor([[x_val]], dtype=torch.float64, requires_grad=True)
        y = F.cpa_flow(x, V, t=t_val, xmin=xmin, xmax=xmax, gradient=gradient)
        assert float(y[0, 0].detach()) == x_val  # exact fixed point
        gx, gV = torch.autograd.grad(y.sum(), (x, V))

        dV_got = float(gV[0, j])
        dx_got = float(gx[0, 0])
        left_dV, right_dV = _E(a_left, t_val), _E(a_right, t_val)
        left_dx, right_dx = math.exp(a_left * t_val), math.exp(a_right * t_val)

        matches_left = abs(dV_got - left_dV) < 1e-11 and abs(dx_got - left_dx) < 1e-11
        matches_right = abs(dV_got - right_dV) < 1e-11 and abs(dx_got - right_dx) < 1e-11
        assert matches_left or matches_right, (
            f"Expected one-sided derivative ({left_dV}, {left_dx}) or ({right_dV}, {right_dx}), "
            f"got ({dV_got}, {dx_got})"
        )

        # Verify one-sided finite differences match Lean's exact E(a_-, t) and E(a_+, t) for t > 0
        if t_val > 0:
            eps = 1e-7
            Vp, Vm = V.detach().clone(), V.detach().clone()
            Vp[0, j] += eps
            Vm[0, j] -= eps
            fd_right = float(F.cpa_flow(x.detach(), Vp, t=t_val, xmin=xmin, xmax=xmax) - x_val) / eps
            fd_left = float(F.cpa_flow(x.detach(), Vm, t=t_val, xmin=xmin, xmax=xmax) - x_val) / (-eps)
            np.testing.assert_allclose(fd_right, right_dV, rtol=1e-5, atol=1e-6)
            np.testing.assert_allclose(fd_left, left_dV, rtol=1e-5, atol=1e-6)

    # 2) Exercise BOTH rounding outcomes (vertex held by left cell vs right cell on uniform grid)
    seen_sides = set()
    for nc in range(3, 50):
        cells = F._Cells(torch.zeros(1, nc + 1, dtype=torch.float64), 0.0, 1.0, None)
        for j in range(1, nc):
            xj = cells.verts[j : j + 1]
            side = "right" if int(cells.of(xj)) == j else "left"
            if side in seen_sides:
                continue
            seen_sides.add(side)
            V = torch.zeros(1, nc + 1, dtype=torch.float64)
            V[0, j - 1] = 1.0 / nc  # slope -1 on left cell
            V[0, j + 1] = 1.0 / nc  # slope +1 on right cell
            V.requires_grad_(True)
            y = F.cpa_flow(xj, V, t=1.0, gradient=gradient)
            (gV,) = torch.autograd.grad(y.sum(), V)
            expected = _E(1.0, 1.0) if side == "right" else _E(-1.0, 1.0)
            np.testing.assert_allclose(float(gV[0, j]), expected, rtol=1e-11, atol=1e-12)
        if len(seen_sides) == 2:
            break
    assert seen_sides == {"left", "right"}


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_tiny_cells_next_to_wide_cells(gradient, dtype):
    """Extreme cell-width ratios: h ~ 1e-6 next to h ~ 0.5 (ratio 5e5)."""
    _skip_if_no_kernel(gradient)
    verts = torch.tensor([0.0, 0.499998, 0.499999, 0.5, 0.500001, 1.0], dtype=dtype)
    # Keep slopes reasonable across the tiny cells so velocity doesn't explode beyond float limits
    V_base = torch.tensor(
        [
            [0.0, 0.4, 0.4 + 2e-6, 0.4 + 1e-6, 0.4 + 3e-6, 0.0],
            [0.3, 0.5, 0.5 - 1e-6, 0.5 + 2e-6, 0.5, 0.2],
        ],
        dtype=dtype,
    )
    x_base = torch.tensor(
        [0.05, 0.3, 0.4999985, 0.4999995, 0.5000005, 0.55, 0.85],
        dtype=dtype,
    ).expand(2, -1).contiguous()

    V = V_base.clone().requires_grad_(True)
    x = x_base.clone().requires_grad_(True)
    t = torch.tensor(0.8, dtype=dtype, requires_grad=True)
    y, ld = F.cpa_flow(x, V, t=t, vertices=verts, log_derivative=True, gradient=gradient)
    assert torch.isfinite(y).all() and torch.isfinite(ld).all()
    assert (y[:, 1:] > y[:, :-1]).all()

    # Exact inverse across the tiny cells
    x_back = F.cpa_flow(y.detach(), V_base, t=-0.8, vertices=verts, gradient=gradient)
    tol_inv = 1e-11 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(x_back, x_base, rtol=tol_inv, atol=tol_inv)

    # Backward finiteness and agreement with autograd
    gx, gV, gt = torch.autograd.grad((y.square() + 0.2 * ld).sum(), (x, V, t))
    assert torch.isfinite(gx).all() and torch.isfinite(gV).all() and torch.isfinite(gt).all()

    if gradient != "autograd":
        Vr = V_base.clone().requires_grad_(True)
        xr = x_base.clone().requires_grad_(True)
        tr = torch.tensor(0.8, dtype=dtype, requires_grad=True)
        yr, ldr = F.cpa_flow(xr, Vr, t=tr, vertices=verts, log_derivative=True, gradient="autograd")
        gxr, gVr, gtr = torch.autograd.grad((yr.square() + 0.2 * ldr).sum(), (xr, Vr, tr))
        tol_y = 1e-12 if dtype == torch.float64 else 2e-5
        tol_g = 1e-9 if dtype == torch.float64 else 5e-3
        torch.testing.assert_close(y.detach(), yr.detach(), rtol=tol_y, atol=tol_y)
        torch.testing.assert_close(ld.detach(), ldr.detach(), rtol=tol_y, atol=tol_y)
        torch.testing.assert_close(gx, gxr, rtol=tol_g, atol=tol_g)
        torch.testing.assert_close(gV, gVr, rtol=tol_g, atol=tol_g)
        torch.testing.assert_close(gt, gtr, rtol=tol_g, atol=tol_g)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_long_integration_times(gradient, dtype):
    """Long integration times t in [10, 100] across fixed ends, free ends, and periodic."""
    _skip_if_no_kernel(gradient)
    rng = np.random.default_rng(77)
    # Fixed ends: moderate field so contraction stays well-resolved at t = 10..100
    V_fixed = torch.tensor([[0.0, 0.08, -0.05, 0.06, -0.04, 0.0]], dtype=dtype)
    # Periodic: strictly positive velocity makes many complete turns in t = 100
    V_per = torch.tensor([[0.35, 0.55, 0.40, 0.60, 0.45, 0.35]], dtype=dtype)
    x = torch.linspace(0.05, 0.95, 31, dtype=dtype)[None]

    for t_val in (10.0, 35.0, 100.0):
        # Fixed ends
        V = V_fixed.clone().requires_grad_(True)
        y, ld = F.cpa_flow(x, V, t=t_val, log_derivative=True, gradient=gradient)
        assert torch.isfinite(y).all() and torch.isfinite(ld).all()
        assert (y >= 0.0).all() and (y <= 1.0).all()
        (gV,) = torch.autograd.grad((y.square() + 0.1 * ld).sum(), V)
        assert torch.isfinite(gV).all()

        # Periodic (many whole turns)
        Vp = V_per.clone().requires_grad_(True)
        yp, ldp = F.cpa_flow(x, Vp, t=t_val, periodic=True, log_derivative=True, gradient=gradient)
        assert torch.isfinite(yp).all() and torch.isfinite(ldp).all()
        assert (yp - x).min() > 3.0  # definitely completed multiple turns
        (gVp,) = torch.autograd.grad((yp.square() + 0.1 * ldp).sum(), Vp)
        assert torch.isfinite(gVp).all()

        if gradient != "autograd":
            Vr = V_per.clone().requires_grad_(True)
            yr, ldr = F.cpa_flow(x, Vr, t=t_val, periodic=True, log_derivative=True, gradient="autograd")
            (gVr,) = torch.autograd.grad((yr.square() + 0.1 * ldr).sum(), Vr)
            tol_y = 1e-10 if dtype == torch.float64 else 1e-3
            tol_g = 1e-8 if dtype == torch.float64 else 2e-2
            torch.testing.assert_close(yp.detach(), yr.detach(), rtol=tol_y, atol=tol_y)
            torch.testing.assert_close(ldp.detach(), ldr.detach(), rtol=tol_y, atol=tol_y)
            torch.testing.assert_close(gVp, gVr, rtol=tol_g, atol=tol_g)

    # Group law at long time: phi^50(phi^50(x)) == phi^100(x)
    y50 = F.cpa_flow(x, V_per, t=50.0, periodic=True, gradient=gradient)
    y50_50 = F.cpa_flow(y50, V_per, t=50.0, periodic=True, gradient=gradient)
    y100 = F.cpa_flow(x, V_per, t=100.0, periodic=True, gradient=gradient)
    tol_gl = 1e-10 if dtype == torch.float64 else 2e-3
    torch.testing.assert_close(y50_50, y100, rtol=tol_gl, atol=tol_gl)


@pytest.mark.parametrize("dtype", DTYPES, ids=["f32", "f64"])
@pytest.mark.parametrize("gradient", GRADIENTS)
def test_huge_expansions_beyond_exponent_limits(gradient, dtype):
    """a * t > 80 in float32 and a * t > 700 in float64 must produce NO NaN or Inf
    in outputs or gradients across autograd, closed_form, and kernel."""
    _skip_if_no_kernel(gradient)
    # 4 cells on [0, 1] => h = 0.25, slope = 4 * peak
    # f32: peak = 30 -> a*t = 120 (> 80), peak = 100 -> a*t = 400
    # f64: peak = 200 -> a*t = 800 (> 700), peak = 500 -> a*t = 2000
    peaks = (30.0, 100.0) if dtype == torch.float32 else (200.0, 500.0)
    for peak in peaks:
        # Both expanding ends AND an expanding interior zero (repelling equilibrium)
        V_base = torch.tensor(
            [
                [0.0, peak, 0.5, -peak, 0.0],
                [0.0, -peak, peak, -peak, 0.0],
            ],
            dtype=dtype,
        )
        # Include exact ends, exact interior repelling zero (x=0.375), and points near them
        x_base = torch.cat(
            [
                torch.linspace(0.0, 1.0, 201, dtype=dtype),
                torch.tensor([1e-7, 0.375, 0.375 + 1e-7, 1.0 - 1e-7], dtype=dtype),
            ]
        ).sort().values
        for t_val in (1.0, -1.0):
            for log_deriv in (False, True):
                V = V_base.clone().requires_grad_(True)
                x = x_base.clone().requires_grad_(True)
                t = torch.tensor(t_val, dtype=dtype, requires_grad=True)
                out = F.cpa_flow(x, V, t=t, log_derivative=log_deriv, gradient=gradient)
                if log_deriv:
                    y, ld = out
                    assert torch.isfinite(y).all() and torch.isfinite(ld).all()
                    loss = y.sum() + 0.01 * ld.sum()
                else:
                    y = out
                    assert torch.isfinite(y).all()
                    loss = y.sum()
                assert (y[:, 0] == 0.0).all() and (y[:, -1] == 1.0).all()
                assert (y >= 0.0).all() and (y <= 1.0).all()
                gx, gV, gt = torch.autograd.grad(loss, (x, V, t))
                assert torch.isfinite(gx).all(), f"non-finite gx for {gradient}/{dtype}/peak={peak}"
                assert torch.isfinite(gV).all(), f"non-finite gV for {gradient}/{dtype}/peak={peak}"
                assert torch.isfinite(gt).all(), f"non-finite gt for {gradient}/{dtype}/peak={peak}"


@pytest.mark.parametrize("gradient", ["closed_form", "kernel"])
def test_adversarial_deterministic_fuzz(gradient):
    """Deterministic multi-regime adversarial fuzzing comparing closed_form and kernel
    against autograd across 24 varied tricky fields."""
    _skip_if_no_kernel(gradient)
    rng = np.random.default_rng(20261215)

    for trial in range(24):
        dtype = torch.float64 if trial % 2 == 0 else torch.float32
        periodic = (trial % 5 == 0)
        nc = int(rng.choice([1, 2, 3, 6, 11]))
        n_batch = int(rng.choice([1, 3]))
        n_points = int(rng.choice([17, 53]))

        # Adversarial field generation
        regime = trial % 6
        if regime == 0:
            V_np = rng.normal(scale=0.01, size=(n_batch, nc + 1))  # near-zero slopes
        elif regime == 1:
            V_np = rng.normal(scale=1.5 if dtype == torch.float32 else 3.0, size=(n_batch, nc + 1))  # strong field
            V_np[:, 0] = V_np[:, -1] = 0.0
        elif regime == 2:
            V_np = np.full((n_batch, nc + 1), 0.4)
            if nc >= 2:
                V_np[:, nc // 2] = 0.4 + 1e-7  # nearly flat with tiny perturbation
        elif regime == 3:
            V_np = rng.normal(scale=1.0, size=(n_batch, nc + 1))
            V_np[:, ::2] = 0.0  # zeros on alternating vertices
        elif regime == 4:
            V_np = np.abs(rng.normal(scale=0.8, size=(n_batch, nc + 1))) + 0.1  # unidirectional
            if trial % 4 == 1:
                V_np = -V_np
        else:
            V_np = rng.normal(scale=0.6, size=(n_batch, nc + 1))
        if periodic:
            V_np[:, -1] = V_np[:, 0]

        # Non-uniform vertices: keep max |a * t| below the exponent clamp so autograd & closed_form share regime
        if trial % 3 == 0:
            verts = None
        else:
            w = np.exp(rng.uniform(-2.5 if dtype == torch.float32 else -4.0, 0.0, size=(1 if trial % 3 == 1 else n_batch, nc)))
            v = np.concatenate([np.zeros((w.shape[0], 1)), np.cumsum(w, axis=1) / np.sum(w, axis=1, keepdims=True)], axis=1)
            v[:, -1] = 1.0
            verts = torch.tensor(v[0] if v.shape[0] == 1 else v, dtype=dtype)

        x_np = np.sort(rng.uniform(-0.1 if not periodic else 0.01, 1.1 if not periodic else 0.99, size=(n_batch, n_points)), axis=1)
        t_np = rng.uniform(-2.5, 2.5, size=(n_batch,))
        wy_np = rng.normal(size=(n_batch, n_points))
        wl_np = rng.normal(size=(n_batch, n_points))

        V_ref = torch.tensor(V_np, dtype=dtype, requires_grad=True)
        x_ref = torch.tensor(x_np, dtype=dtype, requires_grad=True)
        t_ref = torch.tensor(t_np, dtype=dtype, requires_grad=True)
        wy = torch.tensor(wy_np, dtype=dtype)
        wl = torch.tensor(wl_np, dtype=dtype)

        y_ref, l_ref = F.cpa_flow(x_ref, V_ref, t=t_ref, log_derivative=True, vertices=verts, periodic=periodic, gradient="autograd")
        gx_r, gV_r, gt_r = torch.autograd.grad((y_ref * wy + l_ref * wl).sum(), (x_ref, V_ref, t_ref))

        V_got = torch.tensor(V_np, dtype=dtype, requires_grad=True)
        x_got = torch.tensor(x_np, dtype=dtype, requires_grad=True)
        t_got = torch.tensor(t_np, dtype=dtype, requires_grad=True)
        y_got, l_got = F.cpa_flow(x_got, V_got, t=t_got, log_derivative=True, vertices=verts, periodic=periodic, gradient=gradient)
        gx_g, gV_g, gt_g = torch.autograd.grad((y_got * wy + l_got * wl).sum(), (x_got, V_got, t_got))

        assert torch.isfinite(y_got).all() and torch.isfinite(l_got).all()
        assert torch.isfinite(gx_g).all() and torch.isfinite(gV_g).all() and torch.isfinite(gt_g).all()

        tol_y = 1e-11 if dtype == torch.float64 else 3e-5
        tol_g = 1e-9 if dtype == torch.float64 else 3e-3
        torch.testing.assert_close(y_got.detach(), y_ref.detach(), rtol=tol_y, atol=tol_y)
        torch.testing.assert_close(l_got.detach(), l_ref.detach(), rtol=tol_y, atol=tol_y)

        # Row-normalized gradient comparison (cumulative sums round at scale of row max)
        def rel_diff(a, b, whole_rows=False):
            scale = a.abs().amax(dim=-1, keepdim=True) if whole_rows else a.abs()
            return float(((a - b).abs() / (1.0 + scale)).max())

        assert rel_diff(gV_r, gV_g, whole_rows=True) < tol_g, f"trial {trial} gV mismatch"
        assert rel_diff(gx_r, gx_g, whole_rows=False) < tol_g, f"trial {trial} gx mismatch"
        assert rel_diff(gt_r, gt_g, whole_rows=False) < tol_g, f"trial {trial} gt mismatch"


# ==============================================================================
# 3. CPU / MPS / CUDA COHERENCE TESTS WITH FMA-CONTRACTION TOLERANCE
# ==============================================================================
#
# Mathematical derivation of the cross-device float32 tolerance:
#
# Let eps = 2^-23 ~= 1.192e-7 be float32 machine epsilon (unit roundoff u = eps / 2).
# When the exact same tensor operations run on CPU vs Apple MPS (Metal) or NVIDIA CUDA (PTX),
# three hardware/compiler mechanisms create bounded, deterministic rounding differences:
#   1. FMA contraction: Metal/CUDA fuse `a * b + c` into `fma(a, b, c)` (single rounding of
#      0.5 ulp) whereas CPU without contraction rounds twice (mul then add, up to 1 ulp each),
#      yielding up to 1 ulp (~u) difference per affine or Horner step.
#   2. Transcendental ULP spread: `exp`, `expm1`, `log`, `log1p`, `sqrt` in Metal/CUDA vs
#      CPU SLEEF/libm differ by up to ~4 ulps per call.
#   3. Parallel backward reduction: `sum` / `scatter_add_` over N points is non-associative,
#      introducing O(sqrt(N) * u) relative error (worst-case N * u) in parameter gradients.
#
# Error amplification through each warp family:
#   - 1D flow with max Lipschitz slope K = max_c |a_c| over time |t|:
#       By `Flow.lean`, phi^t is bi-Lipschitz with constant exp(K |t|). A local rounding
#       perturbation delta_0 <= C_op * eps (with C_op = 16 covering Horner/expm1/log1p + FMA)
#       amplifies in position by at most exp(K |t|):
#           tol_y(K, t) = C_op * eps * exp(K * |t|) * (1 + |t|)
#       Log-derivative accumulates slope * time across cells (C_ld = 32):
#           tol_ld(K, t) = C_ld * eps * (1 + K * |t|) * exp(K * |t|)
#       Backward adjoint multiplies by the Jacobian (another factor exp(K |t|)) and sums
#       across N points in parallel:
#           tol_grad(K, t, N) = 64 * eps * sqrt(N) * exp(2 * K * |t|)
#   - BoxWarp (2D / 3D, n_steps Strang steps => 2 * d * n_steps 1D sub-steps):
#       Compounds the 1D amplification across sub-steps (same formula with total Lipschitz
#       exponent K_total = sum of sub-step |a| * dt).
#   - TriangleWarp (2D exact triangle-to-triangle flow):
#       Each crossing solves a 1D Halley root to ~4 ulps and applies a 2x2 matrix exponential;
#       forward error scales with C_tri * eps * exp(K * |t|) (C_tri = 64), and backward
#       implicit-function differentiation of crossing times scales with sqrt(N) * exp(2 K |t|).
#   - PiecewiseLinearWarp & RationalQuadraticWarp:
#       No ODE amplification; error is bounded by C_spline * eps * (1 + S_max) where S_max is
#       the largest segment/knot slope (C_spline = 64), and backward reduction by sqrt(N) * eps.
#   - SimplexWarp (fixed-step approximation, discontinuous across simplex faces):
#       Points strictly inside simplices obey the FMA bound C_simp * n_steps * eps * exp(K|t|).
#       However, a point within O(eps) of a simplex face can be routed to the adjacent simplex
#       on one device, producing a jump of O((t / n_steps)^2). We therefore assert BOTH:
#         (a) >= 99% of points agree within the tight FMA bound, AND
#         (b) every point agrees within O(K * (t / n_steps)^2).

_F32_EPS = torch.finfo(torch.float32).eps


def _fma_flow_tolerances(max_slope, t, n_points, c_op=16.0, c_ld=32.0, c_grad=64.0):
    amp = math.exp(min(max_slope * abs(t), 10.0))
    tol_y = c_op * _F32_EPS * amp * (1.0 + abs(t))
    tol_ld = c_ld * _F32_EPS * (1.0 + max_slope * abs(t)) * amp
    tol_g = c_grad * _F32_EPS * math.sqrt(max(n_points, 1)) * amp * amp
    return tol_y, tol_ld, tol_g


@pytest.mark.parametrize("gradient", ["autograd", "closed_form"])
def test_gpu_coherence_cpa_warp(gpu, gradient):
    """CPU vs MPS/CUDA coherence for CPAWarp (autograd and closed_form) with FMA tolerance."""
    warp = CPAWarp(8, gradient=gradient)
    theta = random_params(warp, n_batch=4, seed=201, dtype=torch.float32)
    x = warp.grid(512, dtype=torch.float32)
    # Measure actual max cell slope K = max |a_c| to compute exact bi-Lipschitz FMA bound
    V = warp.vertex_velocities(theta)
    max_slope = float(((V[:, 1:] - V[:, :-1]) * warp.n_cells).abs().max())
    tol_y, tol_ld, tol_g = _fma_flow_tolerances(max_slope, t=1.0, n_points=x.numel() * theta.shape[0])

    results = []
    for device in ("cpu", gpu):
        th = theta.detach().to(device).requires_grad_(True)
        y, ld = warp.forward_with_log_derivative(x.to(device), th)
        assert y.device.type == ld.device.type == device
        (g,) = torch.autograd.grad((y.square() + ld).sum(), th)
        results.append((y.detach().cpu(), ld.detach().cpu(), g.cpu()))

    (y_c, ld_c, g_c), (y_g, ld_g, g_g) = results
    torch.testing.assert_close(y_g, y_c, rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(ld_g, ld_c, rtol=tol_ld, atol=tol_ld)
    torch.testing.assert_close(g_g, g_c, rtol=tol_g, atol=tol_g)


@pytest.mark.parametrize("n_cells", [(6, 5), (4, 4, 4)], ids=["2d", "3d"])
def test_gpu_coherence_box_warp(gpu, n_cells):
    """CPU vs MPS/CUDA coherence for BoxWarp (2D and 3D) with FMA tolerance."""
    warp = BoxWarp(n_cells, n_steps=2)
    d = len(n_cells)
    gen = torch.Generator().manual_seed(202 + d)
    theta = 0.4 * torch.randn(2, warp.n_params, dtype=torch.float32, generator=gen)
    points = torch.rand(2, 512, d, dtype=torch.float32, generator=gen)
    # Effective max slope across grid cells; conservative K bound from field differences
    comps = warp.fields(theta)
    max_slope = max(
        float((torch.diff(c, dim=k + 1) * n_cells[k]).abs().max())
        for k, c in enumerate(comps)
    )
    tol_y, tol_ld, tol_g = _fma_flow_tolerances(
        max_slope, t=1.0, n_points=points.shape[0] * points.shape[1], c_op=32.0 * d, c_ld=64.0 * d, c_grad=128.0 * d
    )

    results = []
    for device in ("cpu", gpu):
        th = theta.detach().to(device).requires_grad_(True)
        y, ld = warp.forward_with_log_determinant(points.to(device), th)
        assert y.device.type == ld.device.type == device
        (g,) = torch.autograd.grad((y.square().sum() + ld.sum()), th)
        results.append((y.detach().cpu(), ld.detach().cpu(), g.cpu()))

    (y_c, ld_c, g_c), (y_g, ld_g, g_g) = results
    torch.testing.assert_close(y_g, y_c, rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(ld_g, ld_c, rtol=tol_ld, atol=tol_ld)
    torch.testing.assert_close(g_g, g_c, rtol=tol_g, atol=tol_g)


def test_gpu_coherence_triangle_warp(gpu):
    """CPU vs MPS/CUDA coherence for TriangleWarp with FMA + Halley-root tolerance."""
    warp = TriangleWarp((5, 5))
    gen = torch.Generator().manual_seed(203)
    theta = 0.25 * torch.randn(2, warp.n_params, dtype=torch.float32, generator=gen)
    points = torch.rand(2, 512, 2, dtype=torch.float32, generator=gen)
    max_v = float(warp.velocities(theta).abs().max())
    # Conservative triangle Lipschitz constant K <= 2 * n_cells * max_v
    max_slope = 2.0 * 5.0 * max_v
    tol_y, tol_ld, tol_g = _fma_flow_tolerances(
        max_slope, t=1.0, n_points=points.shape[0] * points.shape[1], c_op=64.0, c_ld=128.0, c_grad=256.0
    )

    results = []
    for device in ("cpu", gpu):
        th = theta.detach().to(device).requires_grad_(True)
        y, ld = warp.forward_with_log_determinant(points.to(device), th)
        assert y.device.type == ld.device.type == device
        (g,) = torch.autograd.grad((y.square().sum() + ld.sum()), th)
        results.append((y.detach().cpu(), ld.detach().cpu(), g.cpu()))

    (y_c, ld_c, g_c), (y_g, ld_g, g_g) = results
    torch.testing.assert_close(y_g, y_c, rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(ld_g, ld_c, rtol=tol_ld, atol=tol_ld)
    torch.testing.assert_close(g_g, g_c, rtol=tol_g, atol=tol_g)


@pytest.mark.parametrize("step", ["exp", "midpoint"])
@pytest.mark.parametrize("n_cells", [(5, 5), (3, 3, 3)], ids=["2d", "3d"])
def test_gpu_coherence_simplex_warp(gpu, n_cells, step):
    """CPU vs MPS/CUDA coherence for SimplexWarp (2D/3D, exp/midpoint).

    Because SimplexWarp is discontinuous across simplex faces, a point within O(eps) of a face
    can take the adjacent simplex on the other device, shifting its endpoint by O(dt^2).
    We verify both the tight FMA bound on >= 99% of points and the O(dt^2) worst-case bound.
    """
    n_steps = 25
    warp = SimplexWarp(n_cells, n_steps=n_steps, step=step)
    d = len(n_cells)
    gen = torch.Generator().manual_seed(204 + d + (10 if step == "midpoint" else 0))
    theta = 0.1 * torch.randn(2, warp.n_params, dtype=torch.float32, generator=gen)
    points = torch.rand(2, 512, d, dtype=torch.float32, generator=gen)

    dt = 1.0 / n_steps
    max_v = float(warp.velocities(theta).abs().max())
    max_slope = 2.0 * max(n_cells) * max_v
    tol_fma = 64.0 * n_steps * _F32_EPS * math.exp(min(max_slope, 6.0))
    tol_face_jump = max(5.0 * max_slope * dt * dt, 5e-3)

    results = []
    for device in ("cpu", gpu):
        th = theta.detach().to(device).requires_grad_(True)
        y = warp(points.to(device), th)
        assert y.device.type == device
        (g,) = torch.autograd.grad(y.square().sum(), th)
        results.append((y.detach().cpu(), g.cpu()))

    (y_c, g_c), (y_g, g_g) = results
    point_err = (y_g - y_c).abs().amax(dim=-1)
    assert float((point_err <= tol_fma).float().mean()) >= 0.99
    assert float(point_err.max()) < tol_face_jump
    # Parameter gradient norm coherence (face-flipping points contribute O(dt^2 / N))
    assert float((g_g - g_c).norm()) < max(0.05 * float(g_c.norm()), 1e-2)


@pytest.mark.parametrize("kind", ["rational_quadratic", "piecewise_linear"])
def test_gpu_coherence_spline_and_piecewise_linear(gpu, kind):
    """CPU vs MPS/CUDA coherence for RationalQuadraticWarp and PiecewiseLinearWarp."""
    warp = RationalQuadraticWarp(6) if kind == "rational_quadratic" else PiecewiseLinearWarp(8)
    theta = random_params(warp, n_batch=4, seed=205, dtype=torch.float32)
    x = warp.grid(512, dtype=torch.float32)
    # Compute actual max derivative on CPU to derive explicit FMA error bound
    with torch.no_grad():
        _, ld_probe = warp.forward_with_log_derivative(x, theta)
        s_max = float(ld_probe.exp().max())
    tol_y = 64.0 * _F32_EPS * (1.0 + s_max)
    tol_ld = 128.0 * _F32_EPS * (1.0 + s_max)
    tol_g = 128.0 * _F32_EPS * math.sqrt(x.numel() * theta.shape[0]) * (1.0 + s_max)

    results = []
    for device in ("cpu", gpu):
        th = theta.detach().to(device).requires_grad_(True)
        y, ld = warp.forward_with_log_derivative(x.to(device), th)
        assert y.device.type == ld.device.type == device
        (g,) = torch.autograd.grad((y.square() + ld).sum(), th)
        results.append((y.detach().cpu(), ld.detach().cpu(), g.cpu()))

    (y_c, ld_c, g_c), (y_g, ld_g, g_g) = results
    torch.testing.assert_close(y_g, y_c, rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(ld_g, ld_c, rtol=tol_ld, atol=tol_ld)
    torch.testing.assert_close(g_g, g_c, rtol=tol_g, atol=tol_g)


def test_cuda_kernel_coherence():
    """CPU vs CUDA coherence for compiled kernels (CPAWarp and SimplexWarp) when CUDA is available."""
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    warp_cpa = CPAWarp(8, gradient="kernel")
    theta = random_params(warp_cpa, n_batch=4, seed=206, dtype=torch.float32)
    x = warp_cpa.grid(1024, dtype=torch.float32)
    V = warp_cpa.vertex_velocities(theta)
    max_slope = float(((V[:, 1:] - V[:, :-1]) * warp_cpa.n_cells).abs().max())
    tol_y, tol_ld, tol_g = _fma_flow_tolerances(max_slope, t=1.0, n_points=x.numel() * theta.shape[0])

    cpa_res = []
    for device in ("cpu", "cuda"):
        th = theta.detach().to(device).requires_grad_(True)
        y, ld = warp_cpa.forward_with_log_derivative(x.to(device), th)
        (g,) = torch.autograd.grad((y.square() + ld).sum(), th)
        cpa_res.append((y.detach().cpu(), ld.detach().cpu(), g.cpu()))
    (y_c, ld_c, g_c), (y_g, ld_g, g_g) = cpa_res
    torch.testing.assert_close(y_g, y_c, rtol=tol_y, atol=tol_y)
    torch.testing.assert_close(ld_g, ld_c, rtol=tol_ld, atol=tol_ld)
    torch.testing.assert_close(g_g, g_c, rtol=tol_g, atol=tol_g)

    warp_simp = SimplexWarp((5, 5), n_steps=25, gradient="kernel")
    gen = torch.Generator().manual_seed(207)
    th_s = 0.1 * torch.randn(2, warp_simp.n_params, dtype=torch.float32, generator=gen)
    pts_s = torch.rand(2, 512, 2, dtype=torch.float32, generator=gen)
    simp_res = []
    for device in ("cpu", "cuda"):
        th = th_s.detach().to(device).requires_grad_(True)
        y = warp_simp(pts_s.to(device), th)
        (g,) = torch.autograd.grad(y.square().sum(), th)
        simp_res.append((y.detach().cpu(), g.cpu()))
    (ys_c, gs_c), (ys_g, gs_g) = simp_res
    # Bounds from float32 error analysis, measured on CPU (no CUDA on the machine that set them).
    # Each device's float32 result is within 6e-7 of float64 here (25 steps, |A| ~ 0.1), so
    # points that take the same pieces on both devices agree to ~1e-6; 1e-5 leaves 10x.
    # A point whose path comes within rounding (~1e-7) of a side at the start of a step can take
    # the other piece on the other device; a 1e-7 nudge of points on interior sides moves y by
    # at most 1.5e-3 for this theta (a step of size h with the other affine map: ~h^2 |dA| |v|).
    # Expected number of such points over 1024 x 25 point-steps is below one, so at most a few.
    err = (ys_g - ys_c).abs().amax(-1).flatten()
    assert int((err > 1e-5).sum()) <= 4, err.topk(8).values
    assert float(err.max()) < 2e-3
    assert float((gs_g - gs_c).norm()) < max(0.02 * float(gs_c.norm()), 1e-3)
