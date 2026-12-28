"""QuadraticWarp: the flow of a C1 piecewise-quadratic field of one variable for the whole map,
with fixed work per point, against the walk from cell to cell of `box`, BoxWarp in one
dimension, the CPA closed form, an ODE solver that stops at the knots, and autograd."""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import BSpline

import diffwarp.quadratic as Q
from diffwarp import BoxWarp, QuadraticWarp
from diffwarp import functional as F
from diffwarp.box import _flow_tables
from diffwarp.quadratic import quadratic_flow, quadratic_velocity, spline_tables

D = torch.float64


def random_theta(warp, strength, n_batch=3, seed=0):
    return strength * torch.randn(n_batch, warp.n_params, dtype=D, generator=torch.Generator().manual_seed(seed))


def points(n, seed=1, knots=None):
    x = torch.rand(n, dtype=D, generator=torch.Generator().manual_seed(seed))
    if knots is not None:
        x = torch.cat([x, torch.arange(knots + 1, dtype=D) / knots])
    return x


def walk(x, V, G, t):
    """The reference of `box`: from cell to cell, one crossing per round, on (0, 1)."""
    return _flow_tables(x, V[None, :-1], V[None, 1:], G[None], t)


def tables_through(values, slope, at):
    """(V, G) of the C1 piecewise-quadratic field through `values` at the knots, with `slope`
    at knot `at`."""
    v = torch.as_tensor(values, dtype=D)
    n = v.shape[0] - 1
    slopes = [None] * (n + 1)
    slopes[at] = torch.tensor(slope / n, dtype=D)  # times h
    for j in range(at, n):
        slopes[j + 1] = 2 * (v[j + 1] - v[j]) - slopes[j]
    for j in range(at, 0, -1):
        slopes[j - 1] = 2 * (v[j] - v[j - 1]) - slopes[j]
    s = torch.stack(slopes)
    return v, (s[1:] - s[:-1]) / 2


def degenerate_coefficients():
    """A double zero inside cell 1 (D = 0), no curvature in cell 3, a zero on knot 5, zeros at
    both ends: 7 cells."""
    return torch.tensor([0.0, 3.0, -1.0, 3.0, 2.0, 1.0, -1.0, 0.5, 0.0], dtype=D)


# ---------------------------------------------------------------- the field


def test_the_field_is_the_quadratic_b_spline():
    warp = QuadraticWarp(9, domain=(-1.0, 2.0))
    theta = random_theta(warp, 1.0)
    e = warp.coefficients(theta)
    assert e.shape == (3, 11) and not e[:, 0].any() and not e[:, -1].any()
    x = torch.cat([torch.linspace(-1, 2, 10, dtype=D), -1 + 3 * points(200)])
    knots = np.concatenate([[-1.0, -1.0], np.linspace(-1, 2, 10), [2.0, 2.0]])
    for b in range(3):
        expected = BSpline(knots, e[b].numpy(), 2)(x.numpy())
        np.testing.assert_allclose(warp.velocity(x, theta)[b].numpy(), expected, rtol=0, atol=1e-13)
        V, G = spline_tables(e[b : b + 1])
        np.testing.assert_allclose(quadratic_velocity(x, V, G, -1.0, 2.0)[0].numpy(), expected, rtol=0, atol=1e-13)
    assert (warp.velocity(torch.tensor([-1.0, 2.0], dtype=D), theta) == 0).all()


def test_the_parameters():
    for basis in ("step", "nodal"):
        warp = QuadraticWarp(6, basis=basis)
        assert warp.n_params == 6 and warp.basis_matrix(D).shape == (8, 6)
        assert (warp.identity_params(4, D) == 0).all() and warp.identity_params((2, 3)).shape == (2, 3, 6)
    torch.testing.assert_close(QuadraticWarp(6, basis="nodal").coefficients(torch.eye(6, dtype=D))[:, 1:-1], torch.eye(6, dtype=D))


# ---------------------------------------------------------------- against the other closed forms


@pytest.mark.parametrize("basis", ["step", "nodal"])
@pytest.mark.parametrize("n,strength", [(1, 2.0), (2, 1.0), (10, 2.0), (25, 6.0)])
def test_equals_the_walk_from_cell_to_cell_and_box_warp(n, strength, basis):
    warp = QuadraticWarp(n, basis=basis)
    box = BoxWarp((n,), field="quadratic", basis=basis) if n >= 2 else None
    theta = random_theta(warp, strength)
    x = points(400, knots=n)
    V, G = warp.tables(theta)
    for t in (1.0, -2.0, 5.0, 0.3):
        y, log_d = warp.forward_with_log_derivative(x, theta, t=t)
        for b in range(3):
            y_ref, log_ref = walk(x, V[b], G[b], t)
            torch.testing.assert_close(y[b], y_ref, rtol=0, atol=1e-13)
            torch.testing.assert_close(log_d[b], log_ref, rtol=0, atol=1e-11)
        if box is not None:
            y_box, log_box = box.forward_with_log_determinant(x[:, None], theta, t=t)
            torch.testing.assert_close(y, y_box[..., 0], rtol=0, atol=1e-13)
            torch.testing.assert_close(log_d, log_box, rtol=0, atol=1e-11)


@pytest.mark.parametrize("domain", [(0.0, 1.0), (-2.0, 3.0)])
def test_with_no_curvature_it_is_the_cpa_flow(domain):
    rng = np.random.default_rng(2)
    for n in (2, 7, 30):
        V = torch.tensor(rng.normal(size=(3, n + 1)) * 3)
        V[:, 0] = V[:, -1] = 0
        x = torch.cat([domain[0] + (domain[1] - domain[0]) * points(300, seed=n), torch.linspace(*domain, n + 1, dtype=D)])
        for t in (1.0, -0.6, 2.5, torch.tensor([0.5, -1.0, 3.0], dtype=D)):
            y, log_d = quadratic_flow(x, V, torch.zeros(3, n, dtype=D), t, *domain, log_derivative=True)
            y_cpa, log_cpa = F.cpa_flow(x, V, t, *domain, log_derivative=True)
            # the rounding of x moved to [0, 1] and back, times the derivative of the map
            assert ((y - y_cpa).abs() <= 1e-13 + 1e-15 * log_cpa.exp()).all()
            torch.testing.assert_close(log_d, log_cpa, rtol=0, atol=1e-11)


def test_the_domain_only_rescales_the_map():
    # velocities are in units of x: on [a, b] the same map as on [0, 1] with the field / (b - a)
    unit, other = QuadraticWarp(8), QuadraticWarp(8, domain=(-1.0, 3.0))
    theta = random_theta(unit, 1.5)
    u = points(200, knots=8)
    y, log_d = other.forward_with_log_derivative(-1.0 + 4.0 * u, 4.0 * theta, t=0.8)
    y_unit, log_unit = unit.forward_with_log_derivative(u, theta, t=0.8)
    torch.testing.assert_close(y, -1.0 + 4.0 * y_unit, rtol=0, atol=1e-13)
    torch.testing.assert_close(log_d, log_unit, rtol=0, atol=1e-11)
    assert (other(torch.tensor([-1.0, 3.0], dtype=D), theta) == torch.tensor([-1.0, 3.0], dtype=D)).all()


# ---------------------------------------------------------------- against an ODE solver


def flow_by_cells(v, dv, x, t, n):
    """(map, log-derivative) of the flow of v from x for a time t, by DOP853 from knot to knot
    (across a knot the second derivative of the field jumps), with d log J / dt = v'(x)."""
    state = [x, 0.0]
    direction = np.sign(v(x)) * np.sign(t)
    time, end = 0.0, abs(t)
    sign = np.sign(t)

    def rhs(_, z):
        return [sign * v(z[0]), sign * dv(z[0])]

    while True:
        k = math.floor(state[0] * n + 1e-12) + 1 if direction > 0 else math.ceil(state[0] * n - 1e-12) - 1
        events = []
        if direction and 0 < k < n:
            events = [lambda _, z, k=k: z[0] - k / n]
            events[0].terminal = True
        out = solve_ivp(rhs, (time, end), state, method="DOP853", rtol=2.3e-14, atol=1e-16, events=events)
        if out.status != 1:
            return out.y[:, -1]
        time, state = out.t_events[0][0], [k / n, out.y_events[0][0][1]]


def regimes():
    rng = np.random.default_rng(5)
    out = {}
    for strength in (1.0, 4.0):
        e = rng.normal(size=12) * strength
        e[0] = e[-1] = 0
        out["random %g" % strength] = e
    out["degenerate"] = degenerate_coefficients().numpy()
    return out


@pytest.mark.parametrize("name", list(regimes()))
def test_against_an_ode_solver_that_stops_at_the_knots(name):
    e = regimes()[name]
    n = e.shape[0] - 2
    knots = np.concatenate([[0.0, 0.0], np.linspace(0, 1, n + 1), [1.0, 1.0]])
    spline = BSpline(knots, e, 2)
    slope = spline.derivative()
    warp = QuadraticWarp(n, basis="nodal")
    theta = torch.tensor(e[1:-1])[None]
    x = torch.linspace(0.013, 0.987, 19, dtype=D)
    for t in (0.7, -1.5, 3.0):
        y, log_d = warp.forward_with_log_derivative(x, theta, t=t)
        expected = np.array([flow_by_cells(lambda z: float(spline(z)), lambda z: float(slope(z)), float(p), t, n) for p in x]).T
        np.testing.assert_allclose(y[0].numpy(), expected[0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(log_d[0].numpy(), expected[1], rtol=0, atol=1e-7)


def test_narrow_pass_and_double_zero_against_the_walk():
    values = 0.3 * np.ones(11)
    values[0] = values[-1] = 0
    a, s = 25.0, 0.05
    x = torch.linspace(0.013, 0.987, 41, dtype=D)
    for gap in (1e-4, 0.0):  # a narrow pass (D < 0), then a double zero inside cell 4
        values[4], values[5] = a * s**2 + gap, a * (0.1 - s) ** 2 + gap
        V, G = tables_through(values, -2 * a * s, 4)
        for t in (0.7, -1.5, 30.0):
            y, log_d = quadratic_flow(x, V[None], G[None], t, log_derivative=True)
            y_ref, log_ref = walk(x, V, G, t)
            torch.testing.assert_close(y[0], y_ref, rtol=0, atol=1e-13)
            torch.testing.assert_close(log_d[0], log_ref, rtol=0, atol=1e-10)


# ---------------------------------------------------------------- the group


def test_zero_parameters_and_zero_time_are_the_identity():
    warp = QuadraticWarp(7, domain=(-0.5, 2.0))
    x = -0.5 + 2.5 * points(300, knots=7)
    y, log_d = warp.forward_with_log_derivative(x, warp.identity_params(2, D), t=3.0)
    assert (y == x).all() and (log_d == 0).all()
    y, log_d = warp.forward_with_log_derivative(x, random_theta(warp, 2.0), t=0.0)
    assert (y == x).all() and (log_d == 0).all()


@pytest.mark.parametrize("strength", [0.5, 3.0])
def test_group_law_and_inverse_for_any_time(strength):
    warp = QuadraticWarp(12)
    theta = random_theta(warp, strength)
    x = points(500, knots=12)
    for s, t in [(0.4, 0.9), (-1.3, 0.5), (2.0, -2.7), (1.1, 1.1)]:
        y_s, log_s = warp.forward_with_log_derivative(x, theta, t=s)
        y_ts, log_ts = warp.forward_with_log_derivative(y_s, theta, t=t)
        y, log_d = warp.forward_with_log_derivative(x, theta, t=s + t)
        # judged where the maps are well conditioned: a point contracted by e^-k onto a stable
        # zero has lost k / log(10) digits, by any method
        fine = (log_s.abs() < 8) & (log_d.abs() < 8)
        torch.testing.assert_close(y_ts[fine], y[fine], rtol=0, atol=1e-11)
        torch.testing.assert_close((log_s + log_ts)[fine], log_d[fine], rtol=0, atol=1e-8)
    times = torch.tensor([0.7, -2.0, 4.0], dtype=D)
    y, log_d = warp.forward_with_log_derivative(x, theta, t=times)
    back, log_back = warp.inverse_with_log_derivative(y, theta, t=times)
    fine = log_d.abs() < 8
    torch.testing.assert_close(back[fine], x.expand(3, -1)[fine], rtol=0, atol=1e-11)
    torch.testing.assert_close(log_back[fine], -log_d[fine], rtol=0, atol=1e-8)
    torch.testing.assert_close(warp.inverse(x, theta, t=times), warp(x, theta, t=-times), rtol=0, atol=0)


def test_increasing_and_the_ends_do_not_move():
    warp = QuadraticWarp(10, domain=(1.0, 4.0))
    theta = random_theta(warp, 5.0)
    x = warp.grid(5001, D)
    for t in (1.0, -3.0, 10.0):
        y = warp(x, theta, t=t)
        # to rounding: points contracted by e^-60 onto an end are all on it, up to an ulp
        assert (y[:, 1:] - y[:, :-1] >= -1e-14).all()
        assert (y[:, 0] == 1.0).all() and (y[:, -1] == 4.0).all()
        assert ((y >= 1.0) & (y <= 4.0)).all()


def test_log_derivative_is_that_of_autograd():
    warp = QuadraticWarp(9)
    theta = random_theta(warp, 1.0)
    x = points(300).requires_grad_()
    for t in (1.0, -2.5):
        y, log_d = warp.forward_with_log_derivative(x, theta, t=t)
        for b in range(3):
            (dy,) = torch.autograd.grad(y[b].sum(), x, retain_graph=True)
            # where autograd resolves it: y = x0 + dy cancels when a point is contracted onto
            # an end, and the derivative of y loses as many digits (to 0 at e^-60); the
            # log-derivative of the closed form does not
            fine = log_d[b] > -15
            assert fine.sum() > 80
            torch.testing.assert_close(log_d[b][fine], dy.log()[fine], rtol=0, atol=1e-9)


def test_the_map_is_c1_at_the_knots():
    # the derivative is continuous across a knot (CPA's jumps there)
    warp = QuadraticWarp(6, basis="nodal")
    theta = torch.tensor([[1.0, -0.5, 2.0, 0.7, -1.0, 0.3]], dtype=D)
    knots = torch.arange(1, 6, dtype=D) / 6
    for t in (0.0, 1.0):  # at t = 0 it is the field: its slope at the knots
        x = torch.cat([knots - 1e-9, knots + 1e-9])
        _, log_d = warp.forward_with_log_derivative(x, theta, t=t if t else 1e-3)
        torch.testing.assert_close(log_d[0, :5], log_d[0, 5:], rtol=0, atol=1e-6)


# ---------------------------------------------------------------- gradients


@pytest.mark.parametrize("basis", ["step", "nodal"])
def test_gradcheck_in_points_parameters_and_time(basis):
    warp = QuadraticWarp(6, basis=basis)
    theta = random_theta(warp, 1.5, n_batch=2).requires_grad_()
    x = torch.tensor([0.03, 0.21, 0.5, 0.77, 0.94], dtype=D, requires_grad=True)
    for value in (0.8, -1.7):
        time = torch.tensor([value, 0.6 * value], dtype=D, requires_grad=True)
        assert torch.autograd.gradcheck(lambda p, th, t: warp.forward_with_log_derivative(p, th, t=t), (x, theta, time), eps=1e-6, atol=1e-6)


def test_gradcheck_where_points_cross_many_cells():
    warp = QuadraticWarp(10, basis="nodal")
    theta = torch.tensor([[3.0, 4.0, 3.5, 5.0, 4.0, 3.0, 4.5, 3.0, 2.0, 1.0]], dtype=D, requires_grad=True)
    x = torch.tensor([0.02, 0.15, 0.33], dtype=D, requires_grad=True)
    time = torch.tensor([0.12], dtype=D, requires_grad=True)
    y = warp(x.detach(), theta.detach(), t=time.detach())
    assert (y * 10).floor().sub((x.detach() * 10).floor()).min() >= 3  # each crosses at least three cells
    assert torch.autograd.gradcheck(lambda p, th, t: warp.forward_with_log_derivative(p, th, t=t), (x, theta, time), eps=1e-7, atol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 1e-12, -1e-10])
def test_no_nan_gradients_in_degenerate_regimes(offset):
    # double zeros (D = 0), a cell with no curvature, a zero on a knot, points on the knots and
    # on the zeros, and the zero field
    warp = QuadraticWarp(7, basis="nodal")
    theta = (degenerate_coefficients()[1:-1] + offset)[None].requires_grad_()
    knots = torch.arange(8, dtype=D) / 7
    x = torch.cat([knots, torch.tensor([1.5 / 7, 3.5 / 7, 0.2, 0.31, 0.77]), knots[1:-1] + 1e-13]).requires_grad_()
    time = torch.tensor([0.9], dtype=D, requires_grad=True)
    for t in (time, -time, 40 * time):
        y, log_d = warp.forward_with_log_derivative(x, theta, t=t)
        grads = torch.autograd.grad(y.sum() + log_d.sum(), (theta, x, time))
        assert torch.isfinite(y).all() and torch.isfinite(log_d).all()
        assert all(torch.isfinite(g).all() for g in grads)
    theta = warp.identity_params(dtype=D).requires_grad_()
    y, log_d = warp.forward_with_log_derivative(x, theta, t=time)
    grads = torch.autograd.grad((y**2).sum() + log_d.sum(), (theta, x, time))
    assert all(torch.isfinite(g).all() for g in grads)
    torch.testing.assert_close(grads[1], 2 * x.detach(), rtol=0, atol=0)


def test_no_nan_gradients_at_a_tangency():
    # a field that just touches zero inside cell 4 (D about 0 from both sides)
    values = 0.3 * np.ones(11)
    values[0] = values[-1] = 0
    a, s = 25.0, 0.05
    for gap in (1e-14, 0.0, -1e-14):
        values[4], values[5] = a * s**2 + gap, a * (0.1 - s) ** 2 + gap
        V, G = tables_through(values, -2 * a * s, 4)
        V, G = V[None].requires_grad_(), G[None].requires_grad_()
        x = torch.linspace(0.0, 1.0, 41, dtype=D).requires_grad_()
        y, log_d = quadratic_flow(x, V, G, 2.0, log_derivative=True)
        grads = torch.autograd.grad(y.sum() + log_d.sum(), (V, G, x))
        assert all(torch.isfinite(g).all() for g in grads)


def test_gradients_near_a_double_zero_match_finite_differences():
    warp = QuadraticWarp(7, basis="nodal")
    theta = (degenerate_coefficients()[1:-1] + 1e-3 * torch.linspace(-1, 1, 7, dtype=D))[None].requires_grad_()
    x = torch.tensor([0.17, 0.2, 0.31, 0.45, 0.6], dtype=D, requires_grad=True)
    time = torch.tensor([0.9], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p, th, t: warp.forward_with_log_derivative(p, th, t=t), (x, theta, time), eps=1e-7, atol=1e-5)


# ---------------------------------------------------------------- fixed work per point


def test_the_work_does_not_depend_on_the_cells_crossed(monkeypatch):
    # A field that carries points across every cell: one step out of the own cell and one
    # closed-form step for every point, no loop over the cells crossed, and the same map as the
    # walk, which needs as many rounds as cells
    n = 40
    warp = QuadraticWarp(n, basis="nodal")
    e = torch.ones(1, n, dtype=D)
    e[0, -1] = 0.5
    calls = {"leave": 0, "finish": 0}
    leave, finish = Q._leave, Q._finish

    def counted(name, function):
        def call(*args):
            calls[name] += 1
            return function(*args)

        return call

    monkeypatch.setattr(Q, "_leave", counted("leave", leave))
    monkeypatch.setattr(Q, "_finish", counted("finish", finish))
    x = torch.linspace(0.0, 1.0, 2001, dtype=D)
    V, G = warp.tables(e)
    for t in (0.5, 3.0, 20.0):
        y, log_d = warp.forward_with_log_derivative(x, e, t=t)
        y_ref, log_ref = walk(x, V[0], G[0], t)
        torch.testing.assert_close(y[0], y_ref, rtol=0, atol=1e-13)
        torch.testing.assert_close(log_d[0], log_ref, rtol=0, atol=1e-10)
    assert calls == {"leave": 3, "finish": 3}
    crossed = (y[0] * n).floor() - (x * n).floor().clamp(max=n - 1)
    assert crossed.max() >= n - 2  # some points went through every interior cell


# ---------------------------------------------------------------- precisions and devices


def test_float32_agrees_with_float64():
    warp = QuadraticWarp(12)
    theta = random_theta(warp, 0.15).float().double()  # the same inputs in both precisions
    x = points(1000, knots=12).float().double()
    y, log_d = warp.forward_with_log_derivative(x, theta)
    y32, log32 = warp.forward_with_log_derivative(x.float(), theta.float())
    assert y32.dtype == log32.dtype == torch.float32
    torch.testing.assert_close(y32.double(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log32.double(), log_d, rtol=0, atol=1e-3)
    fine = log_d > -3  # the inverse loses e^-log_d times the rounding of y
    torch.testing.assert_close(warp.inverse(y32, theta.float())[fine], x.float().expand(3, -1)[fine], rtol=0, atol=2e-5)


def test_gpu_matches_the_cpu(gpu):
    warp = QuadraticWarp(16)
    theta = random_theta(warp, 0.25).float().requires_grad_()
    x = points(3000, knots=16).float()
    y, log_d = warp.forward_with_log_derivative(x, theta, t=2.0)
    (gradient,) = torch.autograd.grad(y.sum() + log_d.sum(), theta)
    theta_gpu = theta.detach().to(gpu).requires_grad_()
    y_gpu, log_gpu = warp.forward_with_log_derivative(x.to(gpu), theta_gpu, t=2.0)
    (gradient_gpu,) = torch.autograd.grad(y_gpu.sum() + log_gpu.sum(), theta_gpu)
    torch.testing.assert_close(y_gpu.cpu(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_gpu.cpu(), log_d, rtol=0, atol=1e-3)
    torch.testing.assert_close(gradient_gpu.cpu(), gradient, rtol=1e-3, atol=1e-2)


# ---------------------------------------------------------------- what is refused


def test_what_is_refused():
    for bad in (0, -2, 2.5, True):
        with pytest.raises(ValueError, match="n_cells"):
            QuadraticWarp(bad)
    with pytest.raises(ValueError, match="basis"):
        QuadraticWarp(4, basis="bspline")
    warp = QuadraticWarp(4)
    theta = warp.identity_params(2, D)
    with pytest.raises(ValueError, match="domain"):
        warp(torch.tensor([0.5, 1.2], dtype=D), theta)
    with pytest.raises(ValueError, match="t must"):
        warp(torch.tensor([0.5], dtype=D), theta, t=torch.ones(3, dtype=D))
    with pytest.raises(ValueError, match="t must be finite"):
        warp(torch.tensor([0.5], dtype=D), theta, t=float("inf"))
    assert "basis=step" in repr(warp)
