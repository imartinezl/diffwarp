"""The interval as a circle: fields with the same velocity at both ends, whose flow takes the
points that leave through one end back in through the other."""
import numpy as np
import pytest
import torch

import reference
from cases import t64
from diffwarp import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, nodal_basis, step_basis
from diffwarp import functional as F
from families import UNEQUAL, random_params


def periodic_field(kind, n_cells, seed=71):
    """Vertex velocities [n_cells + 1] with the same value at both ends."""
    rng = np.random.default_rng(seed + n_cells)
    V = rng.normal(size=n_cells + 1)
    if kind == "turns_right":
        V = np.abs(V) + 0.2
    elif kind == "turns_left":
        V = -np.abs(V) - 0.2
    elif kind == "touches_zero":
        V = np.abs(V) + 0.05
        V[n_cells // 2] = 0.0
    elif kind == "constant":
        V = np.full(n_cells + 1, 0.3)
    elif kind == "zero":
        V = np.zeros(n_cells + 1)
    else:
        assert kind == "changes_sign"
    V[-1] = V[0]
    return V


KINDS = ["changes_sign", "turns_right", "turns_left", "touches_zero", "constant", "zero"]
LAYOUTS = {  # name: (n_cells, xmin, xmax, uneven cells)
    "unit": (5, 0.0, 1.0, False),
    "other_interval": (6, -1.0, 2.0, False),
    "uneven": (7, 0.0, 1.0, True),
    "uneven_other_interval": (4, -3.0, -1.0, True),
    "one_cell": (1, 0.0, 1.0, False),
    "two_cells": (2, 0.0, 1.0, True),
}


def layout_vertices(n_cells, xmin, xmax, uneven, seed=72):
    if not uneven:
        return np.linspace(xmin, xmax, n_cells + 1)
    widths = np.random.default_rng(seed + n_cells).uniform(0.3, 2.0, size=n_cells)
    verts = xmin + (xmax - xmin) * np.concatenate([[0.0], np.cumsum(widths) / widths.sum()])
    verts[-1] = xmax
    return verts


@pytest.fixture(params=[(kind, layout) for kind in KINDS for layout in LAYOUTS], ids=lambda p: "%s-%s" % p)
def circle(request):
    """(kind of field, vertices, vertex velocities, keyword arguments for the functions)."""
    kind, layout = request.param
    n_cells, xmin, xmax, uneven = LAYOUTS[layout]
    verts = layout_vertices(n_cells, xmin, xmax, uneven)
    kwargs = dict(xmin=xmin, xmax=xmax, periodic=True, vertices=t64(verts) if uneven else None)
    return kind, verts, periodic_field(kind, n_cells), kwargs


def points(verts, n_points=13, periods=2.0, seed=73):
    length = verts[-1] - verts[0]
    return np.sort(np.random.default_rng(seed).uniform(verts[0] - periods * length, verts[-1] + periods * length, size=n_points))


def unrolled(verts, V, copies=16):
    """The same field on the line: `copies` periods to each side of the interval."""
    length = verts[-1] - verts[0]
    shifts = np.arange(-copies, copies + 1) * length
    line = np.concatenate([verts[:-1] + s for s in shifts] + [[verts[-1] + shifts[-1]]])
    return line, np.concatenate([V[:-1]] * len(shifts) + [V[:1]])


def flow(V, x, t, **kwargs):
    return F.cpa_flow(t64(x), t64(V)[None], t, **kwargs)[0].numpy()


@pytest.mark.parametrize("time", [0.7, -1.3, 4.0, 0.0])
def test_matches_an_independent_ode_solver_on_the_unrolled_field(circle, time):
    kind, verts, V, kwargs = circle
    x = np.concatenate([points(verts), verts[:-1]])
    expected = reference.flow(x, *unrolled(verts, V), time)
    np.testing.assert_allclose(flow(V, x, time, **kwargs), expected, rtol=0, atol=1e-10)


def test_velocity_repeats(circle):
    kind, verts, V, kwargs = circle
    del kwargs["periodic"]
    x = points(verts)
    got = F.cpa_velocity(t64(x), t64(V)[None], periodic=True, **kwargs)[0].numpy()
    np.testing.assert_allclose(got, reference.velocity(x, *unrolled(verts, V)), rtol=0, atol=1e-12)
    length = verts[-1] - verts[0]
    np.testing.assert_allclose(F.cpa_velocity(t64(x + 3 * length), t64(V)[None], periodic=True, **kwargs)[0].numpy(), got, rtol=0, atol=1e-12)


def test_the_velocity_at_the_last_vertex_is_not_read(circle):
    kind, verts, V, kwargs = circle
    other = V.copy()
    other[-1] += 5.0
    x = points(verts)
    np.testing.assert_array_equal(flow(other, x, 0.9, **kwargs), flow(V, x, 0.9, **kwargs))
    del kwargs["periodic"]
    args = (t64(x), t64(other)[None])
    np.testing.assert_array_equal(F.cpa_velocity(*args, periodic=True, **kwargs).numpy(), F.cpa_velocity(t64(x), t64(V)[None], periodic=True, **kwargs).numpy())
    np.testing.assert_array_equal(
        F.cpa_flow_numeric(*args, 0.9, n_steps=7, periodic=True, **kwargs).numpy(),
        F.cpa_flow_numeric(t64(x), t64(V)[None], 0.9, n_steps=7, periodic=True, **kwargs).numpy(),
    )


def test_a_constant_field_turns_the_circle():
    x = np.linspace(-0.3, 1.9, 23)
    for velocity, time in [(0.3, 1.0), (0.3, 9.0), (-0.7, 5.5), (2.0, -40.25)]:
        y, log_derivative = F.cpa_flow(t64(x), t64(np.full((1, 5), velocity)), time, log_derivative=True, periodic=True)
        np.testing.assert_allclose(y[0].numpy(), x + velocity * time, rtol=0, atol=1e-12)
        np.testing.assert_allclose(log_derivative.numpy(), 0, rtol=0, atol=1e-12)


def test_zero_field_and_time_zero_are_the_identity(circle):
    kind, verts, V, kwargs = circle
    x = points(verts)
    np.testing.assert_allclose(flow(V, x, 0.0, **kwargs), x, rtol=0, atol=1e-15)
    np.testing.assert_allclose(flow(0 * V, x, 1.7, **kwargs), x, rtol=0, atol=1e-15)
    inside = np.linspace(verts[0], verts[-1], 30)[:-1]
    np.testing.assert_array_equal(flow(0 * V, inside, 1.7, **kwargs), inside)  # exactly, inside the interval


def test_commutes_with_whole_turns(circle):
    # phi(x + length) = phi(x) + length
    kind, verts, V, kwargs = circle
    length = verts[-1] - verts[0]
    x = points(verts, periods=0.0)
    y, log_derivative = F.cpa_flow(t64(x), t64(V)[None], 1.3, log_derivative=True, **kwargs)
    for turns in (-3, 1, 7):
        moved, log_moved = F.cpa_flow(t64(x + turns * length), t64(V)[None], 1.3, log_derivative=True, **kwargs)
        np.testing.assert_allclose(moved.numpy(), y.numpy() + turns * length, rtol=0, atol=1e-11)
        np.testing.assert_allclose(log_moved.numpy(), log_derivative.numpy(), rtol=0, atol=1e-9)


@pytest.mark.parametrize("s,t", [(0.3, 0.5), (0.7, -0.2), (-0.4, -0.9), (2.5, 6.0)])
def test_times_add_up(circle, s, t):
    kind, verts, V, kwargs = circle
    if s + t > 2 and kind in ("changes_sign", "touches_zero"):
        pytest.skip("after that long, a field with zeros has squeezed the points beyond the precision")
    x = points(verts)
    np.testing.assert_allclose(flow(V, flow(V, x, s, **kwargs), t, **kwargs), flow(V, x, s + t, **kwargs), rtol=0, atol=1e-9)


def test_negative_time_is_the_inverse(circle):
    kind, verts, V, kwargs = circle
    x = points(verts)
    np.testing.assert_allclose(flow(V, flow(V, x, 0.2, **kwargs), -0.2, **kwargs), x, rtol=0, atol=1e-9)


def test_is_increasing(circle):
    kind, verts, V, kwargs = circle
    length = verts[-1] - verts[0]
    x = np.unique(np.concatenate([np.linspace(verts[0] - length, verts[-1] + length, 3001), verts, verts + length, verts - length]))
    for time in (1.0, -0.6, 7.0):
        assert (np.diff(flow(V, x, time, **kwargs)) >= -1e-14).all()


def period_of(verts, V):
    """Time of a whole turn of a field that never vanishes, cell by cell."""
    v_left, v_right, width = V[:-1], np.append(V[1:-1], V[0]), np.diff(verts)
    same = np.isclose(v_left, v_right)
    crossing = np.where(same, width / v_left, width * np.log(v_right / v_left) / np.where(same, 1.0, v_right - v_left))
    return np.abs(crossing).sum()


@pytest.mark.parametrize("kind", ["turns_right", "turns_left", "constant"])
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_whole_turns_take_whole_periods(kind, layout):
    n_cells, xmin, xmax, uneven = LAYOUTS[layout]
    verts, V = layout_vertices(n_cells, xmin, xmax, uneven), periodic_field(kind, n_cells)
    kwargs = dict(xmin=xmin, xmax=xmax, periodic=True, vertices=t64(verts) if uneven else None)
    period, direction = period_of(verts, V), np.sign(V[0])
    x = points(verts, periods=0.5)
    for turns in (1, 3, 250):
        y, log_derivative = F.cpa_flow(t64(x), t64(V)[None], turns * period, log_derivative=True, **kwargs)
        np.testing.assert_allclose(y[0].numpy(), x + direction * turns * (xmax - xmin), rtol=0, atol=1e-8 * turns)
        np.testing.assert_allclose(log_derivative.numpy(), 0, rtol=0, atol=1e-7 * turns)
    # Two and a half turns one way, then back
    there = flow(V, x, 2.5 * period, **kwargs)
    assert ((there - x) * direction > 2 * (xmax - xmin)).all() and ((there - x) * direction < 3 * (xmax - xmin)).all()
    np.testing.assert_allclose(flow(V, there, -2.5 * period, **kwargs), x, rtol=0, atol=1e-9)


def test_a_batch_is_each_field_on_its_own():
    verts = layout_vertices(6, -1.0, 2.0, True)
    V = t64(np.stack([periodic_field(kind, 6) for kind in KINDS]))
    x = t64(np.stack([points(verts, seed=s) for s in range(len(KINDS))]))
    times = t64([0.8, 9.0, -6.5, 2.0, -30.0, 1.0])
    for vertices in (None, t64(verts), t64(np.stack([layout_vertices(6, -1.0, 2.0, True, seed=s) for s in range(len(KINDS))]))):
        kwargs = dict(xmin=-1.0, xmax=2.0, periodic=True)
        y, log_derivative = F.cpa_flow(x, V, times, log_derivative=True, vertices=vertices, **kwargs)
        for b in range(len(KINDS)):
            own = vertices if vertices is None or vertices.dim() == 1 else vertices[b]
            one, log_one = F.cpa_flow(x[b : b + 1], V[b : b + 1], float(times[b]), log_derivative=True, vertices=own, **kwargs)
            np.testing.assert_allclose(y[b].numpy(), one[0].numpy(), rtol=0, atol=1e-13)
            np.testing.assert_allclose(log_derivative[b].numpy(), log_one[0].numpy(), rtol=0, atol=1e-12)


@pytest.mark.parametrize("time", [1.0, -0.6, 5.0])
def test_log_derivative_is_the_log_of_the_derivative(circle, time):
    kind, verts, V, kwargs = circle
    x = t64(points(verts)).requires_grad_()
    y, log_derivative = F.cpa_flow(x, t64(V)[None], time, log_derivative=True, **kwargs)
    (dy_dx,) = torch.autograd.grad(y.sum(), x)
    np.testing.assert_allclose(log_derivative.detach().exp().numpy()[0], dy_dx.numpy(), rtol=1e-9, atol=1e-13)
    np.testing.assert_array_equal(y.detach().numpy(), F.cpa_flow(x, t64(V)[None], time, **kwargs).detach().numpy())


def clear_points(verts, n_points=8, seed=74):
    """Points in two periods that stay clear of the vertices: derivatives jump there."""
    length = verts[-1] - verts[0]
    x = np.sort(np.random.default_rng(seed).uniform(verts[0] - length, verts[-1] + length, size=300))
    apart = np.abs((x[:, None] - verts[None, :-1] + 0.5 * length) % length - 0.5 * length).min(1)
    return x[apart > 2e-3 * length][:: 300 // n_points][:n_points]


@pytest.mark.parametrize("time", [1.0, -0.6, 5.0])
def test_gradcheck_in_points_field_and_time(circle, time):
    kind, verts, V, kwargs = circle
    vertices = kwargs.pop("vertices")
    # A field that touches zero without crossing it is on the edge between turning and not
    # turning: the flow has no derivative with respect to that velocity
    smooth_in_the_field = kind != "touches_zero"
    inputs = (t64(clear_points(verts)).requires_grad_(), t64(V)[None].requires_grad_(smooth_in_the_field), t64([time]).requires_grad_())
    assert torch.autograd.gradcheck(lambda x, V, t: F.cpa_flow(x, V, t, vertices=vertices, **kwargs), inputs, eps=1e-7, atol=1e-5, rtol=1e-4)
    with_log = lambda x, V, t: F.cpa_flow(x, V, t, log_derivative=True, vertices=vertices, **kwargs)[1]  # noqa: E731
    assert torch.autograd.gradcheck(with_log, inputs, eps=1e-7, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kind", ["changes_sign", "turns_right", "turns_left"])
def test_gradcheck_in_the_vertices(kind):
    verts, V = layout_vertices(5, 0.0, 1.0, True), periodic_field(kind, 5)
    inputs = (t64(clear_points(verts)).requires_grad_(), t64(V)[None].requires_grad_(), t64(verts).requires_grad_())
    assert torch.autograd.gradcheck(lambda x, V, verts: F.cpa_flow(x, V, 3.0, vertices=verts, periodic=True), inputs, eps=1e-7, atol=1e-5, rtol=1e-4)


def test_numerical_integration_on_the_circle(circle):
    kind, verts, V, kwargs = circle
    x = t64(points(verts))
    exact, log_exact = F.cpa_flow(x, t64(V)[None], 2.5, log_derivative=True, **kwargs)
    numeric, log_numeric = F.cpa_flow_numeric(x, t64(V)[None], 2.5, n_steps=4000, log_derivative=True, **kwargs)
    np.testing.assert_allclose(numeric.numpy(), exact.numpy(), rtol=0, atol=1e-6)
    # The derivative of the numerical map is off by a term of the order of the step at every
    # vertex that a point passes, where the slope of the field jumps
    np.testing.assert_allclose(log_numeric.numpy(), log_exact.numpy(), rtol=0, atol=2e-2)
    coarse = F.cpa_flow_numeric(x, t64(V)[None], 2.5, n_steps=400, log_derivative=True, **kwargs)[1]
    assert (log_numeric - log_exact).abs().max() <= 0.5 * (coarse - log_exact).abs().max() + 1e-9  # and it converges


def test_float32_is_close_to_float64(circle):
    kind, verts, V, kwargs = circle
    x = points(verts, periods=0.5)
    vertices = kwargs.pop("vertices")
    y64 = F.cpa_flow(t64(x), t64(V)[None], 2.0, vertices=vertices, **kwargs)
    y32 = F.cpa_flow(t64(x).float(), t64(V)[None].float(), 2.0, vertices=None if vertices is None else vertices.float(), **kwargs)
    assert y32.dtype == torch.float32
    np.testing.assert_allclose(y32.double().numpy(), y64.numpy(), rtol=0, atol=5e-5)


# ---------------------------------------------------------------- bases


@pytest.mark.parametrize("n_cells", [1, 2, 6])
def test_periodic_bases_span_the_fields_of_the_circle(n_cells):
    verts = t64(layout_vertices(n_cells, -1.0, 2.0, True))
    bases = [
        nodal_basis(n_cells, periodic=True, dtype=torch.float64),
        step_basis(n_cells, periodic=True, dtype=torch.float64),
        step_basis(n_cells, zero_boundary=False, periodic=True, dtype=torch.float64),
        step_basis(n_cells, periodic=True, vertices=verts),
    ]
    for basis in bases:
        assert basis.shape == (n_cells + 1, n_cells) and basis.dtype == torch.float64
        assert (basis[0] == basis[-1]).all()  # one velocity for the two ends
        assert torch.linalg.matrix_rank(basis) == n_cells
    assert (bases[1][:, 0] == 1).all()  # the first parameter turns the circle
    np.testing.assert_array_equal(bases[1].numpy(), bases[2].numpy())
    if n_cells > 1:
        np.testing.assert_array_equal(bases[1][:, 1:].numpy(), step_basis(n_cells, dtype=torch.float64).numpy())
        np.testing.assert_array_equal(bases[3][:, 1:].numpy(), step_basis(n_cells, vertices=verts).numpy())
    assert step_basis(n_cells, periodic=True, vertices=torch.stack([verts, verts])).shape == (2, n_cells + 1, n_cells)
    np.testing.assert_array_equal(bases[0][:-1].numpy(), np.eye(n_cells))


# ---------------------------------------------------------------- CPAWarp(periodic=True)


def test_periodic_warp():
    warp = CPAWarp(6, periodic=True, domain=(-1.0, 2.0))
    assert warp.periodic and warp.n_params == 6 and not warp.zero_boundary and warp.basis is None
    assert "periodic" in repr(warp) and "zero_boundary" not in repr(warp) and "periodic" not in repr(CPAWarp(6))
    theta = random_params(warp)
    V = warp.vertex_velocities(theta)
    assert (V[:, 0] == V[:, -1]).all()
    np.testing.assert_allclose(V.numpy(), (theta @ step_basis(6, periodic=True, dtype=torch.float64).T).numpy(), rtol=0, atol=1e-15)
    x = t64(points(np.array([-1.0, 2.0])))
    y, log_derivative = warp.forward_with_log_derivative(x, theta, t=1.5)
    expected, log_expected = F.cpa_flow(x, V, 1.5, -1.0, 2.0, log_derivative=True, periodic=True)
    np.testing.assert_array_equal(y.numpy(), expected.numpy())
    np.testing.assert_array_equal(log_derivative.numpy(), log_expected.numpy())
    np.testing.assert_array_equal(warp(x, theta, t=1.5).numpy(), expected.numpy())
    np.testing.assert_array_equal(warp.velocity(x, theta).numpy(), F.cpa_velocity(x, V, -1.0, 2.0, periodic=True).numpy())
    back, log_back = warp.inverse_with_log_derivative(y, theta, t=1.5)
    np.testing.assert_allclose(back.numpy(), x.repeat(3, 1).numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(log_back.numpy(), -log_derivative.numpy(), rtol=0, atol=1e-9)
    identity = warp(x, warp.identity_params(2, torch.float64))
    np.testing.assert_allclose(identity.numpy(), x.repeat(2, 1).numpy(), rtol=0, atol=1e-15)
    # The first parameter alone turns the circle
    turn = torch.zeros(1, 6, dtype=torch.float64)
    turn[0, 0] = 0.4
    np.testing.assert_allclose(warp(x, turn, t=20.0)[0].numpy(), x.numpy() + 8.0, rtol=0, atol=1e-11)
    # It is not the warp with fixed ends
    assert (CPAWarp(7, domain=(-1.0, 2.0))(x, theta) - warp(x, theta)).abs().max() > 1e-3


def test_periodic_grid_and_signals():
    warp = CPAWarp(5, periodic=True)
    np.testing.assert_allclose(warp.grid(4, torch.float64).numpy(), [0.0, 0.25, 0.5, 0.75], rtol=0, atol=1e-16)
    np.testing.assert_allclose(CPAWarp(5, periodic=True, domain=(-1.0, 1.0)).grid(4).numpy(), [-1.0, -0.5, 0.0, 0.5], rtol=0, atol=1e-7)
    signal = t64(np.random.default_rng(75).normal(size=(2, 3, 40)))
    same = warp.warp_signal(signal, warp.identity_params(2, torch.float64))
    np.testing.assert_allclose(same.numpy(), signal.numpy(), rtol=0, atol=1e-13)
    # Turning the circle by a whole number of samples rolls the signal: out[i] = signal[i + k]
    turn = torch.zeros(2, 5, dtype=torch.float64)
    turn[0, 0], turn[1, 0] = 7 / 40, -43 / 40
    rolled = warp.warp_signal(signal, turn)
    np.testing.assert_allclose(rolled[0].numpy(), torch.roll(signal[0], -7, -1).numpy(), rtol=0, atol=1e-11)
    np.testing.assert_allclose(rolled[1].numpy(), torch.roll(signal[1], 43, -1).numpy(), rtol=0, atol=1e-11)
    # A smooth periodic signal read through a warp, against its formula
    warped = warp.warp_signal(torch.sin(2 * np.pi * 3 * warp.grid(400, torch.float64)).repeat(3, 1), random_params(warp), n_points=90)
    expected = torch.sin(2 * np.pi * 3 * warp(warp.grid(90, torch.float64), random_params(warp)))
    np.testing.assert_allclose(warped.numpy(), expected.numpy(), rtol=0, atol=2e-3)


def test_periodic_warp_with_vertices_channels_and_times():
    warp = CPAWarp(vertices=UNEQUAL, periodic=True)
    assert warp.n_cells == 7 and warp.n_params == 7
    theta = random_params(warp, (2, 3))
    x = t64(np.sort(np.random.default_rng(76).uniform(-1, 2, size=(2, 3, 11)), axis=-1))
    times = t64([[0.5, -1.0, 3.0], [0.2, 1.5, -2.3]])
    y, log_derivative = warp.forward_with_log_derivative(x, theta, t=times)
    V = warp.vertex_velocities(theta)
    assert V.shape == (2, 3, 8) and (V[..., 0] == V[..., -1]).all()
    for b in range(2):
        for c in range(3):
            one, log_one = F.cpa_flow(x[b, c][None], V[b, c][None], float(times[b, c]), log_derivative=True, vertices=t64(UNEQUAL), periodic=True)
            np.testing.assert_allclose(y[b, c].numpy(), one[0].numpy(), rtol=0, atol=1e-12)
            np.testing.assert_allclose(log_derivative[b, c].numpy(), log_one[0].numpy(), rtol=0, atol=1e-11)
    np.testing.assert_allclose(warp.inverse(y, theta, t=times).numpy(), x.numpy(), rtol=0, atol=1e-8)
    # Vertices given on the call
    moved = F.increasing_knots(t64(np.random.default_rng(77).normal(size=(2, 3, 7))))
    again = CPAWarp(7, periodic=True)(x, theta, t=times, vertices=moved)
    one = F.cpa_flow(x[1, 2][None], (step_basis(7, periodic=True, vertices=moved[1, 2]) @ theta[1, 2])[None], float(times[1, 2]), vertices=moved[1, 2], periodic=True)
    np.testing.assert_allclose(again[1, 2].numpy(), one[0].numpy(), rtol=0, atol=1e-12)


def test_periodic_numerical_warp():
    exact, numeric = CPAWarp(6, periodic=True), NumericCPAWarp(6, periodic=True, n_steps=600)
    theta = random_params(exact)
    x = t64(points(np.array([0.0, 1.0])))
    np.testing.assert_allclose(numeric(x, theta, t=3.0).numpy(), exact(x, theta, t=3.0).numpy(), rtol=0, atol=1e-6)
    assert (NumericCPAWarp(6, zero_boundary=False, basis=step_basis(6, periodic=True), n_steps=600)(x, theta, t=3.0) - exact(x, theta, t=3.0)).abs().max() > 1e-3


def test_periodic_warp_with_a_basis():
    warp = CPAWarp(4, periodic=True, basis=nodal_basis(4, periodic=True, dtype=torch.float64))
    theta = random_params(warp)
    assert warp.n_params == 4
    np.testing.assert_array_equal(warp.vertex_velocities(theta).numpy(), torch.cat([theta, theta[:, :1]], 1).numpy())
    with pytest.raises(ValueError, match="first and last rows of the basis must be equal"):
        CPAWarp(4, periodic=True, basis=nodal_basis(4, zero_boundary=False))
    fixed = CPAWarp(4, periodic=True, basis=nodal_basis(4))  # a point of the circle that does not move
    assert fixed.zero_boundary and fixed.periodic


def test_periodic_and_composition():
    first, second = CPAWarp(5, periodic=True), CPAWarp(vertices=UNEQUAL, periodic=True)
    both = ComposedWarp([first, second])
    assert both.periodic and both.n_params == 12
    params = random_params(both)
    x = t64(points(np.array([0.0, 1.0])))
    p1, p2 = both.split(params)
    np.testing.assert_array_equal(both(x, params).numpy(), second(first(x, p1), p2).numpy())
    np.testing.assert_allclose(both.inverse(both(x, params), params).numpy(), x.repeat(3, 1).numpy(), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(both.grid(8, torch.float64).numpy(), first.grid(8, torch.float64).numpy())
    signal = t64(np.random.default_rng(78).normal(size=(3, 30)))
    np.testing.assert_allclose(both.warp_signal(signal, both.identity_params(3, torch.float64)).numpy(), signal.numpy(), rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="all periodic or none"):
        ComposedWarp([first, CPAWarp(5)])
    with pytest.raises(ValueError, match="all periodic or none"):
        ComposedWarp([PiecewiseLinearWarp(4), second])


def test_gradcheck_periodic_warp():
    warp = CPAWarp(5, periodic=True)
    theta = random_params(warp, 2)
    theta[1, 0] = 2.5  # this one turns
    assert (warp.vertex_velocities(theta)[1] > 0).all()
    x = t64(clear_points(np.linspace(0, 1, 6), 7))
    assert torch.autograd.gradcheck(lambda th: warp(x, th, t=2.0), (theta.requires_grad_(),), eps=1e-7, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(lambda th: warp.forward_with_log_derivative(x, th, t=2.0)[1], (theta,), eps=1e-7, atol=1e-5, rtol=1e-4)


def test_gpu_matches_the_cpu(gpu):
    signal = torch.randn(3, 2, 64, generator=torch.Generator().manual_seed(79))
    for warp in (CPAWarp(6, periodic=True), CPAWarp(vertices=UNEQUAL, periodic=True)):
        theta = random_params(warp, dtype=torch.float32)
        theta[1, 0] = 2.5  # this one turns
        theta.requires_grad_()
        x = torch.linspace(-1, 2, 200)
        y, log_derivative = warp.forward_with_log_derivative(x, theta, t=2.0)
        (y.sum() + log_derivative.sum()).backward()
        theta_gpu = theta.detach().to(gpu).requires_grad_()
        y_gpu, log_gpu = warp.forward_with_log_derivative(x.to(gpu), theta_gpu, t=2.0)
        (y_gpu.sum() + log_gpu.sum()).backward()
        assert y_gpu.device.type == gpu
        np.testing.assert_allclose(y_gpu.detach().cpu().numpy(), y.detach().numpy(), rtol=0, atol=5e-5)
        np.testing.assert_allclose(log_gpu.detach().cpu().numpy(), log_derivative.detach().numpy(), rtol=0, atol=5e-4)
        np.testing.assert_allclose(theta_gpu.grad.cpu().numpy(), theta.grad.numpy(), rtol=5e-3, atol=5e-3)
        warped = warp.warp_signal(signal.to(gpu), theta_gpu.detach())
        np.testing.assert_allclose(warped.cpu().numpy(), warp.warp_signal(signal, theta.detach()).numpy(), rtol=0, atol=1e-3)
    # Vertices given on the call, one set per map, and series of different lengths
    warp = CPAWarp(6)
    theta = random_params(warp, dtype=torch.float32)
    vertices = F.increasing_knots(torch.randn(3, 6, generator=torch.Generator().manual_seed(80)))
    lengths = torch.tensor([40, 64, 51])
    expected = warp.warp_signal(signal, theta, lengths=lengths, vertices=vertices)
    got = warp.warp_signal(signal.to(gpu), theta.to(gpu), lengths=lengths.to(gpu), vertices=vertices.to(gpu))
    np.testing.assert_allclose(got.cpu().numpy(), expected.numpy(), rtol=0, atol=1e-3)
