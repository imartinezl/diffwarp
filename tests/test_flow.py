"""Values of the flow: against an independent ODE solver, and the properties it must have."""
import numpy as np
import pytest
import torch

import reference
from cases import CASES, GRID, TIMES, field, t64, vertices
from diffwarp import functional as F


def flow(V, x, t=1.0, **kwargs):
    return F.cpa_flow(t64(x), field(V), t, **kwargs)[0].numpy()


def some_vertices(verts, count=12):
    """Up to `count` vertices, the two ends among them."""
    return verts[np.unique(np.linspace(0, len(verts) - 1, count).round().astype(int))]


@pytest.mark.parametrize("time", TIMES)
def test_matches_an_independent_ode_solver(case, time):
    name, V = case
    verts = vertices(V)
    # Also points on the vertices, on the two ends and outside the interval
    x = np.sort(np.concatenate([GRID[::3], some_vertices(verts), [-0.15, 1.2]]))
    expected = reference.flow(x, verts, V, time)
    np.testing.assert_allclose(flow(V, x, time), expected, rtol=1e-10, atol=1e-11)


def test_velocity_matches_the_reference(case):
    name, V = case
    x = np.sort(np.concatenate([GRID, vertices(V), [-0.15, 1.2]]))
    got = F.cpa_velocity(t64(x), field(V))[0].numpy()
    np.testing.assert_allclose(got, reference.velocity(x, vertices(V), V), rtol=0, atol=1e-13)


def test_time_zero_is_the_identity(case):
    name, V = case
    np.testing.assert_array_equal(flow(V, GRID, 0.0), GRID)


def test_zero_field_is_the_identity():
    for time in (1.0, -2.5):
        np.testing.assert_array_equal(flow(np.zeros(7), GRID, time), GRID)


@pytest.mark.parametrize("s,t", [(0.3, 0.5), (0.7, -0.2), (-0.4, -0.9)])
def test_times_add_up(case, s, t):
    # phi^t(phi^s(x)) = phi^(t + s)(x): the maps of one field form a group
    name, V = case
    np.testing.assert_allclose(flow(V, flow(V, GRID, s), t), flow(V, GRID, s + t), rtol=1e-9, atol=1e-9)


def test_negative_time_is_the_inverse(case):
    name, V = case
    np.testing.assert_allclose(flow(V, flow(V, GRID, 0.2), -0.2), GRID, rtol=0, atol=1e-9)


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_is_increasing(case, time):
    name, V = case
    x = np.unique(np.concatenate([np.linspace(0, 1, 2001), vertices(V)]))
    assert (np.diff(flow(V, x, time)) >= -1e-15).all()


@pytest.mark.parametrize("time", [1.0, -0.6, 7.0])
def test_zero_boundary_maps_the_interval_onto_itself(case, time):
    name, V = case
    if V[0] != 0 or V[-1] != 0:
        pytest.skip("the ends of this field move")
    y = flow(V, np.linspace(0, 1, 501), time)
    assert y[0] == 0 and y[-1] == 1  # exactly: the ends do not move
    assert (y >= 0).all() and (y <= 1).all()  # exactly too


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("domain", [(0.0, 1.0), (-1.0, 0.0), (-3.0, 2.0)])
def test_strong_zero_boundary_fields_keep_every_point_inside(dtype, domain):
    # Fields with slopes of up to 200: contractions and expansions far beyond the precision.
    # Floating-point numbers are densest around zero, so that is the end where rounding shows
    xmin, xmax = domain
    rng = np.random.default_rng(22)
    V = np.zeros((64, 18))
    V[:, 1:-1] = 3.0 * (xmax - xmin) * rng.normal(size=(64, 16))
    x = torch.linspace(xmin, xmax, 1000, dtype=dtype)
    for time in (1.0, -1.0, 5.0):
        y, log_derivative = F.cpa_flow(x, torch.tensor(V, dtype=dtype), time, xmin, xmax, log_derivative=True)
        assert torch.isfinite(y).all() and torch.isfinite(log_derivative).all()
        assert (y >= xmin).all() and (y <= xmax).all()  # exactly
        assert (y[:, 0] == xmin).all() and (y[:, -1] == xmax).all()
        # Increasing, up to the rounding of the points that a contraction brings together
        assert (y[:, 1:] - y[:, :-1] >= -2 * max(1.0, -xmin, xmax) * torch.finfo(dtype).eps).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("peak", [30.0, 200.0])
def test_expansions_that_overflow_stay_finite(dtype, peak):
    # The slope of the two end cells is 4 peak = 120 or 800, and both expand: exp(120) overflows
    # in float32, exp(800) in float64 too. The ends are zeros of the field and must stay put
    V = torch.tensor([[0.0, peak, 0.5, -peak, 0.0]], dtype=dtype, requires_grad=True)
    x = torch.linspace(0, 1, 401, dtype=dtype).requires_grad_()
    for time in (1.0, -1.0):
        y, log_derivative = F.cpa_flow(x, V, time, log_derivative=True)
        assert torch.isfinite(y).all() and torch.isfinite(log_derivative).all()
        assert y[0, 0] == 0 and y[0, -1] == 1
        assert (y >= 0).all() and (y <= 1).all()
        assert (y[0, 1:] - y[0, :-1] >= -2 * torch.finfo(dtype).eps).all()
        np.testing.assert_allclose(log_derivative[0, [0, -1]].detach().numpy(), 4 * peak * time, rtol=1e-6)
        grad_x, grad_V = torch.autograd.grad(y.sum(), (x, V))
        assert not torch.isnan(grad_x).any() and not torch.isnan(grad_V).any()


def test_a_batch_is_each_element_on_its_own():
    rng = np.random.default_rng(21)
    V = t64(rng.normal(size=(4, 8)))
    x = t64(np.sort(rng.uniform(0, 1, size=(4, 30)), axis=1))
    together = F.cpa_flow(x, V, 0.8)
    for i in range(4):
        np.testing.assert_array_equal(together[i].numpy(), F.cpa_flow(x[i : i + 1], V[i : i + 1], 0.8)[0].numpy())


def test_one_grid_can_be_shared_by_the_batch():
    V = t64(np.random.default_rng(22).normal(size=(3, 6)))
    shared = F.cpa_flow(t64(GRID), V, -0.7)
    assert shared.shape == (3, GRID.size)
    np.testing.assert_array_equal(shared.numpy(), F.cpa_flow(t64(GRID).repeat(3, 1), V, -0.7).numpy())


def test_time_can_differ_between_batch_elements():
    V = t64(np.random.default_rng(23).normal(size=(4, 6)))
    times = [0.9, -0.4, 0.0, 2.0]
    for shape in ((4,), (4, 1)):
        together = F.cpa_flow(t64(GRID), V, t64(times).reshape(shape))
        for i, time in enumerate(times):
            np.testing.assert_allclose(together[i].numpy(), F.cpa_flow(t64(GRID), V[i : i + 1], time)[0].numpy(), rtol=0, atol=1e-15)


def test_any_interval_can_be_the_domain():
    xmin, xmax = -2.0, 3.0
    V = 0.8 * np.random.default_rng(24).normal(size=7)
    verts = vertices(V, xmin, xmax)
    x = np.sort(np.concatenate([np.linspace(xmin + 0.013, xmax - 0.017, 14), verts, [xmin - 0.4, xmax + 0.3]]))
    for time in (1.0, -0.6):
        np.testing.assert_allclose(flow(V, x, time, xmin=xmin, xmax=xmax), reference.flow(x, verts, V, time), rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_float32_is_close_to_float64(case, time):
    name, V = case
    x32, V32 = torch.tensor(GRID, dtype=torch.float32), torch.tensor(V, dtype=torch.float32).reshape(1, -1)
    exact = F.cpa_flow(x32.double(), V32.double(), time)  # the same rounded inputs, in float64
    got = F.cpa_flow(x32, V32, time)
    assert got.dtype == torch.float32
    np.testing.assert_allclose(got.double().numpy(), exact.numpy(), rtol=2e-5, atol=2e-6)


def test_float32_is_not_spoiled_by_a_very_slow_cell():
    # The third cell takes about 1e5 time units to cross. It must stay out of the clock of the
    # points beyond it: added to their clock, it would leave float32 with two correct digits
    V32 = torch.tensor([[1.0, 1.0, 1e-6, 1e-6, 1.0, 1.0, 1.0]], dtype=torch.float32)
    x32 = torch.linspace(0.01, 0.99, 197, dtype=torch.float32)
    for time in (0.5, -0.5):
        exact = F.cpa_flow(x32.double(), V32.double(), time)
        np.testing.assert_allclose(F.cpa_flow(x32, V32, time).double().numpy(), exact.numpy(), rtol=0, atol=2e-6)


def test_other_precisions_are_refused():
    with pytest.raises(TypeError, match="float32 and float64"):
        F.cpa_flow(torch.zeros(3, dtype=torch.float16), torch.ones(1, 4, dtype=torch.float16))
