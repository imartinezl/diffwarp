"""Derivatives of the flow. They all come from autograd, so what is tested is that the forward
pass is written in a way autograd differentiates correctly, including the degenerate fields."""
import numpy as np
import pytest
import torch

from cases import CASES, GRID, field, t64
from diffwarp import functional as F

EPS = 1e-6


def inputs(V, n_points=None):
    grid = GRID if n_points is None else GRID[:: max(1, GRID.size // n_points)]
    return t64(grid).requires_grad_(), field(V).requires_grad_()


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_gradcheck_in_points_and_field(case, time):
    name, V = case
    x, Vt = inputs(V, 12 if name == "many_cells" else None)
    assert torch.autograd.gradcheck(lambda x, V: F.cpa_flow(x, V, time), (x, Vt), eps=EPS, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_log_derivative_is_the_log_of_the_derivative(case, time):
    name, V = case
    x, Vt = inputs(V)
    y, log_derivative = F.cpa_flow(x, Vt, time, log_derivative=True)
    (dy_dx,) = torch.autograd.grad(y.sum(), x)
    assert (dy_dx > 0).all()
    # Compared as derivatives, not as logarithms: where the map contracts by 1e-15 the derivative
    # from autograd has no correct digits left, while the log-derivative keeps them all
    np.testing.assert_allclose(log_derivative.detach().exp().numpy()[0], dy_dx.numpy(), rtol=1e-9, atol=1e-13)
    np.testing.assert_array_equal(y.detach().numpy(), F.cpa_flow(x, Vt, time).detach().numpy())


def test_log_derivative_is_exact_under_strong_contraction():
    # One cell with slope -40: phi^t(x) = x* + (x - x*) exp(-40 t), so log dy/dx = -40 t exactly
    x, Vt = t64(GRID), field([20.0, -20.0])
    for time in (1.0, -1.0, 3.0):
        _, log_derivative = F.cpa_flow(x, Vt, time, log_derivative=True)
        np.testing.assert_allclose(log_derivative.numpy(), np.full((1, GRID.size), -40.0 * time), rtol=1e-14, atol=0)


@pytest.mark.parametrize("s,t", [(0.3, 0.5), (0.7, -0.2), (-0.4, -0.9)])
def test_log_derivatives_add_up_along_a_trajectory(case, s, t):
    # Chain rule for phi^(t + s) = phi^t o phi^s
    name, V = case
    x, Vt = t64(GRID), field(V)
    mid, first = F.cpa_flow(x, Vt, s, log_derivative=True)
    _, second = F.cpa_flow(mid, Vt, t, log_derivative=True)
    _, whole = F.cpa_flow(x, Vt, s + t, log_derivative=True)
    np.testing.assert_allclose((first + second).numpy(), whole.numpy(), rtol=1e-8, atol=1e-8)


def test_log_derivative_matches_finite_differences(case):
    name, V = case
    x, Vt = t64(GRID), field(V)
    _, log_derivative = F.cpa_flow(x, Vt, 0.8, log_derivative=True)
    fd = (F.cpa_flow(x + EPS, Vt, 0.8) - F.cpa_flow(x - EPS, Vt, 0.8)) / (2 * EPS)
    # A coarse check: the second derivative of the map jumps whenever a trajectory ends on a
    # vertex, and the finite difference is only first order there
    np.testing.assert_allclose(log_derivative.exp().numpy(), fd.numpy(), rtol=1e-4, atol=1e-7)


def test_log_derivative_of_the_inverse_is_the_opposite(case):
    name, V = case
    x, Vt = t64(GRID), field(V)
    y, forward = F.cpa_flow(x, Vt, 0.3, log_derivative=True)
    back, backward = F.cpa_flow(y, Vt, -0.3, log_derivative=True)
    np.testing.assert_allclose(backward.numpy(), -forward.numpy(), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("time", [1.0, -0.6])
def test_gradcheck_of_the_log_derivative(case, time):
    # What a normalising flow or a regulariser on the deformation differentiates
    name, V = case
    x, Vt = inputs(V, 12 if name == "many_cells" else None)
    assert torch.autograd.gradcheck(lambda x, V: F.cpa_flow(x, V, time, log_derivative=True)[1], (x, Vt), eps=EPS, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("time", [0.9, -0.5])
def test_derivative_in_time_is_the_velocity_at_the_end_point(case, time):
    # d phi^t(x) / dt = v(phi^t(x)), which also checks that the time is differentiable
    name, V = case
    x, Vt = t64(GRID), field(V)
    t = torch.tensor([time], dtype=torch.float64, requires_grad=True)
    y = F.cpa_flow(x, Vt, t)
    dy_dt = torch.autograd.functional.jacobian(lambda t: F.cpa_flow(x, Vt, t)[0], t)[:, 0]
    np.testing.assert_allclose(dy_dt.numpy(), F.cpa_velocity(y.detach(), Vt)[0].numpy(), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("time", [1.0, -0.6, 0.0])
def test_gradients_are_finite_everywhere(case, time, dtype):
    # Points on the vertices, on the zeros of the field and outside the interval; fields that are
    # zero or constant. A masked branch that divides by zero would show up here as NaN.
    name, V = case
    verts = np.linspace(0, 1, len(V))
    x = torch.tensor(np.concatenate([GRID, verts, [-0.15, 1.2]]), dtype=dtype, requires_grad=True)
    Vt = torch.tensor(V, dtype=dtype).reshape(1, -1).requires_grad_()
    t = torch.tensor([time], dtype=dtype, requires_grad=True)
    y, log_derivative = F.cpa_flow(x, Vt, t, log_derivative=True)
    (y.sum() + log_derivative.sum()).backward()
    for tensor in (y, log_derivative, x.grad, Vt.grad, t.grad):
        assert torch.isfinite(tensor).all()


def test_second_derivatives():
    # Nothing is written by hand, so higher derivatives are available too
    x, Vt = t64(GRID[::6]).requires_grad_(), field(CASES["random_free"]).requires_grad_()
    assert torch.autograd.gradgradcheck(lambda x, V: F.cpa_flow(x, V, 0.7), (x, Vt), eps=EPS, atol=1e-4, rtol=1e-3)


def test_jacobian_with_torch_func():
    x, Vt = t64(GRID), field(CASES["random_free"])
    jacobian = torch.func.jacrev(lambda V: F.cpa_flow(x, V, 0.7)[0])(Vt)[:, 0]
    reference = torch.autograd.functional.jacobian(lambda V: F.cpa_flow(x, V, 0.7)[0], Vt)[:, 0]
    np.testing.assert_allclose(jacobian.numpy(), reference.numpy(), rtol=0, atol=1e-13)
