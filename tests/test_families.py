"""What every family of warps must satisfy, and what is specific to each one."""
import numpy as np
import pytest
import torch

from cases import GRID, t64
from diffwarp import CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, nodal_basis
from diffwarp import functional as F
from families import FAMILIES, INVERSE_TOLERANCE, random_params


def test_zero_parameters_are_the_identity(family):
    name, warp, params = family
    x = t64(GRID)
    y, log_derivative = warp.forward_with_log_derivative(x, warp.identity_params(2, torch.float64))
    np.testing.assert_allclose(y.numpy(), np.tile(GRID, (2, 1)), rtol=0, atol=1e-14)
    np.testing.assert_allclose(log_derivative.numpy(), 0, rtol=0, atol=1e-13)


def test_is_increasing_and_keeps_the_ends(family):
    name, warp, params = family
    y = warp(warp.grid(1001, torch.float64), params).numpy()
    assert (np.diff(y, axis=1) >= -1e-14).all()
    assert (y[:, 0] == 0).all() and (y[:, -1] == 1).all()  # exactly


def test_inverse_undoes_forward_and_the_other_way_round(family):
    name, warp, params = family
    tolerance = INVERSE_TOLERANCE.get(name, 1e-10)
    x = t64(GRID)
    np.testing.assert_allclose(warp.inverse(warp(x, params), params).numpy(), np.tile(GRID, (3, 1)), rtol=0, atol=tolerance)
    np.testing.assert_allclose(warp(warp.inverse(x, params), params).numpy(), np.tile(GRID, (3, 1)), rtol=0, atol=tolerance)


def test_log_derivative_is_the_log_of_the_derivative(family):
    name, warp, params = family
    x = t64(GRID).requires_grad_()
    y, log_derivative = warp.forward_with_log_derivative(x, params)
    np.testing.assert_array_equal(y.detach().numpy(), warp(x, params).detach().numpy())
    for b in range(3):  # each output row depends on the shared grid: one row at a time
        (dy_dx,) = torch.autograd.grad(y[b].sum(), x, retain_graph=True)
        np.testing.assert_allclose(log_derivative[b].detach().exp().numpy(), dy_dx.numpy(), rtol=1e-9, atol=1e-12)


def test_inverse_log_derivative(family):
    # The derivative of the inverse at y is one over the derivative of the map at the point that
    # goes to y; and it is the derivative that autograd gives for inverse()
    name, warp, params = family
    y = t64(GRID).requires_grad_()
    x, log_inverse = warp.inverse_with_log_derivative(y, params)
    np.testing.assert_array_equal(x.detach().numpy(), warp.inverse(y, params).detach().numpy())
    for b in range(3):
        (dx_dy,) = torch.autograd.grad(x[b].sum(), y, retain_graph=True)
        np.testing.assert_allclose(log_inverse[b].detach().exp().numpy(), dx_dy.numpy(), rtol=1e-9, atol=1e-12)
    if name not in INVERSE_TOLERANCE:  # an exact inverse
        log_forward = warp.forward_with_log_derivative(x.detach(), params)[1]
        np.testing.assert_allclose(log_inverse.detach().numpy(), -log_forward.numpy(), rtol=0, atol=1e-9)


def test_gradcheck_forward(family):
    name, warp, params = family
    x = t64(GRID[::4]).requires_grad_()
    params = params[:2].clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda x, p: warp(x, p), (x, params), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(lambda x, p: warp.forward_with_log_derivative(x, p)[1], (x, params), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_gradcheck_inverse(family):
    name, warp, params = family
    y = t64(GRID[::4]).requires_grad_()
    params = params[:2].clone().requires_grad_()
    assert torch.autograd.gradcheck(lambda y, p: warp.inverse(y, p), (y, params), eps=1e-6, atol=1e-5, rtol=1e-4)
    assert torch.autograd.gradcheck(lambda y, p: warp.inverse_with_log_derivative(y, p)[1], (y, params), eps=1e-6, atol=1e-5, rtol=1e-4)


def test_a_batch_is_each_element_on_its_own(family):
    name, warp, params = family
    x = t64(np.sort(np.random.default_rng(12).uniform(0, 1, size=(3, 25)), axis=1))
    together = warp(x, params)
    shared = warp(x[0], params)  # one grid for the three elements
    for b in range(3):
        np.testing.assert_allclose(together[b].numpy(), warp(x[b : b + 1], params[b : b + 1])[0].numpy(), rtol=0, atol=1e-15)
        np.testing.assert_allclose(shared[b].numpy(), warp(x[:1], params[b : b + 1])[0].numpy(), rtol=0, atol=1e-15)


def test_float32_is_close_to_float64(family):
    name, warp, params = family
    x32, p32 = torch.tensor(GRID, dtype=torch.float32), params.float()
    y32, log32 = warp.forward_with_log_derivative(x32, p32)
    y64, log64 = warp.forward_with_log_derivative(x32.double(), p32.double())
    assert y32.dtype == log32.dtype == torch.float32
    np.testing.assert_allclose(y32.double().numpy(), y64.numpy(), rtol=0, atol=2e-5)
    np.testing.assert_allclose(log32.double().numpy(), log64.numpy(), rtol=0, atol=2e-4)


def test_warp_signal(family):
    name, warp, params = family
    signal = torch.sin(7 * warp.grid(120, torch.float64)).repeat(3, 2, 1)  # [3, 2 channels, 120]
    same = warp.warp_signal(signal, warp.identity_params(3, torch.float64))
    np.testing.assert_allclose(same.numpy(), signal.numpy(), rtol=0, atol=1e-12)
    warped = warp.warp_signal(signal, params, n_points=50)
    assert warped.shape == (3, 2, 50)
    expected = torch.sin(7 * warp(warp.grid(50, torch.float64), params))
    np.testing.assert_allclose(warped[:, 0].numpy(), expected.numpy(), rtol=0, atol=2e-3)  # linear interpolation


@pytest.mark.parametrize(
    "build,error,match",
    [
        (lambda w, x, p: w(x, p[:, :-1]), ValueError, "must be \\[n_batch"),
        (lambda w, x, p: w(x.repeat(2, 1), p), ValueError, "x must be"),
        (lambda w, x, p: w(x.float(), p), TypeError, "both be float32 or both float64"),
        (lambda w, x, p: w(x, p * float("nan")), ValueError, "finite"),
        (lambda w, x, p: w.inverse(x * float("inf"), p), ValueError, "finite"),
        (lambda w, x, p: w.forward_with_log_derivative(x.numpy(), p), TypeError, "must be tensors"),
    ],
)
def test_bad_inputs_are_refused(family, build, error, match):
    name, warp, params = family
    with pytest.raises(error, match=match):
        build(warp, t64(GRID), params)


def test_domain_must_be_an_interval(family):
    name, warp, params = family
    with pytest.raises(ValueError, match="domain"):
        FAMILIES[name](domain=(2.0, 2.0))
    assert "n_params=%d" % warp.n_params in repr(warp)


@pytest.mark.parametrize("name", ["piecewise_linear", "rational_quadratic", "rational_quadratic_fixed_ends"])
def test_the_domain_only_rescales_the_map(name):
    # With the same parameters, the map on [a, b] is the map on [0, 1] carried by the affine change
    unit, other = FAMILIES[name](), FAMILIES[name](domain=(-1.0, 3.0))
    params = random_params(unit)
    u = t64(GRID)
    y, log_derivative = other.forward_with_log_derivative(-1.0 + 4.0 * u, params)
    y_unit, log_unit = unit.forward_with_log_derivative(u, params)
    np.testing.assert_allclose(y.numpy(), -1.0 + 4.0 * y_unit.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(log_derivative.numpy(), log_unit.numpy(), rtol=0, atol=1e-12)
    outside = t64([-1.5, -1.0, 3.0, 4.2])
    np.testing.assert_array_equal(other(outside, params).numpy(), outside.repeat(3, 1).numpy())  # identity outside


def test_gpu_matches_the_cpu(family, gpu):
    name, warp, params = family
    params = params.float().requires_grad_()
    x = torch.linspace(0, 1, 200)
    y, log_derivative = warp.forward_with_log_derivative(x, params)
    (y.sum() + log_derivative.sum()).backward()
    on_gpu = FAMILIES[name]().to(gpu)
    params_gpu = params.detach().to(gpu).requires_grad_()
    y_gpu, log_gpu = on_gpu.forward_with_log_derivative(x.to(gpu), params_gpu)
    assert y_gpu.device.type == log_gpu.device.type == gpu
    (y_gpu.sum() + log_gpu.sum()).backward()
    np.testing.assert_allclose(y_gpu.detach().cpu().numpy(), y.detach().numpy(), rtol=0, atol=2e-5)
    np.testing.assert_allclose(log_gpu.detach().cpu().numpy(), log_derivative.detach().numpy(), rtol=0, atol=2e-4)
    np.testing.assert_allclose(params_gpu.grad.cpu().numpy(), params.grad.numpy(), rtol=2e-3, atol=2e-3)


# ---------------------------------------------------------------- piecewise linear


def test_piecewise_linear_goes_through_its_knots():
    warp = PiecewiseLinearWarp(8)
    params = random_params(warp)
    Y = warp.knot_values(params)
    assert Y.shape == (3, 9) and (Y[:, 0] == 0).all() and (Y[:, -1] == 1).all()
    assert (Y[:, 1:] > Y[:, :-1]).all()
    np.testing.assert_array_equal(warp(warp.grid(9, torch.float64), params).numpy(), Y.numpy())
    # Straight between two knots
    mid = warp(t64([0.0625 + 0.125 * k for k in range(8)]), params)
    np.testing.assert_allclose(mid.numpy(), 0.5 * (Y[:, 1:] + Y[:, :-1]).numpy(), rtol=0, atol=1e-15)


def test_piecewise_linear_slopes_have_a_floor():
    warp = PiecewiseLinearWarp(6, min_slope=1e-3)
    params = t64([[60.0, -60.0, 0.0, 0.0, -60.0, 60.0]])
    y, log_derivative = warp.forward_with_log_derivative(warp.grid(200, torch.float64), params)
    assert torch.isfinite(log_derivative).all() and log_derivative.min() >= np.log(1e-3) - 1e-9
    x = t64(GRID)
    np.testing.assert_allclose(warp(warp.inverse(x, params), params).numpy()[0], GRID, rtol=0, atol=1e-10)
    with pytest.raises(ValueError):
        PiecewiseLinearWarp(1)
    with pytest.raises(ValueError):
        PiecewiseLinearWarp(4, min_slope=1.0)


# ---------------------------------------------------------------- rational-quadratic splines


@pytest.mark.parametrize("free_ends", [True, False])
def test_rational_quadratic_has_the_knots_and_derivatives_it_is_given(free_ends):
    warp = RationalQuadraticWarp(5, free_ends=free_ends)
    assert warp.n_params == (16 if free_ends else 14)
    params = random_params(warp)
    X, Y, D = warp.knots(params)
    for knots in (X, Y):
        assert knots.shape == (3, 6) and (knots[:, 0] == 0).all() and (knots[:, -1] == 1).all()
        assert (knots[:, 1:] > knots[:, :-1]).all()
    assert (D > 0).all() and D.shape == (3, 6)
    if not free_ends:
        assert (D[:, 0] == 1).all() and (D[:, -1] == 1).all()
    np.testing.assert_allclose(warp(X, params).numpy(), Y.numpy(), rtol=0, atol=1e-14)
    # The derivative at each knot, from either side, is the one prescribed: the map is C1
    for side in (-1e-9, 1e-9):
        x = (X[:, 1:-1] + side).requires_grad_()
        (dy_dx,) = torch.autograd.grad(warp(x, params).sum(), x)
        np.testing.assert_allclose(dy_dx.numpy(), D[:, 1:-1].numpy(), rtol=1e-6, atol=0)
    for x, expected in ((X[:, :1] + 1e-9, D[:, :1]), (X[:, -1:] - 1e-9, D[:, -1:])):
        x = x.clone().requires_grad_()
        (dy_dx,) = torch.autograd.grad(warp(x, params).sum(), x)
        np.testing.assert_allclose(dy_dx.numpy(), expected.numpy(), rtol=1e-6, atol=0)


def test_rational_quadratic_is_a_quotient_of_quadratics_in_each_bin():
    # In one bin, y(x) (s + c xi (1 - xi)) is a quadratic in xi: its third differences vanish
    X = t64([[0.0, 0.4, 1.0]])
    Y = t64([[0.0, 0.7, 1.0]])
    D = t64([[0.5, 2.0, 0.3]])
    xi = torch.linspace(0.05, 0.95, 7, dtype=torch.float64)
    y, _ = F.rational_quadratic(0.4 * xi, X, Y, D)
    s = 0.7 / 0.4
    numerator = (y[0] * (s + (0.5 + 2.0 - 2 * s) * xi * (1 - xi))).numpy()
    np.testing.assert_allclose(np.diff(numerator, n=3), 0, rtol=0, atol=1e-13)


def test_rational_quadratic_with_extreme_parameters_stays_finite():
    warp = RationalQuadraticWarp(4)
    rng = np.random.default_rng(13)
    params = t64(30.0 * rng.normal(size=(5, warp.n_params)))
    x = warp.grid(300, torch.float64)
    y, log_derivative = warp.forward_with_log_derivative(x, params)
    assert torch.isfinite(y).all() and torch.isfinite(log_derivative).all()
    assert (y[:, 1:] >= y[:, :-1]).all()
    np.testing.assert_allclose(warp(warp.inverse(x, params), params).numpy(), x.repeat(5, 1).numpy(), rtol=0, atol=1e-9)
    with pytest.raises(ValueError):
        RationalQuadraticWarp(1)


# ---------------------------------------------------------------- numerical integration


@pytest.mark.parametrize("method,order,final", [("rk4", 2.0, 1e-5), ("euler", 1.0, 5e-2)])
def test_numerical_integration_converges_to_the_closed_form(method, order, final):
    exact_warp = CPAWarp(8)
    theta = random_params(exact_warp)
    x = t64(GRID)
    exact = exact_warp(x, theta, t=0.8)
    errors = [float((NumericCPAWarp(8, n_steps=n, method=method)(x, theta, t=0.8) - exact).abs().max()) for n in (10, 20, 40, 80, 160)]
    assert all(later < earlier for earlier, later in zip(errors, errors[1:]))
    assert errors[-1] < final
    # Observed order of convergence. The field has kinks at the vertices, so Runge-Kutta 4 is not
    # of order 4 here: this only checks that it is at least of order `order` - 0.5
    assert np.log2(errors[0] / errors[-1]) / 4 > order - 0.5


def test_numerical_integration_says_when_it_stops_being_increasing():
    # One Euler step of length 1 on a field with slope -20 folds the interval over itself
    velocities = nodal_basis(1, zero_boundary=False, dtype=torch.float64)  # the parameters are the two end velocities
    warp = NumericCPAWarp(1, n_steps=1, method="euler", basis=velocities)
    theta = t64([[10.0, -10.0]])
    y, log_derivative = warp.forward_with_log_derivative(t64([0.2, 0.4, 0.6]), theta)
    assert (np.diff(y.numpy()[0]) < 0).all()
    assert torch.isnan(log_derivative).all()
    # ... while the closed form contracts by exp(-20) and stays increasing
    y_exact, log_exact = CPAWarp(1, basis=velocities).forward_with_log_derivative(t64([0.2, 0.4, 0.6]), theta)
    assert (np.diff(y_exact.numpy()[0]) > 0).all()
    np.testing.assert_allclose(log_exact.numpy(), -20.0, rtol=1e-14)


def test_numerical_integration_arguments():
    with pytest.raises(ValueError, match="method"):
        NumericCPAWarp(4, method="heun")
    with pytest.raises(ValueError, match="n_steps"):
        NumericCPAWarp(4, n_steps=0)
    with pytest.raises(ValueError, match="method"):
        F.cpa_flow_numeric(t64(GRID), t64([[0.1, 0.2]]), method="heun")
    assert "n_steps=7" in repr(NumericCPAWarp(4, n_steps=7))


def test_gradient_of_the_numerical_log_derivative_does_not_converge():
    """A known limit of numerical integration, kept here as a fact: with more steps the
    log-derivative of the numerical flow goes to that of the flow, and its gradient with respect
    to the parameters does not. The slope of the field jumps between cells, and the steps do
    not see how the moment of the jump moves with the parameters; the closed form does."""
    torch.manual_seed(0)
    exact = CPAWarp(16)
    theta = (0.05 * torch.randn(1, exact.n_params, dtype=torch.float64)).requires_grad_(True)
    x = torch.rand(1, 4000, dtype=torch.float64)

    def mean_log_derivative(warp, params):
        return warp.forward_with_log_derivative(x, params)[1].mean()

    (reference,) = torch.autograd.grad(mean_log_derivative(exact, theta), theta)
    by_differences = torch.zeros_like(reference)
    for j in range(exact.n_params):
        step = torch.zeros_like(theta)
        step[0, j] = 1e-6
        with torch.no_grad():
            by_differences[0, j] = (mean_log_derivative(exact, theta + step) - mean_log_derivative(exact, theta - step)) / 2e-6
    torch.testing.assert_close(reference, by_differences, rtol=1e-5, atol=1e-6)

    value_errors, gradient_errors = [], []
    for n_steps in (10, 100):
        numeric = NumericCPAWarp(16, n_steps=n_steps)
        value = mean_log_derivative(numeric, theta)
        (gradient,) = torch.autograd.grad(value, theta)
        value_errors.append(float((value - mean_log_derivative(exact, theta)).detach().abs()))
        gradient_errors.append(float((gradient - reference).norm() / reference.norm()))
    assert value_errors[1] < 0.5 * value_errors[0]
    assert min(gradient_errors) > 0.2 and abs(gradient_errors[1] - gradient_errors[0]) < 0.05
