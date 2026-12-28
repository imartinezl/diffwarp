"""The public interface: CPAWarp, its bases, its checks, signals, devices and torch.compile."""
import numpy as np
import pytest
import torch

import diffwarp
from cases import GRID, t64
from diffwarp import CPAWarp, basis_from_affine, nodal_basis, step_basis
from diffwarp import functional as F


def random_theta(warp, n_batch=3, seed=0, dtype=torch.float64, scale=1.0):
    return torch.tensor(scale * np.random.default_rng(seed).normal(size=(n_batch, warp.n_params)), dtype=dtype)


@pytest.mark.parametrize("zero_boundary", [True, False])
def test_nodal_basis(zero_boundary):
    basis = nodal_basis(6, zero_boundary)
    assert basis.shape == (7, 5 if zero_boundary else 7) and basis.dtype == torch.float32
    assert nodal_basis(6, zero_boundary, dtype=torch.float64).dtype == torch.float64
    warp = CPAWarp(6, basis=basis)
    assert warp.zero_boundary == zero_boundary
    theta = random_theta(warp)
    V = warp.vertex_velocities(theta)
    if zero_boundary:
        assert (V[:, 0] == 0).all() and (V[:, -1] == 0).all()
        np.testing.assert_array_equal(V[:, 1:-1].numpy(), theta.numpy())
    else:
        np.testing.assert_array_equal(V.numpy(), theta.numpy())
    # The parameters are the velocities at the vertices, exactly
    np.testing.assert_array_equal(warp.velocity(warp.grid(7, torch.float64), theta).numpy(), V.numpy())


def test_nodal_basis_needs_enough_cells():
    with pytest.raises(ValueError):
        nodal_basis(1, zero_boundary=True)
    assert nodal_basis(1, zero_boundary=False).shape == (2, 2)


def test_step_basis_gives_the_fields_of_the_nodal_one():
    basis = step_basis(6, dtype=torch.float64)
    assert basis.shape == (7, 5) and torch.linalg.matrix_rank(basis) == 5
    assert (basis[0] == 0).all() and (basis[-1] == 0).all()  # exactly: the ends do not move
    # The parameter of vertex 2: a step up at that vertex, minus the ramp k / 6
    np.testing.assert_allclose(basis[:, 1].numpy(), [0, -1 / 6, 4 / 6, 3 / 6, 2 / 6, 1 / 6, 0], rtol=0, atol=1e-15)
    # The same warp as the nodal basis gives for the vertex velocities of these parameters
    theta = t64(0.3 * np.random.default_rng(41).normal(size=(3, 5)))
    stepped, nodal = CPAWarp(6, basis=basis), CPAWarp(6, basis=nodal_basis(6))
    assert stepped.zero_boundary and stepped.n_params == 5
    x = t64(GRID)
    np.testing.assert_array_equal(stepped(x, theta).numpy(), nodal(x, stepped.vertex_velocities(theta)[:, 1:-1]).numpy())
    assert step_basis(6).dtype == torch.float32 and (step_basis(6)[-1] == 0).all()
    with pytest.raises(ValueError):
        step_basis(1)


def test_step_basis_with_free_ends_starts_with_a_translation():
    basis = step_basis(3, zero_boundary=False, dtype=torch.float64)
    np.testing.assert_array_equal(basis.numpy(), [[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]])
    assert step_basis(1, zero_boundary=False).shape == (2, 2)


@pytest.mark.parametrize("zero_boundary", [True, False])
def test_the_default_basis_is_the_step_basis_in_the_precision_of_the_parameters(zero_boundary):
    warp = CPAWarp(6, zero_boundary)
    assert warp.basis is None and not warp.state_dict()  # nothing to store or to move
    assert warp.n_params == (5 if zero_boundary else 7)
    for dtype in (torch.float32, torch.float64):
        expected = step_basis(6, zero_boundary, dtype=dtype)
        assert warp.basis_matrix(dtype).dtype == dtype and torch.equal(warp.basis_matrix(dtype), expected)
        theta = random_theta(warp, dtype=dtype, scale=0.3)
        x = torch.tensor(GRID, dtype=dtype)
        np.testing.assert_array_equal(warp(x, theta).numpy(), CPAWarp(6, basis=expected)(x, theta).numpy())
    assert CPAWarp(6, basis=nodal_basis(6)).basis_matrix(torch.float64).dtype == torch.float64


def test_basis_from_affine_coefficients():
    # Two cells on [0, 1]: fields with vertex values (1, 0, 0), (0, 1, 0), (0, 0, 1)
    h = 0.5
    V = np.eye(3)
    a = (V[1:] - V[:-1]) / h  # [cell, field]
    b = V[:-1] - a * np.array([[0.0], [0.5]])
    B = np.stack([a[0], b[0], a[1], b[1]])  # rows a_0, b_0, a_1, b_1
    np.testing.assert_allclose(basis_from_affine(B).numpy(), V, rtol=0, atol=1e-15)
    B[3] += 0.1  # the second cell no longer meets the first at the vertex
    with pytest.raises(ValueError, match="not continuous"):
        basis_from_affine(B)
    with pytest.raises(ValueError, match=r"\[2 nc, d\]"):
        basis_from_affine(np.zeros((3, 2)))


def test_forward_inverse_and_log_derivative_agree():
    warp = CPAWarp(8)
    theta, x = random_theta(warp, scale=0.3), t64(GRID)  # mild, so that inverting is well conditioned
    y = warp(x, theta)
    np.testing.assert_array_equal(y.numpy(), F.cpa_flow(x, warp.vertex_velocities(theta)).numpy())
    np.testing.assert_allclose(warp.inverse(y, theta).numpy(), np.tile(GRID, (3, 1)), rtol=0, atol=1e-10)
    y2, log_derivative = warp.forward_with_log_derivative(x, theta, t=0.5)
    np.testing.assert_array_equal(y2.numpy(), warp(x, theta, t=0.5).numpy())
    assert log_derivative.shape == y2.shape
    # Powers: applying the half-time map twice is the map itself
    np.testing.assert_allclose(warp(y2, theta, t=0.5).numpy(), y.numpy(), rtol=0, atol=1e-12)
    # A tensor of times is negated by inverse() too
    t = t64([0.3, -0.2, 1.0])
    np.testing.assert_allclose(warp.inverse(warp(x, theta, t), theta, t).numpy(), np.tile(GRID, (3, 1)), rtol=0, atol=1e-10)


def test_identity_parameters_and_grid():
    warp = CPAWarp(5, domain=(-1.0, 2.0))
    theta = warp.identity_params(4, dtype=torch.float64)
    assert theta.shape == (4, warp.n_params)
    grid = warp.grid(11, dtype=torch.float64)
    assert grid[0] == -1.0 and grid[-1] == 2.0
    np.testing.assert_array_equal(warp(grid, theta).numpy(), grid.repeat(4, 1).numpy())
    assert "n_cells=5" in repr(warp)


def test_a_custom_basis_is_used():
    basis = torch.tensor([[0.0], [1.0], [0.0]])  # one parameter: the velocity of the middle vertex
    warp = CPAWarp(2, basis=basis)
    assert warp.n_params == 1
    y = warp(t64([0.5]), t64([[0.2]]), t=1.0)
    # From the middle vertex the point enters the second cell, where v goes from 0.2 to 0 (slope -0.4):
    # x(t) = 0.5 + 0.2 (exp(-0.4 t) - 1) / -0.4
    np.testing.assert_allclose(y.numpy(), [[0.5 + 0.5 * (1 - np.exp(-0.4))]], rtol=0, atol=1e-15)
    assert warp.zero_boundary and not CPAWarp(2, basis=torch.eye(3)).zero_boundary
    with pytest.raises(ValueError, match="basis must be"):
        CPAWarp(3, basis=basis)


@pytest.mark.parametrize(
    "build,error,match",
    [
        (lambda w, x, th: w(x, th[:, :-1]), ValueError, "theta must be"),
        (lambda w, x, th: w(x, th[0]), ValueError, "theta must be"),
        (lambda w, x, th: w(x.repeat(2, 1), th), ValueError, "x must be"),
        (lambda w, x, th: w(x.float(), th), TypeError, "both be float32 or both float64"),
        (lambda w, x, th: w(x.long(), th), TypeError, "both be float32 or both float64"),
        (lambda w, x, th: w(x.numpy(), th), TypeError, "must be tensors"),
        (lambda w, x, th: w(x, th * float("nan")), ValueError, "finite"),
        (lambda w, x, th: w(x * float("inf"), th), ValueError, "finite"),
        (lambda w, x, th: w(x, th, t=float("nan")), ValueError, "t must be finite"),
        (lambda w, x, th: w(x, th, t=torch.ones(2)), ValueError, "one value per map"),
        (lambda w, x, th: w.velocity(x, th[:, :-1]), ValueError, "theta must be"),
    ],
)
def test_bad_inputs_are_refused_with_a_message(build, error, match):
    warp = CPAWarp(6)
    with pytest.raises(error, match=match):
        build(warp, t64(GRID), random_theta(warp))


def test_bad_construction_is_refused():
    with pytest.raises(ValueError, match="domain"):
        CPAWarp(4, domain=(1.0, 1.0))
    with pytest.raises(ValueError):
        CPAWarp(1)


def test_validation_can_be_switched_off():
    warp = CPAWarp(6, validate=False)
    theta = random_theta(warp)
    assert torch.isnan(warp(t64(GRID), theta * float("nan"))).all()


def test_a_basis_that_is_given_travels_with_the_module():
    warp = CPAWarp(6, basis=nodal_basis(6, dtype=torch.float64))
    assert "basis" in warp.state_dict()
    theta32 = random_theta(warp, dtype=torch.float32)
    assert warp.float()(torch.tensor(GRID, dtype=torch.float32), theta32).dtype == torch.float32


def test_warp_signal_reads_the_signal_at_the_warped_positions():
    warp = CPAWarp(4, zero_boundary=False)
    length = 201
    grid = warp.grid(length, dtype=torch.float64)
    signal = torch.stack([torch.sin(6 * grid), grid**2])[None]  # [1, 2 channels, length]
    np.testing.assert_allclose(warp.warp_signal(signal, warp.identity_params(1, torch.float64)).numpy(), signal.numpy(), rtol=0, atol=1e-13)
    # With free ends the first parameter is a constant field. Velocity 0.1 moves every point by
    # 0.1: the output is the signal read 0.1 later
    translation = torch.zeros(1, warp.n_params, dtype=torch.float64)
    translation[0, 0] = 0.1
    shifted = warp.warp_signal(signal, translation, n_points=51)
    assert shifted.shape == (1, 2, 51)
    x = (warp.grid(51, dtype=torch.float64) + 0.1).clamp(max=1.0)
    np.testing.assert_allclose(shifted[0, 1].numpy(), (x**2).numpy(), rtol=0, atol=1e-4)  # linear interpolation
    np.testing.assert_allclose(shifted[0, 0].numpy(), torch.sin(6 * x).numpy(), rtol=0, atol=1e-3)


def test_training_loop_aligns_a_shifted_signal():
    # End to end: recover by gradient descent the warp that undoes a known one
    torch.manual_seed(0)
    warp = CPAWarp(8)
    grid = warp.grid(200, dtype=torch.float64)
    template = torch.exp(-((grid - 0.5) ** 2) / 0.01)[None]
    true_theta = 0.3 * torch.randn(1, warp.n_params, dtype=torch.float64)
    observed = warp.warp_signal(template, true_theta)
    theta = warp.identity_params(1, torch.float64).requires_grad_()
    optimiser = torch.optim.Adam([theta], lr=0.05)
    start = float(((observed - template) ** 2).mean())
    for _ in range(200):
        optimiser.zero_grad()
        loss = ((warp.warp_signal(template, theta) - observed) ** 2).mean()
        loss.backward()
        optimiser.step()
    assert loss.item() < 1e-3 * start


def test_gpu_matches_the_cpu(gpu):
    warp = CPAWarp(16)
    theta = (0.2 * random_theta(warp, n_batch=4, dtype=torch.float32)).requires_grad_()
    x = torch.linspace(0, 1, 300)
    y, log_derivative = warp.forward_with_log_derivative(x, theta)
    (y.sum() + log_derivative.sum()).backward()
    on_gpu = warp.to(gpu)
    theta_gpu = theta.detach().to(gpu).requires_grad_()
    y_gpu, log_derivative_gpu = on_gpu.forward_with_log_derivative(x.to(gpu), theta_gpu)
    (y_gpu.sum() + log_derivative_gpu.sum()).backward()
    np.testing.assert_allclose(y_gpu.detach().cpu().numpy(), y.detach().numpy(), rtol=0, atol=1e-5)
    np.testing.assert_allclose(log_derivative_gpu.detach().cpu().numpy(), log_derivative.detach().numpy(), rtol=0, atol=1e-4)
    np.testing.assert_allclose(theta_gpu.grad.cpu().numpy(), theta.grad.numpy(), rtol=1e-3, atol=1e-3)
    with pytest.raises(ValueError, match="same device"):
        on_gpu(x.to(gpu), theta)
    # A basis that is given lives on the device of the module
    with pytest.raises(ValueError, match="same device"):
        CPAWarp(16, basis=nodal_basis(16)).to(gpu)(x, theta)
    assert CPAWarp(16, basis=nodal_basis(16)).to(gpu).identity_params(2).device.type == gpu
    assert on_gpu.grid(5, device=gpu).device.type == gpu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="float64 on a GPU needs an NVIDIA one")
def test_nvidia_gpu_in_float64_matches_the_cpu():
    warp = CPAWarp(16)
    theta = random_theta(warp, n_batch=4).requires_grad_()
    x = torch.linspace(0, 1, 300, dtype=torch.float64)
    y, log_derivative = warp.forward_with_log_derivative(x, theta)
    (y.sum() + log_derivative.sum()).backward()
    theta_gpu = theta.detach().cuda().requires_grad_()
    y_gpu, log_derivative_gpu = warp.forward_with_log_derivative(x.cuda(), theta_gpu)
    (y_gpu.sum() + log_derivative_gpu.sum()).backward()
    np.testing.assert_allclose(y_gpu.detach().cpu().numpy(), y.detach().numpy(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(log_derivative_gpu.detach().cpu().numpy(), log_derivative.detach().numpy(), rtol=0, atol=1e-11)
    np.testing.assert_allclose(theta_gpu.grad.cpu().numpy(), theta.grad.numpy(), rtol=1e-9, atol=1e-9)


@pytest.mark.slow
def test_torch_compile_gives_the_same_result():
    warp = CPAWarp(16)
    theta = (0.5 * random_theta(warp, n_batch=4, dtype=torch.float32)).requires_grad_()
    x = torch.linspace(0, 1, 300)
    compiled = torch.compile(warp)
    y = compiled(x, theta)
    np.testing.assert_allclose(y.detach().numpy(), warp(x, theta).detach().numpy(), rtol=0, atol=1e-6)
    (grad,) = torch.autograd.grad(y.sum(), theta)
    (expected,) = torch.autograd.grad(warp(x, theta).sum(), theta)
    np.testing.assert_allclose(grad.numpy(), expected.numpy(), rtol=1e-4, atol=1e-5)


def test_public_names():
    families = {"CPAWarp", "NumericCPAWarp", "PiecewiseLinearWarp", "QuadraticWarp", "RationalQuadraticWarp", "ComposedWarp"}
    others = {"BoxWarp", "SimplexWarp", "TriangleWarp", "Warp", "basis_from_affine", "box", "functional", "losses", "nodal_basis", "quadratic", "simplex", "step_basis", "triangle"}
    assert set(diffwarp.__all__) == families | others
    assert all(issubclass(getattr(diffwarp, name), diffwarp.Warp) for name in families)
