"""Same numbers as difw, the library this one grew out of, when given the same basis.

difw's NumPy backend (float64) is the oracle. Skipped when difw is not importable.
"""
import numpy as np
import pytest
import torch

from cases import GRID, TIMES, t64
from diffwarp import CPAWarp, basis_from_affine

difw = pytest.importorskip("difw")

SETUPS = [(5, True, 1.0), (8, False, 0.4), (6, True, 3.0), (16, True, 1.0), (3, False, 1.0)]  # cells, zero boundary, scale


@pytest.fixture(params=SETUPS, ids=lambda s: "nc%d-%s-x%g" % (s[0], "zero" if s[1] else "free", s[2]))
def pair(request):
    nc, zero_boundary, scale = request.param
    T = difw.Cpab(nc, backend="numpy", zero_boundary=zero_boundary)
    warp = CPAWarp(nc, zero_boundary, basis=basis_from_affine(np.asarray(T.params.B, dtype=np.float64)))
    theta = scale * np.random.default_rng(7).normal(size=(2, T.params.d))
    return T, warp, theta


def test_same_number_of_parameters_as_the_nodal_basis(pair):
    T, warp, theta = pair
    assert warp.n_params == T.params.d == CPAWarp(warp.n_cells, warp.zero_boundary).n_params
    assert warp.zero_boundary == T.params.zero_boundary
    if warp.zero_boundary:  # exactly zero, so that the ends are exactly fixed
        assert (warp.basis[0] == 0).all() and (warp.basis[-1] == 0).all()
        ends = warp(t64([0.0, 1.0]), t64(theta), t=5.0)
        assert (ends[:, 0] == 0).all() and (ends[:, 1] == 1).all()


@pytest.mark.parametrize("time", TIMES)
def test_same_values(pair, time):
    T, warp, theta = pair
    expected = T.transform_grid(GRID, theta, time=time)
    np.testing.assert_allclose(warp(t64(GRID), t64(theta), t=time).numpy(), expected, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(warp.velocity(t64(GRID), t64(theta)).numpy(), T.calc_velocity(GRID, theta), rtol=0, atol=1e-12)


@pytest.mark.parametrize("time", [1.0, 0.45, -0.6])
def test_same_derivatives(pair, time):
    T, warp, theta = pair
    x = t64(GRID)
    # d phi / d theta [n_batch, n_points, d]: difw has it in closed form, here it is autograd
    jacobian = torch.autograd.functional.jacobian(lambda th: warp(x, th, t=time), t64(theta))
    ours = torch.stack([jacobian[b, :, b, :] for b in range(theta.shape[0])])
    np.testing.assert_allclose(ours.numpy(), T.gradient_grid(GRID, theta, time=time), rtol=1e-9, atol=1e-10)
    # d phi / d x [n_batch, n_points]: here it is the exponential of the exact log-derivative
    _, log_derivative = warp.forward_with_log_derivative(x, t64(theta), t=time)
    np.testing.assert_allclose(log_derivative.exp().numpy(), T.gradient_space(GRID, theta, time=time), rtol=1e-9, atol=1e-10)
