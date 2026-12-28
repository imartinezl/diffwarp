"""The log-determinant of the fixed steps on triangles and tetrahedra against that of the exact flow.

The exact flow is `triangle_flow` in the plane and, in space, the independent tracer of
`simplex_reference` (SciPy DOP853 one tetrahedron at a time; its gradient by central differences).
With the crossing term the value converges as the square of the step and the gradient with respect
to the parameters as the step. Without it the value converges too, but the gradient stays biased
whatever the number of steps: the time a point spends in each piece is a whole number of steps, so
the sum has no term for how that time changes with the parameters.

The gradient error is uneven: a few points that pass near a vertex, or cross a face at a shallow
angle, carry most of it, and their error goes up and down with where the steps fall. The tests
therefore look at the median over points and at ratios between step counts a factor 8 apart, with
margins measured over several seeds, rather than at any single point.
"""
import functools

import numpy as np
import pytest
import torch

from diffwarp import SimplexWarp
from diffwarp.simplex import simplex_flow
from diffwarp.triangle import triangle_flow
from families import kernel_missing
from simplex_reference import Mesh, exact_flow, exact_gradient

D = torch.float64
SHAPES = [(3, 3), (2, 2, 2)]
IDS = ["triangles", "tetrahedra"]
N_POINTS = 60
COARSE, FINE = 13, 104  # a factor 8 apart


@pytest.fixture
def compiled():
    if kernel_missing():
        pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())


def field(n_cells, seed, scale=0.25):
    """Parameters [n_params] and points [N_POINTS, d] in NumPy. With 0.25 the time of the coarse
    step times the largest row sum of a Jacobian is about 0.5 in the plane and 0.3 in space."""
    rng = np.random.default_rng(100 + seed)
    theta = scale * rng.standard_normal(SimplexWarp(n_cells).n_params)
    return theta, 0.01 + 0.98 * rng.random((N_POINTS, len(n_cells)))


@functools.lru_cache(maxsize=None)
def exact(n_cells, seed, t):
    """(log-determinant [N], its gradient [N, n_params]) of the exact flow, for each point."""
    theta, points = field(n_cells, seed)
    warp = SimplexWarp(n_cells)
    if len(n_cells) == 2:
        th = torch.tensor(theta).expand(len(points), -1).clone().requires_grad_(True)
        _, ld = triangle_flow(torch.tensor(points)[:, None], warp.velocities(th), n_cells, t=t)
        (g,) = torch.autograd.grad(ld.sum(), th)
        return ld[:, 0].detach().numpy(), g.numpy()
    V = warp.velocities(torch.tensor(theta)[None])[0].numpy()
    return exact_flow(n_cells, V, points, t)[1], exact_gradient(n_cells, warp, theta, points, t)


def stepped(n_cells, seed, t, n_steps, crossing_term=True, step="exp", gradient="autograd", dtype=D):
    """(log-determinant [N], its gradient [N, n_params]) of the fixed steps, for each point: one map
    per point, with the same parameters, so that the gradient of the sum is that of each point."""
    theta, points = field(n_cells, seed)
    th = torch.tensor(theta, dtype=dtype).expand(len(points), -1).clone().requires_grad_(True)
    _, ld = simplex_flow(torch.tensor(points, dtype=dtype)[:, None], SimplexWarp(n_cells).velocities(th), n_cells, t=t,
                         n_steps=n_steps, step=step, gradient=gradient, log_determinant=True, crossing_term=crossing_term)
    (g,) = torch.autograd.grad(ld.sum(), th)
    return ld[:, 0].detach().double().numpy(), g.double().numpy()


def errors(found, reference):
    """(mean absolute error of the value, median over points of the relative error of the gradient,
    relative error of the gradient of the sum over points)."""
    (ld, g), (ld_ref, g_ref) = found, reference
    per_point = np.linalg.norm(g - g_ref, axis=1) / np.linalg.norm(g_ref, axis=1)
    summed = np.linalg.norm(g.sum(0) - g_ref.sum(0)) / np.linalg.norm(g_ref.sum(0))
    return np.abs(ld - ld_ref).mean(), np.median(per_point), summed


def test_the_tracer_is_the_exact_flow_in_the_plane():
    """The reference used in space, checked where there is an exact flow in the library."""
    n_cells = (3, 3)
    theta, points = field(n_cells, 0)
    V = SimplexWarp(n_cells).velocities(torch.tensor(theta)[None])
    x_ref, ld_ref = exact_flow(n_cells, V[0].numpy(), points[:20], -0.7)
    y, ld = triangle_flow(torch.tensor(points[:20])[None], V, n_cells, t=-0.7)
    np.testing.assert_allclose(x_ref, y[0].numpy(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(ld_ref, ld[0].numpy(), rtol=0, atol=1e-10)
    g_ref = exact_gradient(n_cells, SimplexWarp(n_cells), theta, points[:20], -0.7).sum(0)
    g = exact(n_cells, 0, -0.7)[1][:20].sum(0)
    assert np.linalg.norm(g_ref - g) < 1e-6 * np.linalg.norm(g)


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("t", [1.0, -0.7], ids=["forward", "backward"])
def test_with_the_crossing_term_value_and_gradient_approach_the_exact_flow(n_cells, seed, t):
    """From 13 to 104 steps the value error fell by 37 to 270 and the median gradient error by 5 to
    19 over seeds 0-3 (orders 2 and 1 give 64 and 8); at 104 steps the gradient of the sum was off
    by 0.3-1.9 %."""
    reference = exact(n_cells, seed, t)
    v0, m0, _ = errors(stepped(n_cells, seed, t, COARSE), reference)
    v1, m1, s1 = errors(stepped(n_cells, seed, t, FINE), reference)
    assert v1 < v0 / 20 and v1 < 3e-4
    assert m1 < m0 / 3 and m1 < 5e-3
    assert s1 < 0.03


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
@pytest.mark.parametrize("step", ["exp", "midpoint"])
def test_without_the_crossing_term_the_gradient_stays_biased(n_cells, step):
    """The plain sum h * sum_k tr(A_{c_k}): its gradient was 60-89 % off at 13, 104 and 416 steps;
    with the crossing term the error fell to 0.06-0.25 % at 416."""
    reference = exact(n_cells, 0, 1.0)
    plain = [errors(stepped(n_cells, 0, 1.0, n, False, step), reference)[2] for n in (COARSE, FINE, 4 * FINE)]
    crossing = [errors(stepped(n_cells, 0, 1.0, n, True, step), reference)[2] for n in (COARSE, FINE, 4 * FINE)]
    assert min(plain) > 0.4 and plain[-1] > 0.9 * plain[0]
    assert crossing[-1] < 0.01 and crossing[-1] < crossing[0] / 5
    assert errors(stepped(n_cells, 0, 1.0, 4 * FINE, False, step), reference)[0] < 0.01  # its value converges


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_the_plain_sum_is_the_determinant_of_the_steps_and_the_crossing_term_is_closer_to_the_flow(n_cells):
    """With step="exp" the plain sum is log|det| of the Jacobian of the map that is computed, to
    rounding. The value with the crossing term is not: it is O(h) away from it (0.12-0.57 at 13
    steps, 0.014-0.08 at 104 over seeds 0-1), and closer to the exact flow."""
    d = len(n_cells)
    theta, points = field(n_cells, 0)
    V = SimplexWarp(n_cells).velocities(torch.tensor(theta)[None])
    ld_exact = exact(n_cells, 0, 1.0)[0]
    apart = []
    for n_steps in (COARSE, FINE):
        p = torch.tensor(points)[None].requires_grad_(True)
        y, plain = simplex_flow(p, V, n_cells, t=1.0, n_steps=n_steps, log_determinant=True, crossing_term=False)
        _, crossing = simplex_flow(p.detach(), V, n_cells, t=1.0, n_steps=n_steps, log_determinant=True, crossing_term=True)
        J = torch.stack([torch.autograd.grad(y[..., k].sum(), p, retain_graph=True)[0] for k in range(d)], -2)[0]
        of_the_map = torch.linalg.slogdet(J)[1].detach().numpy()
        plain, crossing = plain[0].detach().numpy(), crossing[0].numpy()
        np.testing.assert_allclose(plain, of_the_map, rtol=0, atol=1e-12)
        apart.append(np.abs(crossing - of_the_map).max())
        assert np.abs(crossing - ld_exact).mean() < np.abs(of_the_map - ld_exact).mean() / 5
    assert apart[0] > 1e-2 and apart[1] < apart[0] / 4


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_forward_and_backward_log_determinants_cancel_as_the_steps_shrink(n_cells):
    """There and back, the two values add up to O(h) (the map back is not the exact inverse)."""
    theta, points = field(n_cells, 1)
    V = SimplexWarp(n_cells).velocities(torch.tensor(theta)[None])
    gaps = []
    for n_steps in (COARSE, FINE):
        y, there = simplex_flow(torch.tensor(points)[None], V, n_cells, t=1.0, n_steps=n_steps, log_determinant=True)
        _, back = simplex_flow(y, V, n_cells, t=-1.0, n_steps=n_steps, log_determinant=True)
        gaps.append(float((there + back).abs().mean()))
    assert gaps[1] < gaps[0] / 10 and gaps[1] < 1e-3


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_the_kernel_has_the_log_determinant_and_gradient_of_autograd(compiled, n_cells):
    """With the crossing term, at 104 steps, against the exact flow: float64 to rounding, float32
    within 1e-4 in value and 1e-3 in gradient (measured up to 2.3e-5 and 4.7e-5)."""
    found = stepped(n_cells, 0, 1.0, FINE)
    k64 = stepped(n_cells, 0, 1.0, FINE, gradient="kernel")
    np.testing.assert_allclose(k64[0], found[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(k64[1], found[1], rtol=1e-10, atol=1e-10 * np.abs(found[1]).max())
    k32 = stepped(n_cells, 0, 1.0, FINE, gradient="kernel", dtype=torch.float32)
    value, median, summed = errors(k32, found)
    assert np.abs(k32[0] - found[0]).max() < 1e-4 and median < 1e-3 and summed < 1e-3
    assert errors(k64, exact(n_cells, 0, 1.0))[2] < 0.03


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
@pytest.mark.parametrize("gradient", ["autograd", "kernel"])
def test_no_field_gives_a_log_determinant_of_zero_and_the_exact_gradient(n_cells, gradient):
    """With no field nothing moves and the log-determinant is exactly 0. The exact gradient there is
    t times that of the divergence of the piece of each point, which is linear in the parameters:
    taken here from the reference's own A_c, one parameter at a time."""
    if gradient == "kernel" and kernel_missing():
        pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())
    t = 0.8
    warp = SimplexWarp(n_cells)
    _, points = field(n_cells, 2)
    mesh = Mesh(n_cells)
    pieces = [mesh.locate(p) for p in points]
    expected = np.zeros((len(points), warp.n_params))
    for j in range(warp.n_params):
        unit = torch.zeros(1, warp.n_params, dtype=D)
        unit[0, j] = 1.0
        A, _ = mesh.affine(warp.velocities(unit)[0].numpy())
        expected[:, j] = t * np.trace(A, axis1=1, axis2=2)[pieces]
    for crossing_term in (True, False):
        th = torch.zeros(len(points), warp.n_params, dtype=D, requires_grad=True)
        x = torch.tensor(points)[:, None]
        y, ld = simplex_flow(x, warp.velocities(th), n_cells, t=t, n_steps=13, gradient=gradient,
                             log_determinant=True, crossing_term=crossing_term)
        assert (ld == 0).all() and (y == x).all()
        (g,) = torch.autograd.grad(ld.sum(), th)
        np.testing.assert_allclose(g.numpy(), expected, rtol=0, atol=1e-12 * np.abs(expected).max())


@pytest.mark.parametrize("n_cells,scale", [((4, 4), 1.5), ((3, 3, 3), 1.0)], ids=IDS)
@pytest.mark.parametrize("n_steps", [1, 3])
def test_steps_across_many_pieces_integrate_the_divergence_along_the_segment(n_cells, scale, n_steps):
    """With one or three long steps (up to a dozen faces crossed in one), the value is h times the
    divergence of each piece times the fraction of the straight segment of the step inside it. Here
    that fraction comes from clipping the segment against every piece, with no neighbour table and
    no walk, and the divergence from the reference's own A_c. Paths that leave the domain are left
    out: there the value means nothing (see the module `diffwarp.simplex`)."""
    d = len(n_cells)
    warp = SimplexWarp(n_cells)
    rng = np.random.default_rng(7)
    theta = scale * rng.standard_normal(warp.n_params)
    points = rng.random((300, d))
    V = warp.velocities(torch.tensor(theta)[None])
    mesh = Mesh(n_cells)
    A, _ = mesh.affine(V[0].numpy())
    divergence = np.trace(A, axis1=1, axis2=2)
    h = 1.0 / n_steps
    y, ld = simplex_flow(torch.tensor(points)[None], V, n_cells, t=1.0, n_steps=n_steps, log_determinant=True)
    path = [torch.tensor(points)[None]]
    for _ in range(n_steps):
        path.append(simplex_flow(path[-1], V, n_cells, t=h, n_steps=1))
    torch.testing.assert_close(path[-1], y, rtol=0, atol=1e-13)
    path = [p[0].numpy() for p in path]
    inside = np.all([(p >= 0).all(1) & (p <= 1).all(1) for p in path], 0)
    assert inside.sum() > 50
    expected, most = np.zeros(len(points)), 0
    for i in np.flatnonzero(inside):
        for k in range(n_steps):
            fractions = mesh.clipped_fractions(path[k][i], path[k + 1][i])
            expected[i] += h * (fractions * divergence).sum() / fractions.sum()
            most = max(most, int((fractions > 1e-12).sum()))
    assert most >= 6
    np.testing.assert_allclose(ld[0].numpy()[inside], expected[inside], rtol=0, atol=1e-10)
