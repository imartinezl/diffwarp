"""The flow on triangles: against an ODE solver, autograd, and the properties of a flow."""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.ndimage import map_coordinates

from diffwarp import TriangleWarp
from diffwarp.triangle import _BACK, _DEGREE, _locate, _pair, triangle_flow, triangle_mesh, triangle_velocity
from families import kernel_missing

D = torch.float64
SHAPES = [(4, 4), (3, 5)]


def random_points(n, seed=0, lead=(1,)):
    return torch.rand(*lead, n, 2, dtype=D, generator=torch.Generator().manual_seed(seed))


def random_theta(warp, strength, seed=0, lead=(1,)):
    return strength * torch.randn(*lead, warp.n_params, dtype=D, generator=torch.Generator().manual_seed(seed))


def vortex_theta(warp, turns):
    """A whirl about the centre of the square that makes `turns` turns there in a unit of time and
    dies out at the sides. Its trajectories through the vertices pass through other vertices."""
    n0, n1 = warp.n_cells
    at = warp.vertices(D)
    fade = torch.sin(math.pi * at[:, 0]) * torch.sin(math.pi * at[:, 1])
    V = 2 * math.pi * turns * torch.stack([-(at[:, 1] - 0.5), at[:, 0] - 0.5], -1) * fade[:, None]
    corners = V[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    return torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), V[(n0 + 1) * (n1 + 1) :].reshape(-1)])[None]


def field(warp, theta):
    """The velocity at points [n, 2] of the unit square, with NumPy and without the tables of
    the library: the triangle of each point by trying them all, and its barycentric coordinates."""
    mesh = triangle_mesh(warp.n_cells)
    corners = mesh.vertices.numpy()[mesh.triangles.numpy()]  # [n_triangles, 3, 2]
    values = warp.velocities(theta)[0].numpy()[mesh.triangles.numpy()]  # [n_triangles, 3, 2]
    to_weights = np.linalg.inv(np.concatenate([corners, np.ones((len(corners), 3, 1))], -1))  # [n_triangles, 3, 3]

    def velocity(points):
        weights = np.einsum("nj,tjk->ntk", np.concatenate([points, np.ones((len(points), 1))], -1), to_weights)
        inside = weights.min(-1).argmax(-1)
        return np.einsum("nk,nki->ni", weights[np.arange(len(points)), inside], values[inside])

    return velocity


def solver(warp, theta, points, t=1.0):
    """The flow of the field with a solver of ordinary differential equations, a point at a time
    (together, each would make the steps of all the others shorter at every edge it crosses)."""
    velocity = field(warp, theta)
    right = lambda _, z: np.sign(t) * velocity(np.clip(z[None], 0, 1))[0]
    ends = [solve_ivp(right, (0, abs(t)), p, method="DOP853", rtol=1e-12, atol=1e-13).y[:, -1] for p in points.reshape(-1, 2).numpy()]
    return torch.tensor(np.array(ends))


# ---------------------------------------------------------------- the mesh and the field


@pytest.mark.parametrize("cells", SHAPES + [(1, 1)])
def test_the_mesh(cells):
    n0, n1 = cells
    mesh = triangle_mesh(cells)
    assert mesh.vertices.shape == ((n0 + 1) * (n1 + 1) + n0 * n1, 2)
    assert mesh.triangles.shape == mesh.neighbours.shape == (4 * n0 * n1, 3)
    slopes, centre = mesh.geometry[:, :6].reshape(-1, 3, 2), mesh.geometry[:, 6:]
    corners = mesh.vertices[mesh.triangles]
    # each barycentric coordinate is 1 at its vertex and 0 at the other two
    weights = torch.einsum("tkj,tvj->tkv", slopes, corners - centre[:, None]) + mesh.third
    torch.testing.assert_close(weights, torch.eye(3, dtype=D).expand_as(weights), rtol=0, atol=1e-13)
    # the triangle across the edge k has this one across its edge _BACK[k], and shares the edge
    for k in range(3):
        there = mesh.neighbours[:, k] >= 0
        ours = torch.arange(len(mesh.triangles))[there]
        theirs = mesh.neighbours[there, k]
        assert (mesh.neighbours[theirs, _BACK[k]] == ours).all()
        shared = [j for j in range(3) if j != k]
        other = [j for j in range(3) if j != _BACK[k]]
        assert (mesh.triangles[ours][:, shared].sort(-1).values == mesh.triangles[theirs][:, other].sort(-1).values).all()
    # the edges with nothing across are the 2 (n_0 + n_1) on the sides of the square
    assert int((mesh.neighbours < 0).sum()) == 2 * (n0 + n1)
    # every point is found in a triangle that holds it
    points = random_points(500)[0]
    found = _locate(points, n0, n1)
    weights = torch.einsum("nkj,nj->nk", slopes[found], points - centre[found]) + mesh.third[:, 0]
    assert weights.min() >= -1e-13


@pytest.mark.parametrize("cells", SHAPES)
def test_velocity_is_the_field(cells):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, 1.0)
    V = warp.velocities(theta)
    assert V.shape == (1, warp.n_vertices, 2)
    # at the vertices it is what `velocities` says
    at = warp.vertices(D)
    torch.testing.assert_close(warp.velocity(at, theta), V, rtol=0, atol=1e-13)
    # in between, the interpolation
    points = random_points(300)
    torch.testing.assert_close(warp.velocity(points, theta)[0], torch.tensor(field(warp, theta)(points[0].numpy())), rtol=0, atol=1e-13)
    # nothing goes through the sides (to rounding, 1.1e-15 on Linux: the flow itself keeps the points on them)
    s = torch.linspace(0, 1, 41, dtype=D)
    for side in (0.0, 1.0):
        assert warp.velocity(torch.stack([torch.full_like(s, side), s], -1), theta)[..., 0].abs().max() < 1e-14
        assert warp.velocity(torch.stack([s, torch.full_like(s, side)], -1), theta)[..., 1].abs().max() < 1e-14


def test_the_parameters_are_the_free_velocities():
    warp = TriangleWarp((3, 2))
    assert warp.n_params == 2 * 3 + 4 * 1 + 2 * 6  # first component, second component, centres
    theta = torch.arange(1.0, warp.n_params + 1, dtype=D)[None]
    V = warp.velocities(theta)[0]
    corners = V[:12].reshape(4, 3, 2)
    assert (corners[[0, -1], :, 0] == 0).all() and (corners[:, [0, -1], 1] == 0).all()
    assert sorted(V[V != 0].tolist()) == theta[0].tolist()


# ---------------------------------------------------------------- the flow


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("t", [1.0, -0.6])
@pytest.mark.parametrize("strength", [0.1, 0.5])
def test_it_is_the_flow_of_the_field(cells, t, strength):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, strength, seed=3)
    points = random_points(60)
    y = warp(points, theta, t=t)
    # the solver takes the field as smooth, which it is not: its own error is what is left
    torch.testing.assert_close(y[0], solver(warp, theta, points, t), rtol=0, atol=2e-8)


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("which", ["random", "vortex"])
def test_points_on_vertices_and_edges(cells, which):
    # A lattice that holds the vertices, the middles of the edges and more points on them. With
    # the whirl, trajectories leave a vertex along an edge and pass through other vertices
    warp = TriangleWarp(cells)
    theta = random_theta(warp, 0.3, seed=1) if which == "random" else vortex_theta(warp, 2)
    for refine in (1, 2, 4):
        points = warp.grid((refine * cells[0] + 1, refine * cells[1] + 1), D)[None]
        y = warp(points, theta)
        torch.testing.assert_close(warp.inverse(y, theta), points, rtol=0, atol=1e-9)
        if refine < 4:
            torch.testing.assert_close(y[0], solver(warp, theta, points), rtol=0, atol=1e-7)


def test_a_field_along_the_grid_lines():
    # The first component depends on the second coordinate only: every line across is kept, the
    # edges on them included, and each point moves along its own with a known speed
    warp = TriangleWarp((4, 4))
    n0, n1 = warp.n_cells
    at = warp.vertices(D)
    V = torch.stack([0.3 * torch.sin(math.pi * at[:, 1]), torch.zeros_like(at[:, 1])], -1)
    corners = V[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    theta = torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), V[(n0 + 1) * (n1 + 1) :].reshape(-1)])[None]
    points = warp.grid((17, 17), D)[None]
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert (y[..., 1] == points[..., 1]).all()
    torch.testing.assert_close(y[0], solver(warp, theta, points), rtol=0, atol=1e-8)
    torch.testing.assert_close(warp.inverse(y, theta), points, rtol=0, atol=1e-13)


@pytest.mark.parametrize("cells", SHAPES)
def test_zero_parameters_and_zero_time_are_the_identity(cells):
    warp = TriangleWarp(cells)
    points = random_points(100)
    y, log_det = warp.forward_with_log_determinant(points, warp.identity_params(1, D))
    assert (y == points).all() and (log_det == 0).all()
    y, log_det = warp.forward_with_log_determinant(points, random_theta(warp, 1.0), t=0.0)
    assert (y == points).all() and (log_det == 0).all()


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("strength", [0.1, 0.4])
def test_inverse_undoes_forward(cells, strength):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, strength, lead=(2,))
    points = random_points(300)
    y, log_det = warp.forward_with_log_determinant(points, theta)
    back, log_det_back = warp.inverse_with_log_determinant(y, theta)
    torch.testing.assert_close(back, points.expand_as(back), rtol=0, atol=1e-10)
    torch.testing.assert_close(log_det_back, -log_det, rtol=0, atol=1e-8)
    assert (y - points).abs().max() > 0.01


@pytest.mark.parametrize("cells", SHAPES)
def test_one_time_after_another_is_their_sum(cells):
    # what makes it a flow, and what a splitting or a fixed step only approaches
    warp = TriangleWarp(cells)
    theta = random_theta(warp, 0.4)
    points = random_points(300)
    whole, log_det = warp.forward_with_log_determinant(points, theta, t=1.0)
    part, first = warp.forward_with_log_determinant(points, theta, t=0.37)
    rest, second = warp.forward_with_log_determinant(part, theta, t=0.63)
    torch.testing.assert_close(rest, whole, rtol=0, atol=1e-12)
    torch.testing.assert_close(first + second, log_det, rtol=0, atol=1e-11)


@pytest.mark.parametrize("cells", SHAPES)
def test_log_determinant_is_that_of_the_jacobian(cells):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, 0.3)
    points = random_points(40)
    for call in (warp.forward_with_log_determinant, warp.inverse_with_log_determinant):
        _, log_det = call(points, theta)
        jacobian = torch.autograd.functional.jacobian(lambda p: call(p, theta)[0].sum(1), points)[0, :, 0]  # [2, n, 2]
        torch.testing.assert_close(log_det[0], torch.linalg.det(jacobian.transpose(0, 1)).log(), rtol=0, atol=1e-10)
        assert log_det.abs().max() > 0.1


@pytest.mark.parametrize("cells", SHAPES)
def test_the_square_is_kept(cells):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, 2.0)
    points = warp.grid((21, 21), D)
    for call in (warp.forward, warp.inverse):
        y = call(points, theta)[0].reshape(21, 21, 2)
        assert y.min() >= 0 and y.max() <= 1
        # the sides go to themselves, the corners stay
        for side, index in ((0.0, 0), (1.0, -1)):
            assert (y[index, :, 0] == side).all() and (y[:, index, 1] == side).all()
        assert (y[[0, 0, -1, -1], [0, -1, 0, -1]] == points.reshape(21, 21, 2)[[0, 0, -1, -1], [0, -1, 0, -1]]).all()


def test_gradients_match_finite_differences():
    warp = TriangleWarp((2, 3))
    theta = random_theta(warp, 0.4, lead=(2,)).requires_grad_()
    points = (0.05 + 0.9 * random_points(4, lead=(2,))).requires_grad_()
    t = torch.tensor([0.8, 1.2], dtype=D, requires_grad=True)
    for call in (warp.forward_with_log_determinant, warp.inverse_with_log_determinant):
        # the images and the determinant, in points, parameters and time
        assert torch.autograd.gradcheck(lambda p, th, time: call(p, th, time), (points, theta, t), eps=1e-7, atol=1e-5, rtol=1e-4)


def test_one_map_per_row_of_parameters_with_any_leading_dimensions():
    warp = TriangleWarp((3, 3))
    theta = random_theta(warp, 0.4, lead=(2, 3))
    shared = random_points(20)[0]
    y, log_det = warp.forward_with_log_determinant(shared, theta)
    assert y.shape == (2, 3, 20, 2) and log_det.shape == (2, 3, 20)
    for i in range(2):
        for j in range(3):
            alone, log_alone = warp.forward_with_log_determinant(shared, theta[i, j][None])
            torch.testing.assert_close(y[i, j], alone[0], rtol=0, atol=1e-14)
            torch.testing.assert_close(log_det[i, j], log_alone[0], rtol=0, atol=1e-13)
    # points of their own, and a time for each map, some of them backwards
    own = random_points(20, lead=(2, 3))
    times = torch.tensor([[1.0, -0.5, 0.2], [0.0, 2.0, -1.0]], dtype=D)
    y = warp(own, theta, t=times)
    for i in range(2):
        for j in range(3):
            torch.testing.assert_close(y[i, j], warp(own[i, j], theta[i, j][None], t=float(times[i, j]))[0], rtol=0, atol=1e-14)


def test_a_domain_other_than_the_unit_square():
    unit, other = TriangleWarp((3, 4)), TriangleWarp((3, 4), domain=((-1.0, 3.0), (2.0, 2.5)))
    theta = random_theta(unit, 0.4)
    points = random_points(50)
    lo, side = torch.tensor([-1.0, 2.0], dtype=D), torch.tensor([4.0, 0.5], dtype=D)
    y, log_det = unit.forward_with_log_determinant(points, theta)
    moved, log_moved = other.forward_with_log_determinant(lo + points * side, theta)
    torch.testing.assert_close(moved, lo + y * side, rtol=0, atol=1e-13)
    torch.testing.assert_close(log_moved, log_det, rtol=0, atol=1e-11)
    torch.testing.assert_close(other.velocity(lo + points * side, theta), unit.velocity(points, theta), rtol=0, atol=1e-13)
    torch.testing.assert_close(other.vertices(D), lo + unit.vertices(D) * side, rtol=0, atol=1e-14)
    assert other.grid((3, 2), D).tolist() == [[-1.0, 2.0], [-1.0, 2.5], [1.0, 2.0], [1.0, 2.5], [3.0, 2.0], [3.0, 2.5]]


def test_too_few_pieces_are_an_error():
    warp = TriangleWarp((8, 8), max_crossings=2)
    with pytest.raises(RuntimeError, match="max_crossings"):
        warp(random_points(200), vortex_theta(warp, 1))
    # the default is enough for a field many times stronger than any useful one
    strong = TriangleWarp((8, 8))
    y = strong(random_points(200), vortex_theta(strong, 6))
    assert torch.isfinite(y).all()


# ---------------------------------------------------------------- images, precision, devices


def blobs(size, seed=0):
    rng = np.random.default_rng(seed)
    rows, cols = np.meshgrid(np.linspace(0, 1, size[0]), np.linspace(0, 1, size[1]), indexing="ij")
    image = np.zeros(size)
    for _ in range(6):
        r, c, s = rng.uniform(0.2, 0.8), rng.uniform(0.2, 0.8), rng.uniform(0.05, 0.15)
        image += rng.normal() * np.exp(-((rows - r) ** 2 + (cols - c) ** 2) / (2 * s * s))
    return torch.tensor(image, dtype=D)[None, None]


def test_an_image_is_read_at_the_warped_positions():
    warp = TriangleWarp((4, 4))
    theta = random_theta(warp, 0.1)
    image = blobs((48, 40))
    out = warp.warp_image(image, theta)
    y = warp(warp.grid((48, 40), D), theta)[0]
    where = (y * torch.tensor([47.0, 39.0], dtype=D)).T.numpy()
    expected = map_coordinates(image[0, 0].numpy(), where, order=1).reshape(48, 40)
    torch.testing.assert_close(out[0, 0], torch.tensor(expected), rtol=0, atol=1e-10)
    # another size of output, and the identity
    assert warp.warp_image(image, theta, size=(20, 30)).shape == (1, 1, 20, 30)
    torch.testing.assert_close(warp.warp_image(image, warp.identity_params(1, D)), image, rtol=0, atol=1e-12)


@pytest.mark.parametrize("cells", SHAPES)
def test_float32_agrees_with_float64(cells):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, 0.3)
    points = random_points(500)
    y, log_det = warp.forward_with_log_determinant(points, theta)
    y32, log_det32 = warp.forward_with_log_determinant(points.float(), theta.float())
    assert y32.dtype == torch.float32
    torch.testing.assert_close(y32.double(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_det32.double(), log_det, rtol=0, atol=2e-3)
    torch.testing.assert_close(warp.inverse(y32, theta.float()), points.float(), rtol=0, atol=1e-4)


def test_gpu_matches_the_cpu(gpu):
    warp = TriangleWarp((6, 6))
    theta = random_theta(warp, 0.3).float().requires_grad_()
    points = random_points(2000).float()
    y, log_det = warp.forward_with_log_determinant(points, theta)
    there = theta.detach().to(gpu).requires_grad_()
    y_gpu, log_det_gpu = warp.forward_with_log_determinant(points.to(gpu), there)
    torch.testing.assert_close(y_gpu.cpu(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_det_gpu.cpu(), log_det, rtol=0, atol=2e-3)
    (y.square().sum() + log_det.sum()).backward()
    (y_gpu.square().sum() + log_det_gpu.sum()).backward()
    torch.testing.assert_close(there.grad.cpu(), theta.grad, rtol=5e-2, atol=5e-2)


def test_what_is_refused():
    with pytest.raises(ValueError, match="n_cells"):
        TriangleWarp((4,))
    with pytest.raises(ValueError, match="n_cells"):
        TriangleWarp((4, 0))
    with pytest.raises(ValueError, match="domain"):
        TriangleWarp((4, 4), domain=((0, 1), (1, 1)))
    with pytest.raises(ValueError, match="max_crossings"):
        TriangleWarp((4, 4), max_crossings=0)
    with pytest.raises(ValueError, match="gradient"):
        TriangleWarp((4, 4), gradient="closed_form")
    with pytest.raises(ValueError, match="gradient"):
        triangle_flow(random_points(5), TriangleWarp((4, 4)).velocities(TriangleWarp((4, 4)).identity_params(1, D)), (4, 4), gradient="bad")
    warp = TriangleWarp((4, 4))
    theta, points = warp.identity_params(2, D), random_points(5)
    with pytest.raises(TypeError, match="tensors"):
        warp(points.numpy(), theta)
    with pytest.raises(TypeError, match="float"):
        warp(points.float(), theta)
    with pytest.raises(ValueError, match="theta"):
        warp(points, theta[:, :-1])
    with pytest.raises(ValueError, match="points"):
        warp(points[..., :1], theta)
    with pytest.raises(ValueError, match="points"):
        warp(random_points(5, lead=(3,)), theta)
    with pytest.raises(ValueError, match="rectangle"):
        warp(points + 1, theta)
    with pytest.raises(ValueError, match="finite"):
        warp(points, theta + math.nan)
    with pytest.raises(ValueError, match="t must"):
        warp(points, theta, t=torch.ones(3, dtype=D))
    with pytest.raises(ValueError, match="t must"):
        warp(points, theta, t=math.inf)
    with pytest.raises(ValueError, match="image"):
        warp.warp_image(torch.zeros(2, 1, 4, 4, 4, dtype=D), theta)
    assert "n_cells=(4, 4)" in repr(warp)
    # zero points are no points
    y, log_det = triangle_flow(torch.zeros(2, 0, 2, dtype=D), warp.velocities(theta), (4, 4))
    assert y.shape == (2, 0, 2) and log_det.shape == (2, 0)
    assert triangle_velocity(torch.zeros(2, 0, 2, dtype=D), warp.velocities(theta), (4, 4)).shape == (2, 0, 2)


# ---------------------------------------------------------------- float32 strong contraction


def _sink_theta(warp, target=(0.37, 0.19), rate=8.0):
    n0, n1 = warp.n_cells
    at = warp.vertices(D)
    V = -rate * (at - torch.tensor(target, dtype=D))
    for i in range(len(at)):
        if at[i, 0] in (0.0, 1.0):
            V[i, 0] = 0.0
        if at[i, 1] in (0.0, 1.0):
            V[i, 1] = 0.0
    corners = V[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    return torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), V[(n0 + 1) * (n1 + 1) :].reshape(-1)])[None]


def test_pair_float32_accuracy_in_contracting_regimes():
    cases = [
        (-10.0, 0.0, 5.0),
        (-10.0, 0.0, 20.0),
        (-10.0, 81.0, 5.0),
        (-10.0, 99.0, 10.0),
        (-10.0, 1e-6, 10.0),
        (-5.0, -100.0, 5.0),
        (-5.0, -100.0, 20.0),
        (-0.5, -400.0, 10.0),
        (-50.0, 2400.0, 2.0),
    ]
    for m, delta, t in cases:
        m64 = torch.tensor([m], dtype=D)
        d64 = torch.tensor([delta], dtype=D)
        t64 = torch.tensor([t], dtype=D)
        det64 = m64 * m64 - d64
        ec64, es64, ic64, is64 = _pair(m64, d64, t64, 0, _DEGREE[D], det64)
        ec32, es32, ic32, is32 = _pair(m64.float(), d64.float(), t64.float(), 0, _DEGREE[torch.float32], det64.float())
        for a, b in ((ic64, ic32), (is64, is32)):
            rel = abs(b.double().item() - a.item()) / max(abs(a.item()), 1e-30)
            assert rel < 5e-6, f"case {(m, delta, t)} rel={rel}"


@pytest.mark.parametrize("t", [5.0, 10.0, 20.0])
def test_float32_strongly_contracting_sink_matches_float64(t):
    warp = TriangleWarp((2, 2))
    theta = _sink_theta(warp)
    points = random_points(400, seed=1)
    y64, ld64 = warp.forward_with_log_determinant(points, theta, t=t)
    y32, ld32 = warp.forward_with_log_determinant(points.float(), theta.float(), t=t)
    assert torch.isfinite(y32).all() and torch.isfinite(ld32).all()
    torch.testing.assert_close(y32.double(), y64, rtol=0, atol=1e-6)
    torch.testing.assert_close(ld32.double(), ld64, rtol=0, atol=1e-3)


@pytest.mark.parametrize("cells,strength,t", [((4, 4), 1.0, 5.0), ((4, 4), 2.0, 10.0), ((4, 4), 3.0, 10.0), ((8, 8), 2.0, 5.0)])
def test_float32_strong_random_fields_no_false_crossings_or_nans(cells, strength, t):
    warp = TriangleWarp(cells)
    theta = random_theta(warp, strength, seed=7 if strength != 3.0 else 0)
    points = random_points(400, seed=7 if strength != 3.0 else 0)
    y64, ld64 = warp.forward_with_log_determinant(points, theta, t=t)
    y32, ld32 = warp.forward_with_log_determinant(points.float(), theta.float(), t=t)
    assert torch.isfinite(y32).all() and torch.isfinite(ld32).all()
    torch.testing.assert_close(y32.double(), y64, rtol=0, atol=1e-4)
    torch.testing.assert_close(ld32.double(), ld64, rtol=0, atol=2e-2)


# ---------------------------------------------------------------- compiled kernels


@pytest.fixture
def compiled():
    if kernel_missing():
        pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())


def _assert_ld_vs_float64(ldk, lda, points, theta, t, n_cells, atol_ld):
    # float32 log-determinants of both paths are compared with float64 autograd: the kernel's error may not
    # exceed twice float32 autograd's worst error on the same points plus atol_ld.
    _, ld6 = TriangleWarp(n_cells, gradient="autograd").forward_with_log_determinant(points.to(D), theta.to(D), t.to(D))
    err_k, err_a = (ldk.detach().to(D) - ld6).abs(), (lda.detach().to(D) - ld6).abs()
    bound = 2.0 * float(err_a.max()) + atol_ld
    assert float(err_k.max()) <= bound, (float(err_k.max()), float(err_a.max()))


def _assert_kernel_parity(n_cells, points, theta, t, dtype, atol_y, atol_ld, rtol_g, grad_vs_float64=False, ld_vs_float64=False):
    pa = points.to(dtype).clone().requires_grad_(True)
    tha = theta.to(dtype).clone().requires_grad_(True)
    ta = t.to(dtype).clone().requires_grad_(True)
    pk = points.to(dtype).clone().requires_grad_(True)
    thk = theta.to(dtype).clone().requires_grad_(True)
    tk = t.to(dtype).clone().requires_grad_(True)
    ya, lda = TriangleWarp(n_cells, gradient="autograd").forward_with_log_determinant(pa, tha, ta)
    yk, ldk = TriangleWarp(n_cells, gradient="kernel").forward_with_log_determinant(pk, thk, tk)
    torch.testing.assert_close(yk, ya, rtol=0, atol=atol_y)
    if ld_vs_float64:
        _assert_ld_vs_float64(ldk, lda, points, theta, t, n_cells, atol_ld)
    else:
        torch.testing.assert_close(ldk, lda, rtol=1e-11 if dtype == D else 2e-5, atol=atol_ld)
    gen = torch.Generator().manual_seed(99)
    wy = torch.randn(ya.shape, dtype=dtype, generator=gen)
    wld = torch.randn(lda.shape, dtype=dtype, generator=gen)
    ga = torch.autograd.grad((ya * wy).sum() + (lda * wld).sum(), (pa, tha, ta))
    gk = torch.autograd.grad((yk * wy).sum() + (ldk * wld).sum(), (pk, thk, tk))
    if not grad_vs_float64:
        for a, k in zip(ga, gk):
            torch.testing.assert_close(k, a, rtol=rtol_g, atol=rtol_g * max(1.0, float(a.abs().max())))
        return
    # The gradient is too ill-conditioned for float32 to compute: compare both float32 paths with float64
    # autograd and require, element by element, that the kernel is no worse than float32 autograd.
    p6, th6, t6 = (v.to(D).clone().requires_grad_(True) for v in (points, theta, t))
    y6, ld6 = TriangleWarp(n_cells, gradient="autograd").forward_with_log_determinant(p6, th6, t6)
    g6 = torch.autograd.grad((y6 * wy.to(D)).sum() + (ld6 * wld.to(D)).sum(), (p6, th6, t6))
    for a, k, r in zip(ga, gk, g6):
        err_a, err_k = (a.to(D) - r).abs(), (k.to(D) - r).abs()
        bound = 2.0 * err_a + rtol_g * max(1.0, float(r.abs().max()))
        assert bool((err_k <= bound).all()), float((err_k - bound).max())


@pytest.mark.parametrize("dtype,ay,ald,rg", [(D, 1e-13, 1e-12, 1e-11), (torch.float32, 5e-6, 5e-5, 2e-4)], ids=["float64", "float32"])
def test_kernel_matches_autograd_across_regimes(compiled, dtype, ay, ald, rg):
    w = TriangleWarp((4, 5))
    theta = random_theta(w, 0.4, seed=1, lead=(3,))
    pts = random_points(300, seed=2, lead=(3,))
    t = torch.tensor([[1.0], [-0.7], [1.4]], dtype=D)
    _assert_kernel_parity((4, 5), pts, theta, t, dtype, ay, ald, rg)
    # shared points + scalar t
    _assert_kernel_parity((4, 5), random_points(300, seed=3)[0], theta, torch.tensor(0.85, dtype=D), dtype, ay, ald, rg)
    # strongly contracting sink
    w2 = TriangleWarp((2, 2))
    _assert_kernel_parity((2, 2), random_points(200, seed=4), _sink_theta(w2, rate=6.0), torch.tensor([5.0], dtype=D), dtype, ay, ald, rg)
    # high-crossing vortex (>32 crossings, exercises multi-level checkpointing)
    # in float32, autograd uses polynomial squaring while kernel uses cos/sin; each is within 5e-6 of float64
    # in position, so their difference reaches ~7e-6. The float32 gradient is not computable on this vortex:
    # on the Mac, 122 of the 150 points have a float32 point-gradient (kernel and autograd alike) more than
    # 1% of the gradient's scale away from float64, up to 700 on a scale of 379, while the float64 kernel
    # matches float64 autograd to 2e-9. The two float32 paths agree with each other on ARM (0.17) only because
    # they round alike; with x86's cos/sin they differed by 0.65. So in float32 the kernel's gradient is
    # checked against float64: no worse than float32 autograd's, element by element.
    wv = TriangleWarp((6, 6))
    _assert_kernel_parity((6, 6), 0.1 + 0.8 * random_points(150, seed=5), vortex_theta(wv, 4), torch.tensor([1.0], dtype=D), dtype, ay if dtype == D else 1e-5, ald, rg if dtype == D else 1e-3, grad_vs_float64=dtype != D)
    # lattice vertices and edges (in float32, a boundary point at x=0/1 can round to +/-1e-9 across clamp's 0-subgradient)
    grid = w.grid((13, 16), D)
    if dtype == D:
        _assert_kernel_parity((4, 5), grid, theta[:1], torch.tensor([1.0], dtype=D), dtype, ay, ald, rg)
    else:
        # On the lattice |log det| reaches 10.75 and both float32 paths are ~4e-5 off float64 (Mac: kernel
        # 3.95e-5, autograd 4.0e-5, kernel vs autograd 2.4e-5); on x86 (T4 CPU) the kernel-autograd gap was
        # 1.12e-4 at 1 of 154 points. Both errors are float32 accumulation, so the log-determinant is checked
        # against float64: the kernel no worse than twice float32 autograd's worst error plus ald.
        interior = ((grid > 0) & (grid < 1)).all(-1)
        _assert_kernel_parity((4, 5), grid[interior], theta[:1], torch.tensor([1.0], dtype=D), dtype, ay, ald, rg, ld_vs_float64=True)
        yk, ldk = TriangleWarp((4, 5), gradient="kernel").forward_with_log_determinant(grid.float(), theta[:1].float())
        ya, lda = TriangleWarp((4, 5), gradient="autograd").forward_with_log_determinant(grid.float(), theta[:1].float())
        torch.testing.assert_close(yk, ya, rtol=0, atol=ay)
        _assert_ld_vs_float64(ldk, lda, grid, theta[:1], torch.tensor(1.0, dtype=D), (4, 5), ald)


def test_kernel_gradcheck(compiled):
    warp = TriangleWarp((2, 3), gradient="kernel")
    theta = random_theta(warp, 0.4, lead=(2,)).requires_grad_()
    points = (0.05 + 0.9 * random_points(4, lead=(2,))).requires_grad_()
    t = torch.tensor([0.8, 1.2], dtype=D, requires_grad=True)
    for call in (warp.forward_with_log_determinant, warp.inverse_with_log_determinant):
        assert torch.autograd.gradcheck(lambda p, th, time: call(p, th, time), (points, theta, t), eps=1e-7, atol=1e-5, rtol=1e-4)


def test_kernel_partial_grads_zero_points_and_max_crossings(compiled):
    wa = TriangleWarp((3, 3), gradient="autograd")
    wk = TriangleWarp((3, 3), gradient="kernel")
    theta = random_theta(wa, 0.3, lead=(2,))
    points = random_points(50, lead=(2,))
    # y-only and log_det-only gradients
    for which in ("y", "ld"):
        pa, tha = points.clone().requires_grad_(True), theta.clone().requires_grad_(True)
        pk, thk = points.clone().requires_grad_(True), theta.clone().requires_grad_(True)
        ya, lda = wa.forward_with_log_determinant(pa, tha)
        yk, ldk = wk.forward_with_log_determinant(pk, thk)
        la = ya.square().sum() if which == "y" else lda.sum()
        lk = yk.square().sum() if which == "y" else ldk.sum()
        for a, k in zip(torch.autograd.grad(la, (pa, tha)), torch.autograd.grad(lk, (pk, thk))):
            torch.testing.assert_close(k, a, rtol=1e-11, atol=1e-12)
    # zero points
    y, ld = wk.forward_with_log_determinant(torch.empty(2, 0, 2, dtype=D), theta.clone().requires_grad_(True))
    assert y.shape == (2, 0, 2) and ld.shape == (2, 0)
    # max_crossings error
    short = TriangleWarp((8, 8), max_crossings=2, gradient="kernel")
    with pytest.raises(RuntimeError, match="max_crossings"):
        short(random_points(200), vortex_theta(short, 1))


def test_kernel_refuses_second_derivatives_torch_func_and_mps(compiled):
    warp = TriangleWarp((3, 3), gradient="kernel")
    theta = random_theta(warp, 0.3).requires_grad_(True)
    points = random_points(20)
    (first,) = torch.autograd.grad(warp(points, theta).square().sum(), theta, create_graph=True)
    with pytest.raises(RuntimeError, match="first derivatives only"):
        first.sum().backward()
    with pytest.raises(RuntimeError, match="torch.func"):
        torch.func.grad(lambda p: warp(points, p).square().sum())(theta.detach())
    if torch.backends.mps.is_available():
        with pytest.raises(RuntimeError, match="autograd"):
            warp(points.float().to("mps"), theta.detach().float().to("mps"))


@pytest.mark.parametrize("dtype", [D, torch.float32], ids=["float64", "float32"])
def test_cuda_triangle_kernel_matches_cpu(dtype):
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    warp = TriangleWarp((5, 4), gradient="kernel")
    theta = random_theta(warp, 0.3, lead=(3,)).to(dtype)
    points = random_points(1000, lead=(3,)).to(dtype)
    t = torch.tensor([[1.0], [-0.6], [1.2]], dtype=dtype)
    wy = torch.randn(3, 1000, 2, dtype=dtype, generator=torch.Generator().manual_seed(2))
    wld = torch.randn(3, 1000, dtype=dtype, generator=torch.Generator().manual_seed(3))
    tol = 1e-11 if dtype == D else 2e-4
    results = []
    for device in ("cpu", "cuda"):
        p = points.to(device).requires_grad_(True)
        th = theta.to(device).requires_grad_(True)
        tm = t.to(device).requires_grad_(True)
        y, ld = warp.forward_with_log_determinant(p, th, tm)
        grads = torch.autograd.grad((y * wy.to(device)).sum() + (ld * wld.to(device)).sum(), (p, th, tm))
        results.append((y.detach().cpu(), ld.detach().cpu(), [g.cpu() for g in grads]))
    (yc, ldc, gc), (yg, ldg, gg) = results
    torch.testing.assert_close(yg, yc, rtol=tol, atol=tol)
    torch.testing.assert_close(ldg, ldc, rtol=tol, atol=tol)
    for a, b in zip(gc, gg):
        torch.testing.assert_close(b, a, rtol=tol, atol=tol * max(1.0, float(a.abs().max())))
