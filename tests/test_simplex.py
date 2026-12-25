"""The fixed steps on triangles and tetrahedra: the meshes, the field, the map against the flow
that it approaches, its gradients, and the compiled kernels against the tensor operations."""
import math

import pytest
import torch
from scipy.integrate import solve_ivp

from diffwarp import SimplexWarp, TriangleWarp
from diffwarp.simplex import MAX_KERNEL_STEPS, _exp_minus_one, _field, _locate, _steps, _StepKernel, simplex_flow, simplex_mesh, simplex_velocity
from diffwarp.triangle import triangle_mesh
from families import kernel_missing

D = torch.float64
SHAPES = [(4, 3), (3, 2, 3)]
IDS = ["triangles", "tetrahedra"]
STEPS = ["exp", "midpoint"]


def random_points(n, d, seed=0, lead=(1,), dtype=D):
    return torch.rand(*lead, n, d, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def random_theta(warp, strength=0.2, seed=0, lead=(1,), dtype=D):
    return strength * torch.randn(*lead, warp.n_params, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def order(coarse, fine, times):
    """The power of the step with which an error falls, from its values with a step and with one
    `times` smaller. Each change of piece adds its own error, so two nearby steps do not show it."""
    return math.log(coarse / fine) / math.log(times)


@pytest.fixture
def compiled():
    if kernel_missing():
        pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())


# ---- the meshes


@pytest.mark.parametrize("n_cells", [(1, 1, 1), (2, 3, 2), (3, 2, 4), (2, 2), (3, 5)])
def test_the_pieces_fill_the_domain_and_every_point_is_in_its_piece(n_cells):
    d = len(n_cells)
    mesh = simplex_mesh(n_cells)
    corners = mesh.vertices[mesh.cells]
    volume = torch.linalg.det(corners[:, 1:] - corners[:, :1]).abs() / math.factorial(d)
    assert volume.min() > 0
    torch.testing.assert_close(volume.sum(), torch.tensor(1.0, dtype=D), rtol=1e-13, atol=0)
    x = random_points(20000, d)[0]
    piece, u = _locate(x, n_cells)
    assert piece.unique().numel() == mesh.cells.shape[0]
    system = torch.cat([mesh.vertices[mesh.cells[piece]], torch.ones(len(x), d + 1, 1, dtype=D)], -1)
    barycentric = torch.linalg.solve(system.transpose(1, 2), torch.cat([x, torch.ones(len(x), 1, dtype=D)], -1))
    assert barycentric.min() > -1e-12
    assert u.min() >= 0 and u.max() <= 1


def test_the_tetrahedra_share_whole_faces():
    """Every triangle is the face of two tetrahedra, or of one and on the border."""
    mesh = simplex_mesh((3, 2, 3))
    faces = torch.cat([mesh.cells[:, [a, b, c]] for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]).sort(-1).values
    unique, counts = faces.unique(dim=0, return_counts=True)
    assert set(counts.tolist()) == {1, 2}
    alone = mesh.vertices[unique[counts == 1]]  # [faces, 3, 3]
    flat = (alone.max(1).values - alone.min(1).values).min(-1)  # the axis along which a face has no extent
    on_border = alone[:, 0].gather(1, flat.indices[:, None])[:, 0]
    assert (flat.values == 0).all() and ((on_border == 0) | (on_border == 1)).all()


def test_in_the_plane_the_mesh_and_the_field_are_those_of_the_exact_flow():
    assert (simplex_mesh((3, 5)).cells == triangle_mesh((3, 5)).triangles).all()
    stepped, exact = SimplexWarp((3, 5)), TriangleWarp((3, 5))
    assert stepped.n_params == exact.n_params and stepped.n_vertices == exact.n_vertices
    theta = random_theta(stepped, lead=(2,))
    torch.testing.assert_close(stepped.velocities(theta), exact.velocities(theta), rtol=0, atol=0)
    points = random_points(500, 2, lead=(2,))
    torch.testing.assert_close(stepped.velocity(points, theta), exact.velocity(points, theta), rtol=1e-12, atol=1e-13)
    torch.testing.assert_close(stepped.vertices(D), exact.vertices(D), rtol=0, atol=0)


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_the_field_takes_its_values_at_the_vertices_is_continuous_and_stays_inside(n_cells):
    d = len(n_cells)
    warp = SimplexWarp(n_cells)
    theta = random_theta(warp)
    V = warp.velocities(theta)
    assert V.shape == (1, warp.n_vertices, d)
    at = warp.vertices(D)
    torch.testing.assert_close(warp.velocity(at, theta), V, rtol=1e-12, atol=1e-13)
    for axis in range(d):  # nothing across the faces
        on_face = (at[:, axis] == 0) | (at[:, axis] == 1)
        assert on_face.any() and (V[0, on_face, axis] == 0).all()
        assert (V[0, ~on_face, axis] != 0).all()
    points = random_points(5000, d)
    apart = (warp.velocity(points, theta) - warp.velocity(points + 1e-9, theta)).abs().max()
    assert apart < 1e-7  # the largest slope is of the order of ten
    face = random_points(500, d, seed=1)
    face[..., 0] = 1.0
    assert warp.velocity(face, theta)[..., 0].abs().max() < 1e-14
    assert warp.identity_params(3).shape == (3, warp.n_params)


# ---- the map


@pytest.mark.parametrize("step", STEPS)
def test_in_the_plane_the_steps_approach_the_exact_flow(step):
    exact = TriangleWarp((4, 4))
    theta = random_theta(exact, 0.15, lead=(2,))
    points = random_points(3000, 2)
    y = exact(points, theta)
    errors = [(SimplexWarp((4, 4), n_steps=n, step=step)(points, theta) - y).abs().mean().item() for n in (25, 50, 100, 200)]
    assert errors[1] < 3e-5 and errors[3] < 2e-6
    assert 1.8 < order(errors[0], errors[3], 8) < 2.2


@pytest.mark.parametrize("step", STEPS)
def test_in_space_the_steps_approach_an_ode_solver(step):
    warp = SimplexWarp((3, 2, 3))
    theta = random_theta(warp, 0.15)
    points = random_points(200, 3)[0]

    def field(_, p):
        return warp.velocity(torch.tensor(p.reshape(-1, 3)), theta).reshape(-1).numpy()

    solved = solve_ivp(field, (0, 1), points.reshape(-1).numpy(), rtol=1e-11, atol=1e-13, method="DOP853")
    y = torch.tensor(solved.y[:, -1]).reshape(-1, 3)
    errors = [(SimplexWarp((3, 2, 3), n_steps=n, step=step)(points, theta)[0] - y).abs().mean().item() for n in (25, 50, 100, 200)]
    assert errors[1] < 1e-5 and errors[3] < 1e-6
    assert 1.8 < order(errors[0], errors[3], 8) < 2.2


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_a_field_that_is_affine_everywhere_is_integrated_exactly(n_cells):
    """Then every piece has the same exact flow, and it does not matter where a point is."""
    d = len(n_cells)
    generator = torch.Generator().manual_seed(3)
    A, b = 0.5 * torch.randn(d, d, dtype=D, generator=generator), 0.1 * torch.randn(d, dtype=D, generator=generator)
    mesh = simplex_mesh(n_cells)
    velocities = (mesh.vertices @ A.T + b)[None]
    points = random_points(400, d)
    whole = torch.linalg.matrix_exp(torch.cat([torch.cat([A, b[:, None]], 1), torch.zeros(1, d + 1, dtype=D)]))
    expected = points @ whole[:d, :d].T + whole[:d, d]
    for n_steps in (1, 7, 50):
        torch.testing.assert_close(simplex_flow(points, velocities, n_cells, n_steps=n_steps), expected, rtol=1e-12, atol=1e-13)
    apart = (simplex_flow(points, velocities, n_cells, n_steps=50, step="midpoint") - expected).abs().max()
    assert 1e-7 < apart < 1e-4


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("m", [3, 4])
def test_the_exponential_of_a_step_keeps_its_digits(m, dtype):
    """exp(G) - 1 against a long series in float64 for short steps, where taking the 1 from
    `torch.linalg.matrix_exp` loses digits, and against that function for long ones."""
    generator = torch.Generator().manual_seed(m)
    tol = 1e-12 if dtype == torch.float64 else 2e-5
    for scale in (1e-6, 1e-3, 0.1, 1.0, 10.0):
        G = scale * torch.randn(300, m, m, dtype=D, generator=generator)
        G[:, -1] = 0
        if scale < 0.1:
            expected, power = torch.zeros_like(G), torch.eye(m, dtype=D).expand_as(G)
            for k in range(1, 12):
                power = power @ G / k
                expected = expected + power
        else:
            expected = torch.linalg.matrix_exp(G) - torch.eye(m, dtype=D)
        got = _exp_minus_one(G.to(dtype))
        assert got.dtype == dtype
        size = expected.abs().amax((-1, -2), keepdim=True)
        assert ((got.double() - expected).abs() / size).max() < tol, scale


def test_the_exponential_of_a_step_does_not_depend_on_the_other_pieces():
    """Each matrix is halved as many times as it needs, and not as many as the largest."""
    G = torch.randn(7, 4, 4, generator=torch.Generator().manual_seed(0))
    assert torch.equal(_exp_minus_one(torch.cat([G, 300 * G]))[:7], _exp_minus_one(G))
    assert _exp_minus_one(torch.zeros(2, 3, 3)).abs().max() == 0
    assert _exp_minus_one(torch.zeros(0, 5, 3, 3)).shape == (0, 5, 3, 3)
    assert _exp_minus_one(torch.full((1, 3, 3), float("nan"))).isnan().all()


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_the_exact_step_goes_backward_with_products_only(n_cells):
    """The backward pass of `torch.linalg.matrix_exp` is an exponential of matrices that hold
    the incoming gradient: its cost grows with that gradient, and without bound on the CPU. So
    it must not be in the graph of the steps, whose gradient is checked here with steps long
    enough to be halved several times."""
    mesh = simplex_mesh(n_cells)
    velocities = (0.3 * torch.randn(2, mesh.vertices.shape[0], len(n_cells), dtype=D, generator=torch.Generator().manual_seed(1))).requires_grad_()
    h = torch.tensor([[0.7], [-0.4]], dtype=D)
    seen, pending = set(), [_steps(velocities, mesh, h, "exp").grad_fn]
    while pending:
        node = pending.pop()
        if node is not None and node not in seen:
            seen.add(node)
            pending.extend(parent for parent, _ in node.next_functions)
    assert seen and not [node.name() for node in seen if "MatrixExp" in node.name()]
    assert (h[:, :, None, None] * _field(velocities, mesh)[0]).abs().sum(-1).max() > 4
    assert torch.autograd.gradcheck(lambda v: _steps(v, mesh, h, "exp"), (velocities,), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_no_field_moves_nothing_and_time_runs_both_ways(n_cells):
    d = len(n_cells)
    warp = SimplexWarp(n_cells, n_steps=40)
    points = random_points(300, d, lead=(3,))
    assert (warp(points, warp.identity_params(3, D)) == points).all()
    theta = random_theta(warp, lead=(3,))
    assert (warp(points, theta, 0.0) == points).all()
    torch.testing.assert_close(warp(points, theta, -0.6), warp(points, -theta, 0.6), rtol=1e-12, atol=1e-13)
    assert (warp.inverse(points, theta, 0.6) == warp(points, theta, -0.6)).all()
    # the inverse undoes the map up to the error of the steps
    trips = [(SimplexWarp(n_cells, n_steps=n).inverse(SimplexWarp(n_cells, n_steps=n)(points, theta), theta) - points).abs().mean().item() for n in (40, 80)]
    assert trips[0] < 1e-4 and 1.7 < order(trips[0], trips[1], 2) < 2.3


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_maps_points_and_times_in_batches(n_cells):
    d = len(n_cells)
    warp = SimplexWarp(n_cells, n_steps=20)
    theta = random_theta(warp, lead=(2, 3))
    points = random_points(50, d, lead=(2, 3))
    t = torch.tensor([[0.3, 1.0, -0.5], [2.0, 0.1, 1.0]], dtype=D)
    y = warp(points, theta, t)
    assert y.shape == (2, 3, 50, d)
    for i in range(2):
        for j in range(3):
            torch.testing.assert_close(y[i, j], warp(points[i, j], theta[i, j][None], t[i, j].item())[0], rtol=1e-12, atol=1e-13)
    shared = random_points(50, d)[0]
    torch.testing.assert_close(warp(shared, theta), warp(shared.expand(2, 3, 50, d), theta), rtol=0, atol=0)
    torch.testing.assert_close(warp(points, theta, t[..., None]), y, rtol=0, atol=0)
    domain = SimplexWarp(n_cells, n_steps=20, domain=[(-1.0, 3.0)] * d)
    torch.testing.assert_close(domain(4 * points - 1, theta), 4 * warp(points, theta) - 1, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_points_outside_move_with_the_piece_next_to_them(n_cells):
    """A step can leave a point outside by a little; the map goes on there without a jump."""
    d = len(n_cells)
    warp = SimplexWarp(n_cells, n_steps=30)
    theta = random_theta(warp)
    face = random_points(200, d)
    face[..., 0] = 1.0
    out = face.clone()
    out[..., 0] += 1e-9
    assert (warp(out, theta) - warp(face, theta)).abs().max() < 1e-7
    far = warp(random_points(200, d) * 3 - 1, theta)
    assert torch.isfinite(far).all()


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_gradients_against_finite_differences(n_cells, step):
    """Along one direction of every input, point by point. The map of the steps is not
    continuous: where a step leaves a point depends on the piece that the point is in, and the
    two pieces of a side do not agree beyond the first order of the step. A point that changes
    piece within the difference is then off by far, and there can be a few of those."""
    d = len(n_cells)
    warp = SimplexWarp(n_cells, n_steps=20, step=step)
    inputs = (random_points(400, d, lead=(2,)), random_theta(warp, lead=(2,)), torch.tensor([[0.8], [-1.1]], dtype=D))
    eps = 1e-6
    for k in range(3):
        direction = torch.randn(inputs[k].shape, dtype=D, generator=torch.Generator().manual_seed(6 + k))
        along = tuple(direction if i == k else torch.zeros_like(a) for i, a in enumerate(inputs))
        _, exact = torch.autograd.functional.jvp(lambda *a: warp(*a), inputs, along)
        with torch.no_grad():
            moved = [[a + sign * eps * direction if i == k else a for i, a in enumerate(inputs)] for sign in (1, -1)]
            slope = (warp(*moved[0]) - warp(*moved[1])) / (2 * eps)
        off = ((slope - exact).abs() > 1e-6 * (1 + exact.abs())).any(-1)
        assert off.sum() <= 4, "%d of %d points" % (off.sum(), off.numel())
        assert exact.abs().max() > 0.1


def test_images_and_volumes_are_read_at_the_warped_positions():
    for n_cells, size in (((3, 3), (17, 19)), ((2, 2, 2), (7, 8, 9))):
        warp = SimplexWarp(n_cells, n_steps=10)
        image = torch.rand(2, 3, *size, dtype=D, generator=torch.Generator().manual_seed(1))
        still = warp.identity_params(2, D)
        torch.testing.assert_close(warp.warp_image(image, still), image, rtol=1e-12, atol=1e-13)
        larger = tuple(2 * n for n in size)
        moved = warp.warp_image(image, random_theta(warp, 0.3, lead=(2,)), size=larger)
        assert moved.shape == (2, 3, *larger)
        assert (moved - warp.warp_image(image, still, size=larger)).abs().max() > 0.05


def test_an_image_is_read_where_the_exact_flow_reads_it():
    """The same field and the same convention for the rows and the columns as `TriangleWarp`."""
    exact, stepped = TriangleWarp((4, 4)), SimplexWarp((4, 4), n_steps=200)
    rows = torch.linspace(0, 1, 40, dtype=D)[:, None].expand(40, 30)
    image = torch.stack([rows, torch.linspace(0, 1, 30, dtype=D)[None].expand(40, 30) ** 2])[None]  # [1, 2, 40, 30], smooth
    theta = random_theta(exact, 0.1)
    reference = exact.warp_image(image, theta)
    assert (stepped.warp_image(image, theta) - reference).abs().max() < 1e-4
    assert (image - reference).abs().max() > 1e-2


def test_the_checks_of_the_inputs_can_be_left_out():
    for n_cells in SHAPES:
        checked, loose = SimplexWarp(n_cells, n_steps=10), SimplexWarp(n_cells, n_steps=10, validate=False)
        theta, points = random_theta(checked, lead=(2,)), random_points(50, len(n_cells), lead=(2,))
        assert (loose(points, theta) == checked(points, theta)).all()
        assert torch.isnan(loose(points * float("nan"), theta)).all()


def test_what_is_not_accepted():
    with pytest.raises(ValueError, match="n_cells"):
        SimplexWarp((4,))
    with pytest.raises(ValueError, match="n_cells"):
        SimplexWarp((4, 0))
    with pytest.raises(ValueError, match="n_steps"):
        SimplexWarp((4, 4), n_steps=0)
    with pytest.raises(ValueError, match="step"):
        SimplexWarp((4, 4), step="rk4")
    with pytest.raises(ValueError, match="gradient"):
        SimplexWarp((4, 4), gradient="closed_form")
    with pytest.raises(ValueError, match="domain"):
        SimplexWarp((4, 4), domain=[(0, 1)])
    with pytest.raises(ValueError, match="%d steps" % MAX_KERNEL_STEPS):
        SimplexWarp((4, 4), n_steps=MAX_KERNEL_STEPS + 1, gradient="kernel")
    warp = SimplexWarp((4, 4))
    theta = random_theta(warp)
    with pytest.raises(ValueError, match="theta"):
        warp(random_points(5, 2), theta[:, :-1])
    with pytest.raises(ValueError, match="points"):
        warp(random_points(5, 3), theta)
    with pytest.raises(TypeError, match="float32"):
        warp(random_points(5, 2).float(), theta)
    with pytest.raises(ValueError, match="finite"):
        warp(random_points(5, 2) * float("nan"), theta)
    with pytest.raises(ValueError, match="t must"):
        warp(random_points(5, 2), theta, torch.ones(3, dtype=D))


def test_the_gpu_matches_the_cpu(gpu):
    """The steps taken with tensor operations, on the two kinds of GPU. The rounding is not
    that of the CPU, and a point that is closer than that to a side of a piece takes another
    piece and ends elsewhere, by something of the order of the square of a step: a few may."""
    for n_cells in SHAPES:
        d = len(n_cells)
        warp = SimplexWarp(n_cells, n_steps=20)
        theta = random_theta(warp, lead=(2,), dtype=torch.float32).requires_grad_(True)
        points = random_points(300, d, lead=(2,), dtype=torch.float32)
        y = warp(points, theta)
        (gradient,) = torch.autograd.grad(y.square().sum(), theta)
        there = theta.detach().to(gpu).requires_grad_(True)
        y_gpu = warp(points.to(gpu), there)
        assert y_gpu.device.type == gpu
        (gradient_gpu,) = torch.autograd.grad(y_gpu.square().sum(), there)
        apart = (y_gpu.detach().cpu() - y.detach()).abs().amax(-1)
        assert apart.median() < 2e-6 and (apart > 2e-5).float().mean() < 0.01 and apart.max() < 2e-3
        assert (gradient_gpu.cpu() - gradient).norm() < 1e-2 * gradient.norm()


# ---- the compiled kernels


def both(n_cells, step, n_steps, points, theta, t, weights):
    """[(map, gradients in the points, the parameters and the time)]: with tensor operations, compiled."""
    found = []
    for gradient in ("autograd", "kernel"):
        warp = SimplexWarp(n_cells, n_steps=n_steps, step=step, gradient=gradient)
        y = warp(points, theta, t)
        found.append((y.detach(), torch.autograd.grad((y * weights).sum(), (points, theta, t), allow_unused=True)))
    return found


def assert_same(found, tolerance, where=""):
    (y, in_torch), (y_kernel, compiled) = found
    assert (y_kernel == y).all(), where  # the same operations on every point
    for a, b in zip(in_torch, compiled):
        assert (a is None) == (b is None), where
        if a is not None:
            torch.testing.assert_close(b, a, rtol=tolerance, atol=tolerance * max(1.0, float(a.abs().max())), msg=where)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_the_kernel_takes_the_same_steps_and_has_their_gradients(compiled, n_cells, step, dtype):
    d = len(n_cells)
    warp = SimplexWarp(n_cells)
    tolerance = 1e-12 if dtype == torch.float64 else 2e-5
    theta = random_theta(warp, lead=(3,), dtype=dtype).requires_grad_(True)
    weights = torch.randn(3, 700, d, dtype=dtype, generator=torch.Generator().manual_seed(2))
    points = (random_points(700, d, lead=(3,), dtype=dtype) * 1.2 - 0.1).requires_grad_(True)  # some of them outside
    t = torch.tensor([[1.0], [-0.7], [0.4]], dtype=dtype, requires_grad=True)
    for n_steps in (1, 2, 17, 50):  # one stretch of steps, and several
        assert_same(both(n_cells, step, n_steps, points, theta, t, weights), tolerance, "%d steps" % n_steps)
    shared = random_points(700, d, dtype=dtype)[0].requires_grad_(True)
    assert_same(both(n_cells, step, 30, shared, theta, 1.0 * t.detach()[0, 0].requires_grad_(True), weights), tolerance, "shared points")


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_the_kernel_on_vertices_and_sides_of_the_pieces(compiled, n_cells):
    """Where a sign would choose the piece, the two choose the same."""
    d = len(n_cells)
    warp = SimplexWarp(n_cells)
    theta = random_theta(warp, lead=(2,)).requires_grad_(True)
    grid = warp.grid([4 * n + 1 for n in n_cells], D).requires_grad_(True)  # corners, centres, sides and diagonals
    weights = torch.randn(2, grid.shape[0], d, dtype=D, generator=torch.Generator().manual_seed(2))
    assert_same(both(n_cells, "exp", 25, grid, theta, torch.ones(2, 1, dtype=D, requires_grad=True), weights), 1e-12)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("n_cells", [(8, 8), (4, 4, 4)], ids=IDS)
def test_the_kernel_with_many_maps_and_many_points(compiled, n_cells, dtype):
    """Enough for several threads, which then share maps."""
    d = len(n_cells)
    warp = SimplexWarp(n_cells)
    theta = random_theta(warp, 0.1, lead=(5,), dtype=dtype).requires_grad_(True)
    points = random_points(2003, d, lead=(5,), dtype=dtype).requires_grad_(True)
    weights = torch.randn(5, 2003, d, dtype=dtype, generator=torch.Generator().manual_seed(2))
    assert_same(both(n_cells, "exp", 50, points, theta, torch.ones(5, 1, dtype=dtype, requires_grad=True), weights), 1e-11 if dtype == torch.float64 else 1e-4)


def test_the_kernel_with_the_most_steps(compiled):
    warp = SimplexWarp((3, 3))
    theta = random_theta(warp, lead=(2,)).requires_grad_(True)
    points = random_points(40, 2, lead=(2,)).requires_grad_(True)
    weights = torch.ones(2, 40, 2, dtype=D)
    assert_same(both((3, 3), "exp", MAX_KERNEL_STEPS, points, theta, torch.ones(2, 1, dtype=D, requires_grad=True), weights), 1e-11)


def test_the_kernel_with_no_points(compiled):
    warp = SimplexWarp((3, 3), gradient="kernel")
    theta = random_theta(warp, lead=(2,)).requires_grad_(True)
    y = warp(torch.empty(2, 0, 2, dtype=D), theta)
    assert y.shape == (2, 0, 2)
    (gradient,) = torch.autograd.grad(y.sum(), theta)
    assert (gradient == 0).all()


def test_the_kernel_gives_only_the_gradients_that_are_asked(compiled):
    warp = SimplexWarp((3, 3), n_steps=10, gradient="kernel")
    reference = SimplexWarp((3, 3), n_steps=10)
    theta = random_theta(warp, lead=(2,))
    points = random_points(40, 2, lead=(2,)).requires_grad_(True)
    (in_points,) = torch.autograd.grad(warp(points, theta).square().sum(), points)
    (expected,) = torch.autograd.grad(reference(points, theta).square().sum(), points)
    torch.testing.assert_close(in_points, expected, rtol=1e-12, atol=1e-13)
    assert not warp(points.detach(), theta).requires_grad
    with torch.no_grad():
        assert (warp(points, theta.requires_grad_(True)) == reference(points, theta)).all()


def test_the_kernel_refuses_second_derivatives_and_torch_func(compiled):
    """The tables of the steps come from the parameters by operations that have second
    derivatives, so a part of the answer would come out if the kernel did not refuse."""
    warp = SimplexWarp((3, 3), n_steps=10, gradient="kernel")
    theta = random_theta(warp).requires_grad_(True)
    points = random_points(20, 2)
    for second in (lambda first: first.sum().backward(), lambda first: torch.autograd.grad(first.sum(), theta)):
        (first,) = torch.autograd.grad(warp(points, theta).square().sum(), theta, create_graph=True)
        with pytest.raises(RuntimeError, match="first derivatives only"):
            second(first)
    with pytest.raises(RuntimeError, match="torch.func"):
        torch.func.grad(lambda parameters: warp(points, parameters).square().sum())(theta.detach())


def test_the_kernel_is_not_for_the_gpu_of_apple():
    if not torch.backends.mps.is_available():
        pytest.skip("no mps device")
    warp = SimplexWarp((3, 3), n_steps=10, step="midpoint", gradient="kernel")
    with pytest.raises(RuntimeError, match="autograd"):
        warp(torch.rand(20, 2, device="mps"), 0.1 * torch.randn(1, warp.n_params, device="mps"))


@pytest.mark.parametrize("n_points", [50, 4099], ids=["few_points", "many_points"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("n_cells", [(5, 4), (3, 4, 3)], ids=IDS)
def test_cuda_takes_the_steps_of_the_cpu(n_cells, dtype, n_points):
    """The CUDA kernel runs the arithmetic of the C++ one. With the same table of steps the
    maps are the same number for number; the sums of the gradients are added in another order."""
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    d = len(n_cells)
    warp = SimplexWarp(n_cells)
    mesh = simplex_mesh(n_cells, dtype)
    velocities = warp.velocities(random_theta(warp, lead=(5,), dtype=dtype))
    table = _steps(velocities, mesh, torch.tensor([[0.02], [-0.02], [0.01], [0.03], [0.02]], dtype=dtype), "exp")
    points = random_points(n_points, d, lead=(5,), dtype=dtype) * 1.2 - 0.1
    weights = torch.randn(5, n_points, d, dtype=dtype, generator=torch.Generator().manual_seed(2))
    tolerance = 1e-11 if dtype == torch.float64 else 1e-4
    for shared in (False, True):
        found = []
        for device in ("cpu", "cuda"):
            x = (points[0].expand(5, -1, -1) if shared else points).to(device).requires_grad_(True)
            there = table.to(device).requires_grad_(True)
            y = _StepKernel.apply(x, there, n_cells, 40)
            assert y.device.type == device
            gradients = torch.autograd.grad((y * weights.to(device)).sum(), (x, there))
            found.append((y.detach().cpu(), [g.cpu() for g in gradients]))
        assert_same(found, tolerance, "shared points" if shared else "")
    # and the gradient in the points alone, with no sums for the table
    x = points.cuda().requires_grad_(True)
    (alone,) = torch.autograd.grad((_StepKernel.apply(x, table.cuda(), n_cells, 40) * weights.cuda()).sum(), x)
    x = points.cuda().requires_grad_(True)
    (with_table,) = torch.autograd.grad((_StepKernel.apply(x, table.cuda().requires_grad_(True), n_cells, 40) * weights.cuda()).sum(), x)
    assert (alone == with_table).all()


def test_cuda_with_the_whole_warp():
    """With the tables of the steps computed on each device. They differ in the rounding, and
    a point that is closer than that to a side of a piece takes another piece on the other
    device and ends elsewhere, by something of the order of the square of a step. In float32
    some of the points do."""
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    for n_cells in ((8, 8), (4, 4, 4)):
        for dtype, apart, gradients_apart in ((torch.float64, 1e-10, 1e-9), (torch.float32, 1e-3, 2e-2)):
            results = []
            for device in ("cpu", "cuda"):
                warp = SimplexWarp(n_cells, gradient="kernel")
                theta = random_theta(warp, 0.1, lead=(4,), dtype=dtype).to(device).requires_grad_(True)
                y = warp(random_points(4000, len(n_cells), dtype=dtype)[0].to(device), theta)
                (gradient,) = torch.autograd.grad(y.square().sum(), theta)
                results.append((y.detach().cpu(), gradient.cpu()))
            (y_cpu, gradient_cpu), (y_gpu, gradient_gpu) = results
            assert (y_gpu - y_cpu).abs().max() < apart
            assert (gradient_gpu - gradient_cpu).norm() < gradients_apart * gradient_cpu.norm()


# ---- crossing-term log-determinant


@pytest.mark.parametrize("n_cells", [(3, 4), (2, 3, 2)], ids=["2d", "3d"])
def test_simplex_mesh_neighbours_and_back_faces(n_cells):
    d = len(n_cells)
    mesh = simplex_mesh(n_cells)
    n_pieces = mesh.cells.shape[0]
    assert mesh.neighbours.shape == (n_pieces, d + 1)
    assert mesh.back.shape == (n_pieces, d + 1)
    assert mesh.consts.shape == (n_pieces, d + 1)
    for f in range(d + 1):
        there = mesh.neighbours[:, f] >= 0
        ours = torch.arange(n_pieces)[there]
        theirs = mesh.neighbours[there, f]
        bf = mesh.back[there, f]
        assert (mesh.neighbours[theirs, bf] == ours).all()
        assert (mesh.back[theirs, bf] == f).all()
        # shared vertices of face f match those of face bf in neighbour
        for o, t_id, b_id in zip(ours[:40].tolist(), theirs[:40].tolist(), bf[:40].tolist()):
            v_ours = sorted(mesh.cells[o, k].item() for k in range(d + 1) if k != f)
            v_theirs = sorted(mesh.cells[t_id, k].item() for k in range(d + 1) if k != b_id)
            assert v_ours == v_theirs


@pytest.mark.parametrize("n_cells", SHAPES, ids=IDS)
def test_crossing_log_determinant_affine_field_is_exact(n_cells):
    d = len(n_cells)
    gen = torch.Generator().manual_seed(5)
    A = 0.4 * torch.randn(d, d, dtype=D, generator=gen)
    b = 0.1 * torch.randn(d, dtype=D, generator=gen)
    mesh = simplex_mesh(n_cells)
    velocities = (mesh.vertices @ A.T + b)[None]
    points = random_points(200, d)
    expected_ld = torch.full((1, 200), float(A.trace()), dtype=D)
    for n_steps in (1, 5, 20):
        for ct in (True, False):
            _, ld = simplex_flow(points, velocities, n_cells, t=1.0, n_steps=n_steps, log_determinant=True, crossing_term=ct)
            torch.testing.assert_close(ld, expected_ld, rtol=1e-12, atol=1e-12)


def test_crossing_log_determinant_2d_matches_exact_triangle_warp():
    """In 2D, plain log-det gradient stays biased (>10%) while crossing_term=True drops <0.5%."""
    n_cells = (8, 8)
    exact = TriangleWarp(n_cells)
    # Smooth field (as in the premise protocol) so 16 steps resolve the trajectories well
    at = exact.vertices(D)
    V = 0.08 * torch.stack(
        [
            torch.sin(math.pi * at[:, 0]) * torch.cos(math.pi * at[:, 1]),
            torch.sin(math.pi * at[:, 1]) * torch.sin(math.pi * at[:, 0]),
        ],
        -1,
    )
    corners = V[: (n_cells[0] + 1) * (n_cells[1] + 1)].reshape(n_cells[0] + 1, n_cells[1] + 1, 2)
    theta = torch.cat(
        [corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), V[(n_cells[0] + 1) * (n_cells[1] + 1) :].reshape(-1)]
    )[None]
    points = random_points(1500, 2, seed=4)
    th_ex = theta.clone().requires_grad_(True)
    y_ex, ld_ex = exact.forward_with_log_determinant(points, th_ex)
    (g_ex,) = torch.autograd.grad(ld_ex.mean(), th_ex)

    warp = SimplexWarp(n_cells, n_steps=16, step="exp")
    th_p = theta.clone().requires_grad_(True)
    _, ld_p = warp.forward_with_log_determinant(points, th_p, crossing_term=False)
    (g_p,) = torch.autograd.grad(ld_p.mean(), th_p)

    th_c = theta.clone().requires_grad_(True)
    y_c, ld_c = warp.forward_with_log_determinant(points, th_c, crossing_term=True)
    (g_c,) = torch.autograd.grad(ld_c.mean(), th_c)

    plain_err = float((g_p - g_ex).norm() / g_ex.norm())
    cross_err = float((g_c - g_ex).norm() / g_ex.norm())
    assert plain_err > 0.10
    assert cross_err < 0.005
    assert abs(float(ld_c.mean().detach()) - float(ld_ex.mean().detach())) < 1e-5
    torch.testing.assert_close(y_c.detach(), y_ex.detach(), rtol=0, atol=5e-4)


@pytest.mark.parametrize("n_cells", [(4, 4), (3, 3, 3)], ids=["2d", "3d"])
@pytest.mark.parametrize("n_steps", [2, 16])
@pytest.mark.parametrize("step", STEPS)
def test_crossing_log_determinant_gradient_matches_finite_differences(n_cells, n_steps, step):
    """Verify crossing-term log-det gradient against central differences in 2D and 3D,
    including small n_steps=2 where single steps cross multiple simplex faces."""
    d = len(n_cells)
    warp = SimplexWarp(n_cells, n_steps=n_steps, step=step)
    theta = random_theta(warp, 0.15, seed=1, lead=(2,))
    points = random_points(300, d, seed=2, lead=(2,))
    t = torch.tensor([[0.9], [-0.7]], dtype=D)

    th_r = theta.clone().requires_grad_(True)
    _, ld = warp.forward_with_log_determinant(points, th_r, t=t, crossing_term=True)
    (grad,) = torch.autograd.grad(ld.mean(), th_r)

    gen = torch.Generator().manual_seed(11)
    eps = 1e-7
    for _ in range(3):
        direction = torch.randn(theta.shape, dtype=D, generator=gen)
        with torch.no_grad():
            up = warp.forward_with_log_determinant(points, theta + eps * direction, t=t, crossing_term=True)[1].mean()
            dn = warp.forward_with_log_determinant(points, theta - eps * direction, t=t, crossing_term=True)[1].mean()
        slope = float((up - dn) / (2 * eps))
        pred = float((direction * grad).sum())
        assert abs(slope - pred) / max(abs(slope), 1e-12) < 1e-4


@pytest.mark.parametrize("n_cells", [(3, 4), (2, 2, 2)], ids=["2d", "3d"])
def test_crossing_log_determinant_inverse_domain_float32_and_zero_points(n_cells):
    d = len(n_cells)
    warp = SimplexWarp(n_cells, n_steps=25)
    theta = random_theta(warp, 0.12, lead=(2,))
    points = random_points(120, d, lead=(2,))
    y, ld = warp.forward_with_log_determinant(points, theta, t=0.8)
    back, ld_back = warp.inverse_with_log_determinant(y, theta, t=0.8)
    torch.testing.assert_close(back, points, rtol=0, atol=1e-3)
    torch.testing.assert_close(ld_back, -ld, rtol=0, atol=2e-2)

    # domain invariance of log-determinant
    dom = SimplexWarp(n_cells, n_steps=25, domain=[(-1.0, 3.0)] * d)
    _, ld_dom = dom.forward_with_log_determinant(4 * points - 1, theta, t=0.8)
    torch.testing.assert_close(ld_dom, ld, rtol=1e-12, atol=1e-12)

    # float32 finite forward + backward matching float64
    th32 = theta.float().requires_grad_(True)
    y32, ld32 = warp.forward_with_log_determinant(points.float(), th32, t=0.8)
    assert torch.isfinite(y32).all() and torch.isfinite(ld32).all()
    (g32,) = torch.autograd.grad(ld32.mean(), th32)
    assert torch.isfinite(g32).all()
    th64 = theta.clone().requires_grad_(True)
    _, ld64 = warp.forward_with_log_determinant(points, th64, t=0.8)
    (g64,) = torch.autograd.grad(ld64.mean(), th64)
    torch.testing.assert_close(ld32.double(), ld64, rtol=1e-4, atol=1e-4)
    assert float((g32.double() - g64).norm() / g64.norm()) < 1e-3

    # zero points
    y0, ld0 = warp.forward_with_log_determinant(torch.empty(2, 0, d, dtype=D), theta)
    assert y0.shape == (2, 0, d) and ld0.shape == (2, 0)


@pytest.mark.parametrize("n_cells", [(7, 9), (4, 5, 6)], ids=["2d", "3d"])
def test_g1_neon_kernel_bit_exact_and_gradient_parity(compiled, n_cells):
    """Compiled float32 SimplexWarp kernel (including ARM64 NEON path) must match tensor ops
    bit-for-bit on forward (including tail lengths and out-of-domain points) and to rounding on backward."""
    d = len(n_cells)
    torch.manual_seed(42)
    wa = SimplexWarp(n_cells, n_steps=50, gradient="autograd")
    wk = SimplexWarp(n_cells, n_steps=50, gradient="kernel")
    pts = -0.05 + 1.10 * torch.rand(3, 519, d, dtype=torch.float32)  # non-multiple of 4/8 + outside unit box
    th = 0.18 * torch.randn(3, wa.n_params, dtype=torch.float32)

    pa, tha = pts.clone().requires_grad_(True), th.clone().requires_grad_(True)
    pk, thk = pts.clone().requires_grad_(True), th.clone().requires_grad_(True)
    ya = wa(pa, tha)
    yk = wk(pk, thk)
    assert torch.equal(ya, yk), f"Forward not bit-exact: max diff = {float((ya - yk).abs().max()):.3e}"

    gen = torch.Generator().manual_seed(7)
    w = torch.randn(ya.shape, dtype=torch.float32, generator=gen)
    g_pa, g_tha = torch.autograd.grad((ya * w).sum(), (pa, tha))
    g_pk, g_thk = torch.autograd.grad((yk * w).sum(), (pk, thk))
    torch.testing.assert_close(g_pk, g_pa, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(g_thk, g_tha, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("d", [2, 3])
def test_g1_block_exp_minus_one_matches_reference(d):
    """Chunked block-triangular _BlockExpMinusOne must match _exp_minus_one forward and backward."""
    from diffwarp.simplex import _BlockExpMinusOne, _exp_minus_one

    torch.manual_seed(13)
    for scale in (0.1, 2.5):
        hA = (scale * torch.randn(4, 9, d, d, dtype=D)).requires_grad_(True)
        hv = (scale * torch.randn(4, 9, d, 1, dtype=D)).requires_grad_(True)
        gA, gv = torch.randn_like(hA), torch.randn_like(hv)
        eA, ev = _BlockExpMinusOne.apply(hA, hv)
        ghA, ghv = torch.autograd.grad((eA * gA).sum() + (ev * gv).sum(), (hA, hv))
        gen = torch.cat([torch.cat([hA, hv], -1), hA.new_zeros(4, 9, 1, d + 1)], -2)
        ref = _exp_minus_one(gen)
        rA, rv = ref[..., :d, :d], ref[..., :d, d:]
        rhA, rhv = torch.autograd.grad((rA * gA).sum() + (rv * gv).sum(), (hA, hv))
        torch.testing.assert_close(eA, rA, rtol=0, atol=1e-13)
        torch.testing.assert_close(ev, rv, rtol=0, atol=1e-13)
        torch.testing.assert_close(ghA, rhA, rtol=1e-11, atol=1e-11)
        torch.testing.assert_close(ghv, rhv, rtol=1e-11, atol=1e-11)

