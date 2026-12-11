"""The bijections of a box: against the closed form of one variable, an ODE solver and autograd."""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator

from diffwarp import BoxWarp, CPAWarp
from diffwarp import functional as F
from diffwarp.box import _cells_ahead, axis_flow, box_flow, box_velocity, split_schedule

D = torch.float64
SHAPES = [(6, 5), (4, 3, 5)]


def smooth_fields(cells, amplitude, seed=0):
    """The components [1, n_0 + 1, ...] of a smooth field that keeps the box: a few waves, zero on
    the two faces across the axis of each component, the largest velocity equal to `amplitude`."""
    rng = np.random.default_rng(seed)
    axes = np.meshgrid(*[np.linspace(0, 1, n + 1) for n in cells], indexing="ij")
    fields = []
    for k in range(len(cells)):
        U = np.zeros_like(axes[0])
        for _ in range(4):
            wave = rng.normal()
            for x in axes:
                wave = wave * np.sin(rng.uniform(1, 5) * x + rng.uniform(0, 6))
            U += wave
        U *= np.sin(np.pi * axes[k])
        U = np.moveaxis(U, k, 0)
        U[0] = U[-1] = 0
        U = np.moveaxis(U, 0, k)
        fields.append(torch.tensor(amplitude * U / np.abs(U).max(), dtype=D)[None])
    return fields


def random_points(n, d, seed=0):
    return torch.rand(1, n, d, dtype=D, generator=torch.Generator().manual_seed(seed))


def random_theta(warp, strength, seed=0, lead=(1,)):
    return strength * torch.randn(*lead, warp.n_params, dtype=D, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------- one sub-step


def test_along_one_axis_it_is_the_closed_form_flow_of_one_variable():
    box, line = BoxWarp((8,)), CPAWarp(8)
    theta = random_theta(box, 1.0, lead=(3,))
    x = torch.rand(3, 50, dtype=D, generator=torch.Generator().manual_seed(1))
    for t in (1.0, -0.6):
        y, log_det = box.forward_with_log_determinant(x[..., None], theta, t=t)
        expected, log_derivative = line.forward_with_log_derivative(x, theta, t=t)
        torch.testing.assert_close(y[..., 0], expected, rtol=0, atol=1e-14)
        torch.testing.assert_close(log_det, log_derivative, rtol=0, atol=1e-13)


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("t", [1.0, -0.4])
def test_a_sub_step_is_the_flow_of_the_field_on_each_line(cells, t):
    # The field on the line through each point, interpolated by SciPy, and one closed-form flow
    # per point: what `axis_flow` computes without building the lines
    d = len(cells)
    points = random_points(200, d)
    for axis in range(d):
        U = smooth_fields(cells, 1.5, seed=axis)[axis]
        interpolate = RegularGridInterpolator([np.linspace(0, 1, n + 1) for n in cells], U[0].numpy())
        V = np.empty((points.shape[1], cells[axis] + 1))
        for k in range(cells[axis] + 1):
            at_vertex = points[0].numpy().copy()
            at_vertex[:, axis] = k / cells[axis]
            V[:, k] = interpolate(at_vertex)
        expected, log_derivative = F.cpa_flow(points[0, :, axis, None], torch.tensor(V), t, log_derivative=True)
        y, log_d = axis_flow(points, U, axis, t)
        torch.testing.assert_close(y[0], expected[:, 0], rtol=0, atol=1e-13)
        torch.testing.assert_close(log_d[0], log_derivative[:, 0], rtol=0, atol=1e-12)


def test_the_sub_steps_of_a_schedule():
    assert split_schedule(1, 3) == [(0, pytest.approx(1.0))]
    assert split_schedule(2, 1) == [(0, 0.5), (1, 1.0), (0, 0.5)]
    assert [axis for axis, _ in split_schedule(3, 1)] == [0, 1, 2, 1, 0]
    for n_dims, n_steps in ((2, 4), (3, 3)):
        schedule = split_schedule(n_dims, n_steps)
        assert len(schedule) == 2 * (n_dims - 1) * n_steps + 1
        assert schedule == schedule[::-1]  # symmetric: the same sub-steps backwards undo it
        for axis in range(n_dims):
            assert sum(fraction for k, fraction in schedule if k == axis) == pytest.approx(1.0)


def test_the_bound_on_the_cells_a_point_can_enter():
    # At most the distance the fastest vertex covers, in cells, and one more for the cell a
    # point leaves; never more than there are
    assert _cells_ahead(0.0, 1.0, 16) == 1
    assert _cells_ahead(0.15, 0.5, 16) == 2
    assert _cells_ahead(0.15, 1.0, 16) == 3
    assert _cells_ahead(1.0, 0.5, 8) == 5
    assert _cells_ahead(1.0, 1.0, 8) == 8 and _cells_ahead(50.0, 1.0, 8) == 8
    assert _cells_ahead(float("nan"), 1.0, 8) == 8 and _cells_ahead(float("inf"), 1.0, 8) == 8


@pytest.mark.parametrize("cells", SHAPES)
def test_the_bound_is_enough_for_every_point(cells, monkeypatch):
    # On a GPU the rounds are not stopped early: as many as the bound says are run. That is
    # forced here on the CPU, and it leaves the points where the early stop does
    import diffwarp.box as module

    d = len(cells)
    points = random_points(300, d)
    rounds = []
    cross = module._cross

    def counted(*args):
        rounds.append(1)
        return cross(*args)

    monkeypatch.setattr(module, "_STAGES", (module._locate, module._begin, counted, module._end))
    for amplitude in (0.3, 2.0, 20.0):
        fields = smooth_fields(cells, amplitude)
        del rounds[:]
        expected = box_flow(points, fields, n_steps=2)
        stopped_early = len(rounds)
        del rounds[:]
        with monkeypatch.context() as patch:
            patch.setattr(torch.compiler, "is_compiling", lambda: True)
            bounded = box_flow(points, fields, n_steps=2)
        assert len(rounds) == sum(_cells_ahead(amplitude, fraction, cells[axis]) for axis, fraction in split_schedule(d, 2))
        assert stopped_early <= len(rounds)
        for got, wanted in zip(bounded, expected):
            assert torch.equal(got, wanted)


# ---------------------------------------------------------------- the map


@pytest.mark.parametrize("cells", SHAPES)
def test_zero_parameters_and_zero_time_are_the_identity(cells):
    warp = BoxWarp(cells, n_steps=2)
    points = random_points(100, len(cells))
    y, log_det = warp.forward_with_log_determinant(points, warp.identity_params(dtype=D))
    assert torch.equal(y, points) and not log_det.any()
    y, log_det = warp.forward_with_log_determinant(points, random_theta(warp, 1.0), t=0.0)
    assert torch.equal(y, points) and not log_det.any()


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("basis", ["step", "nodal"])
@pytest.mark.parametrize("n_steps", [1, 3])
def test_inverse_undoes_forward(cells, basis, n_steps):
    warp = BoxWarp(cells, n_steps=n_steps, basis=basis)
    theta = random_theta(warp, 0.6, lead=(2,))
    points = random_points(300, len(cells))[0]
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert (y - points).abs().max() > 0.05  # the maps are not close to the identity
    back, log_det_back = warp.inverse_with_log_determinant(y, theta)
    torch.testing.assert_close(back, points.expand_as(back), rtol=0, atol=1e-11)
    torch.testing.assert_close(log_det_back, -log_det, rtol=0, atol=1e-10)
    torch.testing.assert_close(warp.forward(y, theta, t=-1.0), back, rtol=0, atol=0)


@pytest.mark.parametrize("cells", SHAPES)
def test_log_determinant_is_that_of_the_jacobian(cells):
    d = len(cells)
    warp = BoxWarp(cells, n_steps=2)
    theta = random_theta(warp, 0.5)
    points = random_points(12, d)
    _, log_det = warp.forward_with_log_determinant(points, theta)
    jacobian = torch.autograd.functional.jacobian(lambda p: warp(p, theta)[0], points[0])  # [n, d, n, d]
    blocks = torch.stack([jacobian[i, :, i, :] for i in range(points.shape[1])])
    determinant = torch.linalg.det(blocks)
    assert (determinant > 0).all()
    torch.testing.assert_close(log_det[0], determinant.log(), rtol=0, atol=1e-11)


@pytest.mark.parametrize("cells", [(8, 8), (5, 6, 4)])
def test_converges_to_the_flow_of_the_whole_field_with_order_two(cells):
    d = len(cells)
    fields = smooth_fields(cells, 0.2)
    points = random_points(60, d)

    def rhs(_, y):
        return box_velocity(torch.from_numpy(y.reshape(1, -1, d)), fields).numpy().ravel()

    solution = solve_ivp(rhs, (0.0, 1.0), points.numpy().ravel(), method="DOP853", rtol=1e-11, atol=1e-13)
    reference = torch.from_numpy(solution.y[:, -1].reshape(1, -1, d))
    errors = [(box_flow(points, fields, n_steps=n)[0] - reference).norm(dim=-1).mean().item() for n in (2, 4, 8)]
    assert errors[2] < 2e-4
    assert 3.0 < errors[0] / errors[1] < 5.5 and 3.0 < errors[1] / errors[2] < 5.5


@pytest.mark.parametrize("cells", SHAPES)
def test_the_box_is_kept(cells):
    # Points on the faces stay on them, the corners do not move, and nothing leaves, however
    # strong the field
    d = len(cells)
    warp = BoxWarp(cells, n_steps=2)
    theta = random_theta(warp, 5.0)
    on_grid = warp.grid([7] * d, dtype=D)
    points = torch.cat([on_grid, random_points(200, d)[0]])
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert torch.isfinite(y).all() and torch.isfinite(log_det).all()
    assert (y >= 0).all() and (y <= 1).all()
    for axis in range(d):
        for face in (0.0, 1.0):
            on_face = points[:, axis] == face
            assert on_face.any() and (y[0, on_face, axis] == face).all()
    corners = ((points == 0) | (points == 1)).all(1)
    assert corners.sum() == 2**d and torch.equal(y[0, corners], points[corners])


@pytest.mark.parametrize("cells", [(3, 4), (3, 2, 3)])
@pytest.mark.parametrize("basis", ["step", "nodal"])
def test_gradients_match_finite_differences(cells, basis):
    warp = BoxWarp(cells, n_steps=2, basis=basis)
    theta = random_theta(warp, 0.4).requires_grad_()
    points = (0.05 + 0.9 * random_points(6, len(cells))).requires_grad_()
    time = torch.tensor([0.8], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p, th, t: warp.forward_with_log_determinant(p, th, t=t), (points, theta, time), eps=1e-6, atol=1e-6)


def test_velocity_is_the_field():
    cells = (4, 3, 5)
    warp = BoxWarp(cells, basis="nodal")
    theta = random_theta(warp, 1.0, lead=(2,))
    fields = warp.fields(theta)
    assert [tuple(U.shape) for U in fields] == [(2, 5, 4, 6)] * 3
    at_vertices = warp.velocity(warp.grid([n + 1 for n in cells], dtype=D), theta)
    for axis, U in enumerate(fields):
        torch.testing.assert_close(at_vertices[..., axis], U.reshape(2, -1), rtol=0, atol=1e-15)
        ends = U.movedim(axis + 1, 1)
        assert not ends[:, 0].any() and not ends[:, -1].any()  # zero on the two faces across its axis
    # inside a cell each component is linear along its own axis
    a, b = torch.tensor([[0.30, 0.4, 0.5]], dtype=D), torch.tensor([[0.45, 0.4, 0.5]], dtype=D)
    middle = warp.velocity((a + b) / 2, theta)[..., 0]
    torch.testing.assert_close(middle, (warp.velocity(a, theta)[..., 0] + warp.velocity(b, theta)[..., 0]) / 2, rtol=0, atol=1e-15)


@pytest.mark.parametrize("cells", SHAPES)
def test_both_bases_give_fields_that_keep_the_box(cells):
    for basis in ("step", "nodal"):
        warp = BoxWarp(cells, basis=basis)
        assert warp.n_params == sum((n - 1) * math.prod(m + 1 for j, m in enumerate(cells) if j != k) for k, n in enumerate(cells))
        for axis, U in enumerate(warp.fields(random_theta(warp, 1.0))):
            ends = U.movedim(axis + 1, 1)
            assert U.abs().max() > 0 and not ends[:, 0].any() and not ends[:, -1].any()


def test_one_map_per_row_of_parameters_with_any_leading_dimensions():
    warp = BoxWarp((4, 5), n_steps=2)
    theta = random_theta(warp, 0.5, lead=(2, 3))
    shared = random_points(40, 2)[0]
    times = torch.tensor([[1.0, 0.5, -0.3], [0.2, -1.0, 0.7]], dtype=D)
    y, log_det = warp.forward_with_log_determinant(shared, theta, t=times)
    assert y.shape == (2, 3, 40, 2) and log_det.shape == (2, 3, 40)
    own = shared.expand(2, 3, 40, 2).clone()
    torch.testing.assert_close(warp(own, theta, t=times[..., None]), y, rtol=0, atol=0)
    for i in range(2):
        for j in range(3):
            one, one_log = warp.forward_with_log_determinant(shared, theta[i, j][None], t=float(times[i, j]))
            torch.testing.assert_close(y[i, j], one[0], rtol=0, atol=1e-15)
            torch.testing.assert_close(log_det[i, j], one_log[0], rtol=0, atol=1e-14)
    # the number of steps can be changed in the call
    torch.testing.assert_close(warp(shared, theta, n_steps=5), BoxWarp((4, 5), n_steps=5)(shared, theta), rtol=0, atol=0)


@pytest.mark.parametrize("cells", SHAPES)
def test_half_the_time_twice_is_the_whole_time_with_twice_the_steps(cells):
    # With a fixed number of steps the maps of different times are not one flow: two halves are
    # the map of the whole time with the steps doubled, and differ from it with the same steps
    warp = BoxWarp(cells, n_steps=1)
    theta = random_theta(warp, 0.5)
    points = random_points(200, len(cells))
    twice = warp(warp(points, theta, t=0.5), theta, t=0.5)
    torch.testing.assert_close(twice, warp(points, theta, n_steps=2), rtol=0, atol=1e-13)
    assert (twice - warp(points, theta)).abs().max() > 1e-4


def test_a_domain_other_than_the_unit_box():
    domain = ((-1.0, 3.0), (10.0, 10.5))
    unit, scaled = BoxWarp((4, 5)), BoxWarp((4, 5), domain=domain)
    theta = random_theta(unit, 0.5)
    points = random_points(50, 2)
    lo, side = torch.tensor([-1.0, 10.0], dtype=D), torch.tensor([4.0, 0.5], dtype=D)
    y, log_det = unit.forward_with_log_determinant(points, theta)
    y_scaled, log_det_scaled = scaled.forward_with_log_determinant(lo + points * side, theta)
    torch.testing.assert_close(y_scaled, lo + y * side, rtol=0, atol=1e-13)
    torch.testing.assert_close(log_det_scaled, log_det, rtol=0, atol=1e-11)
    torch.testing.assert_close(scaled.inverse(y_scaled, theta), lo + points * side, rtol=0, atol=1e-12)
    assert scaled.grid((3, 2), dtype=D).tolist() == [[-1, 10], [-1, 10.5], [1, 10], [1, 10.5], [3, 10], [3, 10.5]]


# ---------------------------------------------------------------- images


def blobs(size, seed=0):
    rng = np.random.default_rng(seed)
    axes = np.meshgrid(*[np.linspace(0, 1, n) for n in size], indexing="ij")
    image = np.zeros(size)
    for _ in range(5):
        centre = rng.uniform(0.2, 0.8, len(size))
        image += np.exp(-sum((x - c) ** 2 for x, c in zip(axes, centre)) / (2 * rng.uniform(0.05, 0.12) ** 2))
    return torch.tensor(image, dtype=D)[None, None]


def test_an_image_is_read_at_the_warped_positions():
    warp = BoxWarp((5, 6), n_steps=2)
    image = blobs((48, 40))
    assert torch.allclose(warp.warp_image(image, warp.identity_params(dtype=D)), image, rtol=0, atol=1e-12)
    theta = random_theta(warp, 0.1)
    warped = warp.warp_image(image, theta)
    assert warped.shape == image.shape and (warped - image).abs().max() > 0.05
    # out(p) = image(w(p)), against SciPy reading the image at the images of the pixels
    y = warp(warp.grid((48, 40), dtype=D), theta)[0].numpy()
    read = RegularGridInterpolator([np.linspace(0, 1, 48), np.linspace(0, 1, 40)], image[0, 0].numpy())(y)
    np.testing.assert_allclose(warped[0, 0].numpy().ravel(), read, rtol=0, atol=1e-12)
    assert warp.warp_image(image, theta, size=(20, 30)).shape == (1, 1, 20, 30)


def test_warping_back_recovers_the_image_up_to_the_interpolation():
    # The map is undone exactly; what is left is the error of reading the image twice between
    # pixels, which goes away as the image gets finer
    warp = BoxWarp((5, 6), n_steps=2)
    theta = random_theta(warp, 0.1)
    errors = []
    for size in ((48, 40), (192, 160)):
        image = blobs(size)
        back = warp.warp_image(warp.warp_image(image, theta), theta, t=-1.0)
        errors.append((back - image).abs().max().item())
    assert errors[1] < 0.02 and errors[1] < errors[0] / 4


def test_the_first_coordinate_runs_along_the_first_axis_of_the_image():
    # A field that only moves the first coordinate, the same on every line: an image that is
    # constant along the first axis does not change, one that varies along it does
    warp = BoxWarp((4, 4), basis="nodal")
    theta = torch.zeros(1, warp.n_params, dtype=D)
    theta[0, : 3 * 5] = 0.5  # the component along the first axis, at its interior vertices
    rows = torch.linspace(0, 1, 32, dtype=D)[:, None].expand(32, 24).clone()[None, None]
    columns = torch.linspace(0, 1, 24, dtype=D)[None, :].expand(32, 24).clone()[None, None]
    assert torch.allclose(warp.warp_image(columns, theta), columns, rtol=0, atol=1e-13)
    assert (warp.warp_image(rows, theta) - rows).abs().max() > 0.05


def test_volumes():
    warp = BoxWarp((3, 4, 2))
    volume = blobs((10, 12, 8))
    assert torch.allclose(warp.warp_image(volume, warp.identity_params(dtype=D)), volume, rtol=0, atol=1e-12)
    theta = random_theta(warp, 0.3)
    y = warp(warp.grid((10, 12, 8), dtype=D), theta)[0].numpy()
    read = RegularGridInterpolator([np.linspace(0, 1, n) for n in (10, 12, 8)], volume[0, 0].numpy())(y)
    np.testing.assert_allclose(warp.warp_image(volume, theta)[0, 0].numpy().ravel(), read, rtol=0, atol=1e-12)


# ---------------------------------------------------------------- precision, devices, inputs


@pytest.mark.parametrize("cells", SHAPES)
def test_float32_agrees_with_float64(cells):
    warp = BoxWarp(cells, n_steps=2)
    theta = random_theta(warp, 0.5)
    points = random_points(500, len(cells))
    y, log_det = warp.forward_with_log_determinant(points, theta)
    y32, log_det32 = warp.forward_with_log_determinant(points.float(), theta.float())
    assert y32.dtype == log_det32.dtype == torch.float32
    torch.testing.assert_close(y32.double(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_det32.double(), log_det, rtol=0, atol=2e-3)
    back = warp.inverse(y32, theta.float())
    torch.testing.assert_close(back, points.float(), rtol=0, atol=2e-5)


def test_gpu_matches_the_cpu(gpu):
    warp = BoxWarp((6, 5), n_steps=2)
    theta = random_theta(warp, 0.5).float().requires_grad_()
    points = random_points(2000, 2).float()
    y, log_det = warp.forward_with_log_determinant(points, theta)
    (gradient,) = torch.autograd.grad(y.sum() + log_det.sum(), theta)
    theta_gpu = theta.detach().to(gpu).requires_grad_()
    y_gpu, log_det_gpu = warp.forward_with_log_determinant(points.to(gpu), theta_gpu)
    assert y_gpu.device.type == log_det_gpu.device.type == gpu
    (gradient_gpu,) = torch.autograd.grad(y_gpu.sum() + log_det_gpu.sum(), theta_gpu)
    torch.testing.assert_close(y_gpu.cpu(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_det_gpu.cpu(), log_det, rtol=0, atol=2e-3)
    torch.testing.assert_close(gradient_gpu.cpu(), gradient, rtol=1e-3, atol=1e-2)
    image = blobs((32, 32)).float()
    torch.testing.assert_close(warp.warp_image(image.to(gpu), theta_gpu).cpu(), warp.warp_image(image, theta), rtol=0, atol=1e-4)


@pytest.mark.slow
def test_compiled_stages_give_the_same_map_and_gradients():
    eager, compiled = BoxWarp((5, 4), n_steps=2), BoxWarp((5, 4), n_steps=2, compiled=True)
    assert "compiled=True" in repr(compiled) and "compiled" not in repr(eager)
    theta = random_theta(eager, 0.5).float().requires_grad_()
    points = random_points(400, 2).float()

    def outputs(warp):
        y, log_det = warp.forward_with_log_determinant(points, theta)
        (gradient,) = torch.autograd.grad((y**2).sum() + log_det.sum(), theta)
        with torch.no_grad():
            back = warp.inverse(y, theta)
        return y.detach(), log_det.detach(), gradient, back

    for got, wanted in zip(outputs(compiled), outputs(eager)):
        torch.testing.assert_close(got, wanted, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(outputs(compiled)[3], points, rtol=0, atol=2e-5)


def test_what_is_refused():
    with pytest.raises(ValueError, match="at least 2"):
        BoxWarp((4, 1))
    with pytest.raises(ValueError, match="basis"):
        BoxWarp((4, 4), basis="sine")
    with pytest.raises(ValueError, match="n_steps"):
        BoxWarp((4, 4), n_steps=0)
    with pytest.raises(ValueError, match="domain"):
        BoxWarp((4, 4), domain=((0, 1),))
    warp = BoxWarp((4, 4))
    theta, points = warp.identity_params(dtype=D), random_points(5, 2)
    with pytest.raises(ValueError, match="theta must be"):
        warp(points, theta[:, :-1])
    with pytest.raises(ValueError, match="points must be"):
        warp(points[..., :1], theta)
    with pytest.raises(TypeError, match="float32 or both float64"):
        warp(points.float(), theta)
    with pytest.raises(ValueError, match="in the box"):
        warp(points + 1, theta)
    with pytest.raises(ValueError, match="finite"):
        warp(points, theta + float("nan"))
    with pytest.raises(ValueError, match="one value per map"):
        warp(points, theta, t=torch.ones(3, dtype=D))
    with pytest.raises(ValueError, match="n_steps"):
        warp(points, theta, n_steps=0)
    with pytest.raises(ValueError, match="image must be"):
        warp.warp_image(torch.zeros(1, 1, 4, 4, 4, dtype=D), theta)
    with pytest.raises(ValueError, match="size must have"):
        warp.grid((4, 4, 4))
