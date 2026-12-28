"""SplitFlow: the split flow of `diffwarp.box` with a field piecewise constant in time and written on
nested grids. Against `BoxWarp`, autograd, its own exact inverse and an independent quadrature."""
import math

import pytest
import torch

from diffwarp import BoxWarp
from diffwarp.box import box_velocity
from diffwarp.split import SplitFlow, gram_matrix, prolongation

D = torch.float64
FIELDS = ["affine", "quadratic"]
CELLS = [8, (4, 8), (4, 4, 4)]  # d = 1, 2, 3


def random_points(n, d, seed=0):
    return torch.rand(n, d, dtype=D, generator=torch.Generator().manual_seed(seed))


def random_theta(warp, strength, seed=0, lead=(1,), dtype=D):
    return strength * torch.randn(*lead, warp.n_params, dtype=dtype, generator=torch.Generator().manual_seed(seed))


def flow(cells, field, levels=2, n_blocks=3, n_steps=2, **options):
    return SplitFlow(cells, levels=levels, n_blocks=n_blocks, n_steps=n_steps, field=field, **options)


# ---------------------------------------------------------------- stationary mode is BoxWarp


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
@pytest.mark.parametrize("dtype", [torch.float32, D])
@pytest.mark.parametrize("basis", ["step", "nodal"])
def test_one_level_and_one_block_is_box_warp_exactly(field, cells, dtype, basis):
    domain = tuple((-1.0, 2.0 + j) for j in range(1 if isinstance(cells, int) else len(cells)))
    box = BoxWarp(cells, n_steps=3, basis=basis, field=field, domain=domain)
    split = SplitFlow(cells, n_steps=3, basis=basis, field=field, domain=domain)
    assert split.n_params == box.n_params and split.stationary
    theta = random_theta(box, 0.8, lead=(2,), dtype=dtype)
    lo = torch.tensor([lo for lo, _ in domain], dtype=dtype)
    side = torch.tensor([hi - lo for lo, hi in domain], dtype=dtype)
    points = lo + side * random_points(50, box.n_dims).to(dtype)
    for a, b in zip(box.fields(theta), split.fields(theta)[0]):
        assert torch.equal(a, b)
    for t in (1.0, -0.7, torch.tensor([0.3, -1.2], dtype=dtype)):
        y, log_det = box.forward_with_log_determinant(points, theta, t=t)
        y2, log_det2 = split.forward_with_log_determinant(points, theta, t=t)
        assert torch.equal(y, y2) and torch.equal(log_det, log_det2)
    assert torch.equal(box.inverse(points, theta), split.inverse(points, theta))
    assert torch.equal(box.velocity(points, theta), split.velocity(points, theta, block=0))


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_equal_blocks_are_the_stationary_flow_with_all_their_steps(field, cells):
    # B blocks of s steps, each for t / B, are B s steps of the same field for t; they differ only
    # where two half sub-steps at a block boundary are one merged sub-step (the group law)
    one = SplitFlow(cells, levels=2, n_steps=6, field=field)
    three = SplitFlow(cells, levels=2, n_blocks=3, n_steps=2, field=field)
    theta = random_theta(one, 0.7, lead=(2,))
    points = random_points(80, one.n_dims)
    for t in (1.0, -0.6):
        y, log_det = one.forward_with_log_determinant(points, theta, t=t)
        y3, log_det3 = three.forward_with_log_determinant(points, theta.repeat(1, 3), t=t)
        torch.testing.assert_close(y3, y, rtol=0, atol=1e-12)
        torch.testing.assert_close(log_det3, log_det, rtol=0, atol=1e-11)


# ---------------------------------------------------------------- exactness of the computed map


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_inverse_undoes_forward(field, cells):
    warp = flow(cells, field)
    theta = random_theta(warp, 0.8, lead=(2,))
    points = random_points(200, warp.n_dims)
    for t in (1.0, torch.tensor([0.5, -1.3], dtype=D)):
        y, log_det = warp.forward_with_log_determinant(points, theta, t=t)
        assert (y - points).abs().max() > 0.05
        back, log_det_back = warp.inverse_with_log_determinant(y, theta, t=t)
        torch.testing.assert_close(back, points.expand_as(back), rtol=0, atol=1e-11)
        torch.testing.assert_close(log_det_back, -log_det, rtol=0, atol=1e-10)
        # and the other way round
        torch.testing.assert_close(warp(warp.inverse(points, theta, t=t), theta, t=t), points.expand_as(back), rtol=0, atol=1e-10)


@pytest.mark.parametrize("field", FIELDS)
def test_negated_time_is_not_the_inverse_of_a_time_varying_flow(field):
    warp = flow((4, 8), field)
    theta = random_theta(warp, 0.8)
    points = random_points(200, 2)
    y = warp(points, theta)
    assert (warp(y, theta, t=-1.0) - points).abs().max() > 1e-3  # the blocks would run in the wrong order
    assert (warp(y, -theta) - points).abs().max() > 1e-3
    torch.testing.assert_close(warp.inverse(y, theta), points[None], rtol=0, atol=1e-11)
    # but with one block, -t and -theta are the inverse, as in BoxWarp
    still = flow((4, 8), field, n_blocks=1)
    theta = random_theta(still, 0.5)
    y = still(points, theta)
    torch.testing.assert_close(still(y, theta, t=-1.0), points[None], rtol=0, atol=1e-10)
    torch.testing.assert_close(still(y, -theta), points[None], rtol=0, atol=1e-10)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_log_determinant_is_that_of_the_jacobian(field, cells):
    warp = flow(cells, field)
    theta = random_theta(warp, 0.6)
    points = random_points(10, warp.n_dims)
    _, log_det = warp.forward_with_log_determinant(points, theta, t=0.9)
    jacobian = torch.autograd.functional.jacobian(lambda p: warp(p, theta, t=0.9)[0], points)  # [n, d, n, d]
    determinant = torch.linalg.det(torch.stack([jacobian[i, :, i, :] for i in range(points.shape[0])]))
    assert (determinant > 0).all()
    torch.testing.assert_close(log_det[0], determinant.log(), rtol=0, atol=1e-10)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_the_box_is_kept_and_the_determinant_is_positive(field, cells):
    warp = flow(cells, field, levels=3 if isinstance(cells, int) else 2)
    d = warp.n_dims
    theta = random_theta(warp, 4.0)
    points = torch.cat([warp.grid([5] * d, dtype=D), random_points(200, d)])
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert torch.isfinite(y).all() and torch.isfinite(log_det).all()
    assert (y >= 0).all() and (y <= 1).all()
    for axis in range(d):
        for face in (0.0, 1.0):
            on_face = points[:, axis] == face
            assert on_face.any() and (y[0, on_face, axis] == face).all()
    corners = ((points == 0) | (points == 1)).all(1)
    assert corners.sum() == 2**d and torch.equal(y[0, corners], points[corners])


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_zero_parameters_and_zero_time_are_the_identity(field, cells):
    warp = flow(cells, field)
    points = random_points(100, warp.n_dims)
    y, log_det = warp.forward_with_log_determinant(points, warp.identity_params(dtype=D))
    assert torch.equal(y[0], points) and not log_det.any()
    y, log_det = warp.forward_with_log_determinant(points, random_theta(warp, 1.0), t=0.0)
    assert torch.equal(y[0], points) and not log_det.any()


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells, levels", [(6, [3, 6]), ((2, 4), [(2, 2), (2, 4)]), ((2, 2, 4), [(2, 2, 2), (2, 2, 4)])])
def test_gradients_match_finite_differences(field, cells, levels):
    # the parameters move along 6 random directions, which keeps the 3D case fast and still
    # reaches every parameter
    warp = flow(cells, field, levels=levels, n_blocks=2, n_steps=1)
    theta = random_theta(warp, 0.4)
    directions = torch.randn(warp.n_params, 6, dtype=D, generator=torch.Generator().manual_seed(2)) / math.sqrt(warp.n_params)
    z = torch.zeros(6, dtype=D, requires_grad=True)
    points = (0.05 + 0.9 * random_points(4, warp.n_dims)).requires_grad_()
    time = torch.tensor([0.8], dtype=D, requires_grad=True)
    for method in (warp.forward_with_log_determinant, warp.inverse_with_log_determinant):
        assert torch.autograd.gradcheck(lambda p, z, t: method(p, theta + directions @ z, t=t), (points, z, time), eps=1e-6, atol=1e-6)
    assert torch.autograd.gradcheck(warp.kinetic_energy, (theta.requires_grad_(),), eps=1e-6, atol=1e-8)


# ---------------------------------------------------------------- the multiscale field


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("coarse, fine", [(2, 4), (2, 8), (3, 6), (4, 12)])
def test_the_prolongation_of_one_axis_is_the_same_function(field, coarse, fine):
    P = prolongation(coarse, fine, field)
    extra = 2 if field == "quadratic" else 1
    assert P.shape == (fine + extra, coarse + extra)
    c = torch.randn(1, coarse + extra, dtype=D, generator=torch.Generator().manual_seed(1))
    c[:, 0] = c[:, -1] = 0  # the zero ends of a component along its own axis
    x = torch.cat([random_points(500, 1), torch.linspace(0, 1, 4 * fine + 1, dtype=D)[:, None]])[None]
    direct = box_velocity(x, [c], field)
    refined = box_velocity(x, [c @ P.T], field)
    torch.testing.assert_close(refined, direct, rtol=0, atol=1e-14)
    if fine // coarse in (2, 4):  # dyadic entries: exact in binary
        assert torch.equal(P, P.float().double())


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_every_level_is_exactly_a_field_of_the_finest_grid(field, cells):
    warp = SplitFlow(cells, levels=[2, 4, 8] if isinstance(cells, int) else 2, n_blocks=2, field=field)
    theta = random_theta(warp, 1.0, lead=(2,))
    d = warp.n_dims
    points = torch.cat([random_points(400, d), warp.grid([9] * d, dtype=D)]).expand(2, -1, -1)
    for block in range(warp.n_blocks):
        total = [torch.zeros_like(U) for U in warp.fields(theta)[block]]
        for level in range(len(warp.levels)):
            coarse = warp.level_fields(theta, level, block)
            fine = warp.prolongate(coarse, level)
            # the coarse field on its own grid and its prolongation on the finest, at the same points
            torch.testing.assert_close(box_velocity(points, fine, field), box_velocity(points, coarse, field), rtol=0, atol=1e-13)
            for k in range(d):  # still zero on the faces across its axis
                assert not fine[k].select(k + 1, 0).any() and not fine[k].select(k + 1, -1).any()
            total = [a + b for a, b in zip(total, fine)]
        for a, b in zip(total, warp.fields(theta)[block]):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-13)


def test_the_levels():
    assert SplitFlow((8, 16), levels=3).levels == ((2, 4), (4, 8), (8, 16))
    assert SplitFlow(8, levels=[2, 8]).levels == ((2,), (8,))
    assert SplitFlow((4, 8), levels=[(2, 2), (4, 8)]).levels == ((2, 2), (4, 8))
    # one level: the free numbers of BoxWarp; more levels add theirs
    affine, quadratic = SplitFlow((8, 8), levels=2), SplitFlow((8, 8), levels=2, field="quadratic")
    assert affine.block_params == BoxWarp((8, 8)).n_params + BoxWarp((4, 4)).n_params
    assert quadratic.block_params == BoxWarp((8, 8), field="quadratic").n_params + BoxWarp((4, 4), field="quadratic").n_params
    assert SplitFlow((8, 8), levels=2, n_blocks=3).n_params == 3 * affine.block_params


# ---------------------------------------------------------------- the regulariser


def test_the_gram_matrices():
    torch.testing.assert_close(gram_matrix(2, "affine"), torch.tensor([[2.0, 1, 0], [1, 4, 1], [0, 1, 2]], dtype=D) / 12)
    for field in FIELDS:
        G = gram_matrix(5, field)
        # the basis functions add up to one, whose square integrates to one
        torch.testing.assert_close(G.sum(), torch.tensor(1.0, dtype=D), rtol=0, atol=1e-15)
        assert torch.linalg.eigvalsh(G).min() > 0


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cells", CELLS)
def test_the_squared_norms_against_a_quadrature_of_the_velocity(field, cells):
    warp = flow(cells, field)
    d = warp.n_dims
    theta = random_theta(warp, 1.0, lead=(2,))
    # 3-point Gauss-Legendre on every cell of the finest grid, in every axis: exact for |v|^2
    nodes = torch.tensor([0.5 - 0.5 * math.sqrt(0.6), 0.5, 0.5 + 0.5 * math.sqrt(0.6)], dtype=D)
    weights = torch.tensor([5.0, 8.0, 5.0], dtype=D) / 18
    axes = [((torch.arange(n, dtype=D)[:, None] + nodes) / n).reshape(-1) for n in warp.n_cells]
    axis_weights = [(weights / n).repeat(n) for n in warp.n_cells]
    points = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, d)
    w = axis_weights[0]
    for extra in axis_weights[1:]:
        w = (w[:, None] * extra[None]).reshape(-1)
    v = warp.velocity(points, theta)  # [2, n_blocks, n_points, d]
    quadrature = ((v**2).sum(-1) * w).sum(-1)
    torch.testing.assert_close(warp.squared_norms(theta), quadrature, rtol=1e-12, atol=0)
    torch.testing.assert_close(warp.kinetic_energy(theta), quadrature.mean(-1), rtol=1e-12, atol=0)
    # stationary: the squared norm of the one field
    still = SplitFlow(cells, levels=2, field=field)
    theta = theta[:, : still.n_params]
    torch.testing.assert_close(still.kinetic_energy(theta), still.squared_norms(theta)[..., 0], rtol=0, atol=0)


# ---------------------------------------------------------------- interface


def test_one_map_per_row_with_any_leading_dimensions():
    warp = flow((4, 4), "quadratic")
    theta = random_theta(warp, 0.5, lead=(2, 3))
    points = random_points(20, 2)
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert y.shape == (2, 3, 20, 2) and log_det.shape == (2, 3, 20)
    y1 = warp(points, theta[1, 2:3])
    torch.testing.assert_close(y[1, 2:3], y1, rtol=0, atol=1e-15)  # batched products round differently
    assert warp.velocity(points, theta).shape == (2, 3, 3, 20, 2)
    assert warp.squared_norms(theta).shape == (2, 3, 3) and warp.kinetic_energy(theta).shape == (2, 3)


@pytest.mark.parametrize("field", FIELDS)
def test_float32_agrees_with_float64(field):
    warp = flow((4, 8), field)
    theta = random_theta(warp, 0.6)
    points = random_points(100, 2)
    y = warp(points, theta)
    y32 = warp(points.float(), theta.float())
    torch.testing.assert_close(y32.double(), y, rtol=0, atol=1e-5)


def test_one_optimiser_step_runs():
    warp = flow((4, 4), "quadratic")
    theta = torch.zeros(1, warp.n_params, requires_grad=True)
    optimiser = torch.optim.Adam([theta], lr=1e-2)
    points = torch.rand(64, 2, generator=torch.Generator().manual_seed(0))
    target = 0.5 + 0.8 * (points - 0.5)
    loss = ((warp(points, theta) - target) ** 2).mean() + 1e-3 * warp.kinetic_energy(theta).sum()
    loss.backward()
    optimiser.step()
    assert theta.grad.abs().sum() > 0 and theta.abs().sum() > 0


def test_what_is_refused():
    with pytest.raises(ValueError):
        SplitFlow((8, 8), field="cubic")
    with pytest.raises(ValueError):
        SplitFlow((8, 8), n_blocks=0)
    with pytest.raises(ValueError):
        SplitFlow((6, 6), levels=3)  # 6 / 4 is not a grid
    with pytest.raises(ValueError):
        SplitFlow((8, 8), levels=[(4, 4)])  # the finest level must be n_cells
    with pytest.raises(ValueError):
        SplitFlow((8, 8), levels=[(3, 4), (8, 8)])  # 3 does not divide 8
    with pytest.raises(ValueError):
        SplitFlow((2, 2, 2, 2))
    warp = flow((4, 4), "affine")
    with pytest.raises(ValueError):
        warp(random_points(5, 2), torch.zeros(1, warp.n_params + 1, dtype=D))
    with pytest.raises(ValueError):
        warp(random_points(5, 2) + 2, torch.zeros(1, warp.n_params, dtype=D))
