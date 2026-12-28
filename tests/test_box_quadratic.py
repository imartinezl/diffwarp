"""BoxWarp with field="quadratic": the C1 field of quadratic B-splines, against SciPy's B-splines,
an ODE solver, the CPA closed form and autograd."""
import math

import numpy as np
import pytest
import torch
from scipy.integrate import solve_ivp
from scipy.interpolate import BSpline

from diffwarp import BoxWarp
from diffwarp import functional as F
from diffwarp.box import _flow_tables, _knots, _spline_step_basis, axis_flow, box_flow, box_velocity

D = torch.float64
SHAPES = [(6, 5), (4, 3, 5)]


def random_points(n, d, seed=0):
    return torch.rand(1, n, d, dtype=D, generator=torch.Generator().manual_seed(seed))


def random_theta(warp, strength, seed=0, lead=(1,)):
    return strength * torch.randn(*lead, warp.n_params, dtype=D, generator=torch.Generator().manual_seed(seed))


def quadratic(cells, **options):
    return BoxWarp(cells, field="quadratic", **options)


def scipy_field(points, coefficients, cells):
    """The tensor-product clamped quadratic B-spline with these coefficients, by SciPy."""
    d = len(cells)
    values = []
    for k in range(d):
        out = coefficients[k]
        for j in reversed(range(d)):  # contract the last axis first
            knots = np.concatenate([[0.0, 0.0], np.linspace(0, 1, cells[j] + 1), [1.0, 1.0]])
            basis = BSpline.design_matrix(points[:, j], knots, 2).toarray()  # [n_points, n_j + 2]
            out = out @ basis.T if j == d - 1 else np.einsum("...ip,pi->...p", out, basis)
        values.append(out)
    return np.stack(values, -1)


def solve(rhs, y0, t, rtol=1e-12, atol=1e-14):
    return solve_ivp(rhs, (0.0, t), y0, method="DOP853", rtol=rtol, atol=atol).y[:, -1]


# ---------------------------------------------------------------- the field


@pytest.mark.parametrize("cells", SHAPES)
def test_the_field_is_the_tensor_product_quadratic_b_spline(cells):
    d = len(cells)
    warp = quadratic(cells, basis="nodal")
    theta = random_theta(warp, 1.0)
    coefficients = [C[0].numpy() for C in warp.fields(theta)]
    assert [C.shape for C in coefficients] == [tuple(n + 2 for n in cells)] * d
    points = torch.cat([random_points(300, d)[0], warp.grid([n + 1 for n in cells], dtype=D)])  # knots included
    velocity = warp.velocity(points, theta)[0].numpy()
    np.testing.assert_allclose(velocity, scipy_field(points.numpy(), coefficients, cells), rtol=0, atol=1e-13)
    for axis in range(d):
        on_faces = (points[:, axis] == 0) | (points[:, axis] == 1)
        assert on_faces.any() and not velocity[on_faces.numpy(), axis].any()  # exactly zero on its faces


def test_the_field_is_c1_across_the_knots():
    cells = (5, 4)
    warp = quadratic(cells)
    theta = random_theta(warp, 1.0)
    for axis in range(2):
        for knot in range(1, cells[axis]):
            sides = []
            for side in (-1e-12, 1e-12):
                point = torch.tensor([[0.37, 0.61]], dtype=D)
                point[0, axis] = knot / cells[axis] + side
                point.requires_grad_()
                v = warp.velocity(point, theta)[0, 0]
                sides.append(torch.stack([torch.autograd.grad(v[k], point, retain_graph=True)[0][0] for k in range(2)]))
            torch.testing.assert_close(sides[0], sides[1], rtol=0, atol=1e-9)


def test_the_parameters():
    for cells in SHAPES:
        warp = quadratic(cells)
        assert warp.n_params == sum(n * math.prod(m + 2 for j, m in enumerate(cells) if j != k) for k, n in enumerate(cells))
        for basis in ("step", "nodal"):
            for axis, C in enumerate(quadratic(cells, basis=basis).fields(random_theta(warp, 1.0))):
                ends = C.movedim(axis + 1, 1)
                assert C.abs().max() > 0 and not ends[:, 0].any() and not ends[:, -1].any()
    for n in (2, 3, 8):
        steps = _spline_step_basis(n, D)
        assert steps.shape == (n + 2, n) and torch.linalg.matrix_rank(steps) == n
        # the line subtracted from the steps is the straight line x: no curvature, slope one
        line = torch.cat([torch.zeros(1, dtype=D), (2 * torch.arange(1, n + 1, dtype=D) - 1) / (2 * n), torch.ones(1, dtype=D)])
        c = torch.arange(n)
        L, R, G = _knots(c, line[:-2], line[1:-1], line[2:], n)
        torch.testing.assert_close(L, c.double() / n, rtol=0, atol=1e-15)
        torch.testing.assert_close(R, (c + 1).double() / n, rtol=0, atol=1e-15)
        assert G.abs().max() < 1e-15
        torch.testing.assert_close((1.0 * (torch.arange(n + 2)[:, None] >= torch.arange(1, n + 1)) - steps)[:, 0], line)


# ---------------------------------------------------------------- one sub-step


def tables_through(values, slope, at):
    """The C1 piecewise-quadratic field through `values` at the n + 1 knots with `slope` at knot
    `at`: tables (L, R, G) [1, n]."""
    v = torch.as_tensor(values, dtype=D)
    n = v.shape[0] - 1
    slopes = [None] * (n + 1)
    slopes[at] = torch.tensor(slope / n, dtype=D)  # times h
    for j in range(at, n):
        slopes[j + 1] = 2 * (v[j + 1] - v[j]) - slopes[j]
    for j in range(at, 0, -1):
        slopes[j - 1] = 2 * (v[j] - v[j - 1]) - slopes[j]
    s = torch.stack(slopes)
    return v[:-1][None], v[1:][None], ((s[1:] - s[:-1]) / 2)[None]


def tables_from_coefficients(e):
    n = e.shape[0] - 2
    c = torch.arange(n)
    return [T[None] for T in _knots(c, e[:-2], e[1:-1], e[2:], n)]


def ode_on_tables(tables, x, t):
    """(map, log-derivative) of the flow of the tables, by DOP853, point by point."""
    L, R, G = (T[0].numpy() for T in tables)
    n = G.shape[0]

    def rhs(_, y):
        c = min(max(int(math.floor(y[0] * n)), 0), n - 1)
        u = y[0] * n - c
        q = (1 - u) * L[c] + u * R[c] + u * (u - 1) * G[c]
        return [q, n * (R[c] - L[c] + G[c] * (2 * u - 1))]

    return np.array([solve(rhs, [float(p), 0.0], t) for p in x]).T


def regimes():
    rng = np.random.default_rng(1)
    out = {}
    for strength in (1.0, 4.0):
        e = torch.tensor(rng.normal(size=12) * strength)
        e[0] = e[-1] = 0
        out["random %g" % strength] = tables_from_coefficients(e)
    values = 0.3 * np.ones(11)
    values[0] = values[-1] = 0
    a, s = 25.0, 0.05  # a (x - x*)^2 + 1e-4 in cell 4: a narrow pass, D < 0
    values[4], values[5] = a * s**2 + 1e-4, a * (0.1 - s) ** 2 + 1e-4
    out["narrow pass"] = tables_through(values, -2 * a * s, 4)
    values[4], values[5] = a * s**2, a * (0.1 - s) ** 2  # a double zero inside cell 4
    out["double zero"] = tables_through(values, -2 * a * s, 4)
    return out


@pytest.mark.parametrize("name", list(regimes()))
def test_the_flow_of_one_variable_against_an_ode_solver(name):
    tables = regimes()[name]
    x = torch.linspace(0.013, 0.987, 23, dtype=D)
    for t in (0.7, -1.5, 3.0):
        y, log_d = _flow_tables(x, *tables, t)
        signed = tables if t > 0 else [-T for T in tables]
        expected = ode_on_tables(signed, x, abs(t))
        np.testing.assert_allclose(y.numpy(), expected[0], rtol=0, atol=1e-10)
        np.testing.assert_allclose(log_d.numpy(), expected[1], rtol=0, atol=1e-7)


def test_with_no_curvature_it_is_the_cpa_flow():
    rng = np.random.default_rng(2)
    for n in (2, 7, 20):
        V = torch.tensor(rng.normal(size=n + 1) * 2)
        V[0] = V[-1] = 0
        x = torch.cat([torch.rand(200, dtype=D, generator=torch.Generator().manual_seed(n)), torch.linspace(0, 1, n + 1, dtype=D)])
        for t in (1.0, -0.6, 2.5):
            y, log_d = _flow_tables(x, V[:-1][None], V[1:][None], torch.zeros(1, n, dtype=D), t)
            expected, log_derivative = F.cpa_flow(x[:, None], V[None].expand(x.shape[0], -1), t, log_derivative=True)
            torch.testing.assert_close(y, expected[:, 0], rtol=0, atol=1e-14)
            torch.testing.assert_close(log_d, log_derivative[:, 0], rtol=0, atol=1e-11)


def clamped_knots(n):
    return np.concatenate([[0.0, 0.0], np.linspace(0, 1, n + 1), [1.0, 1.0]])


def flow_by_cells(v, x, t, n):
    """The flow of the field v of one variable from x for a time t, by DOP853 from knot to knot:
    inside a cell the field is a polynomial, and across a knot its second derivative jumps,
    which an error control that does not stop there can miss."""
    direction = np.sign(v(x)) * np.sign(t)
    time = 0.0
    while direction:
        k = math.floor(x * n) + 1 if direction > 0 else math.ceil(x * n) - 1
        events = []
        if 0 < k < n:
            events = [lambda _, z, k=k: z[0] - k / n]
            events[0].terminal = True
        out = solve_ivp(lambda _, z: v(z), (time, t), [x], method="DOP853", rtol=2.3e-14, atol=1e-18, events=events)
        if out.status != 1:
            return out.y[0, -1]
        time, x = out.t_events[0][0], k / n
    return x


@pytest.mark.parametrize("cells", [(8,), (6, 5), (4, 3, 5)])
def test_a_sub_step_is_the_flow_of_the_field_on_each_line(cells):
    # The field on the line through each point, as a SciPy B-spline of one variable, and its flow
    # by DOP853 from knot to knot, point by point: what `axis_flow` computes without building
    # the lines
    d = len(cells)
    warp = quadratic(cells)
    theta = random_theta(warp, 1.5)
    fields = warp.fields(theta)
    points = random_points(16, d)
    for axis in range(d):
        others = [j for j in range(d) if j != axis]
        lines = []
        for p in points[0].numpy():
            e = np.moveaxis(fields[axis][0].numpy(), axis, -1)
            for j in others:  # the leading axis is always the next one across the line
                e = np.tensordot(BSpline.design_matrix(p[j : j + 1], clamped_knots(cells[j]), 2).toarray()[0], e, axes=(0, 0))
            lines.append(BSpline(clamped_knots(cells[axis]), e, 2))
        for t in (0.8, -0.5):
            y, log_d = axis_flow(points, fields[axis], axis, t, field="quadratic")
            x = points[0, :, axis].numpy()
            expected = np.array([flow_by_cells(v, x0, t, cells[axis]) for x0, v in zip(x, lines)])
            # 1e-11 is the error of DOP853 here: on the worst point the map solves the integral
            # of dx / v from x to y = t, by quadrature, to 1e-16
            np.testing.assert_allclose(y[0].numpy(), expected, rtol=0, atol=1e-10)
            # along the flow of one variable, dy/dx = v(y) / v(x)
            ratio = np.array([v(b) / v(a) for a, b, v in zip(x, expected, lines)])
            np.testing.assert_allclose(log_d[0].numpy(), np.log(ratio), rtol=0, atol=1e-8)


@pytest.mark.parametrize("cells", SHAPES)
def test_the_bound_is_enough_for_every_point(cells, monkeypatch):
    # On a GPU the rounds are not stopped early: as many as the bound says are run (one more per
    # sub-step: the cell of the point). Forced here on the CPU, it leaves the points where the
    # early stop does
    import diffwarp.box as module
    from diffwarp.box import _cells_ahead, split_schedule

    d = len(cells)
    points = random_points(300, d)
    rounds = []
    leave = module._leave

    def counted(*args):
        rounds.append(1)
        return leave(*args)

    monkeypatch.setattr(module, "_leave", counted)
    for strength in (0.3, 2.0, 20.0):
        warp = quadratic(cells, basis="nodal")
        fields = warp.fields(random_theta(warp, strength))
        del rounds[:]
        expected = box_flow(points, fields, n_steps=2, field="quadratic")
        stopped_early = len(rounds)
        del rounds[:]
        with monkeypatch.context() as patch:
            patch.setattr(torch.compiler, "is_compiling", lambda: True)
            bounded = box_flow(points, fields, n_steps=2, field="quadratic")
        fastest = [C.abs().max().item() for C in fields]
        assert len(rounds) == sum(_cells_ahead(fastest[axis], fraction, cells[axis]) + 1 for axis, fraction in split_schedule(d, 2))
        assert stopped_early < len(rounds)
        for got, wanted in zip(bounded, expected):
            assert torch.equal(got, wanted)


# ---------------------------------------------------------------- the map


@pytest.mark.parametrize("cells", SHAPES)
def test_zero_parameters_and_zero_time_are_the_identity(cells):
    warp = quadratic(cells, n_steps=2)
    points = random_points(100, len(cells))
    y, log_det = warp.forward_with_log_determinant(points, warp.identity_params(dtype=D))
    assert torch.equal(y, points) and not log_det.any()
    y, log_det = warp.forward_with_log_determinant(points, random_theta(warp, 1.0), t=0.0)
    assert torch.equal(y, points) and not log_det.any()


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("basis", ["step", "nodal"])
@pytest.mark.parametrize("n_steps", [1, 3])
def test_inverse_undoes_forward(cells, basis, n_steps):
    warp = quadratic(cells, n_steps=n_steps, basis=basis)
    theta = random_theta(warp, 0.6, lead=(2,))
    points = random_points(300, len(cells))[0]
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert (y - points).abs().max() > 0.05
    back, log_det_back = warp.inverse_with_log_determinant(y, theta)
    torch.testing.assert_close(back, points.expand_as(back), rtol=0, atol=1e-11)
    torch.testing.assert_close(log_det_back, -log_det, rtol=0, atol=1e-10)


@pytest.mark.parametrize("cells", SHAPES)
@pytest.mark.parametrize("strength", [0.5, 2.0])
def test_log_determinant_is_that_of_the_jacobian(cells, strength):
    d = len(cells)
    warp = quadratic(cells, n_steps=2)
    theta = random_theta(warp, strength)
    points = random_points(12, d)
    _, log_det = warp.forward_with_log_determinant(points, theta)
    jacobian = torch.autograd.functional.jacobian(lambda p: warp(p, theta)[0], points[0])
    determinant = torch.linalg.det(torch.stack([jacobian[i, :, i, :] for i in range(points.shape[1])]))
    assert (determinant > 0).all()
    # where the map contracts by e^-30 or more, the determinant of the autograd Jacobian is what
    # carries the rounding
    conditioned = log_det[0] > -30
    assert conditioned.sum() >= 8
    torch.testing.assert_close(log_det[0, conditioned], determinant[conditioned].log(), rtol=0, atol=1e-9)


@pytest.mark.parametrize("cells", SHAPES)
def test_the_box_is_kept(cells):
    d = len(cells)
    warp = quadratic(cells, n_steps=2)
    theta = random_theta(warp, 5.0)
    points = torch.cat([warp.grid([7] * d, dtype=D), random_points(200, d)[0]])
    y, log_det = warp.forward_with_log_determinant(points, theta)
    assert torch.isfinite(y).all() and torch.isfinite(log_det).all()  # so the determinant is positive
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
    warp = quadratic(cells, n_steps=2, basis=basis)
    theta = random_theta(warp, 0.5).requires_grad_()
    points = (0.05 + 0.9 * random_points(6, len(cells))).requires_grad_()
    time = torch.tensor([0.8], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p, th, t: warp.forward_with_log_determinant(p, th, t=t), (points, theta, time), eps=1e-6, atol=1e-6)


def degenerate_coefficients():
    """One line of coefficients with the awkward cases of a quadratic piece: a double zero
    inside cell 1 (D = 0 to rounding), no curvature in cell 3 (A = 0), a zero on knot 5, and
    zeros at both ends."""
    return torch.tensor([0.0, 3.0, -1.0, 3.0, 2.0, 1.0, -1.0, 0.5, 0.0], dtype=D)  # 7 cells


def test_the_degenerate_pieces_are_what_they_say():
    L, R, G = (T[0] for T in tables_from_coefficients(degenerate_coefficients()))
    torch.testing.assert_close(torch.stack([L[1], R[1], G[1]]), torch.tensor([1.0, 1.0, 4.0], dtype=D))  # 4 (u - 1/2)^2
    assert G[3] == 0 and L[5] == 0 and R[4] == 0


@pytest.mark.parametrize("offset", [0.0, 1e-12, -1e-10])
def test_no_nan_gradients_in_degenerate_regimes(offset):
    warp = quadratic((7,), basis="nodal")
    theta = (degenerate_coefficients()[1:-1] + offset)[None].requires_grad_()
    knots = torch.arange(8, dtype=D) / 7
    x = torch.cat([knots, torch.tensor([1.5 / 7, 3.5 / 7, 0.2, 0.31, 0.77]), knots[1:-1] + 1e-13]).reshape(-1, 1).requires_grad_()
    time = torch.tensor([0.9], dtype=D, requires_grad=True)
    for t in (time, -time):
        y, log_d = warp.forward_with_log_determinant(x, theta, t=t)
        grads = torch.autograd.grad(y.sum() + log_d.sum(), (theta, x, time))
        assert torch.isfinite(y).all() and torch.isfinite(log_d).all()
        assert all(torch.isfinite(g).all() for g in grads)
    # the zero field, in two dimensions, at the knots and on the faces
    warp = quadratic((4, 3))
    theta = warp.identity_params(dtype=D).requires_grad_()
    points = warp.grid((5, 4), dtype=D).requires_grad_()
    y, log_det = warp.forward_with_log_determinant(points, theta, t=time)
    grads = torch.autograd.grad((y**2).sum() + log_det.sum(), (theta, points, time))
    assert all(torch.isfinite(g).all() for g in grads)
    torch.testing.assert_close(grads[1], 2 * points.detach(), rtol=0, atol=0)


def test_gradients_near_a_double_zero_match_finite_differences():
    warp = quadratic((7,), basis="nodal", n_steps=1)
    theta = (degenerate_coefficients()[1:-1] + 1e-3 * torch.linspace(-1, 1, 7, dtype=D))[None].requires_grad_()
    x = torch.tensor([[0.17], [0.2], [0.31], [0.45], [0.6]], dtype=D, requires_grad=True)
    time = torch.tensor([0.9], dtype=D, requires_grad=True)
    assert torch.autograd.gradcheck(lambda p, th, t: warp.forward_with_log_determinant(p, th, t=t), (x, theta, time), eps=1e-7, atol=1e-5)


def test_the_map_is_c1():
    # The largest jump of the Jacobian between neighbouring samples on a segment through the box
    # falls with the spacing (a Lipschitz Jacobian); with the affine field it does not
    def largest_jump(field, spacing):
        warp = BoxWarp((5, 4), n_steps=2, field=field)
        theta = random_theta(warp, 0.4)
        s = torch.arange(0, 0.6, spacing, dtype=D)[:, None]
        points = (torch.tensor([0.2, 0.15], dtype=D) + s * torch.tensor([1.0, 1.2], dtype=D)).requires_grad_()
        y = warp(points, theta)[0]
        rows = torch.stack([torch.autograd.grad(y[:, k].sum(), points, retain_graph=True)[0] for k in range(2)], 1)
        return (rows[1:] - rows[:-1]).abs().amax().item()

    quadratic_jumps = [largest_jump("quadratic", h) for h in (1e-3, 1e-4)]
    affine_jumps = [largest_jump("affine", h) for h in (1e-3, 1e-4)]
    assert quadratic_jumps[1] < quadratic_jumps[0] / 5
    assert affine_jumps[1] > affine_jumps[0] / 2


@pytest.mark.parametrize("cells", [(6, 5), (4, 3, 3)])
def test_converges_to_the_flow_of_the_whole_field_with_order_two(cells):
    d = len(cells)
    warp = quadratic(cells, basis="nodal")
    fields = warp.fields(random_theta(warp, 0.4))
    points = random_points(60, d)

    def rhs(_, y):
        return box_velocity(torch.from_numpy(y.reshape(1, -1, d)), fields, field="quadratic").numpy().ravel()

    reference = torch.from_numpy(solve(rhs, points.numpy().ravel(), 1.0).reshape(1, -1, d))
    errors = [(box_flow(points, fields, n_steps=n, field="quadratic")[0] - reference).norm(dim=-1).mean().item() for n in (2, 4, 8)]
    assert errors[2] < 1e-3
    assert 3.0 < errors[0] / errors[1] < 5.5 and 3.0 < errors[1] / errors[2] < 5.5


def test_one_map_per_row_of_parameters_and_images():
    warp = quadratic((4, 5), n_steps=2)
    theta = random_theta(warp, 0.5, lead=(2, 3))
    shared = random_points(40, 2)[0]
    times = torch.tensor([[1.0, 0.5, -0.3], [0.2, -1.0, 0.7]], dtype=D)
    y, log_det = warp.forward_with_log_determinant(shared, theta, t=times)
    assert y.shape == (2, 3, 40, 2) and log_det.shape == (2, 3, 40)
    one, one_log = warp.forward_with_log_determinant(shared, theta[1, 2][None], t=0.7)
    torch.testing.assert_close(y[1, 2], one[0], rtol=0, atol=1e-15)
    torch.testing.assert_close(log_det[1, 2], one_log[0], rtol=0, atol=1e-14)
    image = torch.rand(2, 1, 24, 20, dtype=D, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(warp.warp_image(image, warp.identity_params(2, dtype=D)), image, rtol=0, atol=1e-12)
    assert warp.warp_image(image, theta[0, :2]).shape == image.shape


@pytest.mark.parametrize("cells", SHAPES)
def test_float32_agrees_with_float64(cells):
    warp = quadratic(cells, n_steps=2)
    theta = random_theta(warp, 0.5)
    points = random_points(500, len(cells))
    y, log_det = warp.forward_with_log_determinant(points, theta)
    y32, log_det32 = warp.forward_with_log_determinant(points.float(), theta.float())
    assert y32.dtype == log_det32.dtype == torch.float32
    torch.testing.assert_close(y32.double(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_det32.double(), log_det, rtol=0, atol=2e-3)
    torch.testing.assert_close(warp.inverse(y32, theta.float()), points.float(), rtol=0, atol=2e-5)


def test_gpu_matches_the_cpu(gpu):
    warp = quadratic((6, 5), n_steps=2)
    theta = random_theta(warp, 0.5).float().requires_grad_()
    points = random_points(2000, 2).float()
    y, log_det = warp.forward_with_log_determinant(points, theta)
    (gradient,) = torch.autograd.grad(y.sum() + log_det.sum(), theta)
    theta_gpu = theta.detach().to(gpu).requires_grad_()
    y_gpu, log_det_gpu = warp.forward_with_log_determinant(points.to(gpu), theta_gpu)
    (gradient_gpu,) = torch.autograd.grad(y_gpu.sum() + log_det_gpu.sum(), theta_gpu)
    torch.testing.assert_close(y_gpu.cpu(), y, rtol=0, atol=2e-5)
    torch.testing.assert_close(log_det_gpu.cpu(), log_det, rtol=0, atol=2e-3)
    torch.testing.assert_close(gradient_gpu.cpu(), gradient, rtol=1e-3, atol=1e-2)


def test_what_is_refused():
    with pytest.raises(ValueError, match="field"):
        BoxWarp((4, 4), field="cubic")
    with pytest.raises(NotImplementedError, match="compiled"):
        BoxWarp((4, 4), field="quadratic", compiled=True)
    assert "field=quadratic" in repr(quadratic((4, 4))) and "field" not in repr(BoxWarp((4, 4)))
    with pytest.raises(NotImplementedError, match="compiled"):
        box_flow(random_points(3, 2), [torch.zeros(1, 6, 6, dtype=D)] * 2, compiled=True, field="quadratic")
