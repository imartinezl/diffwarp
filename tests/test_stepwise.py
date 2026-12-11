"""method="stepwise" (the cells walked one at a time) against method="clock" (the running sum of
the crossing times and a binary search), which is what `cpa_flow` does by default: the same map,
the same log-derivative and the same gradients, and both against numerical integration."""
import pytest
import torch

from diffwarp import functional as F

N_BATCH, N_POINTS = 3, 61
KINDS = [
    "changes_sign", "to_the_right", "to_the_left", "still_ends", "strong", "constant", "flat_cells",
    "nearly_constant", "zeros_at_vertices", "nearly_zero", "slow_cell_among_fast",
]  # fmt: skip
LAYOUTS = ["equal", "shared", "per_map"]
TIMES = {"one": 1.0, "backwards": -0.7, "per_map": [0.4, -1.3, 2.5], "short": 1e-3}
TOLERANCE = {torch.float64: dict(rtol=1e-10, atol=1e-11), torch.float32: dict(rtol=2e-4, atol=2e-5)}


def fields(kind, n_cells, dtype=torch.float64):
    V = torch.randn(N_BATCH, n_cells + 1, dtype=dtype)
    if kind == "to_the_right":
        V = V.abs() + 0.2
    elif kind == "to_the_left":
        V = -V.abs() - 0.2
    elif kind == "still_ends":
        V[:, 0] = V[:, -1] = 0
    elif kind == "strong":
        V = 4 * V
    elif kind == "constant":
        V = torch.full_like(V, 0.6)
        V[1] = -0.4
    elif kind == "flat_cells":  # pairs of equal velocities: every other cell has slope zero
        V = V.abs() + 0.3
        V[:, 1::2] = V[:, : V.shape[1] - 1 : 2][:, : V[:, 1::2].shape[1]]
    elif kind == "nearly_constant":
        V = 0.5 + 1e-4 * V
    elif kind == "zeros_at_vertices":
        V[:, ::2] = 0
    elif kind == "nearly_zero":  # velocities that almost vanish, of either sign
        V[:, 1::3] = 1e-7 * V[:, 1::3]
    elif kind == "slow_cell_among_fast":  # one cell a thousand times slower than the rest
        V = 3 * (V.abs() + 0.5)
        V[:, n_cells // 2 : n_cells // 2 + 2] = 3e-3
    return V


def cells_of(layout, n_cells, dtype=torch.float64):
    if layout == "equal":
        return None
    widths = torch.rand(N_BATCH if layout == "per_map" else 1, n_cells, dtype=dtype) + 0.2
    vertices = torch.cat([torch.zeros_like(widths[:, :1]), (widths / widths.sum(1, keepdim=True)).cumsum(1)], 1)
    vertices[:, -1] = 1.0
    return vertices if layout == "per_map" else vertices[0]


def points(n_cells, vertices, dtype=torch.float64):
    """Inside the interval, beyond its ends, and on the vertices themselves."""
    x = torch.linspace(-0.2, 1.2, N_POINTS - n_cells - 1, dtype=dtype).expand(N_BATCH, -1)
    x = x + 0.01 * torch.randn(x.shape, dtype=dtype)
    on_vertices = torch.linspace(0, 1, n_cells + 1, dtype=dtype) if vertices is None else vertices
    return torch.cat([x, on_vertices.expand(N_BATCH, -1)], 1)


def time(name, dtype=torch.float64):
    return torch.tensor(TIMES[name], dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("when", list(TIMES))
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", KINDS)
def test_same_map_and_log_derivative(kind, layout, when, dtype):
    torch.manual_seed(0)
    n_cells = 9
    V, vertices = fields(kind, n_cells, dtype), cells_of(layout, n_cells, dtype)
    x, t = points(n_cells, vertices, dtype), time(when, dtype)
    y, log_d = F.cpa_flow(x, V, t, log_derivative=True, vertices=vertices)
    y_step, log_d_step = F.cpa_flow(x, V, t, log_derivative=True, vertices=vertices, method="stepwise")
    assert torch.isfinite(y_step).all() and torch.isfinite(log_d_step).all()
    # Through a vertex where the velocity is 1e-7 of the others, a rounding error in the time of
    # arrival is that much larger in the position: neither integrator is exact to the last digits
    loose = 100.0 if kind == "nearly_zero" and dtype == torch.float64 else 1.0
    torch.testing.assert_close(y_step, y, rtol=loose * TOLERANCE[dtype]["rtol"], atol=loose * TOLERANCE[dtype]["atol"])
    if kind == "zeros_at_vertices" or dtype == torch.float32:
        return  # the log-derivative jumps at a vertex with zero velocity, where points were put
    torch.testing.assert_close(log_d_step, log_d, rtol=loose * 1e-8, atol=loose * 1e-9)


@pytest.mark.parametrize("n_cells", [1, 2, 40, 200])
def test_same_map_with_few_and_many_cells(n_cells):
    torch.manual_seed(1)
    V = 0.3 * torch.randn(N_BATCH, n_cells + 1, dtype=torch.float64) * (n_cells**0.5)
    x = torch.rand(N_BATCH, 300, dtype=torch.float64) * 1.4 - 0.2
    for t in (1.0, -2.0):
        y = F.cpa_flow(x, V, t)
        torch.testing.assert_close(F.cpa_flow(x, V, t, method="stepwise"), y, rtol=1e-10, atol=1e-11)


@pytest.mark.parametrize("method", ["clock", "stepwise"])
@pytest.mark.parametrize("kind", ["changes_sign", "to_the_right", "to_the_left", "flat_cells", "zeros_at_vertices", "slow_cell_among_fast"])
def test_against_numerical_integration(kind, method):
    torch.manual_seed(2)
    n_cells = 6
    V = fields(kind, n_cells) * (0.3 if kind == "slow_cell_among_fast" else 0.5)  # what 4000 steps resolve
    x = points(n_cells, None)
    numeric = F.cpa_flow_numeric(x, V, 0.8, n_steps=4000)
    torch.testing.assert_close(F.cpa_flow(x, V, 0.8, method=method), numeric, rtol=0, atol=2e-6)


@pytest.mark.parametrize("when", ["one", "backwards", "per_map"])
@pytest.mark.parametrize("kind", ["changes_sign", "to_the_right", "to_the_left", "still_ends", "flat_cells", "nearly_zero"])
def test_same_map_on_a_circle(kind, when):
    torch.manual_seed(3)
    n_cells = 7
    V = fields(kind, n_cells)
    x = torch.linspace(-0.5, 1.7, 50, dtype=torch.float64).expand(N_BATCH, -1) + 0.01 * torch.randn(N_BATCH, 50, dtype=torch.float64)
    y, log_d = F.cpa_flow(x, V, time(when), log_derivative=True, periodic=True)
    y_step, log_d_step = F.cpa_flow(x, V, time(when), log_derivative=True, periodic=True, method="stepwise")
    torch.testing.assert_close(y_step, y, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(log_d_step, log_d, rtol=1e-8, atol=1e-9)


def gradients(x, V, t, weights, **options):
    out = F.cpa_flow(x, V, t, log_derivative=True, **options)
    loss = sum((output * weight).sum() for output, weight in zip(out, weights))
    return torch.autograd.grad(loss, (V, x, t))


@pytest.mark.parametrize("when", ["one", "backwards", "per_map"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", ["changes_sign", "to_the_right", "to_the_left", "still_ends", "strong", "flat_cells", "nearly_constant", "slow_cell_among_fast"])
def test_same_gradients(kind, layout, when):
    """Autograd through the walk, autograd through the clock, and the gradients written by hand."""
    torch.manual_seed(4)
    n_cells = 8
    V, vertices = fields(kind, n_cells).requires_grad_(), cells_of(layout, n_cells)
    x = (torch.rand(N_BATCH, 40, dtype=torch.float64) * 1.3 - 0.15).requires_grad_()  # none on a vertex
    t = time(when).requires_grad_()
    weights = (torch.randn(N_BATCH, 40, dtype=torch.float64), torch.randn(N_BATCH, 40, dtype=torch.float64))
    walked = gradients(x, V, t, weights, vertices=vertices, method="stepwise")
    for gradient in ("autograd", "closed_form"):
        for ours, theirs in zip(gradients(x, V, t, weights, vertices=vertices, gradient=gradient), walked):
            torch.testing.assert_close(ours, theirs, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("method", ["clock", "stepwise"])
@pytest.mark.parametrize("kind", ["to_the_right", "to_the_left", "flat_cells", "slow_cell_among_fast"])
def test_gradient_against_finite_differences(kind, method):
    torch.manual_seed(5)
    n_cells = 5
    V = fields(kind, n_cells)[:1].requires_grad_()
    x = (torch.rand(1, 6, dtype=torch.float64) * 0.9 + 0.05).requires_grad_()
    t = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, V, t: F.cpa_flow(x, V, t, method=method), (x, V, t), eps=1e-7, atol=1e-6, rtol=1e-5)


def test_gradient_of_vertices_through_the_walk():
    torch.manual_seed(6)
    V = torch.randn(2, 7, dtype=torch.float64)
    vertices = F.increasing_knots(torch.randn(6, dtype=torch.float64)).requires_grad_()
    x = torch.rand(2, 30, dtype=torch.float64)
    walked = torch.autograd.grad(F.cpa_flow(x, V, 0.6, vertices=vertices, method="stepwise").sum(), vertices)[0]
    clock = torch.autograd.grad(F.cpa_flow(x, V, 0.6, vertices=vertices).sum(), vertices)[0]
    torch.testing.assert_close(walked, clock, rtol=1e-7, atol=1e-8)


def test_options_that_do_not_exist():
    x, V = torch.rand(1, 4), torch.randn(1, 4)
    with pytest.raises(ValueError, match="clock"):
        F.cpa_flow(x, V, method="loop")
    with pytest.raises(ValueError, match="autograd"):
        F.cpa_flow(x, V, method="stepwise", gradient="closed_form")
