"""gradient="closed_form": the gradients of the flow written by hand, which keep no graph, against
those that autograd gives for the same flow."""
import pytest
import torch

from diffwarp import CPAWarp, NumericCPAWarp
from diffwarp import functional as F
from families import UNEQUAL, random_params

N_BATCH, N_POINTS = 3, 41
KINDS = ["changes_sign", "to_the_right", "to_the_left", "still_ends", "strong", "constant", "nearly_constant", "zeros_at_vertices"]
LAYOUTS = ["equal", "shared", "per_map"]
TIMES = {"one": 1.0, "backwards": -0.7, "per_map": [0.4, -1.3, 2.5], "short": 1e-3}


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
    elif kind == "constant":  # no slope: the series of every function, at zero
        V = torch.full_like(V, 0.6)
        V[1] = -0.4
    elif kind == "nearly_constant":
        V = 0.5 + 1e-4 * V
    elif kind == "zeros_at_vertices":
        V[:, ::2] = 0
    return V


def cells_of(layout, n_cells, dtype=torch.float64):
    """None for cells of equal width, or vertices on [0, 1]: [n_cells + 1] or one set per map."""
    if layout == "equal":
        return None
    widths = torch.rand(N_BATCH if layout == "per_map" else 1, n_cells, dtype=dtype) + 0.2
    vertices = torch.cat([torch.zeros_like(widths[:, :1]), (widths / widths.sum(1, keepdim=True)).cumsum(1)], 1)
    vertices[:, -1] = 1.0
    return vertices if layout == "per_map" else vertices[0]


def points(periodic, dtype=torch.float64):
    """Inside the interval, on its ends and beyond them, different for every map."""
    x = torch.linspace(-0.5, 1.7, N_POINTS, dtype=dtype) if periodic else torch.linspace(-0.2, 1.2, N_POINTS, dtype=dtype)
    return x.expand(N_BATCH, -1) + 0.01 * torch.randn(N_BATCH, N_POINTS, dtype=dtype)


def both(x, V, t, weights, **options):
    """[(outputs, gradients in V, x and t)] of the weighted sum of the outputs: autograd, by hand."""
    found = []
    for gradient in ("autograd", "closed_form"):
        out = F.cpa_flow(x, V, t, gradient=gradient, **options)
        outputs = out if isinstance(out, tuple) else (out,)
        loss = sum((output * weight).sum() for output, weight in zip(outputs, weights))
        found.append((outputs, torch.autograd.grad(loss, (V, x, t), allow_unused=True)))
    return found


def difference(reference, value, whole_rows):
    """Largest difference between two gradients, relative to each entry of the reference or,
    with `whole_rows`, to the largest entry of its row."""
    if reference is None or value is None:
        reference = torch.zeros_like(value) if reference is None else reference
        value = torch.zeros_like(reference) if value is None else value
    size = reference.abs().amax(-1, keepdim=True) if whole_rows else reference.abs()
    return float(((reference - value).abs() / (1 + size)).max())


@pytest.mark.parametrize("periodic", [False, True], ids=["interval", "circle"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", KINDS)
def test_same_gradients_as_autograd(kind, layout, periodic):
    """In the points, the times and the velocities, for the map and for its log-derivative.

    The gradient in the velocities is compared with the largest of each map: both ways add the
    weights of the points that cross a cell as a difference of running sums, which is exact to
    the rounding of the largest weight, not of each entry.
    """
    torch.manual_seed(KINDS.index(kind) + 10 * LAYOUTS.index(layout) + 100 * periodic)
    for n_cells in (1, 2, 5, 9):
        for name, time in TIMES.items():
            for log_derivative in (False, True):
                for block_size in (None, 7):
                    V = fields(kind, n_cells).requires_grad_(True)
                    x = points(periodic).requires_grad_(True)
                    t = torch.tensor(time, dtype=torch.float64, requires_grad=True)
                    weights = torch.randn(2, N_BATCH, N_POINTS, dtype=torch.float64)
                    options = dict(log_derivative=log_derivative, vertices=cells_of(layout, n_cells), periodic=periodic, block_size=block_size)
                    (outputs, by_autograd), (same, by_hand) = both(x, V, t, weights, **options)
                    where = "%d cells, t %s, log_derivative %s, blocks of %s" % (n_cells, name, log_derivative, block_size)
                    assert all(torch.equal(a, b) for a, b in zip(outputs, same)), where
                    assert difference(by_autograd[0], by_hand[0], whole_rows=True) < 1e-10, where
                    assert difference(by_autograd[1], by_hand[1], whole_rows=False) < 1e-10, where
                    assert difference(by_autograd[2], by_hand[2], whole_rows=False) < 1e-10, where


@pytest.mark.parametrize("periodic", [False, True], ids=["interval", "circle"])
@pytest.mark.parametrize("kind", ["changes_sign", "to_the_right", "still_ends"])
def test_gradients_against_finite_differences(kind, periodic):
    torch.manual_seed(3 + KINDS.index(kind))
    V = (0.5 * fields(kind, 6)).requires_grad_(True)
    x = points(periodic)[:, ::5].contiguous().requires_grad_(True)
    t = torch.tensor([0.9, -0.6, 0.3], dtype=torch.float64, requires_grad=True)
    flow = lambda x, V, t: F.cpa_flow(x, V, t, log_derivative=True, periodic=periodic, gradient="closed_form", block_size=4)
    assert torch.autograd.gradcheck(flow, (x, V, t), eps=1e-6, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize("block_size", [None, 7])
def test_in_float32_too(block_size):
    torch.manual_seed(5)
    for kind in KINDS:
        V = fields(kind, 9, torch.float32).requires_grad_(True)
        x = points(False, torch.float32).requires_grad_(True)
        t = torch.tensor(1.0, requires_grad=True)
        weights = torch.randn(2, N_BATCH, N_POINTS)
        (outputs, by_autograd), (same, by_hand) = both(x, V, t, weights, log_derivative=True, block_size=block_size)
        assert all(torch.equal(a, b) for a, b in zip(outputs, same)), kind
        assert difference(by_autograd[0], by_hand[0], whole_rows=True) < 2e-3, kind
        assert difference(by_autograd[1], by_hand[1], whole_rows=False) < 2e-3, kind
        assert difference(by_autograd[2], by_hand[2], whole_rows=False) < 2e-3, kind


def test_points_held_on_an_end_do_not_move():
    """A contraction towards an end that float32 cannot resolve: the flow leaves those points
    on the end, in every block, and they pass no gradient."""
    V = torch.tensor([[0.0, -30.0, -30.0, 0.0]], requires_grad=True)
    x = torch.linspace(0.0, 0.95, 400)[None].clone().requires_grad_(True)  # at 1 the derivative overflows
    cells = F._Cells(V.detach(), 0.0, 1.0, None)
    loose = F._flow(x.detach(), V.detach(), torch.tensor([[3.0]]), cells, False, False)
    assert (loose < 0).sum() > 5  # rounding alone takes them out of the interval
    found = []
    for gradient, block_size in (("autograd", None), ("closed_form", 0), ("closed_form", 64)):
        y = F.cpa_flow(x, V, 3.0, gradient=gradient, block_size=block_size)
        found.append((y.detach(), *torch.autograd.grad(y.sum(), (x, V))))
    assert (found[0][0] == 0).sum() > 5 and (found[0][0] >= 0).all()
    for y, in_x, in_V in found[1:]:
        assert torch.equal(y, found[0][0])
        torch.testing.assert_close(in_x, found[0][1], rtol=1e-4, atol=1e-6)  # autograd rounds 1 - 1 to 6e-8
        assert (in_V - found[0][2]).abs().max() < 1e-5 * found[0][2].abs().max()  # rounding of the sums
        assert (in_x[y == 0] == 0).all()


def test_the_blocks_do_not_change_the_result():
    torch.manual_seed(6)
    V = fields("changes_sign", 7).requires_grad_(True)
    x = points(False)
    weights = torch.randn(2, N_BATCH, N_POINTS, dtype=torch.float64)

    def run(block_size):
        y, log_derivative = F.cpa_flow(x, V, 0.8, log_derivative=True, gradient="closed_form", block_size=block_size)
        return y, log_derivative, torch.autograd.grad((y * weights[0] + log_derivative * weights[1]).sum(), V)[0]

    whole = run(0)
    for block_size in (None, 1, 7, N_POINTS - 1, N_POINTS, 10 * N_POINTS):
        y, log_derivative, gradient = run(block_size)
        assert torch.equal(y, whole[0]) and torch.equal(log_derivative, whole[1])
        torch.testing.assert_close(gradient, whole[2], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("used", ["map", "log_derivative"])
def test_one_output_can_go_unused(used):
    torch.manual_seed(7)
    V = fields("changes_sign", 5).requires_grad_(True)
    x = points(False)
    gradients = []
    for gradient in ("autograd", "closed_form"):
        outputs = F.cpa_flow(x, V, 1.0, log_derivative=True, gradient=gradient)
        gradients.append(torch.autograd.grad(outputs[used == "log_derivative"].square().sum(), V)[0])
    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-10, atol=1e-12)


def test_only_what_is_asked_gets_a_gradient():
    torch.manual_seed(8)
    V, x = fields("changes_sign", 5), points(False)
    assert not F.cpa_flow(x, V, 1.0, gradient="closed_form").requires_grad
    moving = x.clone().requires_grad_(True)
    y = F.cpa_flow(moving, V, 1.0, gradient="closed_form")
    (slope,) = torch.autograd.grad(y.sum(), moving)
    log_derivative = F.cpa_flow(x, V, 1.0, log_derivative=True)[1]
    torch.testing.assert_close(slope, log_derivative.exp(), rtol=1e-10, atol=1e-12)


def test_no_graph_of_the_flow_is_kept():
    """The whole flow is one node of the graph, where autograd keeps one per operation."""
    V = fields("changes_sign", 5).requires_grad_(True)
    y = F.cpa_flow(points(False), V, 1.0, gradient="closed_form")
    assert "ClosedFormFlow" in type(y.grad_fn).__name__


def test_second_derivatives_are_refused():
    """Also when the loss reaches the field some other way: `torch.autograd.grad` only runs the
    nodes that lead to what it is asked about, and the node that refuses has to be one of them."""
    V = fields("changes_sign", 5).requires_grad_(True)
    for loss in (lambda y: y.square().sum(), lambda y: y.square().sum() + V.pow(3).sum()):
        for second in (lambda first: first.sum().backward(), lambda first: torch.autograd.grad(first.square().sum(), V)):
            (first,) = torch.autograd.grad(loss(F.cpa_flow(points(False), V, 1.0, gradient="closed_form")), V, create_graph=True)
            with pytest.raises(RuntimeError, match="first derivatives only"):
                second(first)
    # a graph that is kept and not used is no error
    x = points(False)
    (first,) = torch.autograd.grad(F.cpa_flow(x, V, 1.0, gradient="closed_form").square().sum(), V, create_graph=True)
    (again,) = torch.autograd.grad(F.cpa_flow(x, V, 1.0, gradient="closed_form").square().sum(), V)
    assert (first == again).all()


def test_torch_func_gets_no_wrong_answer():
    """Under torch.func the backward pass is not told that a second derivative is wanted: the
    gradient of a gradient and a batch of backward passes are refused, not computed wrong."""
    V, x = fields("changes_sign", 5), points(False)
    loss = lambda V: F.cpa_flow(x, V, 0.7, gradient="closed_form").square().sum()
    with pytest.raises(RuntimeError, match="first derivatives only"):
        torch.func.grad(lambda V: torch.func.grad(loss)(V).square().sum())(V)
    with pytest.raises(RuntimeError, match="vmap"):
        torch.func.jacrev(lambda V: F.cpa_flow(x, V, 0.7, gradient="closed_form"))(V)
    by_autograd = torch.func.grad(lambda V: torch.func.grad(lambda V: F.cpa_flow(x, V, 0.7).square().sum())(V).square().sum())(V)
    assert by_autograd.abs().max() > 0


def test_with_torch_func_grad():
    torch.manual_seed(9)
    V, x = fields("changes_sign", 5), points(False)
    by_hand = torch.func.grad(lambda V: F.cpa_flow(x, V, 0.7, gradient="closed_form").square().sum())(V)
    by_autograd = torch.func.grad(lambda V: F.cpa_flow(x, V, 0.7).square().sum())(V)
    torch.testing.assert_close(by_hand, by_autograd, rtol=1e-10, atol=1e-12)


def test_vertices_cannot_be_learned():
    V = fields("changes_sign", 5)
    vertices = cells_of("shared", 5).requires_grad_(True)
    with pytest.raises(ValueError, match="vertices"):
        F.cpa_flow(points(False), V, 1.0, vertices=vertices, gradient="closed_form")
    with pytest.raises(ValueError, match="vertices"):
        F.cpa_flow(points(True), V, 1.0, vertices=vertices, periodic=True, gradient="closed_form")


def test_options_are_checked():
    V, x = fields("changes_sign", 5), points(False)
    with pytest.raises(ValueError, match="gradient"):
        F.cpa_flow(x, V, 1.0, gradient="by_hand")
    with pytest.raises(ValueError, match="gradient"):
        CPAWarp(5, gradient="by_hand")
    with pytest.raises(ValueError, match="gradient"):
        NumericCPAWarp(5, gradient="closed_form")
    for wrong in (-1, 2.5, True, "all"):
        with pytest.raises(ValueError, match="block_size"):
            CPAWarp(5, gradient="closed_form", block_size=wrong)


def nodes_of(output):
    """Names of the nodes of the graph that computes `output`."""
    names, pending = set(), [output.grad_fn]
    while pending:
        node = pending.pop()
        if node is not None and node not in names:
            names.add(node)
            pending += [parent for parent, _ in node.next_functions]
    return {type(node).__name__ for node in names}


def test_the_warp_computes_in_blocks_and_by_hand(monkeypatch):
    calls = []
    whole = F._flow
    monkeypatch.setattr(F, "_flow", lambda x, *args: calls.append(x.shape[1]) or whole(x, *args))
    warp = CPAWarp(6, gradient="closed_form", block_size=4)
    theta = random_params(warp, 2).requires_grad_(True)
    y = warp(warp.grid(17, dtype=torch.float64), theta)
    assert calls == [4, 4, 4, 4, 1]
    assert any("ClosedFormFlow" in name for name in nodes_of(y))
    assert not any("ClosedFormFlow" in name for name in nodes_of(CPAWarp(6)(warp.grid(17, dtype=torch.float64), theta)))


@pytest.mark.parametrize("options", [{}, {"zero_boundary": False}, {"periodic": True}, {"vertices": UNEQUAL}], ids=["still_ends", "free_ends", "periodic", "unequal_cells"])
def test_the_warp_takes_the_option(options):
    """Same maps and same gradients as the warp that leaves them to autograd: one map per
    channel, both directions, with and without the log-derivative, one time per map."""
    n_cells = {} if "vertices" in options else {"n_cells": 6}
    plain, by_hand = CPAWarp(**n_cells, **options), CPAWarp(**n_cells, **options, gradient="closed_form", block_size=4)
    assert "gradient=closed_form" in repr(by_hand) and "gradient" not in repr(plain)
    theta = random_params(plain, (2, 3)).requires_grad_(True)
    t = torch.tensor([[0.5, -1.0, 2.0], [1.0, 0.3, -0.4]], dtype=torch.float64, requires_grad=True)
    x = plain.grid(17, dtype=torch.float64)
    for method in ("forward", "inverse", "forward_with_log_derivative", "inverse_with_log_derivative"):
        gradients = []
        for warp in (plain, by_hand):
            out = getattr(warp, method)(x, theta, t)
            outputs = out if isinstance(out, tuple) else (out,)
            gradients.append((outputs, torch.autograd.grad(sum(output.square().sum() for output in outputs), (theta, t))))
        (outputs, reference), (same, found) = gradients
        assert all(torch.equal(a, b) for a, b in zip(outputs, same)), method
        torch.testing.assert_close(found[0], reference[0], rtol=1e-9, atol=1e-11, msg=method)
        torch.testing.assert_close(found[1], reference[1], rtol=1e-9, atol=1e-11, msg=method)


def test_gpu_matches_the_cpu(gpu):
    torch.manual_seed(10)
    warp = CPAWarp(8, gradient="closed_form", block_size=16)
    theta = random_params(warp, 4, dtype=torch.float32).requires_grad_(True)
    x = warp.grid(50)
    results = []
    for device in ("cpu", gpu):
        there = theta.detach().to(device).requires_grad_(True)
        y, log_derivative = warp.to(device).forward_with_log_derivative(x.to(device), there)
        (gradient,) = torch.autograd.grad((y.square() + log_derivative).sum(), there)
        results.append((y.detach().cpu(), log_derivative.detach().cpu(), gradient.cpu()))
    for on_cpu, on_gpu in zip(*results):
        torch.testing.assert_close(on_gpu, on_cpu, rtol=1e-3, atol=1e-4)
