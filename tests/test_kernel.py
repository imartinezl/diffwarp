"""gradient="kernel": the compiled kernels (C++ on the CPU, CUDA on an NVIDIA GPU) against
gradient="closed_form", which computes the same map and the same gradients with PyTorch.

The two run every point through the same operations, and differ in the last digits where the
exponential and the logarithm of the C library are not those of PyTorch.
"""
import pytest
import torch

from diffwarp import CPAWarp, NumericCPAWarp
from diffwarp import functional as F
from families import UNEQUAL, kernel_missing, random_params
from test_closed_form_gradient import KINDS, LAYOUTS, N_BATCH, N_POINTS, TIMES, cells_of, difference, fields, nodes_of, points


@pytest.fixture(autouse=True, scope="module")
def compiled():
    if kernel_missing():
        pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())


def both(x, V, t, weights, **options):
    """[(outputs, gradients in V, x and t)] of the weighted sum of the outputs: in PyTorch, compiled."""
    found = []
    for gradient in ("closed_form", "kernel"):
        out = F.cpa_flow(x, V, t, gradient=gradient, **options)
        outputs = out if isinstance(out, tuple) else (out,)
        loss = sum((output * weight).sum() for output, weight in zip(outputs, weights))
        found.append((outputs, torch.autograd.grad(loss, (V, x, t), allow_unused=True)))
    return found


def assert_same(reference, found, where, outputs=1e-12, gradients=1e-10):
    (expected, in_torch), (got, compiled) = reference, found
    assert len(expected) == len(got), where
    for a, b in zip(expected, got):
        torch.testing.assert_close(b, a, rtol=outputs, atol=outputs, msg=where)
    assert difference(in_torch[0], compiled[0], whole_rows=True) < gradients, where
    assert difference(in_torch[1], compiled[1], whole_rows=False) < gradients, where
    assert difference(in_torch[2], compiled[2], whole_rows=False) < gradients, where


@pytest.mark.parametrize("periodic", [False, True], ids=["interval", "circle"])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("kind", KINDS)
def test_same_map_and_gradients_as_the_closed_form(kind, layout, periodic):
    """In the points, the times and the velocities, for the map and for its log-derivative."""
    torch.manual_seed(KINDS.index(kind) + 10 * LAYOUTS.index(layout) + 100 * periodic)
    for n_cells in (1, 2, 5, 9):
        for name, time in TIMES.items():
            for log_derivative in (False, True):
                V = fields(kind, n_cells).requires_grad_(True)
                x = points(periodic).requires_grad_(True)
                t = torch.tensor(time, dtype=torch.float64, requires_grad=True)
                weights = torch.randn(2, N_BATCH, N_POINTS, dtype=torch.float64)
                options = dict(log_derivative=log_derivative, vertices=cells_of(layout, n_cells), periodic=periodic)
                assert_same(*both(x, V, t, weights, **options), "%d cells, t %s, log_derivative %s" % (n_cells, name, log_derivative))


@pytest.mark.parametrize("periodic", [False, True], ids=["interval", "circle"])
@pytest.mark.parametrize("kind", ["changes_sign", "to_the_right", "still_ends"])
def test_gradients_against_finite_differences(kind, periodic):
    torch.manual_seed(3 + KINDS.index(kind))
    V = (0.5 * fields(kind, 6)).requires_grad_(True)
    x = points(periodic)[:, ::5].contiguous().requires_grad_(True)
    t = torch.tensor([0.9, -0.6, 0.3], dtype=torch.float64, requires_grad=True)
    flow = lambda x, V, t: F.cpa_flow(x, V, t, log_derivative=True, periodic=periodic, gradient="kernel")
    assert torch.autograd.gradcheck(flow, (x, V, t), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_in_float32_too():
    torch.manual_seed(5)
    for kind in KINDS:
        V = fields(kind, 9, torch.float32).requires_grad_(True)
        x = points(False, torch.float32).requires_grad_(True)
        t = torch.tensor(1.0, requires_grad=True)
        weights = torch.randn(2, N_BATCH, N_POINTS)
        found = both(x, V, t, weights, log_derivative=True)
        assert all(output.dtype == torch.float32 for output in found[1][0])
        assert_same(*found, kind, outputs=2e-5, gradients=2e-3)


def test_points_held_on_an_end_do_not_move():
    """A contraction towards an end that float32 cannot resolve: those points stay on the end
    and pass no gradient, as in the other two ways of computing the gradients."""
    V = torch.tensor([[0.0, -30.0, -30.0, 0.0]], requires_grad=True)
    x = torch.linspace(0.0, 0.95, 400)[None].clone().requires_grad_(True)
    found = []
    for gradient in ("autograd", "kernel"):
        y = F.cpa_flow(x, V, 3.0, gradient=gradient)
        found.append((y.detach(), *torch.autograd.grad(y.sum(), (x, V))))
    (reference, x_reference, V_reference), (y, in_x, in_V) = found
    assert (y == 0).sum() > 5 and (y >= 0).all()
    assert torch.equal(y == 0, reference == 0)
    torch.testing.assert_close(y, reference, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(in_x, x_reference, rtol=1e-4, atol=1e-6)
    assert (in_V - V_reference).abs().max() < 1e-5 * V_reference.abs().max()
    assert (in_x[y == 0] == 0).all()


def test_points_shared_by_the_maps():
    """One row of points for all the maps is not copied for each of them: same result as with
    a row per map, and the gradient in the points is the sum of those of the maps."""
    torch.manual_seed(6)
    V = fields("changes_sign", 7).requires_grad_(True)
    row = torch.linspace(-0.2, 1.2, N_POINTS, dtype=torch.float64, requires_grad=True)
    per_map = row.detach().repeat(N_BATCH, 1).requires_grad_(True)
    found = []
    for x in (row, per_map):
        y, log_derivative = F.cpa_flow(x, V, 0.8, log_derivative=True, gradient="kernel")
        found.append((y, log_derivative, *torch.autograd.grad((y.square() + log_derivative).sum(), (V, x))))
    for shared, each in zip(found[0][:3], found[1][:3]):
        assert torch.equal(shared, each)
    torch.testing.assert_close(found[0][3], found[1][3].sum(0), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
def test_many_maps_and_many_points(dtype):
    """Enough of both for the threads to share them, and for a thread to start in mid row."""
    torch.manual_seed(7)
    n_batch, n_points = 37, 5003
    V = torch.randn(n_batch, 12, dtype=dtype, requires_grad=True)
    x = (torch.rand(n_batch, n_points, dtype=dtype) * 1.4 - 0.2).requires_grad_(True)
    t = (torch.rand(n_batch, dtype=dtype) * 3 - 1).requires_grad_(True)
    weights = torch.randn(2, n_batch, n_points, dtype=dtype)
    tolerances = dict(outputs=1e-12, gradients=1e-10) if dtype == torch.float64 else dict(outputs=2e-5, gradients=2e-3)
    assert_same(*both(x, V, t, weights, log_derivative=True), str(dtype), **tolerances)


def test_no_points():
    V = fields("changes_sign", 5).requires_grad_(True)
    y, log_derivative = F.cpa_flow(torch.empty(N_BATCH, 0, dtype=torch.float64), V, 1.0, log_derivative=True, gradient="kernel")
    assert y.shape == log_derivative.shape == (N_BATCH, 0)
    (gradient,) = torch.autograd.grad(y.sum() + log_derivative.sum(), V)
    assert torch.equal(gradient, torch.zeros_like(V))


@pytest.mark.parametrize("used", ["map", "log_derivative"])
def test_one_output_can_go_unused(used):
    torch.manual_seed(7)
    V = fields("changes_sign", 5).requires_grad_(True)
    x = points(False)
    gradients = []
    for gradient in ("closed_form", "kernel"):
        outputs = F.cpa_flow(x, V, 1.0, log_derivative=True, gradient=gradient)
        gradients.append(torch.autograd.grad(outputs[used == "log_derivative"].square().sum(), V)[0])
    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-10, atol=1e-12)


def test_only_what_is_asked_gets_a_gradient():
    torch.manual_seed(8)
    V, x = fields("changes_sign", 5), points(False)
    assert not F.cpa_flow(x, V, 1.0, gradient="kernel").requires_grad
    moving = x.clone().requires_grad_(True)
    y = F.cpa_flow(moving, V, 1.0, gradient="kernel")
    (slope,) = torch.autograd.grad(y.sum(), moving)
    log_derivative = F.cpa_flow(x, V, 1.0, log_derivative=True)[1]
    torch.testing.assert_close(slope, log_derivative.exp(), rtol=1e-10, atol=1e-12)


def test_no_graph_of_the_flow_is_kept():
    V = fields("changes_sign", 5).requires_grad_(True)
    y = F.cpa_flow(points(False), V, 1.0, gradient="kernel")
    assert "KernelFlow" in type(y.grad_fn).__name__


def test_second_derivatives_are_refused():
    """Also when the loss reaches the field some other way: `torch.autograd.grad` only runs the
    nodes that lead to what it is asked about, and the node that refuses has to be one of them."""
    V = fields("changes_sign", 5).requires_grad_(True)
    for loss in (lambda y: y.square().sum(), lambda y: y.square().sum() + V.pow(3).sum()):
        for second in (lambda first: first.sum().backward(), lambda first: torch.autograd.grad(first.square().sum(), V)):
            (first,) = torch.autograd.grad(loss(F.cpa_flow(points(False), V, 1.0, gradient="kernel")), V, create_graph=True)
            with pytest.raises(RuntimeError, match="first derivatives only"):
                second(first)
    # a graph that is kept and not used is no error
    x = points(False)
    (first,) = torch.autograd.grad(F.cpa_flow(x, V, 1.0, gradient="kernel").square().sum(), V, create_graph=True)
    (again,) = torch.autograd.grad(F.cpa_flow(x, V, 1.0, gradient="kernel").square().sum(), V)
    assert (first == again).all()


def test_torch_func_is_refused():
    """Its transforms wrap every tensor of the backward pass, and compiled code cannot read them."""
    V, x = fields("changes_sign", 5), points(False)
    with pytest.raises(RuntimeError, match="torch.func"):
        torch.func.grad(lambda V: F.cpa_flow(x, V, 0.7, gradient="kernel").square().sum())(V)
    with pytest.raises(RuntimeError, match="vmap"):
        torch.func.vmap(lambda v: F.cpa_flow(x[:1], v[None], 0.7, gradient="kernel"))(V)


def test_vertices_cannot_be_learned():
    V = fields("changes_sign", 5)
    vertices = cells_of("shared", 5).requires_grad_(True)
    with pytest.raises(ValueError, match="vertices"):
        F.cpa_flow(points(False), V, 1.0, vertices=vertices, gradient="kernel")
    with pytest.raises(ValueError, match="vertices"):
        F.cpa_flow(points(True), V, 1.0, vertices=vertices, periodic=True, gradient="kernel")


def test_a_numerical_integration_does_not_take_it():
    with pytest.raises(ValueError, match="gradient"):
        NumericCPAWarp(5, gradient="kernel")


@pytest.mark.parametrize("options", [{}, {"zero_boundary": False}, {"periodic": True}, {"vertices": UNEQUAL}], ids=["still_ends", "free_ends", "periodic", "unequal_cells"])
def test_the_warp_takes_the_option(options):
    """Same maps and same gradients as the warp that leaves them to autograd: one map per
    channel, both directions, with and without the log-derivative, one time per map."""
    n_cells = {} if "vertices" in options else {"n_cells": 6}
    plain, compiled = CPAWarp(**n_cells, **options), CPAWarp(**n_cells, **options, gradient="kernel")
    assert "gradient=kernel" in repr(compiled)
    theta = random_params(plain, (2, 3)).requires_grad_(True)
    t = torch.tensor([[0.5, -1.0, 2.0], [1.0, 0.3, -0.4]], dtype=torch.float64, requires_grad=True)
    x = plain.grid(17, dtype=torch.float64)
    for method in ("forward", "inverse", "forward_with_log_derivative", "inverse_with_log_derivative"):
        gradients = []
        for warp in (plain, compiled):
            out = getattr(warp, method)(x, theta, t)
            outputs = out if isinstance(out, tuple) else (out,)
            gradients.append((outputs, torch.autograd.grad(sum(output.square().sum() for output in outputs), (theta, t))))
        (outputs, reference), (same, found) = gradients
        assert any("KernelFlow" in name for name in nodes_of(same[0])), method
        for a, b in zip(outputs, same):
            torch.testing.assert_close(b, a, rtol=1e-12, atol=1e-12, msg=method)
        torch.testing.assert_close(found[0], reference[0], rtol=1e-9, atol=1e-11, msg=method)
        torch.testing.assert_close(found[1], reference[1], rtol=1e-9, atol=1e-11, msg=method)


def test_the_gpu_of_apple_is_refused():
    if not torch.backends.mps.is_available():
        pytest.skip("no mps device")
    V = torch.randn(2, 6, device="mps")
    with pytest.raises(RuntimeError, match="closed_form"):
        F.cpa_flow(torch.rand(2, 9, device="mps"), V, 1.0, gradient="kernel")


@pytest.mark.parametrize("n_points", [50, 4099], ids=["few_points", "many_points"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("periodic", [False, True], ids=["interval", "circle"])
def test_cuda_matches_the_cpu(periodic, dtype, n_points):
    """The CUDA kernel runs the arithmetic of the C++ one: with few points every sum is one
    number, with many each is split among the threads of a warp."""
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    torch.manual_seed(10)
    n_batch = 5
    V = torch.randn(n_batch, 9, dtype=dtype)
    x = torch.rand(n_batch, n_points, dtype=dtype) * 1.4 - 0.2
    t = torch.tensor([0.5, -1.0, 2.0, 1e-3, -0.3], dtype=dtype)
    weights = torch.randn(2, n_batch, n_points, dtype=dtype)
    vertices = cells_of("per_map", 8, dtype)[:1].repeat(n_batch, 1) * torch.linspace(1.0, 1.5, n_batch, dtype=dtype)[:, None]
    tolerances = dict(outputs=1e-12, gradients=1e-10) if dtype == torch.float64 else dict(outputs=2e-5, gradients=2e-3)
    for cells in (None, vertices):
        for log_derivative in (False, True):
            found = []
            for device in ("cpu", "cuda"):
                there = [a.to(device).requires_grad_(True) for a in (x, V, t)]
                options = dict(log_derivative=log_derivative, periodic=periodic, vertices=None if cells is None else cells.to(device))
                out = F.cpa_flow(*there, gradient="kernel", **options)
                outputs = out if isinstance(out, tuple) else (out,)
                assert all(output.device.type == device for output in outputs)
                loss = sum((output * weight.to(device)).sum() for output, weight in zip(outputs, weights))
                in_x, in_V, in_t = torch.autograd.grad(loss, there)
                found.append(([output.detach().cpu() for output in outputs], (in_V.cpu(), in_x.cpu(), in_t.cpu())))
            assert_same(*found, "unequal cells %s, log_derivative %s" % (cells is not None, log_derivative), **tolerances)


def test_cuda_with_points_shared_by_the_maps():
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    torch.manual_seed(11)
    warp = CPAWarp(8, gradient="kernel")
    theta = random_params(warp, 4, dtype=torch.float32)
    x = warp.grid(3000)
    results = []
    for device in ("cpu", "cuda"):
        there = theta.to(device).requires_grad_(True)
        y, log_derivative = warp.to(device).forward_with_log_derivative(x.to(device), there)
        (gradient,) = torch.autograd.grad((y.square() + log_derivative).sum(), there)
        results.append((y.detach().cpu(), log_derivative.detach().cpu(), gradient.cpu()))
    for on_cpu, on_gpu in zip(*results):
        torch.testing.assert_close(on_gpu, on_cpu, rtol=1e-3, atol=1e-4)
