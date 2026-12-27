"""The CUDA forward pass of `cpa_flow(gradient="kernel")` in one kernel (branch perf3).

With at most 256 cells and at least 256 points per map, each block builds the tables of its
maps in shared memory (the cells in parallel, the running sums in order by one thread) and
follows its points in the same kernel. The tables are those of the separate tables kernel bit
for bit, so the two paths must give equal numbers, point by point. A Python number for the
time goes to the kernels by value (no tensor, no linspace) and must give the numbers of a
tensor time. The finiteness check of `CPAWarp` on CUDA is one kernel."""
import pytest
import torch

from diffwarp import CPAWarp
from diffwarp import functional as F

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device")
DTYPES = [torch.float32, torch.float64]


def _close_gradients(found, expected, dtype, rel=None):
    """Gradients summed by atomics in another order: equal up to rounding of the sums, measured
    against the largest entry (some entries are sums with cancellation)."""
    assert torch.isfinite(expected).all()
    scale = expected.abs().max().item()
    if rel is None:
        rel = 1e-4 if dtype == torch.float32 else 1e-11
    torch.testing.assert_close(found, expected, rtol=rel, atol=rel * scale)


def _fields(n_batch, nc, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n_batch, nc + 1, generator=g, dtype=dtype)


@cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("nc", [2, 10, 50, 256])
@pytest.mark.parametrize("unequal", [False, True], ids=["equal", "unequal"])
def test_fused_equals_separate_tables_bit_for_bit(dtype, nc, unequal):
    """300 points per map take the fused kernel (blocks straddle two maps since 300 is not a
    multiple of 256); the first 200 of them alone take the separate tables kernel."""
    n_batch = 5
    V = _fields(n_batch, nc, dtype, 1).cuda()
    x = (torch.rand(n_batch, 300, dtype=dtype, generator=torch.Generator().manual_seed(2)) * 1.2 - 0.1).cuda()
    t = torch.tensor([0.5, -1.0, 2.0, 1e-3, -0.3], dtype=dtype, device="cuda")
    vertices = None
    if unequal:
        steps = torch.rand(nc, dtype=dtype, generator=torch.Generator().manual_seed(3)) + 0.2
        vertices = torch.cat([torch.zeros(1, dtype=dtype), steps.cumsum(0) / steps.sum()]).cuda()
        vertices[-1] = 1.0
    for log_derivative in (False, True):
        fused = F.cpa_flow(x, V, t, log_derivative=log_derivative, vertices=vertices, gradient="kernel")
        alone = F.cpa_flow(x[:, :200].contiguous(), V, t, log_derivative=log_derivative, vertices=vertices, gradient="kernel")
        fused = fused if isinstance(fused, tuple) else (fused,)
        alone = alone if isinstance(alone, tuple) else (alone,)
        for a, b in zip(fused, alone):
            assert torch.equal(a[:, :200], b), (nc, unequal, log_derivative)


@cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("nc", [2, 10, 50, 300])
def test_scalar_time_equals_tensor_time(dtype, nc):
    """The fast path (a Python number, vertices cached) against a tensor time: equal outputs,
    and gradients equal up to the order of the atomic sums."""
    torch.manual_seed(4)
    warp_V = _fields(16, nc, dtype, 5).cuda()
    x = torch.linspace(0, 1, 4099, dtype=dtype, device="cuda")
    for t in (1.0, -0.7, 0.0):
        outs = []
        for time in (t, torch.tensor(t, dtype=dtype, device="cuda")):
            V = warp_V.clone().requires_grad_(True)
            y, ld = F.cpa_flow(x, V, time, log_derivative=True, gradient="kernel")
            (g,) = torch.autograd.grad((y + 0.1 * ld).sum(), V)
            outs.append((y.detach(), ld.detach(), g))
        assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]), t
        _close_gradients(outs[0][2], outs[1][2], dtype)


@cuda
@pytest.mark.parametrize("dtype", DTYPES, ids=["float32", "float64"])
@pytest.mark.parametrize("nc", [2, 50, 256])
def test_fused_matches_the_cpu(dtype, nc):
    """Points shared by the maps (one row), many maps, against the C++ kernel."""
    warp = CPAWarp(nc, gradient="kernel")
    theta = 0.3 * torch.randn(7, warp.n_params, dtype=dtype, generator=torch.Generator().manual_seed(6))
    x = warp.grid(1000, dtype=dtype)
    results = []
    for device in ("cpu", "cuda"):
        th = theta.to(device).requires_grad_(True)
        y, ld = warp.to(device).forward_with_log_derivative(x.to(device), th)
        (g,) = torch.autograd.grad((y + 0.1 * ld).sum(), th)
        results.append((y.detach().cpu(), ld.detach().cpu(), g.cpu()))
    # float32: the CUDA and the C++ libm round log1p / expm1 differently (unchanged from main,
    # whose CUDA outputs perf3 reproduces bit for bit); as in test_kernel.py's shared-points test
    tol = dict(rtol=1e-3, atol=1e-4) if dtype == torch.float32 else dict(rtol=1e-12, atol=1e-12)
    for a, b in zip(results[0][:2], results[1][:2]):
        torch.testing.assert_close(b, a, **tol)
    # against another libm and another order of the sums: 2e-3, as test_cuda_matches_the_cpu
    _close_gradients(results[1][2], results[0][2], dtype, rel=2e-3 if dtype == torch.float32 else 1e-10)


@cuda
def test_cuda_finiteness_check_is_one_kernel_and_still_refuses():
    from diffwarp import _kernels

    warp = CPAWarp(10, gradient="kernel").cuda()
    x = warp.grid(1000, device="cuda")
    theta = torch.randn(4, warp.n_params, device="cuda")
    warp(x, theta)  # loads the module
    mod = _kernels.loaded_module(x.device)
    assert mod is not None and mod.with_cuda
    assert mod.all_finite(x, theta)
    for bad in (float("nan"), float("inf"), -float("inf")):
        x2 = x.clone()
        x2[777] = bad
        assert not mod.all_finite(x2, theta)
        with pytest.raises(ValueError, match="finite"):
            warp(x2, theta)
        th2 = theta.clone()
        th2[3, -1] = bad
        with pytest.raises(ValueError, match="finite"):
            warp(x, th2)
    assert mod.all_finite(x[:0], theta[:0])
