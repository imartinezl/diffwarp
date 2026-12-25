"""The compiled block exponential of the steps (`_kernels/blockexp.h`), used by
`simplex_flow(gradient="kernel")` on CUDA: the same function as the tensor code of
`_block_exp_fwd_chunk`, and its reverse the gradient of that function."""
import pytest
import torch

from diffwarp import _kernels
from diffwarp import simplex as S


def _module(device):
    try:
        return _kernels.module(torch.device(device), "autograd")
    except RuntimeError as error:
        pytest.skip(str(error))


def _inputs(d, dtype, device, m=3000):
    g = torch.Generator().manual_seed(d)
    hA = 0.3 * torch.randn(m, d, d, dtype=dtype, generator=g)
    hv = 0.3 * torch.randn(m, d, 1, dtype=dtype, generator=g)
    hA[: m // 10] *= 40  # several halvings
    hv[: m // 20] *= 40
    return hA.to(device), hv.to(device)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("d", [2, 3])
def test_block_exp_kernel_is_the_tensor_code(device, dtype, d):
    mod = _module(device)
    hA, hv = _inputs(d, dtype, device)
    h = S._halvings(hA, hv)
    assert int(h.max()) >= 3
    terms = 8 if dtype == torch.float32 else 14
    eA, ev = S._block_exp_fwd_chunk(hA, hv, h, terms)
    kA, kv = mod.block_exp(hA, hv, h.contiguous())
    tol = 64 * torch.finfo(dtype).eps
    torch.testing.assert_close(kA, eA, rtol=tol, atol=tol * float(eA.abs().max()))
    torch.testing.assert_close(kv, ev, rtol=tol, atol=tol * float(ev.abs().max()))
    gA, gv = torch.randn_like(hA), torch.randn_like(hv)
    rA, rv = S._block_exp_bwd_chunk(hA, hv, h, gA, gv, terms)
    bA, bv = mod.block_exp_back(hA, hv, h.contiguous(), gA, gv)
    torch.testing.assert_close(bA, rA, rtol=tol, atol=tol * float(rA.abs().max()))
    torch.testing.assert_close(bv, rv, rtol=tol, atol=tol * float(rv.abs().max()))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("d", [2, 3])
def test_block_exp_kernel_reverse_is_the_gradient(device, d):
    mod = _module(device)
    hA, hv = _inputs(d, torch.float64, device, m=200)
    h = S._halvings(hA, hv)
    a, v = hA.clone().requires_grad_(True), hv.clone().requires_grad_(True)
    eA, ev = S._block_exp_fwd_chunk(a, v, h, 14)
    gA, gv = torch.randn_like(hA), torch.randn_like(hv)
    rA, rv = torch.autograd.grad((eA * gA).sum() + (ev * gv).sum(), (a, v))
    bA, bv = mod.block_exp_back(hA, hv, h.contiguous(), gA, gv)
    torch.testing.assert_close(bA, rA, rtol=1e-12, atol=1e-12 * float(rA.abs().max()))
    torch.testing.assert_close(bv, rv, rtol=1e-12, atol=1e-12 * float(rv.abs().max()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device")
@pytest.mark.parametrize("n_cells", [(3, 4), (2, 3, 2)])
def test_cuda_warp_with_the_compiled_exponential_matches_the_tensor_exponential(n_cells):
    torch.manual_seed(0)
    warp = S.SimplexWarp(n_cells, gradient="kernel")
    x = torch.rand(500, len(n_cells), dtype=torch.float64, device="cuda")
    theta = (0.3 * torch.randn(4, warp.n_params, dtype=torch.float64, device="cuda")).requires_grad_(True)
    y = warp(x, theta)
    (g,) = torch.autograd.grad((y * y).sum(), theta)
    velocities = warp.velocities(theta).reshape(4, -1, len(n_cells))
    mesh = S.simplex_mesh(n_cells, theta.dtype, theta.device)
    h = torch.full((4, 1), 1.0 / warp.n_steps, dtype=theta.dtype, device="cuda")
    table = S._steps(velocities, mesh, h, "exp", low_mem=False)  # the tensor code
    y_ref = S._StepKernel.apply(x.expand(4, -1, -1), table, mesh.n_cells, warp.n_steps)
    (g_ref,) = torch.autograd.grad((y_ref * y_ref).sum(), theta)
    torch.testing.assert_close(y.reshape(4, -1, len(n_cells)), y_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g, g_ref, rtol=1e-10, atol=1e-10 * float(g_ref.abs().max()))
