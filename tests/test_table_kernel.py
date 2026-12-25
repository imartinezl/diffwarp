"""The compiled table of the steps (`_kernels/table.h`), used by `simplex_flow(gradient="kernel")`
on CUDA: the same function as `_steps(..., "exp")` of the tensor code, and its reverse the
gradient of that function, in the velocities and in the time."""
import pytest
import torch

from diffwarp import _kernels
from diffwarp import simplex as S

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MESHES = [(3, 4), (1, 1), (2, 3, 2), (1, 1, 1)]


def _module(device):
    try:
        return _kernels.module(torch.device(device), "autograd")
    except RuntimeError as error:
        pytest.skip(str(error))


def _inputs(n_cells, dtype, device, n_batch=3, scale=0.4, per_map_h=True):
    g = torch.Generator().manual_seed(len(n_cells) * 10 + n_cells[0])
    mesh = S.simplex_mesh(n_cells, dtype, device)
    vel = scale * torch.randn(n_batch, mesh.vertices.shape[0], len(n_cells), dtype=dtype, generator=g)
    vel[0] *= 60  # several halvings
    h = torch.tensor([0.02, 0.5, -0.3][:n_batch] if per_map_h else [0.1], dtype=dtype)[:, None]
    return mesh, vel.to(device), h.to(device)


def _call(mod, mesh, vel, h):
    return mod.table_steps(vel.contiguous(), h.reshape(-1).contiguous(), *S._table_mesh(mesh))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=["float64", "float32"])
@pytest.mark.parametrize("n_cells", MESHES)
def test_table_kernel_is_the_tensor_table(device, dtype, n_cells):
    mod = _module(device)
    mesh, vel, h = _inputs(n_cells, dtype, device)
    ref = S._steps(vel, mesh, h, "exp", low_mem=False)
    got = _call(mod, mesh, vel, h)
    tol = 256 * torch.finfo(dtype).eps
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol * float(ref.abs().max()))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("per_map_h", [True, False])
@pytest.mark.parametrize("n_cells", MESHES)
def test_table_kernel_reverse_is_the_gradient(device, n_cells, per_map_h):
    """The reverse against autograd of the tensor code in float64: same function, so the same
    gradient up to rounding (the halvings, constant in both, agree)."""
    mod = _module(device)
    mesh, vel, h = _inputs(n_cells, torch.float64, device, per_map_h=per_map_h)
    v_, h_ = vel.clone().requires_grad_(True), h.clone().requires_grad_(True)
    ref = S._steps(v_, mesh, h_, "exp", low_mem=False)
    g = torch.randn_like(ref)
    rv, rh = torch.autograd.grad((ref * g).sum(), (v_, h_))
    order, offsets = S._incidence(mesh)
    gv, gh = mod.table_steps_back(
        vel, h.reshape(-1).contiguous(), *S._table_mesh(mesh), g.contiguous(), order, offsets, True
    )
    gh = gh.sum(1)
    gh = (gh.sum() if h.numel() == 1 else gh).reshape(h.shape)
    torch.testing.assert_close(gv, rv, rtol=1e-11, atol=1e-11 * float(rv.abs().max()))
    torch.testing.assert_close(gh, rh, rtol=1e-11, atol=1e-11 * float(rh.abs().max()))


@pytest.mark.parametrize("device", DEVICES)
def test_table_kernel_function_matches_finite_differences(device):
    """`_TableKernel` as an autograd function (in the velocities and the time), whatever device."""
    _module(device)
    mesh, vel, h = _inputs((2, 2, 1), torch.float64, device, n_batch=2, scale=0.3)
    v_, h_ = vel.clone().requires_grad_(True), h.clone().requires_grad_(True)
    assert torch.autograd.gradcheck(lambda a, b: S._TableKernel.apply(a, b, mesh), (v_, h_), eps=1e-6, atol=1e-6)


def test_incidence_holds_every_slot_once():
    mesh = S.simplex_mesh((2, 3, 2))
    order, offsets = S._incidence(mesh)
    assert offsets[-1] == mesh.cells.numel() and sorted(order.tolist()) == list(range(mesh.cells.numel()))
    flat = mesh.cells.reshape(-1)
    for v in range(mesh.vertices.shape[0]):
        slots = order[offsets[v] : offsets[v + 1]]
        assert bool((flat[slots] == v).all()) and slots.tolist() == sorted(slots.tolist())


def test_cpu_warp_keeps_the_tensor_table():
    """On the CPU `gradient="kernel"` does not take the compiled table: the CPU contracts stay."""
    called = []
    original = S._TableKernel.apply
    S._TableKernel.apply = lambda *a: called.append(1) or original(*a)
    try:
        warp = S.SimplexWarp((2, 2), gradient="kernel")
        warp(torch.rand(10, 2), torch.zeros(1, warp.n_params))
    finally:
        S._TableKernel.apply = original
    assert not called


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no cuda device")
@pytest.mark.parametrize("n_cells", [(3, 4), (2, 3, 2)])
def test_cuda_warp_with_the_compiled_table_matches_the_tensor_table(n_cells):
    torch.manual_seed(0)
    warp = S.SimplexWarp(n_cells, gradient="kernel")
    x = torch.rand(500, len(n_cells), dtype=torch.float64, device="cuda")
    theta = (0.3 * torch.randn(4, warp.n_params, dtype=torch.float64, device="cuda")).requires_grad_(True)
    t = torch.tensor([[1.0], [0.5], [-0.7], [2.0]], dtype=torch.float64, device="cuda", requires_grad=True)
    y = warp(x, theta, t)
    g, gt = torch.autograd.grad((y * y).sum(), (theta, t))
    velocities = warp.velocities(theta).reshape(4, -1, len(n_cells))
    mesh = S.simplex_mesh(n_cells, theta.dtype, theta.device)
    table = S._steps(velocities, mesh, t / warp.n_steps, "exp", low_mem=False)  # the tensor code
    y_ref = S._StepKernel.apply(x.expand(4, -1, -1), table, mesh.n_cells, warp.n_steps)
    g_ref, gt_ref = torch.autograd.grad((y_ref * y_ref).sum(), (theta, t))
    torch.testing.assert_close(y.reshape(4, -1, len(n_cells)), y_ref, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(g, g_ref, rtol=1e-10, atol=1e-10 * float(g_ref.abs().max()))
    torch.testing.assert_close(gt, gt_ref, rtol=1e-10, atol=1e-10 * float(gt_ref.abs().max()))
