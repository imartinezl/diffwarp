"""Tests for SimplexWarp(gradient='kernel') with log_determinant=True (G4)."""
import pytest
import torch

from diffwarp import SimplexWarp

D = torch.float64


@pytest.mark.parametrize("n_cells", [(4, 5), (3, 3, 3)], ids=["2d", "3d"])
@pytest.mark.parametrize("crossing_term", [True, False], ids=["crossing", "plain"])
@pytest.mark.parametrize("dtype", [D, torch.float32], ids=["float64", "float32"])
def test_simplex_kernel_log_det_matches_autograd(n_cells, crossing_term, dtype):
    """Compiled SimplexWarp kernel with log_determinant=True must match autograd forward and
    backward (wrt points, theta, and t) in 2D and 3D, with and without the crossing term."""
    d = len(n_cells)
    torch.manual_seed(7)
    wa = SimplexWarp(n_cells, n_steps=12, step="exp", gradient="autograd")
    wk = SimplexWarp(n_cells, n_steps=12, step="exp", gradient="kernel")
    pts = torch.rand(2, 250, d, dtype=D)
    th = 0.2 * torch.randn(2, wa.n_params, dtype=D)
    t = torch.tensor([[0.9], [-0.7]], dtype=D)

    pa = pts.to(dtype).clone().requires_grad_(True)
    tha = th.to(dtype).clone().requires_grad_(True)
    ta = t.to(dtype).clone().requires_grad_(True)
    pk = pts.to(dtype).clone().requires_grad_(True)
    thk = th.to(dtype).clone().requires_grad_(True)
    tk = t.to(dtype).clone().requires_grad_(True)

    ya, lda = wa.forward_with_log_determinant(pa, tha, ta, crossing_term=crossing_term)
    yk, ldk = wk.forward_with_log_determinant(pk, thk, tk, crossing_term=crossing_term)

    ay = 1e-13 if dtype == D else 2e-6
    ald = 1e-12 if dtype == D else 5e-5
    rg = 1e-11 if dtype == D else 5e-4
    torch.testing.assert_close(yk, ya, rtol=0, atol=ay)
    torch.testing.assert_close(ldk, lda, rtol=rg, atol=ald)

    gen = torch.Generator().manual_seed(23)
    wy = torch.randn(ya.shape, dtype=dtype, generator=gen)
    wld = torch.randn(lda.shape, dtype=dtype, generator=gen)
    ga = torch.autograd.grad((ya * wy).sum() + (lda * wld).sum(), (pa, tha, ta))
    gk = torch.autograd.grad((yk * wy).sum() + (ldk * wld).sum(), (pk, thk, tk))
    for a, k in zip(ga, gk):
        torch.testing.assert_close(k, a, rtol=rg, atol=rg * max(1.0, float(a.abs().max())))


@pytest.mark.parametrize("n_cells", [(4, 4), (3, 2, 3)], ids=["2d", "3d"])
def test_simplex_kernel_log_det_multi_face_crossing_and_shared_points(n_cells):
    """Few steps (n_steps=2, multi-face ray crossings), shared [n_points, d] input, zero points,
    and grad wrt only log_det (gy=None) or only y (gl=None)."""
    d = len(n_cells)
    torch.manual_seed(19)
    wa = SimplexWarp(n_cells, n_steps=2, step="midpoint", gradient="autograd")
    wk = SimplexWarp(n_cells, n_steps=2, step="midpoint", gradient="kernel")
    pts = torch.rand(180, d, dtype=D)  # shared across batch
    th = 0.25 * torch.randn(3, wa.n_params, dtype=D)

    # 1) Shared points + gl only (y unused)
    tha = th.clone().requires_grad_(True)
    thk = th.clone().requires_grad_(True)
    _, lda = wa.forward_with_log_determinant(pts, tha, t=1.1, crossing_term=True)
    _, ldk = wk.forward_with_log_determinant(pts, thk, t=1.1, crossing_term=True)
    torch.testing.assert_close(ldk, lda, rtol=1e-12, atol=1e-12)
    (ga,) = torch.autograd.grad(lda.mean(), tha)
    (gk,) = torch.autograd.grad(ldk.mean(), thk)
    torch.testing.assert_close(gk, ga, rtol=1e-11, atol=1e-11)

    # 2) Zero points
    y0, ld0 = wk.forward_with_log_determinant(torch.empty(3, 0, d, dtype=D), th)
    assert y0.shape == (3, 0, d) and ld0.shape == (3, 0)

    # 3) Central finite differences of the kernel itself
    eps = 1e-7
    gen = torch.Generator().manual_seed(31)
    for _ in range(2):
        direction = torch.randn(th.shape, dtype=D, generator=gen)
        with torch.no_grad():
            up = wk.forward_with_log_determinant(pts, th + eps * direction, t=1.1, crossing_term=True)[1].mean()
            dn = wk.forward_with_log_determinant(pts, th - eps * direction, t=1.1, crossing_term=True)[1].mean()
        slope = float((up - dn) / (2 * eps))
        pred = float((direction * gk).sum())
        assert abs(slope - pred) / max(abs(slope), 1e-12) < 1e-4


@pytest.mark.parametrize("n_cells", [(4, 5), (3, 3, 3)], ids=["2d", "3d"])
@pytest.mark.parametrize("crossing_term", [True, False], ids=["crossing", "plain"])
@pytest.mark.parametrize("dtype", [D, torch.float32], ids=["float64", "float32"])
def test_simplex_kernel_log_det_cuda_matches_cpu(n_cells, crossing_term, dtype):
    """SimplexWarp(gradient='kernel').forward_with_log_determinant on CUDA (steps_ld_cuda and
    steps_ld_back_cuda) against the CPU kernel, forward and backward, 2D and 3D, with and without
    the crossing term. Each device computes its own tables, so their rounding differs. In float64
    that is ~1e-15 per step. In float32 the bulk of the points agree to ~1e-6; a point whose path
    comes within rounding of a side at a step start may take the other piece on one device and
    move by up to ~h^2 |dA| |v| (~1e-3 here), so a few points are allowed that far."""
    if not torch.cuda.is_available():
        pytest.skip("no cuda device")
    d = len(n_cells)
    torch.manual_seed(31)
    pts = torch.rand(2, 600, d, dtype=D).to(dtype)
    warp = SimplexWarp(n_cells, n_steps=12, step="exp", gradient="kernel")
    th = (0.2 * torch.randn(2, warp.n_params, dtype=D)).to(dtype)
    t = torch.tensor([[0.9], [-0.7]], dtype=dtype)
    gen = torch.Generator().manual_seed(37)
    wy = torch.randn(pts.shape, dtype=dtype, generator=gen)
    wld = torch.randn(2, 600, dtype=dtype, generator=gen)

    results = []
    for device in ("cpu", "cuda"):
        p = pts.to(device).requires_grad_(True)
        h = th.to(device).requires_grad_(True)
        tt = t.to(device).requires_grad_(True)
        y, ld = SimplexWarp(n_cells, n_steps=12, step="exp", gradient="kernel").forward_with_log_determinant(
            p, h, tt, crossing_term=crossing_term)
        assert y.device.type == ld.device.type == device
        grads = torch.autograd.grad((y * wy.to(device)).sum() + (ld * wld.to(device)).sum(), (p, h, tt))
        results.append([y.detach().cpu(), ld.detach().cpu()] + [g.cpu() for g in grads])
    cpu, gpu = results

    if dtype == D:
        for a, b in zip(cpu, gpu):
            torch.testing.assert_close(b, a, rtol=1e-9, atol=1e-9 * max(1.0, float(a.abs().max())))
        return
    y_err = (gpu[0] - cpu[0]).abs().amax(-1).flatten()
    ld_err = (gpu[1] - cpu[1]).abs().flatten()
    # The gradient wrt each point is per point, and with the crossing term it can be large
    # (crossing fractions divide by the velocity across a side): relative to its size. On CPU,
    # float32 against float64 gives at most 2e-4 relative here.
    px_err = ((gpu[2] - cpu[2]).abs().amax(-1) / cpu[2].abs().amax(-1).clamp(min=1.0)).flatten()
    for err, bulk, worst in ((y_err, 2e-5, 5e-3), (ld_err, 2e-4, 5e-2), (px_err, 2e-3, None)):
        assert int((err > bulk).sum()) <= 6, err.topk(8).values
        if worst is not None:
            assert float(err.max()) < worst
    for a, b in zip(cpu[3:], gpu[3:]):  # theta and t gather all points
        assert float((b - a).norm()) < 0.02 * float(a.norm()) + 1e-4
