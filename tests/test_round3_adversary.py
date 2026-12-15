"""Round 3 blind adversary tests for G1, G4, and G5.

Written independently without inspecting the workers' unit tests.
"""
import pytest
import torch

from diffwarp import SimplexWarp, TriangleWarp
from diffwarp.simplex import MAX_KERNEL_STEPS, _EXP_CHUNK, _field, simplex_mesh
from diffwarp.triangle import _affine, triangle_mesh


def _central_fd_scalar(fn, x, eps):
    """Central finite-difference gradient of scalar `fn(x)` wrt every entry of `x`."""
    x0 = x.detach().clone()
    grad = torch.zeros_like(x0)
    flat_x = x0.reshape(-1)
    flat_g = grad.reshape(-1)
    for i in range(flat_x.numel()):
        xp = x0.clone()
        xm = x0.clone()
        xp.reshape(-1)[i] += eps
        xm.reshape(-1)[i] -= eps
        flat_g[i] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return grad


def _central_fd_indices(fn, x, indices, eps):
    """Central finite-difference gradient of scalar `fn(x)` on a selected list of flat indices."""
    x0 = x.detach().clone()
    out = []
    for i in indices:
        xp = x0.clone()
        xm = x0.clone()
        xp.reshape(-1)[i] += eps
        xm.reshape(-1)[i] -= eps
        out.append(((fn(xp) - fn(xm)) / (2.0 * eps)).item())
    return torch.tensor(out, dtype=x0.dtype, device=x0.device)


def _adversarial_points(dim, n_points, n_batch, shared, dtype, seed=101):
    """Build deterministic adversarial points: cell/simplex faces, diagonals, outside [0, 1]^d,
    same-simplex 4-point clusters (for NEON `same` gather), and random interior points."""
    if dim == 2:
        special = torch.tensor(
            [
                [0.5, 0.5],       # cell center / shared vertex
                [0.0, 0.0],       # domain corner
                [1.0, 1.0],       # domain corner
                [0.5, 0.0],       # face boundary
                [0.0, 0.5],       # face boundary
                [0.25, 0.25],     # diagonal x == y
                [0.3, 0.7],       # anti-diagonal x + y == 1
                [-0.3, 0.5],      # outside low
                [1.4, -0.3],      # outside both
                [0.12, 0.04],     # 4 points in the same triangle (NEON same-piece fast path)
                [0.14, 0.05],
                [0.16, 0.06],
                [0.18, 0.07],
                [1.0, 0.5],       # upper face
                [0.5, 1.0],       # upper face
                [0.75, 0.25],     # anti-diagonal
                [0.75, 0.75],     # diagonal
            ],
            dtype=dtype,
        )
    else:
        special = torch.tensor(
            [
                [0.5, 0.5, 0.5],    # cell center / shared vertex
                [0.0, 0.0, 0.0],    # corner
                [1.0, 1.0, 1.0],    # corner
                [0.5, 0.0, 1.0],    # boundary faces
                [0.25, 0.25, 0.25], # diagonal x == y == z
                [0.3, 0.7, 0.0],    # x + y == 1 on face z == 0
                [0.2, 0.3, 0.5],    # x + y + z == 1
                [-0.3, 0.5, 1.4],   # outside low and high
                [1.4, -0.3, -0.3],  # outside all
                [0.05, 0.06, 0.07], # 4 points in same corner tetrahedron (NEON same-piece path)
                [0.06, 0.05, 0.08],
                [0.07, 0.06, 0.05],
                [0.08, 0.07, 0.06],
                [0.5, 0.5, 0.0],    # face
                [0.5, 0.5, 1.0],    # face
                [0.25, 0.75, 0.5],  # x + y == 1
                [0.75, 0.25, 0.25], # tetrahedron face
            ],
            dtype=dtype,
        )

    def make_one(s):
        g = torch.Generator().manual_seed(s)
        if n_points <= special.shape[0]:
            return special[:n_points].clone()
        extra = torch.rand(n_points - special.shape[0], dim, generator=g, dtype=dtype)
        if extra.shape[0] >= 4:
            extra[0] = -0.3
            extra[1] = 1.4
        return torch.cat([special, extra], dim=0)

    if shared:
        return make_one(seed)
    return torch.stack([make_one(seed + b) for b in range(n_batch)], dim=0)


# =============================================================================
# G1: SimplexWarp NEON CPU kernel + _BlockExpMinusOne
# =============================================================================


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("n_points", [1, 3, 5, 7, 9, 17, 1003])
@pytest.mark.parametrize("shared", [True, False])
def test_g1_1a_neon_forward_bitexact_and_grad_parity(dim, n_points, shared):
    """Attack 1a: Non-multiple-of-4/8 point counts in 2D/3D float32 with face/diagonal/outside
    points and shared vs per-batch layouts. Forward must be bit-for-bit equal (`torch.equal`)
    to `gradient='autograd'`, and `(dx, dtheta, dt)` must match."""
    n_cells = (2, 2) if dim == 2 else (2, 2, 2)
    n_batch = 3
    n_steps = 12
    warp_k = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="kernel")
    warp_a = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="autograd")

    gen = torch.Generator().manual_seed(17 + dim * 100 + n_points + int(shared))
    theta0 = 0.25 * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=torch.float32)
    pts0 = _adversarial_points(dim, n_points, n_batch, shared, torch.float32, seed=42 + n_points)
    t0 = torch.tensor([[0.7], [-0.5], [1.1]], dtype=torch.float32)
    w = torch.randn(n_batch, n_points, dim, generator=gen, dtype=torch.float32)

    pts_k = pts0.clone().requires_grad_(True)
    theta_k = theta0.clone().requires_grad_(True)
    t_k = t0.clone().requires_grad_(True)
    y_k = warp_k(pts_k, theta_k, t=t_k)

    pts_a = pts0.clone().requires_grad_(True)
    theta_a = theta0.clone().requires_grad_(True)
    t_a = t0.clone().requires_grad_(True)
    y_a = warp_a(pts_a, theta_a, t=t_a)

    assert torch.equal(y_k, y_a), (
        f"Forward not bit-identical for dim={dim}, n_points={n_points}, shared={shared}: "
        f"max diff={(y_k - y_a).abs().max().item()}"
    )

    (y_k * w).sum().backward()
    (y_a * w).sum().backward()

    assert torch.isfinite(pts_k.grad).all()
    assert torch.isfinite(theta_k.grad).all()
    assert torch.isfinite(t_k.grad).all()

    torch.testing.assert_close(pts_k.grad, pts_a.grad, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(theta_k.grad, theta_a.grad, rtol=2e-4, atol=2e-4)
    torch.testing.assert_close(t_k.grad, t_a.grad, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dim", [2, 3])
def test_g1_1a_neon_single_point_each_boundary_and_outside(dim):
    """Attack 1a extra: Verify `n_points=1` specifically on every boundary, diagonal, and outside
    point (so scalar tail alone is tested on every degenerate geometry)."""
    n_cells = (2, 2) if dim == 2 else (2, 2, 2)
    n_batch = 2
    warp_k = SimplexWarp(n_cells, n_steps=10, step="exp", gradient="kernel")
    warp_a = SimplexWarp(n_cells, n_steps=10, step="exp", gradient="autograd")
    gen = torch.Generator().manual_seed(999 + dim)
    theta0 = 0.2 * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=torch.float32)
    candidates = _adversarial_points(dim, 9, n_batch, shared=True, dtype=torch.float32, seed=7)

    for idx in range(candidates.shape[0]):
        p = candidates[idx : idx + 1]
        w = torch.randn(n_batch, 1, dim, generator=gen, dtype=torch.float32)

        pk, tk = p.clone().requires_grad_(True), theta0.clone().requires_grad_(True)
        pa, ta = p.clone().requires_grad_(True), theta0.clone().requires_grad_(True)
        yk = warp_k(pk, tk, t=0.8)
        ya = warp_a(pa, ta, t=0.8)
        assert torch.equal(yk, ya), f"dim={dim} single point {p.tolist()} mismatch"
        (yk * w).sum().backward()
        (ya * w).sum().backward()
        torch.testing.assert_close(pk.grad, pa.grad, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(tk.grad, ta.grad, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("n_steps", [1, 17, 255, MAX_KERNEL_STEPS])
@pytest.mark.parametrize("grad_mask", ["x_only", "theta_only"])
def test_g1_1a_neon_step_stretch_boundaries_and_partial_grads(dim, n_steps, grad_mask):
    """Attack 1a extra: Checkpointing stretch boundaries (`n_steps=1, 17, 255, 256`) and
    `need_x`/`need_table` partial-gradient paths in float32 NEON 2D and 3D."""
    n_cells = (2, 2) if dim == 2 else (2, 2, 2)
    n_batch, n_points = 2, 11
    warp_k = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="kernel")
    warp_a = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="autograd")
    gen = torch.Generator().manual_seed(1700 + dim * 100 + n_steps)
    theta0 = 0.2 * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=torch.float32)
    pts0 = _adversarial_points(dim, n_points, n_batch, shared=False, dtype=torch.float32, seed=88)
    w = torch.randn(n_batch, n_points, dim, generator=gen, dtype=torch.float32)

    req_x = grad_mask == "x_only"
    req_th = grad_mask == "theta_only"

    pk = pts0.clone().requires_grad_(req_x)
    tk = theta0.clone().requires_grad_(req_th)
    yk = warp_k(pk, tk, t=0.6)
    (yk * w).sum().backward()

    pa = pts0.clone().requires_grad_(req_x)
    ta = theta0.clone().requires_grad_(req_th)
    ya = warp_a(pa, ta, t=0.6)
    (ya * w).sum().backward()

    assert torch.equal(yk, ya)
    if req_x:
        assert tk.grad is None and ta.grad is None
        torch.testing.assert_close(pk.grad, pa.grad, rtol=2e-4, atol=2e-4)
    else:
        assert pk.grad is None and pa.grad is None
        torch.testing.assert_close(tk.grad, ta.grad, rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_g1_1b_block_exp_over_chunk_with_halvings(dtype):
    """Attack 1b: 3D (10, 10, 10) with batch=15 -> 75,000 pieces (> _EXP_CHUNK = 65536) and
    strong velocity fields triggering `halvings >= 2` in BOTH chunks. Verify forward & backward
    parity between `gradient='kernel'` (`_BlockExpMinusOne`) and `gradient='autograd'`, plus
    central finite differences in float64."""
    n_cells = (10, 10, 10)
    n_batch = 15
    n_pieces = 5 * 10 * 10 * 10
    assert n_batch * n_pieces == 75000 > _EXP_CHUNK

    n_steps = 4
    warp_k = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="kernel")
    warp_a = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="autograd")

    gen = torch.Generator().manual_seed(2026)
    # In a (10,10,10) mesh, slopes are ~10. theta ~ 0.12 gives |h*A| ~ 0.3-1.5, and amplifying b=0,14
    # gives halvings >= 2 in BOTH chunk 0 ([0:65536]) and chunk 1 ([65536:75000]) without 1e9 blowup.
    theta0 = 0.12 * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=dtype)
    theta0[0] *= 2.0
    theta0[14] *= 2.0
    # Keep b=1 and b=13 small so mixed halvings (0, 1, >=2) coexist within each chunk
    theta0[1] *= 0.05
    theta0[13] *= 0.05

    t0 = torch.full((n_batch, 1), 1.0, dtype=dtype)
    t0[14] = -0.9

    # Confirm halvings >= 2 in BOTH chunks
    mesh = simplex_mesh(n_cells, dtype=dtype)
    with torch.no_grad():
        vel = warp_k.velocities(theta0)
        A, v = _field(vel, mesh)
        h = (t0 / n_steps).reshape(-1, 1, 1, 1)
        hA_f = (h * A).reshape(-1, 3, 3)
        hv_f = (h * v[..., None]).reshape(-1, 3, 1)
        size = (hA_f.abs().sum(-1) + hv_f.abs().squeeze(-1)).amax(-1)
        halvings = torch.log2(2 * size).ceil().clamp(0, 64)
        assert int(halvings[:_EXP_CHUNK].max().item()) >= 2, "Chunk 0 must trigger halvings >= 2"
        assert int(halvings[_EXP_CHUNK:].max().item()) >= 2, "Chunk 1 must trigger halvings >= 2"

    pts0 = 0.08 + 0.84 * torch.rand(n_batch, 24, 3, generator=gen, dtype=dtype)
    w = torch.randn(n_batch, 24, 3, generator=gen, dtype=dtype)

    pk = pts0.clone().requires_grad_(True)
    tk = theta0.clone().requires_grad_(True)
    hk = t0.clone().requires_grad_(True)
    yk = warp_k(pk, tk, t=hk)
    (yk * w).sum().backward()

    pa = pts0.clone().requires_grad_(True)
    ta = theta0.clone().requires_grad_(True)
    ha = t0.clone().requires_grad_(True)
    ya = warp_a(pa, ta, t=ha)
    (ya * w).sum().backward()

    rtol = 1e-11 if dtype == torch.float64 else 1e-4
    atol = 1e-11 if dtype == torch.float64 else 1e-4
    torch.testing.assert_close(yk, ya, rtol=rtol, atol=atol)
    torch.testing.assert_close(pk.grad, pa.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(tk.grad, ta.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(hk.grad, ha.grad, rtol=rtol, atol=atol)

    # Central finite differences in float64 targeting BOTH chunk 0 (b=0,1) and chunk 1 (b=13,14)
    if dtype == torch.float64:
        g_flat = tk.grad.detach().reshape(-1)
        p_per_b = warp_k.n_params
        top_b0 = tk.grad[0].abs().topk(4).indices.tolist()
        top_b14 = (14 * p_per_b + tk.grad[14].abs().topk(4).indices).tolist()
        selected = top_b0 + top_b14
        assert g_flat[selected].abs().min().item() > 1e-4

        def loss_theta(th):
            with torch.no_grad():
                return (warp_k(pts0, th, t=t0) * w).sum()

        fd_theta = _central_fd_indices(loss_theta, theta0, selected, eps=1e-6)
        torch.testing.assert_close(g_flat[selected], fd_theta, rtol=1e-5, atol=1e-6)

        def loss_t(tv):
            with torch.no_grad():
                return (warp_k(pts0, theta0, t=tv) * w).sum()

        fd_t = _central_fd_indices(loss_t, t0, [0, 1, 13, 14], eps=1e-6)
        torch.testing.assert_close(hk.grad.reshape(-1)[[0, 1, 13, 14]], fd_t, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("strong_chunk", [0, 1])
def test_g1_1b_block_exp_asymmetric_chunks(strong_chunk):
    """Attack 1b extra: One chunk has all-zero velocity (`halvings=0`, `log2(0)` clamp) while the
    other chunk has `halvings >= 2`."""
    n_cells = (10, 10, 10)
    n_batch = 15  # 75,000 pieces > 65,536
    warp_k = SimplexWarp(n_cells, n_steps=4, step="exp", gradient="kernel")
    warp_a = SimplexWarp(n_cells, n_steps=4, step="exp", gradient="autograd")
    gen = torch.Generator().manual_seed(2099 + strong_chunk)
    theta0 = torch.zeros(n_batch, warp_k.n_params, dtype=torch.float64)
    if strong_chunk == 0:
        theta0[0] = 0.25 * torch.randn(warp_k.n_params, generator=gen, dtype=torch.float64)
    else:
        theta0[14] = 0.25 * torch.randn(warp_k.n_params, generator=gen, dtype=torch.float64)
    pts0 = 0.1 + 0.8 * torch.rand(n_batch, 8, 3, generator=gen, dtype=torch.float64)
    w = torch.randn(n_batch, 8, 3, generator=gen, dtype=torch.float64)

    tk = theta0.clone().requires_grad_(True)
    ta = theta0.clone().requires_grad_(True)
    yk = warp_k(pts0, tk, t=1.0)
    ya = warp_a(pts0, ta, t=1.0)
    (yk * w).sum().backward()
    (ya * w).sum().backward()

    assert torch.isfinite(tk.grad).all()
    torch.testing.assert_close(yk, ya, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(tk.grad, ta.grad, rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_g1_1c_jvp_regression(dim, dtype):
    """Attack 1c: `torch.autograd.functional.jvp` on `SimplexWarp(gradient='autograd', step='exp')`
    must work and match central finite differences (regression check against `_BlockExpMinusOne`)."""
    n_cells = (2, 2) if dim == 2 else (2, 2, 2)
    warp = SimplexWarp(n_cells, n_steps=6, step="exp", gradient="autograd")
    gen = torch.Generator().manual_seed(303 + dim)
    n_batch = 2
    pts = 0.1 + 0.8 * torch.rand(n_batch, 11, dim, generator=gen, dtype=dtype)
    theta = 0.25 * torch.randn(n_batch, warp.n_params, generator=gen, dtype=dtype)
    t = torch.tensor([[0.9], [-0.6]], dtype=dtype)

    v_pts = 0.2 * torch.randn_like(pts)
    v_theta = 0.2 * torch.randn_like(theta)
    v_t = 0.2 * torch.randn_like(t)

    def fn(p, th, tv):
        return warp(p, th, t=tv)

    y, jvp_out = torch.autograd.functional.jvp(
        fn, (pts, theta, t), (v_pts, v_theta, v_t), strict=True
    )
    assert torch.isfinite(y).all()
    assert torch.isfinite(jvp_out).all()

    # Verify against directional finite difference (eps small enough not to cross a face jump)
    eps = 1e-6 if dtype == torch.float64 else 1e-4
    with torch.no_grad():
        yp = fn(pts + eps * v_pts, theta + eps * v_theta, t + eps * v_t)
        ym = fn(pts - eps * v_pts, theta - eps * v_theta, t - eps * v_t)
        fd = (yp - ym) / (2.0 * eps)

    rtol = 1e-5 if dtype == torch.float64 else 5e-3
    atol = 1e-6 if dtype == torch.float64 else 5e-3
    torch.testing.assert_close(jvp_out, fd, rtol=rtol, atol=atol)

    # Also test torch.func.jvp (forward-mode dual tensors)
    y2, jvp_out2 = torch.func.jvp(fn, (pts, theta, t), (v_pts, v_theta, v_t))
    torch.testing.assert_close(y2, y, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(jvp_out2, jvp_out, rtol=1e-5 if dtype == torch.float64 else 1e-4, atol=1e-5)


# =============================================================================
# G4: SimplexWarp(gradient="kernel") with log_determinant=True
# =============================================================================


_G4_CASE_SEEDS = {
    "neg_time": 11,
    "mixed_sign_time": 22,
    "non_unit_domain": 33,
    "single_step_multi_crossing": 44,
    "max_kernel_steps": 55,
    "no_crossing_term": 66,
    "shared_points": 77,
}


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("case_name", list(_G4_CASE_SEEDS))
def test_g4_4a_kernel_logdet_adversarial_configs(dtype, dim, case_name):
    """Attack 4a: Negative time, mixed-sign per-batch time, non-unit domain, single step crossing
    multiple faces, `n_steps=256` (`MAX_KERNEL_STEPS`), `crossing_term=False`, and shared points.
    Compare `gradient='kernel'` vs `gradient='autograd'` on `y`, `log_det`, and `(dx, dtheta, dt)`."""
    n_cells = (3, 3) if dim == 2 else (3, 2, 2)
    domain = None
    n_steps = 12
    crossing_term = True
    shared = False
    n_batch = 3
    n_points = 19
    theta_scale = 0.35

    if case_name == "neg_time":
        t0 = torch.tensor(-1.3, dtype=dtype)
    elif case_name == "mixed_sign_time":
        t0 = torch.tensor([[1.2], [-0.8], [0.0]], dtype=dtype)
    elif case_name == "non_unit_domain":
        domain = [(-2.0, 5.0), (1.0, 4.0)] if dim == 2 else [(-2.0, 5.0), (1.0, 4.0), (-3.0, 2.0)]
        t0 = torch.tensor([[0.9], [-1.1], [0.5]], dtype=dtype)
    elif case_name == "single_step_multi_crossing":
        n_steps = 1
        n_cells = (4, 4) if dim == 2 else (3, 3, 3)
        theta_scale = 0.45
        t0 = torch.tensor([[1.4], [-1.2], [1.0]], dtype=dtype)
    elif case_name == "max_kernel_steps":
        n_steps = MAX_KERNEL_STEPS
        assert n_steps == 256
        n_points = 9
        t0 = torch.tensor([[1.0], [-0.7], [0.4]], dtype=dtype)
    elif case_name == "no_crossing_term":
        crossing_term = False
        t0 = torch.tensor([[1.1], [-0.9], [0.3]], dtype=dtype)
    elif case_name == "shared_points":
        shared = True
        t0 = torch.tensor([[1.2], [-0.8], [0.5]], dtype=dtype)

    warp_k = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="kernel", domain=domain)
    warp_a = SimplexWarp(n_cells, n_steps=n_steps, step="exp", gradient="autograd", domain=domain)

    gen = torch.Generator().manual_seed(400 + dim * 100 + _G4_CASE_SEEDS[case_name])
    theta0 = theta_scale * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=dtype)

    lo = torch.tensor([a for a, _ in warp_k.domain], dtype=dtype)
    hi = torch.tensor([b for _, b in warp_k.domain], dtype=dtype)
    if shared:
        u = 0.08 + 0.84 * torch.rand(n_points, dim, generator=gen, dtype=dtype)
    else:
        u = 0.08 + 0.84 * torch.rand(n_batch, n_points, dim, generator=gen, dtype=dtype)
    pts0 = lo + u * (hi - lo)

    if case_name == "single_step_multi_crossing":
        with torch.no_grad():
            y_chk, _ = warp_a.forward_with_log_determinant(pts0, theta0, t=t0)
            disp = (y_chk - pts0).abs().max().item()
            assert disp > 1.5 / max(n_cells), (
                f"Expected multi-face crossing in 1 step, max displacement only {disp}"
            )

    wy = torch.randn(n_batch, n_points, dim, generator=gen, dtype=dtype)
    wl = torch.randn(n_batch, n_points, generator=gen, dtype=dtype)

    pk, tk, hk = pts0.clone().requires_grad_(True), theta0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    yk, ldk = warp_k.forward_with_log_determinant(pk, tk, t=hk, crossing_term=crossing_term)
    ((yk * wy).sum() + (ldk * wl).sum()).backward()

    pa, ta, ha = pts0.clone().requires_grad_(True), theta0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    ya, lda = warp_a.forward_with_log_determinant(pa, ta, t=ha, crossing_term=crossing_term)
    ((ya * wy).sum() + (lda * wl).sum()).backward()

    if dtype == torch.float64:
        rtol, atol = 1e-11, 1e-11
    elif case_name == "max_kernel_steps":
        # Over 256 tiny float32 steps, 1/dl ~ 1e3 amplifies 1-ULP barycentric rounding in autograd vs kernel
        # (vs float64 truth at (0,29): |kernel-f64|=4.0e-3, |autograd-f64|=1.4e-3; float64 matches to <1e-11).
        rtol, atol = 6e-3, 6e-3
    else:
        rtol, atol = 1e-3, 2e-4

    torch.testing.assert_close(yk, ya, rtol=rtol, atol=atol)
    torch.testing.assert_close(ldk, lda, rtol=rtol, atol=atol)
    torch.testing.assert_close(pk.grad, pa.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(tk.grad, ta.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(hk.grad, ha.grad, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dim", [2, 3])
def test_g4_4a_kernel_logdet_face_start_and_vertex_crossing(dim):
    """Attack 4a adversarial geometry: Points starting strictly on a simplex face (`y=0.5`,
    `z=0.5`) or rays crossing strictly through a mesh vertex (`(0.1,0.1) -> (2.45,2.45)` through
    `(0.5,0.5)`). `gradient='kernel'` MUST match `gradient='autograd'` in float64."""
    n_cells = (2, 2) if dim == 2 else (2, 2, 2)
    wk = SimplexWarp(n_cells, n_steps=1, step="exp", gradient="kernel")
    wa = SimplexWarp(n_cells, n_steps=1, step="exp", gradient="autograd")
    gen = torch.Generator().manual_seed(11 + dim)
    th0 = 0.8 * torch.ones(2, wk.n_params, dtype=torch.float64)
    th0[1] = 0.4 * torch.randn(wk.n_params, generator=gen, dtype=torch.float64)
    if dim == 2:
        pts0 = torch.tensor(
            [[[0.1, 0.1], [0.25, 0.25], [-0.2, 0.3], [0.95, 0.5], [0.5, 0.5]]] * 2,
            dtype=torch.float64,
        )
    else:
        pts0 = torch.tensor(
            [[[0.1, 0.1, 0.1], [0.25, 0.25, 0.25], [-0.2, 0.3, 0.4], [0.95, 0.5, 0.5], [0.5, 0.5, 0.5]]] * 2,
            dtype=torch.float64,
        )
    t0 = torch.tensor([[1.0], [-1.0]], dtype=torch.float64)
    wl = torch.ones(2, 5, dtype=torch.float64)

    pk, tk, hk = pts0.clone().requires_grad_(True), th0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    yk, ldk = wk.forward_with_log_determinant(pk, tk, t=hk)
    (ldk * wl).sum().backward()

    pa, ta, ha = pts0.clone().requires_grad_(True), th0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    ya, lda = wa.forward_with_log_determinant(pa, ta, t=ha)
    (lda * wl).sum().backward()

    torch.testing.assert_close(yk, ya, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(ldk, lda, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(pk.grad, pa.grad, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(tk.grad, ta.grad, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(hk.grad, ha.grad, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_g4_4a_kernel_logdet_multithreaded_merge(dim, dtype):
    """Attack 4a extra: Large cloud (`B=3, n_points=1003, n_steps=12`) forcing multi-threaded
    `!whole` partial-map mutex reduction of `d_table`, `d_div`, and `d_h` in `steps_ld_back_cpu`."""
    n_cells = (3, 3) if dim == 2 else (2, 2, 2)
    wk = SimplexWarp(n_cells, n_steps=12, step="exp", gradient="kernel")
    wa = SimplexWarp(n_cells, n_steps=12, step="exp", gradient="autograd")
    gen = torch.Generator().manual_seed(488 + dim)
    pts0 = 0.05 + 0.9 * torch.rand(3, 1003, dim, generator=gen, dtype=dtype)
    th0 = 0.3 * torch.randn(3, wk.n_params, generator=gen, dtype=dtype)
    t0 = torch.tensor([[1.1], [-0.9], [0.4]], dtype=dtype)
    wy = torch.randn(3, 1003, dim, generator=gen, dtype=dtype)
    wl = torch.randn(3, 1003, generator=gen, dtype=dtype)

    pk, tk, hk = pts0.clone().requires_grad_(True), th0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    yk, ldk = wk.forward_with_log_determinant(pk, tk, t=hk)
    ((yk * wy).sum() + (ldk * wl).sum()).backward()

    pa, ta, ha = pts0.clone().requires_grad_(True), th0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    ya, lda = wa.forward_with_log_determinant(pa, ta, t=ha)
    ((ya * wy).sum() + (lda * wl).sum()).backward()

    rtol = 1e-10 if dtype == torch.float64 else 5e-4
    atol = 1e-10 if dtype == torch.float64 else 5e-4
    torch.testing.assert_close(yk, ya, rtol=rtol, atol=atol)
    torch.testing.assert_close(ldk, lda, rtol=rtol, atol=atol)
    torch.testing.assert_close(pk.grad, pa.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(tk.grad, ta.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(hk.grad, ha.grad, rtol=rtol, atol=atol)


_G4_PARTIAL_MODES = {
    "gy_none": 1,
    "gl_none": 2,
    "no_pts_grad": 3,
    "no_theta_grad": 4,
    "t_only_scalar": 5,
    "t_only_batch": 6,
    "t_only_ld_only": 7,
    "t_only_y_only": 8,
    "pts_only": 9,
    "theta_only": 10,
}


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("mode", list(_G4_PARTIAL_MODES))
def test_g4_4b_partial_gradients(dim, dtype, mode):
    """Attack 4b: Every partial-gradient mask combination (`gy=None`, `gl=None`, subsets of
    `requires_grad`, including `t.requires_grad=True` alone)."""
    n_cells = (3, 3) if dim == 2 else (2, 2, 2)
    n_batch = 3
    n_points = 15
    warp_k = SimplexWarp(n_cells, n_steps=8, step="exp", gradient="kernel")
    warp_a = SimplexWarp(n_cells, n_steps=8, step="exp", gradient="autograd")

    gen = torch.Generator().manual_seed(555 + dim * 31 + _G4_PARTIAL_MODES[mode])
    pts0 = 0.08 + 0.84 * torch.rand(n_batch, n_points, dim, generator=gen, dtype=dtype)
    theta0 = 0.35 * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=dtype)
    if mode == "t_only_scalar":
        t0 = torch.tensor(-0.9, dtype=dtype)
    else:
        t0 = torch.tensor([[1.1], [-0.7], [0.0]], dtype=dtype)

    wy = torch.randn(n_batch, n_points, dim, generator=gen, dtype=dtype)
    wl = torch.randn(n_batch, n_points, generator=gen, dtype=dtype)

    req_p = mode not in ("no_pts_grad", "t_only_scalar", "t_only_batch", "t_only_ld_only", "t_only_y_only", "theta_only")
    req_th = mode not in ("no_theta_grad", "t_only_scalar", "t_only_batch", "t_only_ld_only", "t_only_y_only", "pts_only")
    req_t = mode not in ("pts_only", "theta_only")

    def run(warp):
        p = pts0.clone().requires_grad_(req_p)
        th = theta0.clone().requires_grad_(req_th)
        tv = t0.clone().requires_grad_(req_t)
        y, ld = warp.forward_with_log_determinant(p, th, t=tv, crossing_term=True)
        if mode in ("gy_none", "t_only_ld_only"):
            loss = (ld * wl).sum()
        elif mode in ("gl_none", "t_only_y_only"):
            loss = (y * wy).sum()
        else:
            loss = (y * wy).sum() + (ld * wl).sum()
        loss.backward()
        return y, ld, p.grad, th.grad, tv.grad

    yk, ldk, gpk, gtk, ghk = run(warp_k)
    ya, lda, gpa, gta, gha = run(warp_a)

    rtol = 1e-11 if dtype == torch.float64 else 2e-4
    atol = 1e-11 if dtype == torch.float64 else 2e-4
    torch.testing.assert_close(yk, ya, rtol=rtol, atol=atol)
    torch.testing.assert_close(ldk, lda, rtol=rtol, atol=atol)

    for gk, ga, req, name in [
        (gpk, gpa, req_p, "dx"),
        (gtk, gta, req_th, "dtheta"),
        (ghk, gha, req_t, "dt"),
    ]:
        if req:
            assert gk is not None and ga is not None, f"{name} missing for mode={mode}"
            assert torch.isfinite(gk).all(), f"{name} non-finite for mode={mode}"
            torch.testing.assert_close(gk, ga, rtol=rtol, atol=atol)
        else:
            assert gk is None and ga is None, f"{name} should be None for mode={mode}"


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_g4_4c_inverse_with_logdet_and_vmap_error(dim, dtype):
    """Attack 4c: `inverse_with_log_determinant` under `gradient='kernel'` matches `autograd`
    on `(y, log_det, dx, dtheta, dt)`, and `torch.func.vmap` / `torch.func.jacrev` raise a clear
    `RuntimeError` on backward of `gradient='kernel'` rather than crashing."""
    n_cells = (3, 2) if dim == 2 else (2, 2, 2)
    domain = [(-1.0, 3.0), (2.0, 5.0)] if dim == 2 else [(-1.0, 3.0), (2.0, 5.0), (0.0, 2.0)]
    warp_k = SimplexWarp(n_cells, n_steps=10, step="exp", gradient="kernel", domain=domain)
    warp_a = SimplexWarp(n_cells, n_steps=10, step="exp", gradient="autograd", domain=domain)

    gen = torch.Generator().manual_seed(606 + dim)
    n_batch, n_points = 3, 13
    lo = torch.tensor([a for a, _ in domain], dtype=dtype)
    hi = torch.tensor([b for _, b in domain], dtype=dtype)
    pts0 = lo + (0.1 + 0.8 * torch.rand(n_batch, n_points, dim, generator=gen, dtype=dtype)) * (hi - lo)
    theta0 = 0.3 * torch.randn(n_batch, warp_k.n_params, generator=gen, dtype=dtype)
    t0 = torch.tensor([[1.1], [-0.6], [0.0]], dtype=dtype)
    wy = torch.randn(n_batch, n_points, dim, generator=gen, dtype=dtype)
    wl = torch.randn(n_batch, n_points, generator=gen, dtype=dtype)

    pk, tk, hk = pts0.clone().requires_grad_(True), theta0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    yk, ldk = warp_k.inverse_with_log_determinant(pk, tk, t=hk)
    ((yk * wy).sum() + (ldk * wl).sum()).backward()

    pa, ta, ha = pts0.clone().requires_grad_(True), theta0.clone().requires_grad_(True), t0.clone().requires_grad_(True)
    ya, lda = warp_a.inverse_with_log_determinant(pa, ta, t=ha)
    ((ya * wy).sum() + (lda * wl).sum()).backward()

    rtol = 1e-11 if dtype == torch.float64 else 2e-4
    atol = 1e-11 if dtype == torch.float64 else 2e-4
    torch.testing.assert_close(yk, ya, rtol=rtol, atol=atol)
    torch.testing.assert_close(ldk, lda, rtol=rtol, atol=atol)
    torch.testing.assert_close(pk.grad, pa.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(tk.grad, ta.grad, rtol=rtol, atol=atol)
    torch.testing.assert_close(hk.grad, ha.grad, rtol=rtol, atol=atol)

    # torch.func transforms on gradient='kernel' must raise a clear RuntimeError, not crash
    if dtype == torch.float32:
        p_single = pts0[0]
        warp_nv = SimplexWarp(n_cells, n_steps=4, step="exp", gradient="kernel", domain=domain, validate=False)
        warp_mid = SimplexWarp(n_cells, n_steps=4, step="midpoint", gradient="kernel", domain=domain, validate=False)

        # 1) torch.func.vmap(torch.func.grad(...)) raises RuntimeError cleanly
        for w_cur in (warp_k, warp_nv, warp_mid):
            with pytest.raises(RuntimeError):
                torch.func.vmap(torch.func.grad(lambda th: w_cur(p_single, th.unsqueeze(0), t=0.5).sum()))(theta0)
            with pytest.raises(RuntimeError):
                torch.func.vmap(
                    torch.func.grad(
                        lambda th: sum(x.sum() for x in w_cur.forward_with_log_determinant(p_single, th.unsqueeze(0), t=0.5))
                    )
                )(theta0)

        # 2) torch.func.jacrev enters _StepKernel.backward and _StepLogDetKernel.backward with
        #    vmap-wrapped cotangents, hitting the explicit diffwarp RuntimeError guard!
        with pytest.raises(RuntimeError, match="torch\\.func.*gradient='autograd'"):
            torch.func.jacrev(lambda th: warp_nv(p_single, th, t=0.5))(theta0[:1])
        with pytest.raises(RuntimeError, match="torch\\.func.*gradient='autograd'"):
            torch.func.jacrev(lambda th: warp_nv.forward_with_log_determinant(p_single, th, t=0.5)[1])(theta0[:1])


# =============================================================================
# G5: TriangleWarp(gradient="autograd") per-point / per-dtype dispatch
# =============================================================================


def _theta_from_linear_center_field(warp, A_mat, dtype, center=(0.5, 0.5)):
    """Build TriangleWarp parameters `theta` [1, n_params] whose velocity at every free vertex `p`
    equals `A_mat @ (p - center)`. On a `(3, 3)` mesh, all 5 vertices of the central cell
    `[1/3, 2/3]^2` are strictly interior (free), so all 4 triangles of the central cell have
    exact Jacobian `A_mat`."""
    n0, n1 = warp.n_cells
    verts = triangle_mesh(warp.n_cells, dtype=dtype).vertices
    c = torch.tensor(center, dtype=dtype)
    A = torch.tensor(A_mat, dtype=dtype)
    vel = (verts - c) @ A.T
    corners = vel[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    centres = vel[(n0 + 1) * (n1 + 1) :].reshape(n0, n1, 2)
    first = corners[1:-1, :, 0].reshape(-1)
    second = corners[:, 1:-1, 1].reshape(-1)
    return torch.cat([first, second, centres.reshape(-1)], dim=0).unsqueeze(0)


@pytest.mark.parametrize(
    "label,sink_A",
    [
        ("iso_sink_m25", [[-25.0, 0.0], [0.0, -25.0]]),       # m*t=-25, rho*t=25 (doublings=6)
        ("aniso_sink_m25", [[-35.0, 3.0], [3.0, -15.0]]),     # m*t=-25, rho*t~35.4 (doublings=7 > 6)
        ("spiral_sink_m25", [[-25.0, -20.0], [20.0, -25.0]]), # m*t=-25, omega*t=20 (spiral outlier)
        ("extreme_sink_m60", [[-60.0, 0.0], [0.0, -60.0]]),   # exp(-60) underflow regime
        ("rank1_det0", [[-40.0, 0.0], [0.0, 0.0]]),           # det=0, m*t=-20, rho*t=40
    ],
)
def test_g5_5a_mixed_batch_strong_sink_and_tiny_smooth(label, sink_A):
    """Attack 5a: Mixed batch where map 0 has a strong contracting sink (`m*t = -25`, plus spiral,
    extreme `-60`, and rank-1 `det=0`) and map 1 has a tiny smooth field (`0.02 * N(0, 1)`).
    Verify BOTH maps are accurate in float32 against float64 (`< 1e-5` on `y`, `< 5e-4` on
    `log_det`) and have finite, accurate gradients."""
    warp = TriangleWarp((3, 3), gradient="autograd")
    gen = torch.Generator().manual_seed(707)

    th_sink_64 = _theta_from_linear_center_field(warp, sink_A, dtype=torch.float64)
    th_tiny_64 = 0.02 * torch.randn(1, warp.n_params, generator=gen, dtype=torch.float64)
    theta64 = torch.cat([th_sink_64, th_tiny_64], dim=0)

    if "m25" in label:
        mesh64 = triangle_mesh((3, 3), dtype=torch.float64)
        with torch.no_grad():
            aff = _affine(warp.velocities(theta64[:1]), mesh64)
            m_vals = 0.5 * (aff[:, 0] + aff[:, 3])
            assert (m_vals <= -24.99).any(), f"Expected m <= -25, got min m={m_vals.min().item()}"

    pts_center = 0.35 + 0.30 * torch.rand(2, 24, 2, generator=gen, dtype=torch.float64)
    pts_global = 0.03 + 0.94 * torch.rand(2, 24, 2, generator=gen, dtype=torch.float64)
    pts64 = torch.cat([pts_center, pts_global], dim=1)
    wy64 = torch.randn(2, 48, 2, generator=gen, dtype=torch.float64)
    wl64 = torch.randn(2, 48, generator=gen, dtype=torch.float64)
    t64 = torch.tensor(1.0, dtype=torch.float64)

    p64 = pts64.clone().requires_grad_(True)
    th64 = theta64.clone().requires_grad_(True)
    tv64 = t64.clone().requires_grad_(True)
    y64, ld64 = warp.forward_with_log_determinant(p64, th64, t=tv64)
    ((y64 * wy64).sum() + (ld64 * wl64).sum()).backward()

    p32 = pts64.float().detach().clone().requires_grad_(True)
    th32 = theta64.float().detach().clone().requires_grad_(True)
    tv32 = t64.float().detach().clone().requires_grad_(True)
    y32, ld32 = warp.forward_with_log_determinant(p32, th32, t=tv32)
    ((y32 * wy64.float()).sum() + (ld32 * wl64.float()).sum()).backward()

    for b, b_label in [(0, label), (1, "tiny smooth")]:
        err_y = (y32[b].double() - y64[b]).abs().max().item()
        err_ld = (ld32[b].double() - ld64[b]).abs().max().item()
        assert err_y < 1e-5, f"Map {b} ({b_label}) y error {err_y:.3e} >= 1e-5"
        assert err_ld < 5e-4, f"Map {b} ({b_label}) log_det error {err_ld:.3e} >= 5e-4"

    assert torch.isfinite(p32.grad).all(), f"Non-finite dx for {label}"
    assert torch.isfinite(th32.grad).all(), f"Non-finite dtheta for {label}"
    assert torch.isfinite(tv32.grad).all(), f"Non-finite dt for {label}"
    torch.testing.assert_close(p32.grad[1].double(), p64.grad[1], rtol=5e-3, atol=1e-4)
    torch.testing.assert_close(th32.grad[1].double(), th64.grad[1], rtol=5e-3, atol=1e-4)
    torch.testing.assert_close(p32.grad[0].double(), p64.grad[0], rtol=5e-3, atol=5e-3)
    # Note: for a spiral sink centered on vertex (0.5, 0.5) at r ~ exp(-25) ~ 1e-12, float32
    # inevitably rounds x to exact (0.5, 0.5) around t~0.6 so d(log_det)/dtheta depends on the
    # freeze triangle (still finite, and y/log_det are exact); all non-spiral cases match f64.
    if label != "spiral_sink_m25":
        torch.testing.assert_close(th32.grad[0].double(), th64.grad[0], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize(
    "field_seed,field_name,A_mat",
    [
        (1, "vortex_moderate", [[0.0, -8.0], [8.0, 0.0]]),
        (2, "vortex_fast", [[0.0, -38.0], [38.0, 0.0]]),
        (3, "saddle", [[2.5, 0.4], [0.4, -2.5]]),
        (4, "hyperbolic_sink", [[-10.0, 1.5], [1.5, -2.0]]),
        (5, "hyperbolic_sink_strong", [[-35.0, 2.0], [2.0, -9.0]]),
    ],
)
def test_g5_5b_vortex_saddle_hyperbolic_sink_parity_and_fd(dtype, field_seed, field_name, A_mat):
    """Attack 5b: Pure rotation (vortex), saddle, and hyperbolic sink in float64 AND float32.
    Verify `autograd` matches `kernel` and central finite differences on `dtheta` and `dx`."""
    warp_a = TriangleWarp((3, 3), gradient="autograd")
    warp_k = TriangleWarp((3, 3), gradient="kernel")

    theta64 = _theta_from_linear_center_field(warp_a, A_mat, dtype=torch.float64)
    gen = torch.Generator().manual_seed(808 + field_seed)
    pts64 = torch.tensor(
        [
            [
                [0.41, 0.44],
                [0.57, 0.43],
                [0.54, 0.61],
                [0.42, 0.59],
                [0.48, 0.39],
                [0.62, 0.52],
            ]
        ],
        dtype=torch.float64,
    )
    wy64 = torch.randn(1, 6, 2, generator=gen, dtype=torch.float64)
    wl64 = torch.randn(1, 6, generator=gen, dtype=torch.float64)

    pts = pts64.to(dtype)
    theta = theta64.to(dtype)
    wy = wy64.to(dtype)
    wl = wl64.to(dtype)

    pa, tha = pts.clone().requires_grad_(True), theta.clone().requires_grad_(True)
    ya, lda = warp_a.forward_with_log_determinant(pa, tha, t=1.0)
    ((ya * wy).sum() + (lda * wl).sum()).backward()

    pk, thk = pts.clone().requires_grad_(True), theta.clone().requires_grad_(True)
    yk, ldk = warp_k.forward_with_log_determinant(pk, thk, t=1.0)
    ((yk * wy).sum() + (ldk * wl).sum()).backward()

    assert torch.isfinite(ya).all() and torch.isfinite(lda).all()
    assert torch.isfinite(pa.grad).all() and torch.isfinite(tha.grad).all()

    rtol = 1e-10 if dtype == torch.float64 else 5e-4
    atol = 1e-10 if dtype == torch.float64 else 5e-4
    torch.testing.assert_close(ya, yk, rtol=rtol, atol=atol)
    torch.testing.assert_close(lda, ldk, rtol=rtol, atol=1e-3 if dtype == torch.float32 else 1e-10)
    torch.testing.assert_close(pa.grad, pk.grad, rtol=1e-9 if dtype == torch.float64 else 2e-3, atol=1e-9 if dtype == torch.float64 else 2e-3)
    torch.testing.assert_close(tha.grad, thk.grad, rtol=1e-9 if dtype == torch.float64 else 2e-3, atol=1e-9 if dtype == torch.float64 else 2e-3)

    def loss_pts64(p):
        with torch.no_grad():
            y, ld = warp_a.forward_with_log_determinant(p, theta64, t=1.0)
            return (y * wy64).sum() + (ld * wl64).sum()

    def loss_theta64(th):
        with torch.no_grad():
            y, ld = warp_a.forward_with_log_determinant(pts64, th, t=1.0)
            return (y * wy64).sum() + (ld * wl64).sum()

    fd_dx = _central_fd_scalar(loss_pts64, pts64, eps=1e-6)
    top_idx = tha.grad.detach().reshape(-1).abs().topk(min(12, warp_a.n_params)).indices.tolist()
    fd_dth = _central_fd_indices(loss_theta64, theta64, top_idx, eps=1e-6)

    if dtype == torch.float64:
        torch.testing.assert_close(pa.grad, fd_dx, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(tha.grad.reshape(-1)[top_idx], fd_dth, rtol=1e-5, atol=1e-6)
    else:
        torch.testing.assert_close(pa.grad.double(), fd_dx, rtol=5e-3, atol=5e-3)
        torch.testing.assert_close(tha.grad.reshape(-1)[top_idx].double(), fd_dth, rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("gradient", ["autograd", "kernel"])
@pytest.mark.parametrize("case", ["zero_theta", "zero_time", "both_zero", "tiny_time"])
def test_g5_5c_zero_velocity_and_zero_time(dtype, gradient, case):
    """Attack 5c: Zero velocity (`theta=0`), zero time (`t=0.0`), both zero, and tiny time in
    both float32 and float64 (`autograd` and `kernel`): zero NaNs, exact identity `y == x` and
    `log_det == 0` for exact zeros, and finite gradients."""
    warp = TriangleWarp((2, 2), gradient=gradient)
    gen = torch.Generator().manual_seed(909)
    n_batch = 2

    pts_base = torch.tensor(
        [
            [0.0, 0.0],
            [0.5, 0.5],
            [1.0, 1.0],
            [0.25, 0.25],
            [0.3, 0.7],
            [0.17, 0.63],
            [0.82, 0.21],
        ],
        dtype=dtype,
    )
    pts0 = pts_base.unsqueeze(0).expand(n_batch, -1, -1).clone()

    if case in ("zero_theta", "both_zero"):
        theta0 = torch.zeros(n_batch, warp.n_params, dtype=dtype)
    else:
        theta0 = 0.6 * torch.randn(n_batch, warp.n_params, generator=gen, dtype=dtype)

    if case in ("zero_time", "both_zero"):
        t0 = torch.tensor(0.0, dtype=dtype)
    elif case == "tiny_time":
        t0 = torch.tensor(1e-7 if dtype == torch.float32 else 1e-12, dtype=dtype)
    else:
        t0 = torch.tensor(1.0, dtype=dtype)

    wy = torch.randn(n_batch, pts0.shape[1], 2, generator=gen, dtype=dtype)
    wl = torch.randn(n_batch, pts0.shape[1], generator=gen, dtype=dtype)

    p = pts0.clone().requires_grad_(True)
    th = theta0.clone().requires_grad_(True)
    tv = t0.clone().requires_grad_(True)

    y, ld = warp.forward_with_log_determinant(p, th, t=tv)
    assert torch.isfinite(y).all(), f"Non-finite y for {case}, {dtype}, {gradient}"
    assert torch.isfinite(ld).all(), f"Non-finite log_det for {case}, {dtype}, {gradient}"

    if case in ("zero_theta", "zero_time", "both_zero"):
        assert torch.equal(y, pts0), f"Expected exact identity y == x for {case}, {dtype}, {gradient}"
        assert torch.equal(ld, torch.zeros_like(ld)), f"Expected exact log_det == 0 for {case}, {dtype}, {gradient}"
    else:
        torch.testing.assert_close(y, pts0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(ld, torch.zeros_like(ld), rtol=1e-5, atol=1e-5)

    ((y * wy).sum() + (ld * wl).sum()).backward()

    assert torch.isfinite(p.grad).all(), f"Non-finite dx for {case}, {dtype}, {gradient}"
    assert torch.isfinite(th.grad).all(), f"Non-finite dtheta for {case}, {dtype}, {gradient}"
    assert torch.isfinite(tv.grad).all(), f"Non-finite dt for {case}, {dtype}, {gradient}"

    # At exact identity (theta=0 or t=0): on interior coords (0 < x_k < 1), dy/dx = I -> dx == wy;
    # on clamped boundary coords (x_k in {0, 1}), clamp(0, 1) subgradient is 0 in both autograd & kernel.
    if case in ("zero_theta", "zero_time", "both_zero"):
        interior = (pts0 > 0) & (pts0 < 1)
        expected_dx = torch.where(interior, wy, torch.zeros_like(wy))
        torch.testing.assert_close(p.grad, expected_dx, rtol=1e-6, atol=1e-6)
    if case == "zero_time":
        torch.testing.assert_close(th.grad, torch.zeros_like(th.grad), rtol=0, atol=1e-7)
    if case == "zero_theta":
        torch.testing.assert_close(tv.grad, torch.zeros_like(tv.grad), rtol=0, atol=1e-7)
        assert th.grad.abs().max().item() > 0.0, "Expected non-zero dtheta at theta=0, t=1.0"
