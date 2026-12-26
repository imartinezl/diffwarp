"""Edge cases and stress tests of the compiled kernels, the thread pool, TriangleWarp and SimplexWarp."""
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import pytest
import torch

from diffwarp import CPAWarp, SimplexWarp, TriangleWarp, _kernels
from diffwarp import functional as F
from diffwarp import simplex
from diffwarp.triangle import _affine, triangle_flow, triangle_mesh
from forking import child_threads

_REPO_DIR = pathlib.Path(__file__).resolve().parent.parent
_SRC_DIR = str(_REPO_DIR / "src")
_KDIR = _REPO_DIR / "src" / "diffwarp" / "_kernels"
# Where the builds with the sanitizer are kept, apart from the ordinary ones
_UBSAN_CACHE = os.environ.get("DIFFWARP_UBSAN_CACHE") or str(pathlib.Path(tempfile.gettempdir()) / "diffwarp_ubsan")


def _wait_pid(pid: int, timeout: float = 15.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        wpid, status = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            return status
        time.sleep(0.02)
    os.kill(pid, signal.SIGKILL)
    os.waitpid(pid, 0)
    pytest.fail(f"Child pid={pid} hung for > {timeout}s")


def _assert_clean_exit(status: int, label: str):
    assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, (
        f"{label} failed: signaled={os.WIFSIGNALED(status)} "
        f"sig={os.WTERMSIG(status) if os.WIFSIGNALED(status) else None} "
        f"exit={os.WEXITSTATUS(status) if os.WIFEXITED(status) else None}"
    )


def _cpa_fwd(n_points: int = 32768, n_cells: int = 32, n_batch: int = 8):
    w = CPAWarp(n_cells, gradient="kernel")
    x = w.grid(n_points, dtype=torch.float32)
    g = torch.Generator().manual_seed(42)
    th = 0.15 * torch.randn(n_batch, w.n_params, dtype=torch.float32, generator=g)
    with torch.no_grad():
        y, ld = w.forward_with_log_derivative(x, th)
    return float(y.sum()), float(ld.sum())


def _cpa_fwd_bwd(n_points: int = 32768, n_cells: int = 32, n_batch: int = 8):
    w = CPAWarp(n_cells, gradient="kernel")
    x = w.grid(n_points, dtype=torch.float32)
    g = torch.Generator().manual_seed(42)
    th = (0.15 * torch.randn(n_batch, w.n_params, dtype=torch.float32, generator=g)).requires_grad_(True)
    y, ld = w.forward_with_log_derivative(x, th)
    (y.sum() + ld.sum()).backward()
    return float(y.sum().detach()), float(ld.sum().detach()), float(th.grad.abs().sum().detach())


def _simplex_fwd(n_cells, n_steps: int = 8, grid_size=None, n_batch: int = 4):
    w = SimplexWarp(n_cells, n_steps=n_steps, gradient="kernel")
    if grid_size is None:
        grid_size = (64, 64) if len(n_cells) == 2 else (16, 16, 16)
    pts = w.grid(grid_size, dtype=torch.float32)
    g = torch.Generator().manual_seed(123)
    th = 0.05 * torch.randn(n_batch, w.n_params, dtype=torch.float32, generator=g)
    with torch.no_grad():
        y = w(pts, th)
    return float(y.sum())


def _triangle_fwd(n_cells=(4, 4), grid_size=(64, 64), n_batch: int = 4):
    w = TriangleWarp(n_cells, gradient="kernel")
    pts = w.grid(grid_size, dtype=torch.float32)
    g = torch.Generator().manual_seed(321)
    th = 0.05 * torch.randn(n_batch, w.n_params, dtype=torch.float32, generator=g)
    with torch.no_grad():
        y, ld = w.forward_with_log_determinant(pts, th, t=0.5)
    return float(y.sum()), float(ld.sum())


# ================================================================================================
# Fork safety: Grandchild double-fork, fork after Simplex/Triangle (2 .so singletons), parent reuse
# ================================================================================================

@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork not available")
def test_grandchild_double_fork_and_parent_reuse():
    """Parent uses CPAWarp(kernel) -> fork -> child uses CPAWarp(kernel) & forks -> grandchild uses CPAWarp(kernel);
    then parent continues using CPAWarp(kernel) cleanly (including backward) after child exits."""
    ref = _cpa_fwd(32768, 32, 8)

    pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(10)
            child_threads()
            c_res = _cpa_fwd(32768, 32, 8)
            for a, b in zip(c_res, ref):
                if abs(a - b) > 1e-3 * max(1.0, abs(b)):
                    os._exit(11)
            gpid = os.fork()
            if gpid == 0:
                try:
                    signal.alarm(10)
                    child_threads()
                    gc_res = _cpa_fwd(32768, 32, 8)
                    for a, b in zip(gc_res, ref):
                        if abs(a - b) > 1e-3 * max(1.0, abs(b)):
                            os._exit(21)
                    os._exit(0)
                except BaseException:
                    os._exit(22)
            else:
                _, gst = os.waitpid(gpid, 0)
                if not (os.WIFEXITED(gst) and os.WEXITSTATUS(gst) == 0):
                    os._exit(23)
                # Child ALSO uses kernel after grandchild finishes!
                c_after = _cpa_fwd(16384, 32, 4)
                if not all(x == x for x in c_after):
                    os._exit(24)
                os._exit(0)
        except BaseException:
            os._exit(12)
    else:
        status = _wait_pid(pid, timeout=15.0)
        _assert_clean_exit(status, "grandchild double-fork")

        # Parent continues using kernel AFTER child finishes (verifies atfork_parent unlocked cleanly!)
        after = _cpa_fwd(32768, 32, 8)
        for a, b in zip(after, ref):
            assert abs(a - b) <= 1e-4 * max(1.0, abs(b)), f"Parent post-fork mismatch: {after} vs {ref}"
        # And parent can still run backward cleanly!
        bwd_res = _cpa_fwd_bwd(16384, 32, 4)
        assert all(x == x for x in bwd_res)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork not available")
def test_fork_after_simplex_and_triangle_both_so_modules():
    """Both main .so (steps.cpp/kernels.cpp) AND triangle .so (triangle.cpp) have separate ThreadPool
    singletons. Warm BOTH with > FEWEST points to spawn worker threads in both .so's, then fork(),
    use BOTH in child, then continue using BOTH in parent."""
    ref_s2 = _simplex_fwd((4, 4), n_steps=8, grid_size=(64, 64), n_batch=4)
    ref_s3 = _simplex_fwd((2, 2, 2), n_steps=6, grid_size=(16, 16, 16), n_batch=2)
    ref_tri = _triangle_fwd((4, 4), grid_size=(64, 64), n_batch=4)

    pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(10)
            c_s2 = _simplex_fwd((4, 4), n_steps=8, grid_size=(64, 64), n_batch=4)
            c_s3 = _simplex_fwd((2, 2, 2), n_steps=6, grid_size=(16, 16, 16), n_batch=2)
            c_tri = _triangle_fwd((4, 4), grid_size=(64, 64), n_batch=4)
            if abs(c_s2 - ref_s2) > 1e-3 * max(1.0, abs(ref_s2)):
                os._exit(31)
            if abs(c_s3 - ref_s3) > 1e-3 * max(1.0, abs(ref_s3)):
                os._exit(32)
            for a, b in zip(c_tri, ref_tri):
                if abs(a - b) > 1e-3 * max(1.0, abs(b)):
                    os._exit(33)
            os._exit(0)
        except BaseException:
            os._exit(39)
    else:
        status = _wait_pid(pid, timeout=15.0)
        _assert_clean_exit(status, "fork after SimplexWarp + TriangleWarp")

        # Parent continues using BOTH .so modules cleanly after child exits
        p_s2 = _simplex_fwd((4, 4), n_steps=8, grid_size=(64, 64), n_batch=4)
        p_s3 = _simplex_fwd((2, 2, 2), n_steps=6, grid_size=(16, 16, 16), n_batch=2)
        p_tri = _triangle_fwd((4, 4), grid_size=(64, 64), n_batch=4)
        assert abs(p_s2 - ref_s2) <= 1e-4 * max(1.0, abs(ref_s2))
        assert abs(p_s3 - ref_s3) <= 1e-4 * max(1.0, abs(ref_s3))
        for a, b in zip(p_tri, ref_tri):
            assert abs(a - b) <= 1e-4 * max(1.0, abs(b))


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork not available")
def test_fork_while_background_thread_hammers_kernel():
    """Fork while another Python thread is actively calling CPAWarp(kernel) in a tight loop:
    stresses atfork_prepare() locking dispatch_mu_ and atfork_parent() unlocking cleanly."""
    import threading

    ref = _cpa_fwd(16384, 32, 4)
    stop = threading.Event()
    errors = []

    def hammer():
        try:
            while not stop.is_set():
                _cpa_fwd(16384, 32, 4)
        except BaseException as exc:
            errors.append(exc)

    th = threading.Thread(target=hammer, daemon=True)
    th.start()
    time.sleep(0.05)  # let background thread actively dispatch work to ThreadPool
    try:
        for _ in range(3):
            pid = os.fork()
            if pid == 0:
                try:
                    signal.alarm(10)
                    child_threads()
                    c_res = _cpa_fwd(16384, 32, 4)
                    for a, b in zip(c_res, ref):
                        if abs(a - b) > 1e-3 * max(1.0, abs(b)):
                            os._exit(41)
                    os._exit(0)
                except BaseException:
                    os._exit(42)
            else:
                status = _wait_pid(pid, timeout=15.0)
                _assert_clean_exit(status, "concurrent-hammer fork")
    finally:
        stop.set()
        th.join(timeout=10.0)
    assert not th.is_alive(), "Background hammer thread deadlocked after fork"
    assert not errors, f"Background hammer thread errored: {errors}"


# ================================================================================================
# TriangleWarp, autograd: Zero/single point, boundary around max_reach_all==8.0 and min_m*t==-4.0, MPS
# ================================================================================================

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n_points", [0, 1])
@pytest.mark.parametrize("strong", [False, True], ids=["small_field", "strong_sink"])
def test_triangle_zero_and_single_point_with_grad(dtype, n_points, strong):
    """TriangleWarp(autograd) with n_points=0 and n_points=1, requires_grad=True on pts, theta, t."""
    w_a = TriangleWarp((2, 2), gradient="autograd")
    w_k = TriangleWarp((2, 2), gradient="kernel")
    scale = 2.0 if strong else 0.1
    t_val = 5.0 if strong else 0.5

    torch.manual_seed(7)
    theta0 = scale * torch.randn(2, w_a.n_params, dtype=dtype)
    if n_points == 0:
        pts0 = torch.empty(2, 0, 2, dtype=dtype)
    else:
        pts0 = torch.tensor([[[0.33, 0.61]], [[0.72, 0.28]]], dtype=dtype)

    pa = pts0.clone().requires_grad_(True)
    tha = theta0.clone().requires_grad_(True)
    ta = torch.tensor(t_val, dtype=dtype, requires_grad=True)
    ya, lda = w_a.forward_with_log_determinant(pa, tha, t=ta)
    assert ya.shape == (2, n_points, 2)
    assert lda.shape == (2, n_points)
    assert torch.isfinite(ya).all() and torch.isfinite(lda).all()
    (ya.sum() + lda.sum()).backward()

    if n_points == 0:
        # Check grads don't crash and are zero or None (if unused)
        if pa.grad is not None:
            assert pa.grad.shape == pa.shape
        if tha.grad is not None:
            assert torch.all(tha.grad == 0)
    else:
        pk = pts0.clone().requires_grad_(True)
        thk = theta0.clone().requires_grad_(True)
        tk = torch.tensor(t_val, dtype=dtype, requires_grad=True)
        yk, ldk = w_k.forward_with_log_determinant(pk, thk, t=tk)
        (yk.sum() + ldk.sum()).backward()

        tol = 1e-10 if dtype == torch.float64 else 1e-3
        torch.testing.assert_close(ya, yk, atol=tol, rtol=tol)
        torch.testing.assert_close(lda, ldk, atol=tol, rtol=tol)
        torch.testing.assert_close(pa.grad, pk.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(tha.grad, thk.grad, atol=tol, rtol=tol)
        torch.testing.assert_close(ta.grad, tk.grad, atol=tol, rtol=tol)


def _field_stats(warp, theta, t_val):
    mesh = triangle_mesh(warp.n_cells, theta.dtype, theta.device)
    vel = warp.velocities(theta)
    table = _affine(vel, mesh)
    a00, a01, a10, a11 = table[:, 0], table[:, 1], table[:, 2], table[:, 3]
    tm = 0.5 * (a00 + a11)
    td = 0.5 * (a00 - a11)
    tdelta = td * td + a01 * a10
    max_reach = float((tm.abs() + tdelta.abs().sqrt()).amax()) * abs(t_val)
    min_m_t = float(tm.amin()) * abs(t_val)
    return max_reach, min_m_t


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_boundary_max_reach_8_and_min_m_t_minus_4(dtype):
    """Verify autograd and kernel agree seamlessly just below, at, and just above
    max_reach_all == 8.0 and min_m * t == -4.0 (the fast_taylor / may_contract thresholds)."""
    w_a = TriangleWarp((2, 2), gradient="autograd")
    w_k = TriangleWarp((2, 2), gradient="kernel")
    # Use off-vertex interior grid so we don't land on codimension-2 mesh vertices (0.25, 0.5, 0.75)
    # where the piecewise-affine flow itself has a non-differentiable kink.
    xs = torch.linspace(0.03, 0.97, 9, dtype=dtype)
    pts = torch.stack(torch.meshgrid(xs, xs, indexing="ij"), -1).reshape(-1, 2)

    # 1) Boundary around max_reach_all == 8.0 (purely positive/neutral m so may_contract stays False!)
    # Use a shear/swirl field centered at (0.5, 0.5) where min_m >= -1 so only max_reach_all crosses 8.0
    torch.manual_seed(11)
    base_th = torch.randn(1, w_a.n_params, dtype=dtype)
    r0, m0 = _field_stats(w_a, base_th, 1.0)
    # Rescale so base_th has max_reach == 1.0 at t=1; check min_m is not <= -4 when scaled to 8
    # Construct a divergence-free-ish rotation around (0.5, 0.5) where m ~ 0 and |omega| > 0!
    verts = w_a.vertices(dtype=dtype)
    dx, dy = verts[:, 0] - 0.5, verts[:, 1] - 0.5
    vel = torch.stack([-dy, dx], dim=-1)
    # Enforce zero normal velocity on boundary
    vel[(verts[:, 0] == 0) | (verts[:, 0] == 1), 0] = 0.0
    vel[(verts[:, 1] == 0) | (verts[:, 1] == 1), 1] = 0.0
    n0, n1 = 2, 2
    corners = vel[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    centres = vel[(n0 + 1) * (n1 + 1) :].reshape(-1)
    rot_th = torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), centres])[None]
    r_rot, m_rot = _field_stats(w_a, rot_th, 1.0)
    assert r_rot > 0

    for target_reach in (7.95, 8.0, 8.05):
        th0 = rot_th * (target_reach / r_rot)
        r_chk, m_chk = _field_stats(w_a, th0, 1.0)
        assert abs(r_chk - target_reach) < 1e-4
        assert m_chk > -4.0, f"Expected may_contract=False, got min_m*t={m_chk}"

        pa = pts.clone().requires_grad_(True)
        tha = th0.clone().requires_grad_(True)
        pk = pts.clone().requires_grad_(True)
        thk = th0.clone().requires_grad_(True)
        ya, lda = w_a.forward_with_log_determinant(pa, tha, t=1.0)
        yk, ldk = w_k.forward_with_log_determinant(pk, thk, t=1.0)
        (ya.sum() + lda.sum()).backward()
        (yk.sum() + ldk.sum()).backward()

        tol_y = 1e-10 if dtype == torch.float64 else 2e-4
        tol_g = 1e-9 if dtype == torch.float64 else 5e-3
        torch.testing.assert_close(ya, yk, atol=tol_y, rtol=tol_y)
        torch.testing.assert_close(lda, ldk, atol=tol_y, rtol=tol_y)
        torch.testing.assert_close(pa.grad, pk.grad, atol=tol_g, rtol=tol_g)
        torch.testing.assert_close(tha.grad, thk.grad, atol=tol_g, rtol=tol_g)

    # 2) Boundary around min_m * t == -4.0 (contracting sink toward (0.5, 0.5))
    vel_sink = -(verts - 0.5)
    vel_sink[(verts[:, 0] == 0) | (verts[:, 0] == 1), 0] = 0.0
    vel_sink[(verts[:, 1] == 0) | (verts[:, 1] == 1), 1] = 0.0
    c_s = vel_sink[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    m_s = vel_sink[(n0 + 1) * (n1 + 1) :].reshape(-1)
    sink_th = torch.cat([c_s[1:-1, :, 0].reshape(-1), c_s[:, 1:-1, 1].reshape(-1), m_s])[None]
    _, min_m_sink = _field_stats(w_a, sink_th, 1.0)
    assert min_m_sink < 0

    for target_mt in (-3.95, -4.0, -4.05):
        t_val = target_mt / min_m_sink  # > 0
        _, m_chk = _field_stats(w_a, sink_th, t_val)
        assert abs(m_chk - target_mt) < 1e-4

        pa = pts.clone().requires_grad_(True)
        tha = sink_th.clone().requires_grad_(True)
        ta = torch.tensor(t_val, dtype=dtype, requires_grad=True)
        pk = pts.clone().requires_grad_(True)
        thk = sink_th.clone().requires_grad_(True)
        tk = torch.tensor(t_val, dtype=dtype, requires_grad=True)

        ya, lda = w_a.forward_with_log_determinant(pa, tha, t=ta)
        yk, ldk = w_k.forward_with_log_determinant(pk, thk, t=tk)
        (ya.sum() + lda.sum()).backward()
        (yk.sum() + ldk.sum()).backward()

        tol_y = 1e-10 if dtype == torch.float64 else 5e-4
        tol_g = 1e-8 if dtype == torch.float64 else 2e-2
        torch.testing.assert_close(ya, yk, atol=tol_y, rtol=tol_y)
        torch.testing.assert_close(lda, ldk, atol=tol_y, rtol=tol_y)
        torch.testing.assert_close(pa.grad, pk.grad, atol=tol_g, rtol=tol_g)
        torch.testing.assert_close(tha.grad, thk.grad, atol=tol_g, rtol=tol_g)
        torch.testing.assert_close(ta.grad, tk.grad, atol=tol_g, rtol=tol_g)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device not available")
def test_triangle_mps_small_and_strong_sink():
    """TriangleWarp on MPS (float32) works with BOTH small fields (fast_taylor=True)
    and strong sinks (fast_taylor=False), forward + backward, matching CPU float32."""
    w = TriangleWarp((2, 2), gradient="autograd")
    pts_cpu = w.grid((12, 12), dtype=torch.float32)
    pts_mps = pts_cpu.to("mps")

    # Case A: small field (fast_taylor=True)
    torch.manual_seed(0)
    th_small_cpu = (0.15 * torch.randn(2, w.n_params, dtype=torch.float32)).requires_grad_(True)
    th_small_mps = th_small_cpu.detach().to("mps").requires_grad_(True)
    p_small_cpu = pts_cpu.clone().requires_grad_(True)
    p_small_mps = pts_mps.clone().requires_grad_(True)

    yc, ldc = w.forward_with_log_determinant(p_small_cpu, th_small_cpu, t=0.8)
    ym, ldm = w.forward_with_log_determinant(p_small_mps, th_small_mps, t=0.8)
    (yc.sum() + ldc.sum()).backward()
    (ym.sum() + ldm.sum()).backward()

    assert torch.isfinite(ym).all() and torch.isfinite(ldm).all()
    torch.testing.assert_close(ym.cpu(), yc, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ldm.cpu(), ldc, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(th_small_mps.grad.cpu(), th_small_cpu.grad, atol=1e-3, rtol=1e-3)

    # Case B: strong contracting sink (fast_taylor=False, may_contract=True)
    # At t=4.0 (m*t = -8.0): both forward AND backward match CPU float32 tightly!
    verts = w.vertices(dtype=torch.float32)
    vel = -(verts - 0.5) * 2.0
    vel[(verts[:, 0] == 0) | (verts[:, 0] == 1), 0] = 0.0
    vel[(verts[:, 1] == 0) | (verts[:, 1] == 1), 1] = 0.0
    n0, n1 = 2, 2
    corners = vel[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    centres = vel[(n0 + 1) * (n1 + 1) :].reshape(-1)
    th_sink = torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), centres])[None]

    th_s_cpu = th_sink.clone().requires_grad_(True)
    th_s_mps = th_sink.to("mps").requires_grad_(True)
    p_s_cpu = pts_cpu.clone().requires_grad_(True)
    p_s_mps = pts_mps.clone().requires_grad_(True)

    ysc, ldsc = w.forward_with_log_determinant(p_s_cpu, th_s_cpu, t=4.0)
    ysm, ldsm = w.forward_with_log_determinant(p_s_mps, th_s_mps, t=4.0)
    (ysc.sum() + ldsc.sum()).backward()
    (ysm.sum() + ldsm.sum()).backward()

    assert torch.isfinite(ysm).all() and torch.isfinite(ldsm).all()
    assert torch.isfinite(th_s_mps.grad).all() and torch.isfinite(p_s_mps.grad).all()
    torch.testing.assert_close(ysm.cpu(), ysc, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ldsm.cpu(), ldsc, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(th_s_mps.grad.cpu(), th_s_cpu.grad, atol=5e-3, rtol=5e-3)

    # Case C: extreme contracting sink at t=10.0 (m*t = -20.0): forward matches CPU float32
    # to machine precision and backward stays completely finite (note: at m*t=-20, 1/slope ~ e^20
    # exceeds float32 mantissa in BOTH CPU and MPS backward).
    th_x_cpu = th_sink.clone().requires_grad_(True)
    th_x_mps = th_sink.to("mps").requires_grad_(True)
    p_x_cpu = pts_cpu.clone().requires_grad_(True)
    p_x_mps = pts_mps.clone().requires_grad_(True)
    yxc, ldxc = w.forward_with_log_determinant(p_x_cpu, th_x_cpu, t=10.0)
    yxm, ldxm = w.forward_with_log_determinant(p_x_mps, th_x_mps, t=10.0)
    (yxm.sum() + ldxm.sum()).backward()
    assert torch.isfinite(yxm).all() and torch.isfinite(ldxm).all()
    assert torch.isfinite(th_x_mps.grad).all() and torch.isfinite(p_x_mps.grad).all()
    torch.testing.assert_close(yxm.cpu(), yxc, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(ldxm.cpu(), ldxc, atol=5e-4, rtol=5e-4)


# ================================================================================================
# Compiled modules: DIFFWARP_NO_NEON=1 with TriangleWarp + SimplexWarp, and reverse failure isolation
# ================================================================================================

def test_diffwarp_no_neon_with_triangle_and_simplex_in_same_process():
    """DIFFWARP_NO_NEON=1 in a process that runs CPAWarp, SimplexWarp (2D & 3D), and TriangleWarp
    all with gradient='kernel': module().use_neon is False AND triangle_module() still works."""
    env = os.environ.copy()
    env["DIFFWARP_NO_NEON"] = "1"
    snippet = f"""
import sys, torch
sys.path.insert(0, {_SRC_DIR!r})
from diffwarp import CPAWarp, SimplexWarp, TriangleWarp, _kernels

m_main = _kernels.module(torch.device("cpu"))
m_tri = _kernels.triangle_module(torch.device("cpu"))
assert m_main.use_neon is False, f"expected use_neon=False, got {{m_main.use_neon}}"
assert m_main is not m_tri

# 1) SimplexWarp 2D & 3D
for n_cells, gsize in [((3, 3), (8, 8)), ((2, 2, 2), (4, 4, 4))]:
    torch.manual_seed(5)
    wk = SimplexWarp(n_cells, n_steps=6, gradient="kernel")
    wa = SimplexWarp(n_cells, n_steps=6, gradient="autograd")
    pts = wk.grid(gsize, dtype=torch.float32)
    thk = (0.1 * torch.randn(2, wk.n_params, dtype=torch.float32)).requires_grad_(True)
    tha = thk.detach().clone().requires_grad_(True)
    yk = wk(pts, thk); yk.sum().backward()
    ya = wa(pts, tha); ya.sum().backward()
    torch.testing.assert_close(yk, ya, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(thk.grad, tha.grad, atol=1e-4, rtol=1e-4)

# 2) TriangleWarp
torch.manual_seed(6)
tk = TriangleWarp((3, 3), gradient="kernel")
ta = TriangleWarp((3, 3), gradient="autograd")
pts = tk.grid((8, 8), dtype=torch.float32)
thk = (0.1 * torch.randn(2, tk.n_params, dtype=torch.float32)).requires_grad_(True)
tha = thk.detach().clone().requires_grad_(True)
yk, lk = tk.forward_with_log_determinant(pts, thk)
ya, la = ta.forward_with_log_determinant(pts, tha)
(yk.sum() + lk.sum()).backward()
(ya.sum() + la.sum()).backward()
torch.testing.assert_close(yk, ya, atol=1e-5, rtol=1e-5)
torch.testing.assert_close(lk, la, atol=1e-5, rtol=1e-5)
torch.testing.assert_close(thk.grad, tha.grad, atol=1e-3, rtol=1e-3)
print("ADV_H3_ALL_OK")
"""
    res = subprocess.run([sys.executable, "-c", snippet], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, f"DIFFWARP_NO_NEON=1 with Simplex+Triangle failed:\n{res.stdout}\n{res.stderr}"
    assert "ADV_H3_ALL_OK" in res.stdout


def test_reverse_isolation_main_failure_does_not_corrupt_triangle(monkeypatch):
    """Simulated failure in main module() must NOT corrupt triangle_module() or TriangleWarp(kernel)."""
    # Warm up triangle module first (or let it load cleanly)
    w_tri = TriangleWarp((3, 3), gradient="kernel")
    w_ref = TriangleWarp((3, 3), gradient="autograd")
    pts = w_tri.grid((6, 6), dtype=torch.float32)
    torch.manual_seed(9)
    th = (0.1 * torch.randn(2, w_tri.n_params, dtype=torch.float32)).requires_grad_(True)

    # Corrupt main _modules entry with simulated compile failure
    # module(cpu) serves the CPU from the CUDA module when that one is loaded, so fail both entries
    for with_cuda in (False, True):
        monkeypatch.setitem(_kernels._modules, (with_cuda, _kernels._no_neon()), RuntimeError("simulated main kernels.cpp failure"))
    with pytest.raises(RuntimeError, match="could not be compiled"):
        _kernels.module(torch.device("cpu"))

    # TriangleWarp(gradient='kernel') must remain completely functional!
    yk, lk = w_tri.forward_with_log_determinant(pts, th)
    (yk.sum() + lk.sum()).backward()

    th_ref = th.detach().clone().requires_grad_(True)
    ya, la = w_ref.forward_with_log_determinant(pts, th_ref)
    (ya.sum() + la.sum()).backward()
    torch.testing.assert_close(yk, ya, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(lk, la, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(th.grad, th_ref.grad, atol=1e-3, rtol=1e-3)


# ================================================================================================
# Sanitizer: NaN/±inf in V, t, non-uniform vertices, gy/gl, Simplex 2D/3D, Triangle
# ================================================================================================

def _ubsan_prefix(ext_name: str, sources_list: list[str], extra_cflags: list[str]) -> str:
    src_paths = [str(_KDIR / s) for s in sources_list]
    cflags = ["-O1", "-g", "-ffp-contract=off", "-fsanitize=undefined", "-fno-sanitize-recover=all"] + extra_cflags
    ldflags = ["-fsanitize=undefined"]
    return f"""
import sys, torch
sys.path.insert(0, {_SRC_DIR!r})
from torch.utils.cpp_extension import load
from diffwarp import _kernels
_kernels._find_ninja()
mod = load(
    name={ext_name!r},
    sources={src_paths!r},
    extra_cflags={cflags!r},
    extra_ldflags={ldflags!r},
    with_cuda=False,
)
"""


@pytest.mark.parametrize("no_neon", [False, True], ids=["neon", "scalar"])
def test_ubsan_cpa_nan_inf_in_V_t_nonuniform_vertices_gy_gl(no_neon):
    """Under UBSan (-fsanitize=undefined -fno-sanitize-recover=all), inject NaN and ±inf into:
    V, t, non-uniform vertices, AND backward gradients gy/gl, in float32 & float64, NEON & scalar!"""
    suffix = "scalar" if no_neon else "neon"
    extra = ["-DDIFFWARP_NO_NEON"] if no_neon else []
    code = _ubsan_prefix(f"diffwarp_ubsan_adv1d_{suffix}", ["kernels.cpp", "steps.cpp"], extra) + f"""
from diffwarp import CPAWarp, _kernels
from diffwarp import functional as F
_kernels._modules[(False, {no_neon!r})] = mod

nan, pinf, ninf = float("nan"), float("inf"), float("-inf")

for dt in (torch.float32, torch.float64):
    # 1) NaN / ±inf in V (uniform grid, both sorted and unsorted x)
    for nc in (4, 12):
        V_bad = torch.randn(3, nc + 1, dtype=dt)
        V_bad[0, 0] = nan
        V_bad[0, nc // 2] = pinf
        V_bad[1, 1] = ninf
        V_bad[2, :] = nan
        V_bad.requires_grad_(True)
        x_sorted = torch.linspace(0.0, 1.0, 64, dtype=dt)
        x_unsorted = torch.tensor([[0.9, 0.1, 0.5, 0.2, 0.8, 0.0, 1.0, 0.3]], dtype=dt)
        for x in (x_sorted, x_unsorted):
            y, ld = F.cpa_flow(x, V_bad, 1.0, log_derivative=True, gradient="kernel")
            gy = torch.ones_like(y)
            gl = torch.ones_like(ld)
            torch.autograd.grad((y, ld), (V_bad,), (gy, gl))

    # 2) NaN / ±inf in t (both scalar and per-batch tensor)
    V_ok = torch.randn(3, 9, dtype=dt, requires_grad=True)
    x_ok = torch.linspace(0.0, 1.0, 64, dtype=dt).requires_grad_(True)
    for t_bad in (nan, pinf, ninf, torch.tensor([[nan], [pinf], [ninf]], dtype=dt, requires_grad=True),
                  torch.tensor([[0.5], [nan], [-1e30]], dtype=dt, requires_grad=True)):
        y, ld = F.cpa_flow(x_ok, V_ok, t_bad, log_derivative=True, gradient="kernel")
        gy = torch.ones_like(y)
        gl = torch.ones_like(ld)
        targets = (x_ok, V_ok, t_bad) if torch.is_tensor(t_bad) else (x_ok, V_ok)
        torch.autograd.grad((y, ld), targets, (gy, gl))

    # 3) Non-uniform vertices (both valid non-uniform with NaN/Inf in x/V, AND NaN/Inf inside vertices!)
    verts_nonunif = torch.tensor([0.0, 0.05, 0.15, 0.4, 0.45, 0.7, 0.95, 1.0], dtype=dt)
    w_nu = CPAWarp(vertices=verts_nonunif.tolist(), gradient="kernel", validate=False)
    x_nu = torch.tensor([[0.2, nan, pinf, ninf, 0.6, 0.01, 0.99, 0.35]], dtype=dt, requires_grad=True)
    th_nu = torch.randn(2, w_nu.n_params, dtype=dt)
    th_nu[0, 0] = nan
    th_nu[1, -1] = pinf
    th_nu.requires_grad_(True)
    y_nu, ld_nu = w_nu.forward_with_log_derivative(x_nu, th_nu)
    torch.autograd.grad((y_nu, ld_nu), (x_nu, th_nu), (torch.ones_like(y_nu), torch.ones_like(ld_nu)))

    # NaN / ±inf directly in vertices tensor
    verts_bad = torch.tensor([0.0, 0.2, nan, 0.6, pinf, 1.0], dtype=dt)
    V_vb = torch.randn(2, 6, dtype=dt, requires_grad=True)
    x_vb = torch.linspace(0.0, 1.0, 32, dtype=dt).requires_grad_(True)
    y_vb, ld_vb = F.cpa_flow(x_vb, V_vb, 0.5, vertices=verts_bad, log_derivative=True, gradient="kernel")
    torch.autograd.grad((y_vb, ld_vb), (x_vb, V_vb), (torch.ones_like(y_vb), torch.ones_like(ld_vb)))

    # 4) NaN / ±inf in gy and gl (backward incoming gradients)
    w_g = CPAWarp(16, gradient="kernel", validate=False)
    x_g = w_g.grid(128, dtype=dt).requires_grad_(True)
    th_g = (0.3 * torch.randn(3, w_g.n_params, dtype=dt)).requires_grad_(True)
    y_g, ld_g = w_g.forward_with_log_derivative(x_g, th_g)
    gy_bad = torch.ones_like(y_g)
    gl_bad = torch.ones_like(ld_g)
    gy_bad[0, 0] = nan; gy_bad[1, 3] = pinf; gy_bad[2, 7] = ninf
    gl_bad[0, 1] = pinf; gl_bad[1, 4] = nan; gl_bad[2, 8] = ninf
    torch.autograd.grad((y_g, ld_g), (x_g, th_g), (gy_bad, gl_bad))

print("UBSAN_ADV_1D_OK")
"""
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = _UBSAN_CACHE
    env["DIFFWARP_NO_NEON"] = "1" if no_neon else "0"
    res = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, f"UBSan ADV 1D ({suffix}) failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "UBSAN_ADV_1D_OK" in res.stdout


def test_ubsan_simplex_2d_3d_and_triangle_nan_inf_all_inputs():
    """Under UBSan, test SimplexWarp(kernel, validate=False) 2D & 3D with NaN/±inf in points, theta, gy;
    and TriangleWarp(kernel, validate=False) with NaN/±inf in points, theta, t, gy, gl."""
    code_simplex = _ubsan_prefix("diffwarp_ubsan_adv1d_neon", ["kernels.cpp", "steps.cpp"], []) + """
from diffwarp import SimplexWarp, _kernels
_kernels._modules[(False, False)] = mod
nan, pinf, ninf = float("nan"), float("inf"), float("-inf")

for dt in (torch.float32, torch.float64):
    # 2D SimplexWarp
    w2 = SimplexWarp((4, 4), n_steps=8, gradient="kernel", validate=False)
    pts2 = torch.tensor([[[0.3, 0.4], [nan, 0.5], [0.5, pinf], [ninf, nan], [1e30, -1e30]]], dtype=dt, requires_grad=True)
    th2 = torch.randn(2, w2.n_params, dtype=dt)
    th2[0, 0] = nan; th2[1, 1] = pinf; th2[1, 2] = ninf
    th2.requires_grad_(True)
    y2 = w2(pts2, th2)
    gy2 = torch.ones_like(y2); gy2[0, 0, 0] = nan; gy2[1, 1, 1] = pinf
    torch.autograd.grad(y2, (pts2, th2), gy2)

    # 3D SimplexWarp
    w3 = SimplexWarp((2, 2, 2), n_steps=6, gradient="kernel", validate=False)
    pts3 = torch.tensor([[[0.2, 0.3, 0.4], [nan, 0.5, 0.1], [pinf, ninf, nan], [1e30, -1e30, 0.5]]], dtype=dt, requires_grad=True)
    th3 = torch.randn(2, w3.n_params, dtype=dt)
    th3[0, 0] = nan; th3[1, -1] = ninf
    th3.requires_grad_(True)
    y3 = w3(pts3, th3)
    gy3 = torch.ones_like(y3); gy3[0, 0, 2] = ninf; gy3[1, 2, 0] = nan
    torch.autograd.grad(y3, (pts3, th3), gy3)

print("UBSAN_ADV_SIMPLEX_OK")
"""
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = _UBSAN_CACHE
    env["DIFFWARP_NO_NEON"] = "0"
    res_s = subprocess.run([sys.executable, "-c", code_simplex], env=env, capture_output=True, text=True, timeout=180)
    assert res_s.returncode == 0, f"UBSan ADV Simplex failed (rc={res_s.returncode}):\nSTDOUT:\n{res_s.stdout}\nSTDERR:\n{res_s.stderr}"
    assert "UBSAN_ADV_SIMPLEX_OK" in res_s.stdout

    # Also TriangleWarp with NaN/Inf in theta, t, gy, gl (backward!) with explicit max_crossings
    # so execution enters the C++ triangle.cpp / triangle.h UBSan kernel.
    code_tri = _ubsan_prefix("diffwarp_ubsan_advtri", ["triangle.cpp"], []) + """
from diffwarp import TriangleWarp, _kernels
_kernels._triangle_modules[False] = mod
nan, pinf, ninf = float("nan"), float("inf"), float("-inf")

for dt in (torch.float32, torch.float64):
    wt = TriangleWarp((3, 3), max_crossings=16, gradient="kernel", validate=False)
    pts = torch.tensor([[[0.3, 0.4], [nan, 0.5], [0.5, pinf], [ninf, nan]]], dtype=dt, requires_grad=True)
    th = (0.05 * torch.randn(2, wt.n_params, dtype=dt))
    th[0, 0] = nan; th[1, 1] = pinf
    th.requires_grad_(True)
    t_bad = torch.tensor([[0.5], [nan]], dtype=dt, requires_grad=True)
    y, ld = wt.forward_with_log_determinant(pts, th, t=t_bad)
    gy = torch.ones_like(y); gy[0, 0, 0] = nan; gy[1, 1, 1] = pinf
    gl = torch.ones_like(ld); gl[0, 0] = ninf; gl[1, 0] = nan
    torch.autograd.grad((y, ld), (pts, th, t_bad), (gy, gl))

print("UBSAN_ADV_TRI_OK")
"""
    res_t = subprocess.run([sys.executable, "-c", code_tri], env=env, capture_output=True, text=True, timeout=180)
    assert res_t.returncode == 0, f"UBSan ADV Triangle failed (rc={res_t.returncode}):\nSTDOUT:\n{res_t.stdout}\nSTDERR:\n{res_t.stderr}"
    assert "UBSAN_ADV_TRI_OK" in res_t.stdout


@pytest.mark.parametrize("gradient", ["autograd", "kernel"])
@pytest.mark.parametrize("bad_val", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_triangle_validate_false_default_max_crossings_nan_inf_in_theta_or_t(gradient, bad_val):
    """TriangleWarp(..., validate=False) with default max_crossings=None
    and NaN/Inf in theta or t must NOT crash on int(32 * fastest * longest * max(n_cells))!"""
    wt = TriangleWarp((3, 3), gradient=gradient, validate=False)
    pts = torch.tensor([[[0.3, 0.4], [0.6, 0.7]]], dtype=torch.float32)
    th = torch.zeros(1, wt.n_params, dtype=torch.float32)
    th[0, 0] = bad_val
    y, ld = wt.forward_with_log_determinant(pts, th, t=0.5)
    assert y.shape == (1, 2, 2) and ld.shape == (1, 2)

    th_ok = torch.zeros(1, wt.n_params, dtype=torch.float32)
    y2, ld2 = wt.forward_with_log_determinant(pts, th_ok, t=bad_val)
    assert y2.shape == (1, 2, 2) and ld2.shape == (1, 2)


# ================================================================================================
# Thread pool: Dynamic thread-count oscillation (6 -> 1 -> 4 -> 2 -> 6 -> 8), small & large sizes
# ================================================================================================

def test_dynamic_thread_count_oscillation():
    """Oscillate torch.set_num_threads(6 -> 1 -> 4 -> 2 -> 6 -> 8) across small and large sizes
    on CPAWarp, SimplexWarp, and TriangleWarp kernels: zero deadlock and exact results."""
    orig_threads = torch.get_num_threads()
    try:
        w = CPAWarp(32, gradient="kernel")
        sizes = [64, 4096, 65536, 128, 32768]
        torch.manual_seed(99)
        theta0 = 0.2 * torch.randn(8, w.n_params, dtype=torch.float32)

        # Compute single-threaded exact references
        torch.set_num_threads(1)
        refs = {}
        for n in sizes:
            x = w.grid(n, dtype=torch.float32)
            th = theta0.clone().requires_grad_(True)
            y, ld = w.forward_with_log_derivative(x, th)
            (y.sum() + ld.sum()).backward()
            refs[n] = (y.detach().clone(), ld.detach().clone(), th.grad.detach().clone())

        # Oscillate thread counts rapidly across both small and large inputs
        seq = [6, 1, 4, 2, 6, 8, 1, 8, 3, 6]
        t0 = time.monotonic()
        for cycle in range(3):
            for idx, n_thr in enumerate(seq):
                torch.set_num_threads(n_thr)
                n = sizes[(cycle * len(seq) + idx) % len(sizes)]
                x = w.grid(n, dtype=torch.float32)
                th = theta0.clone().requires_grad_(True)
                y, ld = w.forward_with_log_derivative(x, th)
                (y.sum() + ld.sum()).backward()
                y_ref, ld_ref, g_ref = refs[n]
                torch.testing.assert_close(y, y_ref, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(ld, ld_ref, atol=1e-6, rtol=1e-6)
                # float32 sum over 65,536 points has ~1e-3 non-associativity across thread counts in scalar mode
                torch.testing.assert_close(th.grad, g_ref, atol=2e-3, rtol=2e-3)

        # Also oscillate on TriangleWarp (separate ThreadPool in triangle.so!)
        wt = TriangleWarp((4, 4), gradient="kernel")
        pts_s = wt.grid((8, 8), dtype=torch.float32)
        pts_l = wt.grid((64, 64), dtype=torch.float32)
        th_t0 = 0.08 * torch.randn(4, wt.n_params, dtype=torch.float32)
        torch.set_num_threads(1)
        t_refs = {}
        for tag, pts in (("s", pts_s), ("l", pts_l)):
            th = th_t0.clone().requires_grad_(True)
            y, ld = wt.forward_with_log_determinant(pts, th, t=0.4)
            (y.sum() + ld.sum()).backward()
            t_refs[tag] = (y.detach().clone(), ld.detach().clone(), th.grad.detach().clone())

        for idx, n_thr in enumerate([6, 1, 4, 2, 6, 8]):
            torch.set_num_threads(n_thr)
            tag, pts = ("l", pts_l) if idx % 2 == 0 else ("s", pts_s)
            th = th_t0.clone().requires_grad_(True)
            y, ld = wt.forward_with_log_determinant(pts, th, t=0.4)
            (y.sum() + ld.sum()).backward()
            yr, lr, gr = t_refs[tag]
            torch.testing.assert_close(y, yr, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(ld, lr, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(th.grad, gr, atol=1e-4, rtol=1e-4)

        assert time.monotonic() - t0 < 30.0, "Thread-count oscillation took suspiciously long (livelock?)"
    finally:
        torch.set_num_threads(orig_threads)


# ================================================================================================
# Simplex neighbours: Repeated simplex_mesh across float32/float64 & MPS, and 2D bit-for-bit match
# ================================================================================================

def test_2d_lazy_neighbours_match_triangle_mesh_bit_for_bit():
    """2D simplex_mesh((10, 12)) lazy neighbours must match triangle_mesh((10, 12)).neighbours bit-for-bit."""
    simplex._MESHES.clear()
    simplex._NEIGHBOURS.clear()

    m32 = simplex.simplex_mesh((10, 12), dtype=torch.float32)
    m64 = simplex.simplex_mesh((10, 12), dtype=torch.float64)
    # Before accessing .neighbours, _NEIGHBOURS must still be empty for (10, 12)!
    assert ((10, 12), torch.device("cpu")) not in simplex._NEIGHBOURS

    tri = triangle_mesh((10, 12), dtype=torch.float64)
    assert torch.equal(m32.neighbours, tri.neighbours)
    assert torch.equal(m64.neighbours, tri.neighbours)
    assert m32.neighbours.data_ptr() == m64.neighbours.data_ptr()
    assert m32.back.data_ptr() == m64.back.data_ptr()

    # Check 2D back-face reciprocity
    n, b = m32.neighbours, m32.back
    valid = n >= 0
    c_idx = torch.arange(n.shape[0])[:, None].expand_as(n)[valid]
    f_idx = torch.arange(n.shape[1])[None, :].expand_as(n)[valid]
    oc, of = n[valid], b[valid]
    assert torch.equal(n[oc, of], c_idx)
    assert torch.equal(b[oc, of], f_idx)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device not available")
def test_simplex_mesh_mps_pointer_sharing_and_isolation_from_cpu():
    """Repeated calls to simplex_mesh across CPU float32/float64 and MPS device:
    lazy neighbours move cleanly to MPS and do NOT share CPU pointer, while distinct dtypes
    (or device aliases 'mps' / 'mps:0') on MPS DO share the same MPS pointer!"""
    simplex._MESHES.clear()
    simplex._NEIGHBOURS.clear()

    m_cpu32 = simplex.simplex_mesh((3, 4, 3), dtype=torch.float32, device="cpu")
    m_cpu64 = simplex.simplex_mesh((3, 4, 3), dtype=torch.float64, device="cpu")
    assert m_cpu32.neighbours.data_ptr() == m_cpu64.neighbours.data_ptr()

    # On MPS: float32 and float16 (MPS doesn't support float64); also check 'mps' vs 'mps:0'
    m_mps32 = simplex.simplex_mesh((3, 4, 3), dtype=torch.float32, device="mps")
    m_mps32_0 = simplex.simplex_mesh((3, 4, 3), dtype=torch.float32, device="mps:0")
    m_mps16 = simplex.simplex_mesh((3, 4, 3), dtype=torch.float16, device="mps")

    n_mps32 = m_mps32.neighbours
    n_mps32_0 = m_mps32_0.neighbours
    n_mps16 = m_mps16.neighbours

    assert n_mps32.device.type == "mps"
    assert m_mps32.back.device.type == "mps"
    assert n_mps32.data_ptr() != m_cpu32.neighbours.data_ptr(), "MPS neighbours must not share CPU pointer"
    assert n_mps32.data_ptr() == n_mps32_0.data_ptr(), "'mps' and 'mps:0' should share MPS neighbours pointer"
    assert n_mps32.data_ptr() == n_mps16.data_ptr(), "float32 and float16 on MPS should share MPS neighbours pointer"
    assert m_mps32.back.data_ptr() == m_mps16.back.data_ptr(), "float32 and float16 on MPS should share MPS back pointer"
    assert torch.equal(n_mps32.cpu(), m_cpu32.neighbours)
    assert torch.equal(m_mps32.back.cpu(), m_cpu32.back)

    # Also verify 2D on MPS
    m2_cpu = simplex.simplex_mesh((5, 6), dtype=torch.float32, device="cpu")
    m2_mps = simplex.simplex_mesh((5, 6), dtype=torch.float32, device="mps")
    assert m2_mps.neighbours.device.type == "mps"
    assert torch.equal(m2_mps.neighbours.cpu(), m2_cpu.neighbours)


# ================================================================================================
# SimplexWarp kernel and the log-determinant: 3D SimplexWarp((2, 2, 2), gradient='kernel') with crossing_term=False/True
# ================================================================================================

@pytest.mark.parametrize("crossing_term", [False, True])
@pytest.mark.parametrize("step", ["exp", "midpoint"])
def test_3d_simplex_kernel_log_det_matches_autograd(crossing_term, step):
    """3D SimplexWarp((2, 2, 2), gradient='kernel') with crossing_term=False and True on BOTH
    forward_with_log_determinant and inverse_with_log_determinant matches gradient='autograd'."""
    wa = SimplexWarp((2, 2, 2), n_steps=4, step=step, gradient="autograd")
    wk = SimplexWarp((2, 2, 2), n_steps=4, step=step, gradient="kernel")
    pts = wa.grid((3, 3, 3), dtype=torch.float32)
    torch.manual_seed(0)
    theta = 0.1 * torch.randn(1, wa.n_params, dtype=torch.float32)

    ya, lda = wa.forward_with_log_determinant(pts, theta, crossing_term=crossing_term)
    yk, ldk = wk.forward_with_log_determinant(pts, theta, crossing_term=crossing_term)
    torch.testing.assert_close(yk, ya, rtol=0, atol=2e-6)
    torch.testing.assert_close(ldk, lda, rtol=1e-4, atol=5e-5)

    ya_i, lda_i = wa.inverse_with_log_determinant(pts, theta, crossing_term=crossing_term)
    yk_i, ldk_i = wk.inverse_with_log_determinant(pts, theta, crossing_term=crossing_term)
    torch.testing.assert_close(yk_i, ya_i, rtol=0, atol=2e-6)
    torch.testing.assert_close(ldk_i, lda_i, rtol=1e-4, atol=5e-5)

    vel = wa.velocities(theta)
    yf, ldf = simplex.simplex_flow(
        pts[None], vel, (2, 2, 2), n_steps=4, step=step,
        gradient="kernel", log_determinant=True, crossing_term=crossing_term,
    )
    torch.testing.assert_close(yf, ya, rtol=0, atol=2e-6)
    torch.testing.assert_close(ldf, lda, rtol=1e-4, atol=5e-5)


# ================================================================================================
# Input checks: velocity(x_with_nan) raises ValueError without compiling; forward on MPS raises RuntimeError
# ================================================================================================

def test_velocity_with_nan_raises_valueerror_without_compiling(monkeypatch):
    """CPAWarp(8, gradient='kernel').velocity(x_with_nan, theta) with clean _modules={}
    MUST raise ValueError WITHOUT triggering C++ compilation."""
    monkeypatch.setattr(_kernels, "_modules", {})
    compiled = []

    def _forbid_build(*args, **kwargs):
        compiled.append((args, kwargs))
        raise AssertionError("velocity() must NEVER trigger kernel compilation!")

    monkeypatch.setattr(_kernels, "_build", _forbid_build)

    w = CPAWarp(8, gradient="kernel")
    x_nan = w.grid(32, dtype=torch.float32).clone()
    x_nan[5] = float("nan")
    th_ok = torch.zeros(2, w.n_params, dtype=torch.float32)

    with pytest.raises(ValueError, match="finite"):
        w.velocity(x_nan, th_ok)
    assert compiled == []

    # Also NaN in theta and +inf in x
    x_ok = w.grid(32, dtype=torch.float32)
    th_nan = torch.zeros(2, w.n_params, dtype=torch.float32)
    th_nan[1, 3] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        w.velocity(x_ok, th_nan)
    assert compiled == []


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device not available")
def test_cpa_kernel_forward_on_mps_raises_clear_runtime_error():
    """CPAWarp(8, gradient='kernel') forward (and SimplexWarp/TriangleWarp kernel) on MPS
    MUST raise a clear RuntimeError, never silently swallowed."""
    w = CPAWarp(8, gradient="kernel")
    x = w.grid(64, dtype=torch.float32, device="mps")
    th = torch.zeros(2, w.n_params, dtype=torch.float32, device="mps")

    with pytest.raises(RuntimeError, match="mps"):
        w(x, th)
    with pytest.raises(RuntimeError, match="mps"):
        w.forward_with_log_derivative(x, th)

    # Also verify SimplexWarp and TriangleWarp with gradient='kernel' on MPS raise RuntimeError
    ws = SimplexWarp((2, 2), n_steps=4, gradient="kernel")
    ps = ws.grid((4, 4), dtype=torch.float32, device="mps")
    ths = torch.zeros(1, ws.n_params, dtype=torch.float32, device="mps")
    with pytest.raises(RuntimeError, match="mps"):
        ws(ps, ths)

    wt = TriangleWarp((2, 2), gradient="kernel")
    pt = wt.grid((4, 4), dtype=torch.float32, device="mps")
    tht = torch.zeros(1, wt.n_params, dtype=torch.float32, device="mps")
    with pytest.raises(RuntimeError, match="mps"):
        wt(pt, tht)


# ================================================================================================
# Portability: Preprocess neon_math.h & cpu_kernels.h with simulated 32-bit ARM macros
# ================================================================================================

@pytest.mark.skipif(shutil.which("clang++") is None, reason="needs clang++ to preprocess the sources")
def test_preprocess_simulated_arm32_has_zero_aarch64_intrinsics():
    """Preprocess neon_math.h and cpu_kernels.h under simulated 32-bit ARM macros
    (-U__aarch64__ -D__ARM_NEON=1 -D__arm__=1): ZERO AArch64-only intrinsics may appear."""
    forbidden = ("vaddvq_f32", "vdivq_f32", "vrndnq_f32", "float64x2_t", "vfmaq_f32", "arm_neon.h")

    for header in ("neon_math.h", "cpu_kernels.h"):
        raw = (_KDIR / header).read_text()
        # Strip standard/system #includes so we can preprocess standalone under fake arm32 macros
        stripped = "\n".join(
            line for line in raw.splitlines()
            if not line.lstrip().startswith("#include")
        )
        res = subprocess.run(
            [
                "clang++", "-x", "c++", "-E", "-P",
                "-U__aarch64__", "-U__arm64__", "-U__x86_64__",
                "-D__ARM_NEON=1", "-D__arm__=1", "-",
            ],
            input=stripped,
            capture_output=True,
            text=True,
            check=True,
        )
        for token in forbidden:
            assert token not in res.stdout, (
                f"AArch64-only intrinsic {token!r} leaked into {header} under 32-bit ARM macros!"
            )

    # Also verify threads.h under simulated MSVC ARM64 uses __yield() and no GNU __asm__
    threads_raw = (_KDIR / "threads.h").read_text()
    threads_stripped = "\n".join(
        line for line in threads_raw.splitlines()
        if not line.lstrip().startswith("#include")
    )
    res_msvc_arm64 = subprocess.run(
        [
            "clang++", "-x", "c++", "-E", "-P",
            "-U__aarch64__", "-U__arm64__", "-U__x86_64__",
            "-D_MSC_VER=1930", "-D_M_ARM64=1", "-D_WIN32=1", "-",
        ],
        input=threads_stripped,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "__asm__" not in res_msvc_arm64.stdout
    assert "__yield()" in res_msvc_arm64.stdout


# ================================================================================================
# Grazing crossings: Grazing crossing with negative time t=-0.3 AND non-unit domain ((-2, 4), (1, 5))
# ================================================================================================

def _grazing_theta(warp, dtype, negate: bool = False):
    """Build parameters that create an exact grazing crossing at unit point (0.5, 0.75) on
    interior edge x0=0.5 (owned by rectangle (1,1), triangle 3) with different divergence across the edge.
    If negate=True, negates the field so flowing with t < 0 follows the exact same grazing trajectory!"""
    unit_verts = triangle_mesh(warp.n_cells, dtype=dtype).vertices
    vel = torch.zeros_like(unit_verts)
    sign = -1.0 if negate else 1.0
    for idx, (vx, vy) in enumerate(unit_verts.tolist()):
        if abs(vx - 0.5) < 1e-9 and abs(vy - 0.5) < 1e-9:
            vel[idx, 0], vel[idx, 1] = sign * 0.5, sign * 0.5
        elif abs(vx - 0.5) < 1e-9 and abs(vy - 1.0) < 1e-9:
            vel[idx, 0], vel[idx, 1] = sign * (-0.5), 0.0
        elif abs(vx - 0.25) < 1e-9 and abs(vy - 0.75) < 1e-9:
            vel[idx, 0], vel[idx, 1] = sign * (-0.8), sign * 0.2
        elif abs(vx - 0.75) < 1e-9 and abs(vy - 0.75) < 1e-9:
            vel[idx, 0], vel[idx, 1] = sign * 0.7, sign * (-0.3)

    n0, n1 = warp.n_cells
    corners = vel[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    centres = vel[(n0 + 1) * (n1 + 1) :].reshape(-1)
    return torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), centres])[None]


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-11), (torch.float32, 1e-5)])
@pytest.mark.parametrize(
    "domain,t_val,negate",
    [
        (((0.0, 1.0), (0.0, 1.0)), -0.3, True),
        (((-2.0, 4.0), (1.0, 5.0)), 0.3, False),
        (((-2.0, 4.0), (1.0, 5.0)), -0.3, True),
    ],
    ids=["unit_neg_t", "nonunit_pos_t", "nonunit_neg_t"],
)
def test_grazing_crossing_negative_t_and_nonunit_domain(dtype, atol, domain, t_val, negate):
    """Grazing crossing with negative time t=-0.3 AND non-unit domain=((-2, 4), (1, 5)):
    verify autograd and kernel agree on y, log_det, d_points, d_theta, AND d_t."""
    w_a = TriangleWarp((2, 2), gradient="autograd", domain=domain)
    w_k = TriangleWarp((2, 2), gradient="kernel", domain=domain)

    theta0 = _grazing_theta(w_a, dtype, negate=negate)
    (lo0, hi0), (lo1, hi1) = domain
    # Map unit point (0.5, 0.75) into domain
    pts0 = torch.tensor([[[lo0 + 0.5 * (hi0 - lo0), lo1 + 0.75 * (hi1 - lo1)]]], dtype=dtype)

    pa = pts0.clone().requires_grad_(True)
    tha = theta0.clone().requires_grad_(True)
    ta = torch.tensor(t_val, dtype=dtype, requires_grad=True)

    pk = pts0.clone().requires_grad_(True)
    thk = theta0.clone().requires_grad_(True)
    tk = torch.tensor(t_val, dtype=dtype, requires_grad=True)

    ya, lda = w_a.forward_with_log_determinant(pa, tha, t=ta)
    yk, ldk = w_k.forward_with_log_determinant(pk, thk, t=tk)

    torch.testing.assert_close(yk, ya, atol=atol, rtol=atol)
    torch.testing.assert_close(ldk, lda, atol=atol, rtol=atol)

    # Check gradients of BOTH y and log_det wrt (points, theta, t)
    loss_a = ya.sum() + lda.sum()
    loss_k = yk.sum() + ldk.sum()
    gpa, gtha, gta = torch.autograd.grad(loss_a, (pa, tha, ta))
    gpk, gthk, gtk = torch.autograd.grad(loss_k, (pk, thk, tk))

    torch.testing.assert_close(gpk, gpa, atol=atol, rtol=atol)
    torch.testing.assert_close(gthk, gtha, atol=atol, rtol=atol)
    torch.testing.assert_close(gtk, gta, atol=atol, rtol=atol)

    # Also specifically isolate d(log_det)/d(points, theta, t) where grazing moment term lives!
    pa2 = pts0.clone().requires_grad_(True)
    tha2 = theta0.clone().requires_grad_(True)
    ta2 = torch.tensor(t_val, dtype=dtype, requires_grad=True)
    pk2 = pts0.clone().requires_grad_(True)
    thk2 = theta0.clone().requires_grad_(True)
    tk2 = torch.tensor(t_val, dtype=dtype, requires_grad=True)

    _, lda2 = w_a.forward_with_log_determinant(pa2, tha2, t=ta2)
    _, ldk2 = w_k.forward_with_log_determinant(pk2, thk2, t=tk2)
    gpa2, gtha2, gta2 = torch.autograd.grad(lda2.sum(), (pa2, tha2, ta2))
    gpk2, gthk2, gtk2 = torch.autograd.grad(ldk2.sum(), (pk2, thk2, tk2))

    torch.testing.assert_close(gpk2, gpa2, atol=atol, rtol=atol)
    torch.testing.assert_close(gthk2, gtha2, atol=atol, rtol=atol)
    torch.testing.assert_close(gtk2, gta2, atol=atol, rtol=atol)


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-11), (torch.float32, 1e-5)])
@pytest.mark.parametrize("t_val,negate", [(0.3, False), (-0.3, True)], ids=["pos_t", "neg_t"])
def test_grazing_crossing_on_diagonal_interior_edge(dtype, atol, t_val, negate):
    """Grazing crossing on the diagonal interior edge y = x between (0.25, 0.25) and (0.5, 0.5)
    at midpoint (0.375, 0.375), with distinct divergence on either side of the diagonal."""
    w_a = TriangleWarp((2, 2), gradient="autograd")
    w_k = TriangleWarp((2, 2), gradient="kernel")
    verts = w_a.vertices(dtype=dtype)
    vel = torch.zeros_like(verts)
    s = -1.0 if negate else 1.0
    for idx, (vx, vy) in enumerate(verts.tolist()):
        if abs(vx - 0.25) < 1e-9 and abs(vy - 0.25) < 1e-9:
            # v0 - v1 = +1.0, v0 + v1 = +0.6
            vel[idx, 0], vel[idx, 1] = s * 0.8, s * (-0.2)
        elif abs(vx - 0.5) < 1e-9 and abs(vy - 0.5) < 1e-9:
            # v0 - v1 = -1.0, v0 + v1 = +0.6 -> at midpoint (0.375, 0.375): v = (0.3, 0.3), zero normal vel!
            vel[idx, 0], vel[idx, 1] = s * (-0.2), s * 0.8
        elif abs(vx - 0.5) < 1e-9 and abs(vy - 0.0) < 1e-9:
            vel[idx, 0], vel[idx, 1] = s * 0.6, 0.0  # different divergence on lower triangle
        elif abs(vx - 0.0) < 1e-9 and abs(vy - 0.5) < 1e-9:
            vel[idx, 0], vel[idx, 1] = 0.0, s * (-0.9)  # different divergence on upper triangle

    corners = vel[:9].reshape(3, 3, 2)
    centres = vel[9:].reshape(-1)
    theta0 = torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), centres])[None]
    pts0 = torch.tensor([[[0.375, 0.375]]], dtype=dtype)

    pa = pts0.clone().requires_grad_(True)
    tha = theta0.clone().requires_grad_(True)
    ta = torch.tensor(t_val, dtype=dtype, requires_grad=True)
    pk = pts0.clone().requires_grad_(True)
    thk = theta0.clone().requires_grad_(True)
    tk = torch.tensor(t_val, dtype=dtype, requires_grad=True)

    ya, lda = w_a.forward_with_log_determinant(pa, tha, t=ta)
    yk, ldk = w_k.forward_with_log_determinant(pk, thk, t=tk)

    torch.testing.assert_close(yk, ya, atol=atol, rtol=atol)
    torch.testing.assert_close(ldk, lda, atol=atol, rtol=atol)

    gpa, gtha, gta = torch.autograd.grad(lda.sum(), (pa, tha, ta))
    gpk, gthk, gtk = torch.autograd.grad(ldk.sum(), (pk, thk, tk))
    torch.testing.assert_close(gpk, gpa, atol=atol, rtol=atol)
    torch.testing.assert_close(gthk, gtha, atol=atol, rtol=atol)
    torch.testing.assert_close(gtk, gta, atol=atol, rtol=atol)
