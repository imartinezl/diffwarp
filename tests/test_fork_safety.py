"""fork, multiprocessing, DataLoader, multi-thread, and exit safety for gradient='kernel'."""
import multiprocessing as mp
import os
import signal
import subprocess
import sys
import threading
import time

import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from diffwarp import CPAWarp
from forking import child_threads


def _skip_if_no_kernel():
    from diffwarp import _kernels

    try:
        _kernels.module(torch.device("cpu"))
    except RuntimeError as exc:
        pytest.skip(str(exc))


def _kernel_fwd(n_points: int = 200, n_cells: int = 50):
    warp = CPAWarp(n_cells, gradient="kernel")
    x = warp.grid(n_points, dtype=torch.float32)
    theta = torch.full((16, warp.n_params), 0.1, dtype=torch.float32)
    y = warp(x, theta)
    return float(y.sum())


def _kernel_fwd_bwd(n_points: int = 200, n_cells: int = 50):
    warp = CPAWarp(n_cells, gradient="kernel")
    x = warp.grid(n_points, dtype=torch.float32)
    theta = torch.full((16, warp.n_params), 0.1, dtype=torch.float32, requires_grad=True)
    y = warp(x, theta)
    y.sum().backward()
    return float(y.sum().detach()), float(theta.grad.abs().sum().detach())


def _mp_worker_fwd(args):
    n_points, n_cells = args
    return _kernel_fwd(n_points, n_cells)


def _mp_worker_fwd_bwd(args):
    n_points, n_cells = args
    return _kernel_fwd_bwd(n_points, n_cells)


class _WarpDataset(Dataset):
    def __init__(self, n_items: int, n_points: int = 16384):
        self.n_items = n_items
        self.n_points = n_points
        self.warp = CPAWarp(16, gradient="kernel")

    def __len__(self):
        return self.n_items

    def __getitem__(self, idx):
        x = self.warp.grid(self.n_points, dtype=torch.float32)
        theta = torch.full((4, self.warp.n_params), 0.05 * ((idx % 3) - 1), dtype=torch.float32)
        return self.warp(x, theta)


def _dl_worker_init(_worker_id):
    child_threads(2)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="os.fork not available")
@pytest.mark.parametrize("child_points", [200, 125000])
def test_os_fork_child_does_not_hang(child_points):
    """Parent runs kernel with 16x125000, forks, child runs kernel (fwd) under SIGALRM(10)."""
    _skip_if_no_kernel()
    ref_parent = _kernel_fwd(125000, 50)
    assert ref_parent == ref_parent

    pid = os.fork()
    if pid == 0:
        try:
            signal.alarm(10)
            child_threads()
            y_sum = _kernel_fwd(child_points, 50)
            assert y_sum == y_sum
            os._exit(0)
        except BaseException:
            os._exit(2)
    else:
        deadline = time.monotonic() + 15.0
        status = None
        while time.monotonic() < deadline:
            wpid, st = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                status = st
                break
            time.sleep(0.05)
        if status is None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            pytest.fail(f"Child hung after os.fork() with child_points={child_points}")
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0, (
            f"Child failed after os.fork() (child_points={child_points}): "
            f"signaled={os.WIFSIGNALED(status)} sig={os.WTERMSIG(status) if os.WIFSIGNALED(status) else None} "
            f"exit={os.WEXITSTATUS(status) if os.WIFEXITED(status) else None}"
        )


@pytest.mark.parametrize("start_method", ["fork", "forkserver", "spawn"])
def test_multiprocessing_contexts(start_method):
    """multiprocessing Pool with fork, forkserver, and spawn after parent uses kernel."""
    if start_method not in mp.get_all_start_methods():
        pytest.skip(f"start method {start_method} not available")
    _skip_if_no_kernel()
    _kernel_fwd(125000, 50)

    ctx = mp.get_context(start_method)
    pool = ctx.Pool(processes=2, initializer=child_threads if start_method == "fork" else None)
    worker_fn = _mp_worker_fwd if start_method == "fork" else _mp_worker_fwd_bwd
    try:
        async_res = pool.map_async(worker_fn, [(200, 50), (32768, 50)])
        results = async_res.get(timeout=20)
        assert len(results) == 2
    finally:
        pool.terminate()
        pool.join()


def test_dataloader_num_workers():
    """DataLoader with num_workers=2 (and 2 intra-op threads) applying CPAWarp(gradient='kernel') after parent uses kernel."""
    _skip_if_no_kernel()
    _kernel_fwd(125000, 50)

    ds = _WarpDataset(n_items=8, n_points=16384)
    ctx_name = "fork" if "fork" in mp.get_all_start_methods() else None
    loader = DataLoader(
        ds, batch_size=2, num_workers=2, multiprocessing_context=ctx_name,
        worker_init_fn=_dl_worker_init, timeout=15,
    )
    batches = list(loader)
    assert len(batches) == 4
    for b in batches:
        assert torch.isfinite(b).all()


def test_concurrent_python_threads():
    """Two Python threads calling gradient='kernel' simultaneously (GIL released) match single-thread results."""
    _skip_if_no_kernel()
    warp = CPAWarp(32, gradient="kernel")
    x = warp.grid(32768, dtype=torch.float32)
    thetas_init = [
        torch.randn(8, warp.n_params, dtype=torch.float32, generator=torch.Generator().manual_seed(100 + idx))
        for idx in (0, 1)
    ]
    errors = []
    outputs = [None, None]

    def worker(idx):
        try:
            theta = thetas_init[idx].clone().requires_grad_(True)
            for _ in range(10):
                y = warp(x, theta)
                theta.grad = None
                y.sum().backward()
            outputs[idx] = (y.detach().clone(), theta.grad.detach().clone())
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=worker, args=(0,))
    t1 = threading.Thread(target=worker, args=(1,))
    t0.start(); t1.start()
    t0.join(timeout=20); t1.join(timeout=20)
    assert not t0.is_alive() and not t1.is_alive(), "Concurrent Python threads hung"
    assert not errors, f"Concurrent thread error: {errors}"

    for idx in (0, 1):
        theta = thetas_init[idx].clone().requires_grad_(True)
        y_ref = warp(x, theta)
        y_ref.sum().backward()
        torch.testing.assert_close(outputs[idx][0], y_ref.detach(), atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(outputs[idx][1], theta.grad.detach(), atol=1e-4, rtol=1e-4)


def test_100_interpreter_start_exit_cycles():
    """100 consecutive Python start/use/exit cycles with zero destructor hang."""
    _skip_if_no_kernel()
    # The diffwarp under test, which is not always the one in src/ (CI tests the installed
    # package): importing the other one would make torch compile its kernel again, in the
    # same cache folder, inside the 15 seconds this test gives each interpreter.
    import diffwarp

    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(diffwarp.__file__)))
    snippet = (
        f"import sys, torch; sys.path.insert(0, {src_dir!r}); "
        "from diffwarp import CPAWarp; "
        "w = CPAWarp(16, gradient='kernel'); "
        "x = w.grid(8192); th = torch.randn(8, w.n_params, requires_grad=True); "
        "w(x, th).sum().backward()"
    )
    env = os.environ.copy()
    for batch_start in range(0, 100, 5):
        procs = [
            subprocess.Popen([sys.executable, "-c", snippet], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            for _ in range(5)
        ]
        for j, proc in enumerate(procs):
            try:
                _, err = proc.communicate(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                pytest.fail(f"Interpreter hung on exit at cycle {batch_start + j}")
            assert proc.returncode == 0, f"Cycle {batch_start + j} failed (rc={proc.returncode}): {err.decode()}"
