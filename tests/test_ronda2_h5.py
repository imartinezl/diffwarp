"""Ronda 2 H5: Clock-bounded spin wait for both workers and dispatcher (no unbounded busy-wait)."""
import pathlib
import resource
import time

import torch

from diffwarp import CPAWarp

_THREADS_H = pathlib.Path(__file__).resolve().parent.parent / "src" / "diffwarp" / "_kernels" / "threads.h"


def test_h5_threads_h_uses_clock_bounded_spin_and_dispatcher_sleep():
    """threads.h must bound spinning by steady_clock (not fixed SPIN_ITERS) and sleep the dispatcher via CV."""
    src = _THREADS_H.read_text()
    assert "SPIN_ITERS" not in src, "threads.h still uses fixed iteration-count spinning (SPIN_ITERS)"
    assert "steady_clock" in src, "threads.h must bound spin duration by std::chrono::steady_clock"
    assert "done_cv_" in src, "dispatcher thread must sleep on a condition variable (done_cv_) instead of spinning unboundedly"


def test_h5_idle_cpu_burn_is_bounded_between_spaced_calls():
    """When kernel calls are spaced 15 ms apart (simulating interleaved work), workers must sleep instead of burning 100% CPU."""
    warp = CPAWarp(50, gradient="kernel")
    x = warp.grid(16384, dtype=torch.float32)
    theta = torch.randn(8, warp.n_params, dtype=torch.float32)
    # Warm up
    for _ in range(3):
        warp(x, theta)

    u0 = resource.getrusage(resource.RUSAGE_SELF).ru_utime
    t0 = time.perf_counter()
    for _ in range(20):
        warp(x, theta)
        time.sleep(0.015)
    wall = time.perf_counter() - t0
    user = resource.getrusage(resource.RUSAGE_SELF).ru_utime - u0
    # Unbounded/long spinning on 5 workers burns ~5x wall time; 50 us clock-bounded spin stays well below 1.0x even in scalar mode
    assert user / wall < 1.0, f"Excessive user CPU burn during idle gaps: user={user:.4f}s wall={wall:.4f}s ratio={user/wall:.2f}"
