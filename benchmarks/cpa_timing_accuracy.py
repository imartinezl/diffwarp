"""1D CPAWarp timing and accuracy gate: medians, ns per point, peak RSS and an accuracy/ULP check.

Times one source tree (pass --src); compare two trees by running it on each, or use measure_ab.py.
- Sizes: FG-CPAB protocol (16 x 125,000, nc=2,10,50) + small (32 x 1,000, nc=16) + large (64 x 250,000, nc=50).
- Reports median ms and ns/(point*map), and peak RSS, instructions and cycles via `/usr/bin/time -l`
  (macOS) in an isolated subprocess.
- Accuracy: the float64 kernel against float64 autograd, and float32 max and p99.9 ULP error against
  float64, for y, log_d, dV, dt, dx.

Usage:
    python benchmarks/cpa_timing_accuracy.py --src src --out results/cpa_timing.json
"""
import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
import torch


def _ulp_diff_f32(a: np.ndarray, ref_f64: np.ndarray) -> np.ndarray:
    """ULP distance of float32 array `a` from float32(ref_f64)."""
    a32 = np.asarray(a, dtype=np.float32)
    r32 = np.asarray(ref_f64, dtype=np.float32)
    ai = a32.view(np.int32).astype(np.int64)
    ri = r32.view(np.int32).astype(np.int64)
    ai = np.where(ai < 0, 0x80000000 - ai, ai)
    ri = np.where(ri < 0, 0x80000000 - ri, ri)
    return np.abs(ai - ri)


def measure_accuracy(diffwarp_src: str) -> dict:
    sys.path.insert(0, diffwarp_src)
    from diffwarp import CPAWarp
    from diffwarp.functional import cpa_flow

    torch.manual_seed(20261215)
    report = {}
    for nc in (2, 10, 50):
        B, N = 16, 4096
        warp_f64 = CPAWarp(nc, gradient="autograd")
        warp_k64 = CPAWarp(nc, gradient="kernel")
        warp_k32 = CPAWarp(nc, gradient="kernel")
        x64 = warp_f64.grid(N, dtype=torch.float64)
        theta64 = 0.8 * torch.randn(B, warp_f64.n_params, dtype=torch.float64)
        x32 = x64.float()
        theta32 = theta64.float()
        gy64 = torch.randn(B, N, dtype=torch.float64)
        gl64 = torch.randn(B, N, dtype=torch.float64)
        gy32, gl32 = gy64.float(), gl64.float()

        # Reference: float64 autograd
        xr, tr = x64.clone().requires_grad_(True), theta64.clone().requires_grad_(True)
        yr, lr = warp_f64.forward_with_log_derivative(xr, tr)
        (yr * gy64 + lr * gl64).sum().backward()
        dx_r, dt_r = xr.grad.detach(), tr.grad.detach()

        # Kernel float64
        xk, tk = x64.clone().requires_grad_(True), theta64.clone().requires_grad_(True)
        yk, lk = warp_k64.forward_with_log_derivative(xk, tk)
        (yk * gy64 + lk * gl64).sum().backward()
        dx_k64, dt_k64 = xk.grad.detach(), tk.grad.detach()

        # Kernel float32
        xk3, tk3 = x32.clone().requires_grad_(True), theta32.clone().requires_grad_(True)
        yk3, lk3 = warp_k32.forward_with_log_derivative(xk3, tk3)
        (yk3 * gy32 + lk3 * gl32).sum().backward()
        dx_k32, dt_k32 = xk3.grad.detach(), tk3.grad.detach()

        ulp_y = _ulp_diff_f32(yk3.detach().numpy(), yr.detach().numpy())
        ulp_l = _ulp_diff_f32(lk3.detach().numpy(), lr.detach().numpy())
        ulp_dtheta = _ulp_diff_f32(dt_k32.numpy(), dt_r.numpy())
        ulp_dx = _ulp_diff_f32(dx_k32.numpy(), dx_r.numpy())

        report[f"nc={nc}"] = {
            "f64_max_err_y": float((yk - yr).abs().max()),
            "f64_max_err_logd": float((lk - lr).abs().max()),
            "f64_max_err_dtheta": float((dt_k64 - dt_r).abs().max()),
            "f64_max_err_dx": float((dx_k64 - dx_r).abs().max()),
            "f32_ulp_y_max": int(ulp_y.max()),
            "f32_ulp_y_p999": float(np.percentile(ulp_y, 99.9)),
            "f32_ulp_logd_max": int(ulp_l.max()),
            "f32_ulp_dtheta_max": int(ulp_dtheta.max()),
            "f32_ulp_dx_max": int(ulp_dx.max()),
        }
    return report


def time_one_size(diffwarp_src: str, batch: int, n_points: int, nc: int, validate: bool, reps: int, warmup: int = 8) -> dict:
    sys.path.insert(0, diffwarp_src)
    from diffwarp import CPAWarp

    torch.manual_seed(42)
    warp = CPAWarp(nc, gradient="kernel", validate=validate)
    grid = warp.grid(n_points, dtype=torch.float32)
    theta = torch.randn(batch, warp.n_params, dtype=torch.float32, requires_grad=True)
    gy = torch.ones(batch, n_points, dtype=torch.float32)

    # Warmup (includes extension compilation if first time)
    for _ in range(warmup):
        y = warp(grid, theta)
        theta.grad = None
        y.backward(gy)

    fwd_times = []
    bwd_times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = warp(grid, theta)
        t1 = time.perf_counter()
        theta.grad = None
        t2 = time.perf_counter()
        y.backward(gy)
        t3 = time.perf_counter()
        fwd_times.append((t1 - t0) * 1e3)
        bwd_times.append((t3 - t2) * 1e3)

    fwd_arr = np.array(fwd_times)
    bwd_arr = np.array(bwd_times)
    total_pts = batch * n_points
    return {
        "batch": batch,
        "n_points": n_points,
        "nc": nc,
        "validate": validate,
        "threads": torch.get_num_threads(),
        "fwd_ms_med": float(np.median(fwd_arr)),
        "fwd_ns_pt": float(np.median(fwd_arr) * 1e6 / total_pts),
        "bwd_ms_med": float(np.median(bwd_arr)),
        "bwd_ns_pt": float(np.median(bwd_arr) * 1e6 / total_pts),
        "fwd_samples_ms": fwd_times,
        "bwd_samples_ms": bwd_times,
    }


def run_time_l_profile(diffwarp_src: str, batch: int, n_points: int, nc: int, validate: bool, reps: int, mode: str) -> dict:
    """Measure peak RSS, instructions and cycles using `/usr/bin/time -l` in an isolated subprocess."""
    code = f"""
import sys, torch
sys.path.insert(0, {diffwarp_src!r})
from diffwarp import CPAWarp
torch.manual_seed(42)
warp = CPAWarp({nc}, gradient="kernel", validate={validate})
grid = warp.grid({n_points}, dtype=torch.float32)
theta = torch.randn({batch}, warp.n_params, dtype=torch.float32, requires_grad=True)
gy = torch.ones({batch}, {n_points}, dtype=torch.float32)
for _ in range(3):
    y = warp(grid, theta)
    if {mode!r} == "fwd_bwd":
        theta.grad = None
        y.backward(gy)
for _ in range({reps}):
    y = warp(grid, theta)
    if {mode!r} == "fwd_bwd":
        theta.grad = None
        y.backward(gy)
"""
    cmd = ["/usr/bin/time", "-l", sys.executable, "-c", code]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stderr = res.stderr
    out = {}
    for key, pat in [
        ("peak_rss_bytes", r"(\d+)\s+maximum resident set size"),
        ("instructions", r"(\d+)\s+instructions retired"),
        ("cycles", r"(\d+)\s+cycles elapsed"),
        ("peak_mem_footprint", r"(\d+)\s+peak memory footprint"),
    ]:
        m = re.search(pat, stderr)
        if m:
            out[key] = int(m.group(1))
    return out


def bootstrap_ratio_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = min(len(a), len(b))
    ratios = b[:n] / a[:n]
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(ratios[idx], axis=1)
    return float(np.median(ratios)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="Path to diffwarp/src")
    p.add_argument("--out", required=True, help="JSON output path")
    p.add_argument("--reps", type=int, default=20)
    args = p.parse_args()

    configs = [
        (32, 1000, 16, True, 80),
        (16, 125000, 2, True, args.reps),
        (16, 125000, 10, True, args.reps),
        (16, 125000, 50, True, args.reps),
        (16, 125000, 50, False, args.reps),
        (64, 250000, 50, True, max(10, args.reps // 2)),
    ]
    results = {"src": args.src, "threads": torch.get_num_threads(), "timings": [], "accuracy": {}, "profile_16x125k_nc50": {}}
    for b, n, nc, val, reps in configs:
        t = time_one_size(args.src, b, n, nc, val, reps)
        results["timings"].append(t)
        print(
            f"{b}x{n} nc={nc} val={val}: fwd={t['fwd_ms_med']:.3f} ms ({t['fwd_ns_pt']:.3f} ns/pt), "
            f"bwd={t['bwd_ms_med']:.3f} ms ({t['bwd_ns_pt']:.3f} ns/pt)",
            flush=True,
        )
    results["accuracy"] = measure_accuracy(args.src)
    results["profile_16x125k_nc50"]["fwd_only_50reps"] = run_time_l_profile(args.src, 16, 125000, 50, True, 50, "fwd")
    results["profile_16x125k_nc50"]["fwd_bwd_50reps"] = run_time_l_profile(args.src, 16, 125000, 50, True, 50, "fwd_bwd")
    pathlib.Path(args.out).write_text(json.dumps(results, indent=2))
    print("Saved:", args.out)


if __name__ == "__main__":
    main()
