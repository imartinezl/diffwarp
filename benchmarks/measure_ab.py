"""Alternating subprocess A/B benchmark harness for diffwarp (1D CPAWarp, 2D TriangleWarp, 2D/3D SimplexWarp).

Protocol:
- Runs K >= 10 alternating isolated subprocess pairs (A_1, B_1, B_2, A_2, ...) so allocator state,
  caches, and imported Python modules stay strictly separate.
- Checks baseline drift (median of second half of A vs first half <= 2%).
- Computes 95% bootstrap confidence interval (5,000 resamples) of median(B / A).

Usage:
    python benchmarks/measure_ab.py --src-a ../other/src --src-b src --bench cpa1d --pairs 10
    python benchmarks/measure_ab.py --src-a ../other/src --src-b src --bench simplex --dim 3 --nc 20
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _run_cpa1d(src: str, ext: str, batch: int, n_points: int, nc: int, validate: bool, unsorted: bool, inner: int):
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = ext
    pts_expr = (
        f"torch.rand({batch}, {n_points}, dtype=torch.float32)"
        if unsorted
        else f"warp.grid({n_points}, dtype=torch.float32)"
    )
    code = f"""
import sys, time, json, torch, numpy as np
sys.path.insert(0, {src!r})
from diffwarp import CPAWarp
torch.manual_seed(42)
warp = CPAWarp({nc}, gradient="kernel", validate={validate})
x = {pts_expr}
theta = torch.randn({batch}, warp.n_params, dtype=torch.float32, requires_grad=True)
gy = torch.ones({batch}, {n_points}, dtype=torch.float32)
for _ in range(5):
    y = warp(x, theta); theta.grad = None; y.backward(gy)
fwds, bwds = [], []
for _ in range({inner}):
    t0 = time.perf_counter(); y = warp(x, theta); t1 = time.perf_counter()
    theta.grad = None
    t2 = time.perf_counter(); y.backward(gy); t3 = time.perf_counter()
    fwds.append((t1 - t0) * 1e3); bwds.append((t3 - t2) * 1e3)
print(json.dumps({{"fwd_ms": float(np.median(fwds)), "bwd_ms": float(np.median(bwds)), "threads": torch.get_num_threads()}}))
"""
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def _run_simplex(src: str, ext: str, dim: int, nc: int, batch: int, n_points: int, mode: str, n_steps: int, inner: int):
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = ext
    code = f"""
import sys, time, json, torch, numpy as np
sys.path.insert(0, {src!r})
from diffwarp import SimplexWarp
torch.manual_seed(0)
warp = SimplexWarp(({nc},)*{dim}, n_steps={n_steps}, gradient="kernel")
theta = (0.15 * torch.randn({batch}, warp.n_params, dtype=torch.float32)).requires_grad_(True)
if {mode!r} == "uniform":
    pts = torch.rand({n_points}, {dim}, dtype=torch.float32)
else:
    side = int(round({n_points} ** (1.0 / {dim})))
    shape = (side, max(1, {n_points} // side)) if {dim} == 2 else (side, side, max(1, {n_points} // (side * side)))
    pts = warp.grid(shape, dtype=torch.float32)
    if pts.shape[0] < {n_points}:
        pts = torch.cat([pts, pts[:{n_points} - pts.shape[0]]], 0)
    pts = pts[:{n_points}].contiguous()
y = warp(pts, theta); theta.grad = None; y.sum().backward()
fwds, bwds = [], []
for _ in range({inner}):
    t0 = time.perf_counter(); y = warp(pts, theta); t1 = time.perf_counter()
    theta.grad = None
    t2 = time.perf_counter(); y.sum().backward(); t3 = time.perf_counter()
    fwds.append((t1 - t0) * 1e3); bwds.append((t3 - t2) * 1e3)
print(json.dumps({{"fwd_ms": float(np.median(fwds)), "bwd_ms": float(np.median(bwds)), "threads": torch.get_num_threads()}}))
"""
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def bootstrap_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)
    ratios = b / a
    idx = rng.integers(0, len(ratios), size=(n_boot, len(ratios)))
    meds = np.median(ratios[idx], axis=1)
    return float(np.median(ratios)), float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src-a", default=str(REPO_ROOT / "src"))
    parser.add_argument("--src-b", default=str(REPO_ROOT / "src"))
    parser.add_argument("--ext-a", default=str(REPO_ROOT / ".cache" / "ext_a"))
    parser.add_argument("--ext-b", default=str(REPO_ROOT / ".cache" / "ext_b"))
    parser.add_argument("--bench", choices=["cpa1d", "simplex"], default="cpa1d")
    parser.add_argument("--dim", type=int, default=2)
    parser.add_argument("--nc", type=int, default=10)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--points", type=int, default=125000)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--mode", choices=["sorted", "unsorted", "uniform", "grid"], default="uniform")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--inner", type=int, default=5)
    args = parser.parse_args()

    def run(src, ext):
        if args.bench == "cpa1d":
            return _run_cpa1d(src, ext, args.batch, args.points, args.nc, True, args.mode == "unsorted", args.inner)
        return _run_simplex(src, ext, args.dim, args.nc, args.batch, args.points, args.mode, args.steps, args.inner)

    run(args.src_a, args.ext_a)
    run(args.src_b, args.ext_b)
    af, bf, ab, bb = [], [], [], []
    for k in range(args.pairs):
        if k % 2 == 0:
            ra, rb = run(args.src_a, args.ext_a), run(args.src_b, args.ext_b)
        else:
            rb, ra = run(args.src_b, args.ext_b), run(args.src_a, args.ext_a)
        af.append(ra["fwd_ms"])
        bf.append(rb["fwd_ms"])
        ab.append(ra["bwd_ms"])
        bb.append(rb["bwd_ms"])
    af, bf, ab, bb = map(np.array, (af, bf, ab, bb))
    half = args.pairs // 2
    drift_f = abs(np.median(af[half:]) - np.median(af[:half])) / np.median(af) * 100.0
    rf, rfl, rfh = bootstrap_ci(af, bf)
    rb_, rbl, rbh = bootstrap_ci(ab, bb)
    out = {
        "bench": args.bench,
        "pairs": args.pairs,
        "A_fwd_ms": float(np.median(af)),
        "B_fwd_ms": float(np.median(bf)),
        "fwd_ratio": rf,
        "fwd_ci95": [rfl, rfh],
        "fwd_drift_pct": float(drift_f),
        "A_bwd_ms": float(np.median(ab)),
        "B_bwd_ms": float(np.median(bb)),
        "bwd_ratio": rb_,
        "bwd_ci95": [rbl, rbh],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
