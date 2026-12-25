"""Forward and backward time of `triangle_flow(gradient="autograd")` for two source trees.

Each tree runs in its own subprocess (the two packages share a name); the rounds alternate
A, B, A, B, ... and the minimum over rounds of the per-round median is reported.

Usage:
    git worktree add /tmp/diffwarp-main main
    python benchmarks/triangle_autograd_vs_ref.py --src-a /tmp/diffwarp-main/src --src-b src --rounds 4
"""

import argparse
import json
import subprocess
import sys

CONFIGS = [
    # cells, batch, points, dtype, scale of the field N(0, 1)
    ((8, 8), 4, 5000, "float32", 0.3),
    ((8, 8), 4, 5000, "float64", 0.3),
    ((8, 8), 4, 5000, "float32", 1.0),
    ((16, 16), 8, 2000, "float32", 0.3),
]

CHILD = r"""
import json, sys, time, torch
sys.path.insert(0, sys.argv[1])
from diffwarp.triangle import triangle_flow, triangle_mesh
cells, batch, n_points, dtype, scale, reps = json.loads(sys.argv[2])
cells, dtype = tuple(cells), getattr(torch, dtype)
mesh = triangle_mesh(cells, dtype)
g = torch.Generator().manual_seed(1)
v = scale * torch.randn(batch, mesh.vertices.shape[0], 2, dtype=dtype, generator=g)
corner = mesh.vertices
v[:, :, 0] *= ((corner[:, 0] > 0) & (corner[:, 0] < 1)).to(dtype)
v[:, :, 1] *= ((corner[:, 1] > 0) & (corner[:, 1] < 1)).to(dtype)
x = torch.rand(batch, n_points, 2, dtype=dtype, generator=g)
v.requires_grad_(True)
fwd, bwd = [], []
for r in range(reps + 3):
    t0 = time.perf_counter()
    y, ld = triangle_flow(x, v, cells)
    t1 = time.perf_counter()
    (y.sum() + ld.sum()).backward()
    t2 = time.perf_counter()
    v.grad = None
    if r >= 3:
        fwd.append(t1 - t0)
        bwd.append(t2 - t1)
fwd.sort(); bwd.sort()
print(json.dumps([1e3 * fwd[len(fwd) // 2], 1e3 * bwd[len(bwd) // 2]]))
"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src-a", required=True, help="reference tree, e.g. main's src")
    p.add_argument("--src-b", required=True, help="tree under test")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--reps", type=int, default=15)
    args = p.parse_args()
    best = {}
    for _ in range(args.rounds):
        for cfg in CONFIGS:
            for name, src in (("A", args.src_a), ("B", args.src_b)):
                out = subprocess.run(
                    [sys.executable, "-c", CHILD, src, json.dumps(list(cfg) + [args.reps])],
                    check=True, capture_output=True, text=True,
                ).stdout.strip().splitlines()[-1]
                f, b = json.loads(out)
                key = (cfg, name)
                old = best.get(key, (float("inf"), float("inf")))
                best[key] = (min(old[0], f), min(old[1], b))
    print("%-34s %10s %10s %10s %10s %7s %7s" % ("config", "A fwd ms", "B fwd ms", "A bwd ms", "B bwd ms", "fwd B/A", "bwd B/A"))
    for cfg in CONFIGS:
        (fa, ba), (fb, bb) = best[(cfg, "A")], best[(cfg, "B")]
        label = "%dx%d B=%d N=%d %s s=%.1f" % (cfg[0][0], cfg[0][1], cfg[1], cfg[2], cfg[3], cfg[4])
        print("%-34s %10.2f %10.2f %10.2f %10.2f %7.3f %7.3f" % (label, fa, fb, ba, bb, fb / fa, bb / ba))


if __name__ == "__main__":
    main()
