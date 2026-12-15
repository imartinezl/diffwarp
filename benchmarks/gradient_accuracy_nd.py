"""Axis 4 gradient accuracy: distance between each library's returned gradient and central
finite differences of the map THAT library computes, in 2D and 3D.

Usage:
    python benchmarks/gradient_accuracy_nd.py [cpu|cuda] [--fgcpab DIR] [--steps 50]
                                              [--dims 2,3] [--cells2 2,10,30] [--cells3 2,10,20]
                                              [--points 4096] [--batch 4] [--dirs 8]
                                              [--out FILE]

Finite-difference step justification:
- float64 (diffwarp): central differences with eps = 1e-6 (and halving check at 5e-7).
  Truncation error O(eps^2) ~ 1e-12 balances float64 rounding O(2.2e-16 / eps) ~ 2e-10.
- float32 (FG-CPAB is float32 only; also measured for diffwarp float32): central differences
  at eps = 1e-3 with step halving at eps = 5e-4. A smaller step than (3*eps_f32)^(1/3) ~ 7e-3
  is chosen because fixed-step SimplexWarp/FG-CPAB maps have O(h^2) jumps where a trajectory
  switches simplex piece; eps = 1e-3 keeps boundary-crossing flips rare while holding float32
  rounding noise around ~1e-4, and reporting |FD(1e-3) - FD(5e-4)| visibly separates FD noise
  from systematic gradient bias (such as FG-CPAB's midpoint backward pass).
"""
import argparse
import json
import pathlib
import sys

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from diffwarp import SimplexWarp  # noqa: E402


def _strip_home(text: str) -> str:
    return text.replace(str(pathlib.Path.home()), "~")


def _central_fd_check(fn, theta, weights, eps, n_dirs, seed=101):
    """Compare parameter gradients g[b, j] against central finite differences of `fn` along
    individual coordinate directions e_{b,j} (perturbing one parameter affects only the local
    simplices in its support, avoiding mesh-wide simplex-boundary flips in fixed-step maps).
    Also evaluates eps / 2 on the same coordinates to bound FD truncation/rounding uncertainty."""
    th = theta.detach().clone().requires_grad_(True)
    out = fn(th)
    loss = (out * weights).sum()
    (grad,) = torch.autograd.grad(loss, th)
    grad_d = grad.detach().double()

    n_batch, n_params = theta.shape
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Pick coordinates with non-trivial gradient magnitude so relative error is well-conditioned
    flat_abs = grad_d.abs().reshape(-1).cpu()
    top_k = min(flat_abs.numel(), max(n_dirs * 4, 32))
    pool = torch.topk(flat_abs, top_k).indices
    perm = torch.randperm(pool.numel(), generator=gen)[: min(n_dirs, pool.numel())]
    chosen = pool[perm].tolist()

    w_d = weights.double()
    rel_errs = []
    half_diffs = []
    for flat_idx in chosen:
        b = flat_idx // n_params
        j = flat_idx % n_params
        pred = float(grad_d[b, j])
        d = torch.zeros_like(theta)
        d[b, j] = 1.0
        with torch.no_grad():
            y_up = fn(theta + eps * d).double()
            y_dn = fn(theta - eps * d).double()
            fd1 = float(((y_up - y_dn) * w_d).sum()) / (2.0 * eps)

            e2 = 0.5 * eps
            y_up2 = fn(theta + e2 * d).double()
            y_dn2 = fn(theta - e2 * d).double()
            fd2 = float(((y_up2 - y_dn2) * w_d).sum()) / (2.0 * e2)
        denom = max(abs(fd1), abs(pred), 1e-12)
        rel_errs.append(abs(pred - fd1) / denom)
        half_diffs.append(abs(fd1 - fd2) / denom)
    return {
        "eps": eps,
        "median_rel_err": float(torch.tensor(rel_errs).median()),
        "max_rel_err": float(max(rel_errs)),
        "median_fd_halving": float(torch.tensor(half_diffs).median()),
    }


def _eval_diffwarp(n_cells, n_points, batch, n_steps, device, step, dtype, strength, n_dirs):
    warp = SimplexWarp(tuple(n_cells), n_steps=n_steps, step=step, gradient="kernel")
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.rand(n_points, len(n_cells), dtype=dtype, generator=gen).to(device)
    theta = (strength * torch.randn(batch, warp.n_params, dtype=dtype, generator=gen)).to(device)
    weights = torch.randn(batch, n_points, len(n_cells), dtype=dtype, generator=gen).to(device)
    eps = 1e-6 if dtype == torch.float64 else 1e-3
    res = _central_fd_check(lambda th: warp(x, th), theta, weights, eps=eps, n_dirs=n_dirs)
    res.update(
        {
            "library": f"diffwarp ({step}, {str(dtype).split('.')[-1]})",
            "dim": len(n_cells),
            "cells": n_cells[0],
            "strength": strength,
            "dtype": str(dtype).split(".")[-1],
        }
    )
    return res


def _eval_fgcpab(fgcpab_dir, n_cells, n_points, batch, n_steps, strength, n_dirs):
    if fgcpab_dir not in sys.path:
        sys.path.insert(0, fgcpab_dir)
    from cpab import Cpab
    from cpab.pytorch.transformer import CPAB_transformer

    T = Cpab(list(n_cells), zero_boundary=True, volume_perservation=False, override=False)
    T.set_solver_params(nstepsolver=n_steps)
    gen = torch.Generator(device="cpu").manual_seed(0)
    x = torch.rand(n_points, len(n_cells), dtype=torch.float32, generator=gen).to("cuda")
    rows = x.T.contiguous()
    theta = (strength * torch.randn(batch, T.params.d, dtype=torch.float32, generator=gen)).to("cuda")
    weights = torch.randn(batch, n_points, len(n_cells), dtype=torch.float32, generator=gen).to("cuda")
    fn = lambda th: CPAB_transformer(rows, th, T.params).transpose(1, 2)
    res = _central_fd_check(fn, theta, weights, eps=1e-3, n_dirs=n_dirs)
    res.update(
        {
            "library": "FG-CPAB (float32)",
            "dim": len(n_cells),
            "cells": n_cells[0],
            "strength": strength,
            "dtype": "float32",
        }
    )
    return res


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--fgcpab", default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--dims", default="2,3")
    parser.add_argument("--cells2", default="2,10,30")
    parser.add_argument("--cells3", default="2,10,20")
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--dirs", type=int, default=8)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    dims = [int(d) for d in args.dims.split(",")]
    cells_by_dim = {
        2: [int(n) for n in args.cells2.split(",")],
        3: [int(n) for n in args.cells3.split(",")],
    }

    rows = []
    header = (
        f"Axis 4 Gradient Accuracy | torch {torch.__version__}, {args.device}, "
        f"{args.batch} maps x {args.points} points, {args.steps} steps, {args.dirs} directions"
    )
    lines = [
        header,
        "FD steps: float64 eps=1e-6 (halving 5e-7); float32 eps=1e-3 (halving 5e-4)",
        "",
        f"{'library':30s} {'dim':>3s} {'nc':>3s} {'str':>5s} {'eps':>7s} {'med_rel_err':>12s} {'max_rel_err':>12s} {'fd_halving':>12s}",
        "-" * 92,
    ]
    print("\n".join(lines), flush=True)

    for dim in dims:
        for nc in cells_by_dim[dim]:
            n_cells = (nc,) * dim
            for step in ("exp", "midpoint"):
                for dtype in (torch.float64, torch.float32):
                    r = _eval_diffwarp(n_cells, args.points, args.batch, args.steps, args.device, step, dtype, 0.1, args.dirs)
                    rows.append(r)
                    line = (
                        f"{r['library']:30s} {r['dim']:>2d}D {r['cells']:>3d} {r['strength']:>5.1f} "
                        f"{r['eps']:>7.1e} {r['median_rel_err']:>12.3e} {r['max_rel_err']:>12.3e} {r['median_fd_halving']:>12.3e}"
                    )
                    lines.append(line)
                    print(line, flush=True)
            if args.device == "cuda" and args.fgcpab:
                for strength in (1.0, 10.0):
                    r = _eval_fgcpab(args.fgcpab, n_cells, args.points, args.batch, args.steps, strength, args.dirs)
                    rows.append(r)
                    line = (
                        f"{r['library']:30s} {r['dim']:>2d}D {r['cells']:>3d} {r['strength']:>5.1f} "
                        f"{r['eps']:>7.1e} {r['median_rel_err']:>12.3e} {r['max_rel_err']:>12.3e} {r['median_fd_halving']:>12.3e}"
                    )
                    lines.append(line)
                    print(line, flush=True)

    text = _strip_home("\n".join(lines) + "\n")
    if args.out:
        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text)
        out_path.with_suffix(".json").write_text(json.dumps({"header": header, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
