"""Memory and compilation time.

    python benchmarks/measure_resources.py [cpu|mps|cuda] [compile]

MEMORY. Peak memory of one evaluation of each family, without a graph (inference) and with the
forward and backward passes of training. Every figure comes from a process of its own, so that
no measurement sees the memory of another. On the CPU it is the growth of the peak resident
memory of the process; on an NVIDIA GPU, the peak of the memory allocated by PyTorch; on the
Apple GPU, which keeps no peak, the memory its driver holds after the run.

COMPILE (with `compile`, on the CPU). What `torch.compile` costs and what it gives: the time of
the first call, which compiles, and the time of the calls after it, next to the plain module.

The output of one run is in benchmarks/results/.
"""
import json
import pathlib
import resource
import subprocess
import sys
import time

import torch

from diffwarp import ComposedWarp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp

RESULTS = pathlib.Path(__file__).parent / "results"
MIB = 2.0**20
UNEVEN = [0.0, 0.01, 0.03, 0.07, 0.15, 0.3, 0.5, 0.7, 0.85, 0.93, 0.97, 0.99, 1.0]

FAMILIES = {
    "CPA flow, 2 cells": lambda: CPAWarp(2),
    "CPA flow, 10 cells": lambda: CPAWarp(10),
    "CPA flow, 16 cells": lambda: CPAWarp(16),
    "CPA flow, 30 cells": lambda: CPAWarp(30),
    "CPA flow, 50 cells": lambda: CPAWarp(50),
    "CPA flow, 200 cells": lambda: CPAWarp(200),
    "CPA flow, 12 uneven cells": lambda: CPAWarp(vertices=UNEVEN),
    "CPA flow, 16 cells, periodic": lambda: CPAWarp(16, periodic=True),
    "two CPA flows composed, 16 cells": lambda: ComposedWarp([CPAWarp(16), CPAWarp(16)]),
    "CPA flow, 16 cells, gradient in closed form": lambda: CPAWarp(16, gradient="closed_form"),
    "CPA flow, 50 cells, gradient in closed form": lambda: CPAWarp(50, gradient="closed_form"),
    "CPA flow, 16 cells, periodic, gradient in closed form": lambda: CPAWarp(16, periodic=True, gradient="closed_form"),
    "two CPA flows composed, 16 cells, gradient in closed form": lambda: ComposedWarp([CPAWarp(16, gradient="closed_form"), CPAWarp(16, gradient="closed_form")]),
    "CPA flow, 16 cells, gradient in closed form, blocks of 1024 points": lambda: CPAWarp(16, gradient="closed_form", block_size=1024),
    "CPA flow, 16 cells, gradient in closed form, all the points at once": lambda: CPAWarp(16, gradient="closed_form", block_size=0),
    "CPA flow, 16 cells, compiled kernel": lambda: CPAWarp(16, gradient="kernel"),
    "CPA flow, 50 cells, compiled kernel": lambda: CPAWarp(50, gradient="kernel"),
    "CPA flow, 16 cells, periodic, compiled kernel": lambda: CPAWarp(16, periodic=True, gradient="kernel"),
    "piecewise linear, 16 segments": lambda: PiecewiseLinearWarp(16),
    "rational-quadratic spline, 5 bins": lambda: RationalQuadraticWarp(5),
    "CPA flow, RK4 50 steps, 16 cells": lambda: NumericCPAWarp(16, n_steps=50),
}
SIZES = [(32, 1000), (16, 125000)]  # (batch, points); the second one is the size used by FG-CPAB


def peak_resident():
    """Peak resident memory of this process so far, in bytes (macOS reports bytes, Linux KiB)."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def memory_of(run, device):
    """Bytes that `run` needs on top of what the process already holds."""
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        run()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - before
    if device == "mps":
        torch.mps.synchronize()
        before = torch.mps.driver_allocated_memory()
        run()
        torch.mps.synchronize()
        return torch.mps.driver_allocated_memory() - before
    before = peak_resident()
    run()
    return max(0, peak_resident() - before)


def one(family, n_batch, n_points, training, device):
    """Runs in a process of its own: one evaluation at a small size first, so that what is
    measured is the evaluation and not what PyTorch loads the first time it is used."""
    torch.manual_seed(0)
    warp = FAMILIES[family]().to(device)
    small = (0.3 * torch.randn(n_batch, warp.n_params, device=device)).requires_grad_(training)
    theta = (0.3 * torch.randn(n_batch, warp.n_params, device=device)).requires_grad_(training)

    def run(points, params):
        x = warp.grid(points, device=device)
        if training:
            warp(x, params).sum().backward()
            params.grad = None
        else:
            with torch.no_grad():
                warp(x, params)

    run(64, small)
    return memory_of(lambda: run(n_points, theta), device)


def measure_memory(device):
    rows = []
    for n_batch, n_points in SIZES:
        for family in FAMILIES:
            if n_batch * n_points > 1e6 and "RK4" in family and device == "cpu":
                continue  # minutes on a CPU for a figure that the smaller size already gives
            if "kernel" in family and device == "mps":
                continue  # there is no kernel for the Apple GPU
            row = {"family": family, "batch": n_batch, "points": n_points}
            for training in (False, True):
                command = [sys.executable, __file__, "--one", json.dumps([family, n_batch, n_points, training, device])]
                done = subprocess.run(command, capture_output=True, text=True)
                if done.returncode:
                    raise RuntimeError(done.stderr[-2000:])
                row["training" if training else "inference"] = float(done.stdout.strip().splitlines()[-1])
            rows.append(row)
    return rows


def best(fn, reps):
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times)


def measure_compile():
    rows = []
    for n_batch, n_points in [(32, 1000), (16, 20000)]:
        torch.manual_seed(0)
        warp = CPAWarp(16)
        x = warp.grid(n_points)
        theta = (0.3 * torch.randn(n_batch, warp.n_params)).requires_grad_()

        def both(module, params=theta, points=x):
            module(points, params).sum().backward()
            params.grad = None

        row = {"batch": n_batch, "points": n_points}
        for _ in range(3):
            both(warp)
        row["plain forward"] = best(lambda: warp(x, theta), 20)
        row["plain both"] = best(lambda: both(warp), 20)
        compiled = torch.compile(warp)
        start = time.perf_counter()
        compiled(x, theta)
        row["first forward"] = 1e3 * (time.perf_counter() - start)
        start = time.perf_counter()
        both(compiled)
        row["first both"] = 1e3 * (time.perf_counter() - start)
        row["compiled forward"] = best(lambda: compiled(x, theta), 20)
        row["compiled both"] = best(lambda: both(compiled), 20)
        # Another batch size: whether the compiled code is reused or compiled again
        other = (0.3 * torch.randn(n_batch + 3, warp.n_params)).requires_grad_()
        start = time.perf_counter()
        both(compiled, other)
        row["first both, another batch size"] = 1e3 * (time.perf_counter() - start)
        rows.append(row)
    return rows


def table(header, rows):
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    lines = ["  ".join(str(cell).ljust(width) for cell, width in zip(line, widths)) for line in (header, *rows)]
    return "\n".join([lines[0], "  ".join("-" * width for width in widths), *lines[1:]])


def main():
    device = next((name for name in ("cpu", "mps", "cuda") if name in sys.argv[1:]), "cpu")
    report = ["torch %s, %s, %d CPU threads, float32" % (torch.__version__, device, torch.get_num_threads()), ""]
    memory = measure_memory(device)
    what = {"cpu": "growth of the peak resident memory", "cuda": "peak memory allocated by PyTorch", "mps": "memory held by the driver after the run"}[device]
    report += ["MEMORY, MiB (%s): inference / training" % what]
    for n_batch, n_points in SIZES:
        result = 4 * n_batch * n_points / MIB
        report += ["", "batch %d x %d points; the result alone takes %.1f MiB" % (n_batch, n_points, result)]
        rows = [(r["family"], "%.1f" % (r["inference"] / MIB), "%.1f" % (r["training"] / MIB), "%.0f" % (r["training"] / MIB / result)) for r in memory if (r["batch"], r["points"]) == (n_batch, n_points)]
        report += [table(("family", "inference", "training", "training / result"), rows)]
    results = {"torch": torch.__version__, "device": device, "memory": memory}
    if "compile" in sys.argv[1:]:
        compiled = measure_compile()
        results["compile"] = compiled
        report += ["", "COMPILE: torch.compile of CPAWarp(16) on the CPU, milliseconds (forward / forward+backward)"]
        rows = [
            (
                "%d x %d" % (r["batch"], r["points"]),
                "%.2f / %.2f" % (r["plain forward"], r["plain both"]),
                "%.0f / %.0f" % (r["first forward"], r["first both"]),
                "%.2f / %.2f" % (r["compiled forward"], r["compiled both"]),
                "%.0f" % r["first both, another batch size"],
            )
            for r in compiled
        ]
        report += [table(("batch x points", "plain", "first call (compiles)", "compiled", "first call, another batch size"), rows)]
    text = "\n".join(report)
    print(text)
    RESULTS.mkdir(exist_ok=True)
    suffix = "" if device == "cpu" else "_" + device
    (RESULTS / ("measure_resources%s.txt" % suffix)).write_text(text + "\n")
    (RESULTS / ("measure_resources%s.json" % suffix)).write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    if "--one" in sys.argv:
        print(one(*json.loads(sys.argv[sys.argv.index("--one") + 1])))
    else:
        main()
