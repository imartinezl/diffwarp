"""Where the time of one forward and one backward pass goes, on an NVIDIA GPU.

    python benchmarks/perf_profile.py --fgcpab DIR --out FILE.json [--impl diffwarp|fgcpab] [--rounds 30]

For each case of the FG-CPAB protocol (16 maps x 125,000 points, float32, 50 steps): the wall
time of the forward pass and of `loss.backward()` (median of `--rounds`, synchronised as in
`fgcpab_protocol.py`), and from one profiled pass with `torch.profiler`: the summed time of
the GPU kernels by name, the number of launches, the time of memory copies and sets, and the
wall time on the host. Host overhead = wall - time the GPU was busy, roughly (kernels do not
overlap here: one stream).

The implementation is whichever `diffwarp` is on the path (run it once per variant, with
PYTHONPATH and TORCH_EXTENSIONS_DIR of its own), or FG-CPAB with `--impl fgcpab`.
"""
import argparse
import json
import statistics
import time

import torch
from torch.profiler import ProfilerActivity, profile

import fgcpab_protocol as one_d
import fgcpab_protocol_nd as nd

CASES = [(1, 2), (1, 10), (1, 50), (2, 2), (2, 10), (2, 30), (3, 2), (3, 10), (3, 20)]


def build(impl, dims, cells, args):
    if dims == 1:
        name = "FG-CPAB" if impl == "fgcpab" else "diffwarp, compiled kernel"
        return one_d.IMPLEMENTATIONS[name][0](cells, 125000, "cuda", args)[:2]
    name = "FG-CPAB" if impl == "fgcpab" else "diffwarp, compiled kernel"
    return nd.IMPLEMENTATIONS[name][0]([cells] * dims, 125000, "cuda", args)[:2]


def wall(fn, rounds):
    times = []
    for _ in range(rounds):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return statistics.median(times)


def breakdown(fn):
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        host_ms = 1e3 * (time.perf_counter() - start)
    kernels, copies, launches = {}, 0.0, 0
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        ms = event.device_time / 1e3 if hasattr(event, "device_time") else event.cuda_time / 1e3
        if "Memcpy" in event.name or "Memset" in event.name:
            copies += ms
            continue
        launches += 1
        kernels[event.name[:90]] = kernels.get(event.name[:90], 0.0) + ms
    syncs = sum(1 for e in prof.events() if e.name in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMemcpyAsync"))
    gpu = sum(kernels.values()) + copies
    top = sorted(kernels.items(), key=lambda kv: -kv[1])[:8]
    return {"wall_ms": host_ms, "kernel_ms": sum(kernels.values()), "copy_ms": copies, "launches": launches,
            "host_overhead_ms": max(0.0, host_ms - gpu), "sync_calls": syncs, "top": top}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fgcpab")
    parser.add_argument("--impl", default="diffwarp", choices=["diffwarp", "fgcpab"])
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--cases", default=None, help="e.g. 1:10,3:20")
    parser.add_argument("--out", required=True)
    options = parser.parse_args()
    args = {"fgcpab": options.fgcpab, "steps": 50, "libcpab": None, "difw": None, "compile": None}
    cases = CASES if not options.cases else [tuple(int(v) for v in c.split(":")) for c in options.cases.split(",")]
    rows = []
    for dims, cells in cases:
        torch.manual_seed(0)
        make_theta, forward = build(options.impl, dims, cells, args)
        theta = make_theta(16)
        if theta.requires_grad:
            theta = theta.detach()

        def fwd():
            forward(theta)

        def bwd_prep():
            th = theta.clone().requires_grad_(True)
            loss = forward(th).sum()
            return loss

        def bwd_timed():
            loss = bwd_prep()
            torch.cuda.synchronize()
            start = time.perf_counter()
            loss.backward()
            torch.cuda.synchronize()
            return 1e3 * (time.perf_counter() - start)

        for _ in range(5):
            fwd(), bwd_timed()
        row = {"impl": options.impl, "dims": dims, "cells": cells, "forward_ms": wall(fwd, options.rounds),
               "backward_ms": statistics.median(bwd_timed() for _ in range(options.rounds))}
        row["forward"] = breakdown(fwd)
        loss = bwd_prep()
        row["backward"] = breakdown(loss.backward)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        bwd_prep().backward()
        row["memory_mib"] = (torch.cuda.max_memory_allocated() - before) / 2**20
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("impl", "dims", "cells", "forward_ms", "backward_ms", "memory_mib")}), flush=True)
    with open(options.out, "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
