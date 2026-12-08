"""Timings of CPAWarp, and of difw on the same fields when difw is importable.

    python benchmarks/bench_cpa.py [mps] [compile]

`mps` adds the Apple GPU and `compile` adds torch.compile on the CPU. Each figure is the best of
several runs, in milliseconds, float32, one grid shared by the batch. "forward" builds the
autograd graph, as in training; "both" is forward plus backward to the parameters.
"""
import sys
import time

import torch

from diffwarp import CPAWarp, basis_from_affine

try:
    import difw
except ImportError:
    difw = None

SIZES = [  # (n_batch, n_points, cells)
    (32, 1000, 16),
    (1024, 500, 16),
    (16, 20000, 16),
    (16, 125000, 16),
    (32, 1000, 64),
    (16, 20000, 64),
]


def best(fn, reps, sync=None):
    for _ in range(2):
        fn()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times)


def measure(forward, theta, reps, sync=None):
    def both():
        forward(theta).sum().backward()
        theta.grad = None

    return best(lambda: forward(theta), reps, sync), best(both, reps, sync)


def main():
    use_mps = "mps" in sys.argv and torch.backends.mps.is_available()
    use_compile = "compile" in sys.argv
    print("torch %s, %d CPU threads, Apple GPU %s, difw %s" % (torch.__version__, torch.get_num_threads(), use_mps, difw is not None))
    print("%-26s %-24s %10s %10s" % ("batch x points, cells", "implementation", "forward", "both"))
    for n_batch, n_points, nc in SIZES:
        reps = 20 if n_batch * n_points < 1e6 else 6
        torch.manual_seed(0)
        rows = []
        if difw is not None:  # same basis and parameters for both libraries
            T = difw.Cpab(nc, backend="pytorch")
            warp = CPAWarp(nc, basis=basis_from_affine(T.params.B)).float()
            grid = torch.linspace(0, 1, n_points)
            theta = (0.5 * torch.randn(n_batch, warp.n_params)).requires_grad_()
            for name, use_slow in (("difw loop (tensors)", True), ("difw C++ (1 thread)", False)):
                T.params.use_slow = use_slow
                rows.append((name,) + measure(lambda th: T.transform_grid(grid, th), theta, reps))
            difference = (warp(grid, theta) - T.transform_grid(grid, theta)).abs().max()
            assert difference < 1e-4, "diffwarp and difw differ by %g" % difference
        else:
            warp = CPAWarp(nc)
            grid = warp.grid(n_points)
            theta = (0.5 * torch.randn(n_batch, warp.n_params)).requires_grad_()
        rows.append(("diffwarp",) + measure(lambda th: warp(grid, th), theta, reps))
        if use_compile:
            compiled = torch.compile(warp)
            rows.append(("diffwarp + torch.compile",) + measure(lambda th: compiled(grid, th), theta, reps))
        if use_mps:
            gpu = CPAWarp(nc, basis=warp.basis).to("mps")
            grid_gpu, theta_gpu = grid.to("mps"), theta.detach().to("mps").requires_grad_()
            rows.append(("diffwarp (Apple GPU)",) + measure(lambda th: gpu(grid_gpu, th), theta_gpu, reps, torch.mps.synchronize))

        label = "%d x %d, %d" % (n_batch, n_points, nc)
        for name, forward, both in rows:
            print("%-26s %-24s %10.2f %10.2f" % (label, name, forward, both))
            label = ""


if __name__ == "__main__":
    main()
