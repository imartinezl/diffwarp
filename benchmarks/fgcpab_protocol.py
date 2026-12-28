"""The 1D measurement of the FG-CPAB paper (arXiv 2610.34766, appendix A), on this machine.

    python benchmarks/fgcpab_protocol.py [cpu|mps|cuda] [--difw DIR] [--libcpab DIR] [--fgcpab DIR]
                                         [--cells 2,5,10,20,30,40,50] [--points 125000] [--batch 16]
                                         [--budget 20] [--compile] [--only "name;name"] [--tag _x]

Protocol of the paper: 16 maps of 125,000 points, float32, the number of cells growing from 2 to
50; the forward latency, the gradient latency (`loss.backward()` alone, with loss = output.sum())
and the peak memory, each the mean of 50 runs after 10 warm-ups. Here:

- every (implementation, number of cells) runs in two processes of its own, one for the times
  and one for the memory;
- the runs are fewer when one takes long: as many as fit in `--budget` seconds, at least 3;
- memory is that of one forward and backward pass, after a pass on a few points that loads what
  the first use loads: on an NVIDIA GPU the peak allocated by PyTorch, on the CPU the growth of
  the peak resident memory of the process. It is not given for the compiled module, where it
  would be that of the compiler, nor for the check against difw;
- with `--only`, the implementations named are measured and the rows of the others are kept
  from the results that are already there;
- each library draws its own parameters from a standard normal, as its `sample_transformation`
  does. They do not mean the same field in different libraries, so "diffwarp, fields of difw"
  repeats diffwarp on exactly the maps that difw computes, and checks that the two agree.

The other libraries are imported from the folders given (clones of their repositories); a
library that is not given, or that does not run on the device, is left out. libcpab is from
2020: three names it uses no longer exist (scipy.transpose, scipy.compress, torch.solve) and
are provided here before importing it, with their current equivalents; its files are not
changed. FG-CPAB runs only on an NVIDIA GPU.
"""
import argparse
import json
import pathlib
import resource
import subprocess
import sys
import time
import types

import torch

RESULTS = pathlib.Path(__file__).parent / "results"
MIB = 2.0**20


def diffwarp_maps(n_cells, n_points, device, args, compiled=False, **options):
    from diffwarp import CPAWarp

    warp = CPAWarp(n_cells, **options).to(device)
    grid = warp.grid(n_points, device=device)
    module = torch.compile(warp) if compiled else warp
    return (lambda batch: torch.randn(batch, warp.n_params, device=device)), (lambda theta: module(grid, theta)), ""


def diffwarp_closed_form_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="closed_form")


def diffwarp_closed_form_one_block_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="closed_form", block_size=0)


def diffwarp_kernel_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="kernel")


def diffwarp_kernel_unchecked_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="kernel", validate=False)


def diffwarp_compiled_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, compiled=True)


def _difw(n_cells, device, args):
    sys.path.insert(0, args["difw"])
    import difw
    from difw.backend.pytorch import transformer

    T = difw.Cpab(n_cells, backend="pytorch", device="gpu" if device == "cuda" else "cpu", zero_boundary=True)
    status = getattr(transformer, "compiled_status", lambda: {})()
    compiled = status.get("gpu" if device == "cuda" else "cpu", getattr(transformer, "_gpu_success" if device == "cuda" else "_cpu_success", None))
    return T, "compiled extension" if compiled else "pure PyTorch path: its extension did not compile"


def difw_maps(n_cells, n_points, device, args):
    T, note = _difw(n_cells, device, args)
    grid = T.uniform_meshgrid(n_points)
    return (lambda batch: T.sample_transformation(batch)), (lambda theta: T.transform_grid(grid, theta)), note


def diffwarp_on_difw_fields(n_cells, n_points, device, args):
    from diffwarp import CPAWarp, basis_from_affine

    T, _ = _difw(n_cells, device, args)
    # The basis of difw is in float32: its fields are continuous to that precision
    warp = CPAWarp(n_cells, basis=basis_from_affine(torch.as_tensor(T.params.B).double().cpu(), atol=1e-5)).float().to(device)
    grid = warp.grid(n_points, device=device)
    theta = T.sample_transformation(4)
    difference = float((warp(grid, theta) - T.transform_grid(T.uniform_meshgrid(n_points), theta)).abs().max())
    assert difference < 1e-3, "diffwarp and difw differ by %g" % difference
    return (lambda batch: T.sample_transformation(batch)), (lambda theta: warp(grid, theta)), "largest difference with difw %.0e" % difference


def import_libcpab(folder, device):
    """Its class `Cpab`, and whether its extension compiled for the device. The three names
    that it uses and no longer exist are provided before importing it."""
    import numpy
    import scipy

    scipy.transpose, scipy.compress = numpy.transpose, numpy.compress
    torch.solve = lambda B, A: (torch.linalg.solve(A, B), None)
    if "tqdm" not in sys.modules:
        try:
            import tqdm  # noqa: F401
        except ImportError:
            sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda iterable, **kwargs: iterable)
    sys.path.insert(0, folder)
    from libcpab import Cpab
    from libcpab.pytorch import transformer

    compiled = transformer._gpu_succes if device == "cuda" else transformer._cpu_succes
    return Cpab, "compiled extension" if compiled else "pure PyTorch path: its extension did not compile"


def libcpab_maps(n_cells, n_points, device, args):
    Cpab, note = import_libcpab(args["libcpab"], device)
    T = Cpab([n_cells], backend="pytorch", device="gpu" if device == "cuda" else "cpu", zero_boundary=True)
    T.set_solver_params(nstepsolver=50)
    grid = T.uniform_meshgrid([n_points])
    return (lambda batch: T.sample_transformation(batch)), (lambda theta: T.transform_grid(grid, theta)), note


def fgcpab_maps(n_cells, n_points, device, args, zero_boundary=True, volume_perservation=False):
    sys.path.insert(0, args["fgcpab"])
    from cpab import Cpab
    from cpab.pytorch.transformer import CPAB_transformer

    T = Cpab([n_cells], zero_boundary=zero_boundary, volume_perservation=volume_perservation, override=False)
    T.set_solver_params(nstepsolver=50)
    points = torch.linspace(0, 1, n_points, device="cuda")[None].contiguous()
    return (lambda batch: T.sample_transformation(batch)), (lambda theta: CPAB_transformer(points, theta, T.params)), ""


def fgcpab_script_defaults(n_cells, n_points, device, args):
    # What benchmarks/benchmark_transformer.py of its repository builds: free ends and volume
    # preservation, which in one dimension leaves the translations only
    return fgcpab_maps(n_cells, n_points, device, args, zero_boundary=False, volume_perservation=True)


IMPLEMENTATIONS = {  # name: (builder, option it needs, devices)
    "diffwarp": (diffwarp_maps, None, ("cpu", "mps", "cuda")),
    "diffwarp, gradient in closed form": (diffwarp_closed_form_maps, None, ("cpu", "mps", "cuda")),
    "diffwarp, gradient in closed form, all the points at once": (diffwarp_closed_form_one_block_maps, None, ("cpu", "mps", "cuda")),
    "diffwarp, compiled kernel": (diffwarp_kernel_maps, None, ("cpu", "cuda")),
    "diffwarp, compiled kernel, inputs not checked": (diffwarp_kernel_unchecked_maps, None, ("cpu", "cuda")),
    "diffwarp + torch.compile": (diffwarp_compiled_maps, "compile", ("cpu", "cuda")),
    "diffwarp, fields of difw": (diffwarp_on_difw_fields, "difw", ("cpu", "cuda")),
    "difw": (difw_maps, "difw", ("cpu", "cuda")),
    "libcpab": (libcpab_maps, "libcpab", ("cpu", "cuda")),
    "FG-CPAB": (fgcpab_maps, "fgcpab", ("cuda",)),
    "FG-CPAB, defaults of its script": (fgcpab_script_defaults, "fgcpab", ("cuda",)),
}


# Not measured: the memory of the compiler, and that of the check against difw
NO_MEMORY = ("diffwarp + torch.compile", "diffwarp, fields of difw")


def peak_resident():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else 1024 * peak


def one(name, n_cells, n_points, batch, device, budget, args, what, implementations=None, first_cells=None):
    """One implementation and one number of cells, in a process of its own: its times, or
    (`what` == "memory") its memory. `implementations` is the table that has it, this one's
    by default. The memory is what a forward and a backward pass add to the peak left by a
    first pass with 256 points, which loads what the first use loads; `first_cells` are the
    cells of that first pass, `n_cells` by default."""
    torch.manual_seed(0)
    build = (implementations or IMPLEMENTATIONS)[name][0]
    sync = torch.cuda.synchronize if device == "cuda" else torch.mps.synchronize if device == "mps" else (lambda: None)

    def gradient(forward, theta):
        theta = theta.clone().detach().requires_grad_(True)
        loss = forward(theta).sum()
        sync()
        start = time.perf_counter()
        loss.backward()
        sync()
        return time.perf_counter() - start

    if what == "memory":
        make_theta, forward, _ = build(first_cells or n_cells, 256, device, args)  # loads what the first use loads
        gradient(forward, make_theta(batch))
        make_theta, forward, _ = build(n_cells, n_points, device, args)
        theta = make_theta(batch)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            gradient(forward, theta)
            return {"memory_mib": (torch.cuda.max_memory_allocated() - before) / MIB}
        if device == "mps":
            return {"memory_mib": float("nan")}  # the Apple GPU keeps no peak
        before = peak_resident()
        gradient(forward, theta)
        return {"memory_mib": max(0, peak_resident() - before) / MIB}

    make_theta, forward, note = build(n_cells, n_points, device, args)
    theta = make_theta(batch)

    def timed_forward():
        sync()
        start = time.perf_counter()
        forward(theta)
        sync()
        return time.perf_counter() - start

    if "compile" in name:  # the first calls compile (torch.compile, or the kernel the first time it is used)
        for _ in range(2):
            timed_forward(), gradient(forward, theta)
    first = timed_forward() + gradient(forward, theta)
    runs = int(min(50, max(3, budget / max(first, 1e-9))))
    warm_ups = min(10, max(1, runs // 5))
    result = {"note": note, "runs": runs}
    for label, step in (("forward", timed_forward), ("gradient", lambda: gradient(forward, theta))):
        for _ in range(warm_ups):
            step()
        times = torch.tensor([step() for _ in range(runs)], dtype=torch.float64)
        result[label + "_ms"] = 1e3 * float(times.mean())
        result[label + "_std_ms"] = 1e3 * float(times.std()) if runs > 1 else 0.0
    return result


def end_of(stderr):
    """The end of what a failed process wrote, as the results keep it: without the home folder
    of who ran it, which the paths of a traceback carry."""
    return stderr[-3000:].replace(str(pathlib.Path.home()), "~")


def table(header, rows):
    widths = [max(len(str(cell)) for cell in column) for column in zip(header, *rows)]
    lines = ["  ".join(str(cell).ljust(width) for cell, width in zip(line, widths)) for line in (header, *rows)]
    return "\n".join([lines[0], "  ".join("-" * width for width in widths), *lines[1:]])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--difw")
    parser.add_argument("--libcpab")
    parser.add_argument("--fgcpab")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--cells", default="2,5,10,20,30,40,50")
    parser.add_argument("--points", type=int, default=125000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--budget", type=float, default=20.0, help="seconds of timed runs per figure")
    parser.add_argument("--only", help="names of implementations, separated by ';'")
    parser.add_argument("--tag", default="", help="added to the names of the files with the results")
    options = parser.parse_args()
    args = {"difw": options.difw, "libcpab": options.libcpab, "fgcpab": options.fgcpab, "compile": options.compile}
    cells = [int(n) for n in options.cells.split(",")]
    names = [
        name
        for name, (_, needs, devices) in IMPLEMENTATIONS.items()
        if (needs is None or args[needs]) and options.device in devices and (not options.only or name in options.only.split(";"))
    ]
    header = "torch %s, %s, %d CPU threads, float32, %d maps x %d points" % (torch.__version__, options.device, torch.get_num_threads(), options.batch, options.points)
    print(header, flush=True)
    stem = "fgcpab_protocol_%s%s" % (options.device, options.tag)
    results, failures = [], []
    if options.only and (RESULTS / (stem + ".json")).exists():  # the rows of the other implementations stay
        kept = json.loads((RESULTS / (stem + ".json")).read_text())
        if kept["header"] != header:
            raise SystemExit("the results in %s.json are of another setting:\n  %s" % (stem, kept["header"]))
        results = [r for r in kept["results"] if r["implementation"] not in names]
        failures = [f for f in kept["failures"] if f["implementation"] not in names]
    for name in names:
        for n_cells in cells:
            row = {"implementation": name, "cells": n_cells}
            for what in ("times", "memory"):
                if what == "memory" and name in NO_MEMORY:
                    row["memory_mib"] = float("nan")
                    continue
                command = [sys.executable, __file__, "--one", json.dumps([name, n_cells, options.points, options.batch, options.device, options.budget, args, what])]
                done = subprocess.run(command, capture_output=True, text=True)
                if done.returncode:
                    said = end_of(done.stderr)
                    error = (said.strip().splitlines() or ["no message"])[-1]
                    failures.append({"implementation": name, "cells": n_cells, "error": error, "stderr": said})
                    print("%-58s %3d cells  FAILED: %s" % (name, n_cells, error), flush=True)
                    break
                row.update(json.loads(done.stdout.strip().splitlines()[-1]))
            else:
                results.append(row)
                print("%-58s %3d cells  forward %9.2f ms  gradient %9.2f ms  memory %8.1f MiB  (%d runs) %s" % (name, n_cells, row["forward_ms"], row["gradient_ms"], row["memory_mib"], row["runs"], row["note"]), flush=True)
    names = [name for name in IMPLEMENTATIONS if any(r["implementation"] == name for r in results + failures)]
    cells = sorted({r["cells"] for r in results + failures})

    report = [header, ""]
    for label, key, form in (("FORWARD, ms", "forward_ms", "%.2f"), ("GRADIENT (backward alone), ms", "gradient_ms", "%.2f"), ("MEMORY of forward and backward, MiB", "memory_mib", "%.1f")):
        rows = []
        for name in names:
            by_cells = {r["cells"]: r for r in results if r["implementation"] == name}
            rows.append([name] + [form % by_cells[n][key] if n in by_cells and by_cells[n][key] == by_cells[n][key] else "-" for n in cells])
        report += [label, table(["cells"] + [str(n) for n in cells], rows), ""]
    report += ["The result alone takes %.2f MiB." % (4 * options.batch * options.points / MIB), ""]
    notes = sorted({"%s: %s" % (r["implementation"], r["note"]) for r in results if r["note"]})
    report += ["Notes:"] + ["  " + note for note in notes] + ["  %s, %d cells: failed (%s)" % (f["implementation"], f["cells"], f["error"]) for f in failures]
    fewer = sorted({"%s (%d)" % (r["implementation"], r["runs"]) for r in results if r["runs"] < 50})
    if fewer:
        report += ["  fewer than 50 runs, the fewest in brackets: " + ", ".join(fewer)]
    text = "\n".join(report)
    print("\n" + text)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / (stem + ".txt")).write_text(text + "\n")
    (RESULTS / (stem + ".json")).write_text(json.dumps({"header": header, "results": results, "failures": failures}, indent=1) + "\n")


if __name__ == "__main__":
    if "--one" in sys.argv:
        print(json.dumps(one(*json.loads(sys.argv[sys.argv.index("--one") + 1]))))
    else:
        main()
