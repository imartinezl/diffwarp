"""The 2D and 3D measurement of FG-CPAB (the figure of its README), on this machine.

    python benchmarks/fgcpab_protocol_nd.py [cpu|mps|cuda] [--fgcpab DIR] [--libcpab DIR] [--dims 2,3]
                                            [--cells2 2,5,10,20,30] [--cells3 2,5,10,20] [--points 125000]
                                            [--batch 16] [--steps 50] [--budget 20] [--only "name;name"] [--tag _x]
                                            [--memory-again]

Protocol of that figure: 16 maps of 125,000 points, float32, 50 steps, the number of cells along
each axis growing; the forward latency, the gradient latency (`loss.backward()` alone, with
loss = output.sum()) and the peak memory. Measured as in `fgcpab_protocol.py`: every
(implementation, size) in two processes of its own, as many runs as fit in `--budget` seconds
(50 at most, 3 at least), the memory that of one forward and backward pass. Here:

- the memory is what that pass adds to the peak of a first one on 2 cells along each axis with
  256 points. In `fgcpab_protocol.py` the first pass has the cells of the one measured; here
  what is kept per piece grows with the mesh (the tables of the steps of diffwarp, 16 x 40,000
  of them in the finest mesh in space), and that would leave it out. `--memory-again` keeps
  the times of the results file and measures the memory alone;

- the points are drawn once, uniform in the square or the cube, and shared by the maps;
- each library draws its own parameters, and they do not mean the same field. FG-CPAB and
  libcpab draw theirs from a standard normal, as their `sample_transformation` does; the
  columns of the basis of FG-CPAB have norm one, which makes its fields weak (a point moves a
  tenth of the side at most, and less the finer the mesh). The parameters of diffwarp are the
  velocities at the vertices themselves, drawn here from a normal of deviation `STRENGTH`,
  0.1: a point moves about a twentieth of the side whatever the mesh. "diffwarp, compiled kernel,
  fields of FG-CPAB" takes the steps of diffwarp on exactly the fields that FG-CPAB draws:
  the two meshes are the same piece by piece (it is checked), so the field of one is given
  to the other by its values at the vertices. That row also says how far the two maps and
  the two gradients are, on those fields and on fields ten times stronger;
- FG-CPAB is built with zero_boundary=True, as in the example of its README: its basis then
  needs no singular value decomposition, which the defaults of its script do;
- libcpab is measured up to the size where its basis, a dense singular value decomposition,
  can be built here: 10 cells along each axis in 2D and 5 in 3D.

The other libraries are imported from the folders given (clones of their repositories), as in
`fgcpab_protocol.py`. FG-CPAB runs only on an NVIDIA GPU.
"""
import argparse
import json
import subprocess
import sys

import torch

import fgcpab_protocol as protocol

LIBCPAB_LARGEST = {2: 10, 3: 5}
STRENGTH = 0.1  # the deviation of the velocities at the vertices in the rows of diffwarp


def points_for(n_cells, n_points, device):
    """[n_points, d], the same for every implementation."""
    return torch.rand(n_points, len(n_cells), generator=torch.Generator().manual_seed(0)).to(device)


def diffwarp_maps(n_cells, n_points, device, args, **options):
    from diffwarp import SimplexWarp

    warp = SimplexWarp(tuple(n_cells), n_steps=args["steps"], **options)
    x = points_for(n_cells, n_points, device)
    return (lambda batch: STRENGTH * torch.randn(batch, warp.n_params, device=device)), (lambda theta: warp(x, theta)), ""


def diffwarp_kernel_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="kernel")


def diffwarp_kernel_unchecked_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="kernel", validate=False)


def diffwarp_kernel_midpoint_maps(n_cells, n_points, device, args):
    return diffwarp_maps(n_cells, n_points, device, args, gradient="kernel", step="midpoint")


def _fgcpab(n_cells, n_points, args):
    sys.path.insert(0, args["fgcpab"])
    from cpab import Cpab
    from cpab.pytorch.transformer import CPAB_transformer

    T = Cpab(list(n_cells), zero_boundary=True, volume_perservation=False, override=False)
    T.set_solver_params(nstepsolver=args["steps"])
    x = points_for(n_cells, n_points, "cuda")
    rows = x.T.contiguous()  # its points are [d, n_points]
    # Standard normal, as its sample_transformation draws them, without the covariance matrix
    return T, x, (lambda batch: torch.randn(batch, T.params.d, device="cuda")), (lambda theta: CPAB_transformer(rows, theta, T.params))


def fgcpab_maps(n_cells, n_points, device, args):
    _, _, make_theta, forward = _fgcpab(n_cells, n_points, args)
    return make_theta, forward, ""


def diffwarp_on_fgcpab_fields(n_cells, n_points, device, args):
    import numpy

    from diffwarp.simplex import _locate, simplex_flow, simplex_mesh

    T, x, make_theta, theirs = _fgcpab(n_cells, n_points, args)
    n_cells = tuple(n_cells)
    d, n_pieces = len(n_cells), int(T.params.nC)
    mesh = simplex_mesh(n_cells, torch.float32, device)
    # The piece of diffwarp that each cell of FG-CPAB is: the one that has its centre
    corners = torch.as_tensor(numpy.asarray(T.tesselation.verts, dtype=numpy.float64))  # [cells, d + 1, d + 1]
    mine = _locate(corners[:, :, :d].mean(1), n_cells)[0]
    assert sorted(mine.tolist()) == list(range(n_pieces)), "the mesh of FG-CPAB is not that of diffwarp"
    cell = torch.empty(n_pieces, dtype=torch.long)
    cell[mine] = torch.arange(n_pieces)
    cell = cell.to(device)
    basis = T.params.basis.tocoo()
    basis = torch.sparse_coo_tensor(numpy.vstack([basis.row, basis.col]), basis.data, basis.shape, dtype=torch.float32, device=device).coalesce()
    at = torch.cat([mesh.vertices, torch.ones(len(mesh.vertices), 1, device=device)], -1)[mesh.cells]  # [pieces, d + 1, d + 1]
    index = mesh.cells.reshape(-1)
    times = torch.zeros(len(mesh.vertices), device=device).index_add_(0, index, torch.ones(len(index), device=device))

    def velocities(theta):
        """[n_batch, n_vertices, d]: its field at the vertices, the mean over the pieces around each."""
        affine = torch.sparse.mm(basis, theta.T).T.reshape(len(theta), n_pieces, d, d + 1)[:, cell]
        values = torch.einsum("bcij,ckj->bcki", affine, at).reshape(len(theta), -1, d)
        return torch.zeros(len(theta), len(times), d, device=device).index_add_(1, index, values) / times[:, None]

    def forward(theta, step="exp"):
        return simplex_flow(x.expand(len(theta), -1, -1), velocities(theta), n_cells, n_steps=args["steps"], step=step, gradient="kernel")

    notes = []
    weights = torch.randn(4, n_points, d, generator=torch.Generator().manual_seed(1)).to(device)
    for strength in (1, 10):
        theta = strength * make_theta(4)
        ours, its = forward(theta), theirs(theta).transpose(1, 2)
        apart = (ours - its).abs().amax(-1).flatten()
        moved = float((its - x).abs().amax(-1).mean())
        gradients = {}
        for label, run in (("FG-CPAB", lambda th: theirs(th).transpose(1, 2)), ("exp", forward), ("midpoint", lambda th: forward(th, "midpoint"))):
            th = theta.clone().requires_grad_(True)
            (gradients[label],) = torch.autograd.grad((run(th) * weights).sum(), th)
        off = {label: float((gradients[label] - gradients["FG-CPAB"]).norm() / gradients["FG-CPAB"].norm()) for label in ("exp", "midpoint")}
        notes.append(
            "fields x%d (a point moves %.2g): maps apart %.0e in the median, %.0e at most, %.2g%% of the points by more than 1e-4; "
            "gradient %.0e from that of FG-CPAB, %.0e with midpoint steps"
            % (strength, moved, float(apart.median()), float(apart.max()), 100 * float((apart > 1e-4).float().mean()), off["exp"], off["midpoint"])
        )
        assert float(apart.median()) < 1e-4, "diffwarp and FG-CPAB differ: " + notes[-1]
    return make_theta, forward, "; ".join(notes)


def libcpab_maps(n_cells, n_points, device, args):
    if n_cells[0] > LIBCPAB_LARGEST[len(n_cells)]:
        raise SystemExit("its basis is not built here beyond %d cells along each axis" % LIBCPAB_LARGEST[len(n_cells)])
    Cpab, note = protocol.import_libcpab(args["libcpab"], device)
    T = Cpab(list(n_cells), backend="pytorch", device="gpu" if device == "cuda" else "cpu", zero_boundary=True)
    T.set_solver_params(nstepsolver=args["steps"])
    grid = points_for(n_cells, n_points, device).T.contiguous()
    return (lambda batch: T.sample_transformation(batch)), (lambda theta: T.transform_grid(grid, theta)), note


IMPLEMENTATIONS = {  # name: (builder, option it needs, devices)
    "diffwarp, steps with tensor operations": (diffwarp_maps, None, ("cpu", "mps", "cuda")),
    "diffwarp, compiled kernel": (diffwarp_kernel_maps, None, ("cpu", "cuda")),
    "diffwarp, compiled kernel, inputs not checked": (diffwarp_kernel_unchecked_maps, None, ("cpu", "cuda")),
    "diffwarp, compiled kernel, midpoint steps": (diffwarp_kernel_midpoint_maps, None, ("cpu", "cuda")),
    "diffwarp, compiled kernel, fields of FG-CPAB": (diffwarp_on_fgcpab_fields, "fgcpab", ("cuda",)),
    "FG-CPAB": (fgcpab_maps, "fgcpab", ("cuda",)),
    "libcpab": (libcpab_maps, "libcpab", ("cpu", "cuda")),
}

# Not measured: the memory of the row that also runs FG-CPAB to compare with it
NO_MEMORY = ("diffwarp, compiled kernel, fields of FG-CPAB",)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("device", nargs="?", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--fgcpab")
    parser.add_argument("--libcpab")
    parser.add_argument("--dims", default="2,3")
    parser.add_argument("--cells2", default="2,5,10,20,30")
    parser.add_argument("--cells3", default="2,5,10,20")
    parser.add_argument("--points", type=int, default=125000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--budget", type=float, default=20.0, help="seconds of timed runs per figure")
    parser.add_argument("--only", help="names of implementations, separated by ';'")
    parser.add_argument("--tag", default="", help="added to the names of the files with the results")
    parser.add_argument("--memory-again", action="store_true", help="keep the times of the results file and measure the memory again")
    options = parser.parse_args()
    args = {"fgcpab": options.fgcpab, "libcpab": options.libcpab, "steps": options.steps}
    sizes = {2: [int(n) for n in options.cells2.split(",")], 3: [int(n) for n in options.cells3.split(",")]}
    dims = [int(d) for d in options.dims.split(",")]
    names = [
        name
        for name, (_, needs, devices) in IMPLEMENTATIONS.items()
        if (needs is None or args[needs]) and options.device in devices and (not options.only or name in options.only.split(";"))
    ]
    header = "torch %s, %s, %d CPU threads, float32, %d maps x %d points, %d steps" % (
        torch.__version__, options.device, torch.get_num_threads(), options.batch, options.points, options.steps,
    )  # fmt: skip
    print(header, flush=True)
    stem = "fgcpab_protocol_nd_%s%s" % (options.device, options.tag)
    results, failures = [], []

    def run(name, d, n, what):
        command = [sys.executable, __file__, "--one", json.dumps([name, [n] * d, options.points, options.batch, options.device, options.budget, args, what])]
        return subprocess.run(command, capture_output=True, text=True)

    if options.memory_again:
        kept = json.loads((protocol.RESULTS / (stem + ".json")).read_text())
        if kept["header"] != header:
            raise SystemExit("the results in %s.json are of another setting:\n  %s" % (stem, kept["header"]))
        results, failures = kept["results"], kept["failures"]
        for row in results:
            name, d, n = row["implementation"], row["dims"], row["cells"]
            if name not in names or d not in dims or name in NO_MEMORY:
                continue
            done = run(name, d, n, "memory")
            row["memory_mib"] = json.loads(done.stdout.strip().splitlines()[-1])["memory_mib"] if not done.returncode else float("nan")
            print("%dD %-46s %3d cells  memory %8.1f MiB %s" % (d, name, n, row["memory_mib"], (done.stderr.strip().splitlines() or [""])[-1] if done.returncode else ""), flush=True)
        dims = []
    if options.only and not options.memory_again and (protocol.RESULTS / (stem + ".json")).exists():  # the rows of the other implementations stay
        kept = json.loads((protocol.RESULTS / (stem + ".json")).read_text())
        if kept["header"] != header:
            raise SystemExit("the results in %s.json are of another setting:\n  %s" % (stem, kept["header"]))
        results = [r for r in kept["results"] if r["implementation"] not in names]
        failures = [f for f in kept["failures"] if f["implementation"] not in names]
    for d in dims:
        for name in names:
            for n in sizes[d]:
                row = {"implementation": name, "dims": d, "cells": n}
                for what in ("times", "memory"):
                    if what == "memory" and name in NO_MEMORY:
                        row["memory_mib"] = float("nan")
                        continue
                    done = run(name, d, n, what)
                    if done.returncode:
                        said = protocol.end_of(done.stderr)
                        error = (said.strip().splitlines() or ["no message"])[-1]
                        failures.append({**row, "error": error, "stderr": said})
                        print("%dD %-46s %3d cells  FAILED: %s" % (d, name, n, error), flush=True)
                        break
                    row.update(json.loads(done.stdout.strip().splitlines()[-1]))
                else:
                    results.append(row)
                    print(
                        "%dD %-46s %3d cells  forward %9.2f ms  gradient %9.2f ms  memory %8.1f MiB  (%d runs) %s"
                        % (d, name, n, row["forward_ms"], row["gradient_ms"], row["memory_mib"], row["runs"], row["note"]),
                        flush=True,
                    )

    report = [header, ""]
    for d in sorted({r["dims"] for r in results + failures}):
        here = [r for r in results if r["dims"] == d]
        failed = [f for f in failures if f["dims"] == d]
        cells = sorted({r["cells"] for r in here + failed})
        names = [name for name in IMPLEMENTATIONS if any(r["implementation"] == name for r in here + failed)]
        pieces = "triangles: 4 per cell" if d == 2 else "tetrahedra: 5 per cell"
        report += ["%dD, %s" % (d, pieces), "=" * (4 + len(pieces)), ""]
        for label, key, form in (("FORWARD, ms", "forward_ms", "%.2f"), ("GRADIENT (backward alone), ms", "gradient_ms", "%.2f"), ("MEMORY of forward and backward, MiB", "memory_mib", "%.1f")):
            rows = []
            for name in names:
                by_cells = {r["cells"]: r for r in here if r["implementation"] == name}
                rows.append([name] + [form % by_cells[n][key] if n in by_cells and by_cells[n][key] == by_cells[n][key] else "-" for n in cells])
            report += [label, protocol.table(["cells along each axis"] + [str(n) for n in cells], rows), ""]
        report += ["The result alone takes %.2f MiB." % (4 * d * options.batch * options.points / protocol.MIB), "", "Notes:"]
        report += ["  %s, %d cells: %s" % (r["implementation"], r["cells"], r["note"]) for name in names for r in here if r["implementation"] == name and r["note"]]
        report += ["  %s, %d cells: failed (%s)" % (f["implementation"], f["cells"], f["error"]) for f in failed]
        fewer = ["%s, %d cells (%d)" % (r["implementation"], r["cells"], r["runs"]) for r in here if r["runs"] < 50]
        if fewer:
            report += ["  fewer than 50 runs, the number in brackets: " + "; ".join(fewer)]
        report += [""]
    text = "\n".join(report)
    print("\n" + text)
    protocol.RESULTS.mkdir(exist_ok=True)
    (protocol.RESULTS / (stem + ".txt")).write_text(text)
    (protocol.RESULTS / (stem + ".json")).write_text(json.dumps({"header": header, "results": results, "failures": failures}, indent=1) + "\n")


if __name__ == "__main__":
    if "--one" in sys.argv:
        one = json.loads(sys.argv[sys.argv.index("--one") + 1])
        print(json.dumps(protocol.one(*one, IMPLEMENTATIONS, first_cells=[2] * len(one[1]))))
    else:
        main()
