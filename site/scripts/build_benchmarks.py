"""Writes the data of the charts of the Benchmarks pages from the saved results of the library.

    python site/scripts/build_benchmarks.py                     (from the root of the repository)

Every number of a chart is read here from a file of `benchmarks/results/`, the output of one run
of a script of `benchmarks/`: none is typed in. The result is `site/src/data/benchmarks.json`, a
chart per name, which `<Chart name="…" />` draws and also sets as a table.

A chart has a form (`rows`: a few numbers per named row; `lines`: a number per series along an
axis), its series, and one view per choice of its switches: `values[series][row or x]`, with
`null` where nothing was measured. A view can have its own unit, scale and reference line. The
views of a chart with the same unit and scale are drawn on one axis, so that a switch moves the
marks and not the axis; those that would be squeezed by it say which views they share one with
(`axis`).
"""
import itertools
import json
import math
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
RESULTS = ROOT / "benchmarks" / "results"
OUT = ROOT / "site" / "src" / "data" / "benchmarks.json"

CHARTS = {}
MIB = 1024 * 1024


def load(name):
    return json.loads((RESULTS / name).read_text())


def text(name):
    return (RESULTS / name).read_text().splitlines()


def number(value):
    """A number as the charts keep it: six digits, and None where there is none."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return float("%.6g" % value)


def times(text_):
    return text_.replace("x", " × ")


def chart(name, form, title, series, views, switches=(), **more):
    """Adds a chart. `views` is a function of the chosen options, one index per switch."""
    options = [range(len(switch["options"])) for switch in switches]
    spec = dict(form=form, title=title, series=series, switches=list(switches), **more)
    spec["views"] = []
    for key in itertools.product(*options):
        view = views(*key)
        if isinstance(view, list):
            view = {"values": view}
        view["values"] = [[number(v) for v in row] for row in view["values"]]
        spec["views"].append({"key": list(key), **view})
    CHARTS[name] = spec


def series(*pairs):
    return [{"name": name, "color": color} for name, color in pairs]


def switch(name, *options):
    return {"name": name, "options": list(options)}


# ---------------------------------------------------------------------------------------------
# Comparing the families (compare_families.json)

FAMILIES = [
    ("CPA flow, closed form", "CPA flow, closed form"),
    ("piecewise linear", "piecewise linear"),
    ("rational-quadratic spline", "rational-quadratic spline"),
    ("CPA flow, RK4 50 steps", "CPA flow, Runge-Kutta 4, 50 steps"),
    ("CPA flow, Euler 50 steps", "CPA flow, Euler, 50 steps"),
]
TARGETS = [
    ("smooth, mild", "smooth, mild"),
    ("smooth, medium", "smooth, medium"),
    ("smooth, strong", "smooth, strong"),
    ("kinked (DTW-like)", "with corners"),
]


def families():
    data = load("compare_families.json")
    source = ["benchmarks/results/compare_families.json"]

    cost = {row["family"]: row for row in data["cost"]["16"]}
    sizes = ["32x1000", "1024x500", "16x20000"]
    chart(
        "families-cost", "rows", "Time of one evaluation",
        series(("forward", "o1"), ("forward and backward", "o3")),
        lambda size: [[cost[key][sizes[size]][what] for key, _ in FAMILIES] for what in ("forward", "forward+backward")],
        [switch("Maps × points", "32 × 1,000", "1,024 × 500", "16 × 20,000")],
        rows=[name for _, name in FAMILIES], unit="ms", scale="log", source=source,
        subtitle="16 parameters in every family, float32, on the CPU. The axis is logarithmic.",
    )

    inverse = {row["family"]: row for row in data["invertibility"]}
    chart(
        "families-inverse", "rows", "How far the inverse is from undoing the map",
        series(("warps that stretch up to e", "o1"), ("up to e³", "o2"), ("up to e⁶", "o3")),
        lambda precision: [[inverse[key]["strength %d" % s][("float64", "float32")[precision]] for key, _ in FAMILIES] for s in (1, 3, 6)],
        [switch("Numbers", "float64", "float32")],
        rows=[name for _, name in FAMILIES], unit="", scale="log", source=source,
        subtitle="The largest distance between a point and where the map and its inverse leave it, in lengths of the interval. The axis is logarithmic.",
    )

    fit = {(row["targets"], row["parameters"], row["family"]): row["median"] for row in data["expressivity"]}
    sizes_fit = [7, 16, 31]
    chart(
        "families-fit", "lines", "How close each family gets to a warp that belongs to none",
        series(*[(name, "c%d" % (i + 1)) for i, (_, name) in enumerate(FAMILIES[:3])]),
        lambda target: [[fit[TARGETS[target][0], n, key] for n in sizes_fit] for key, _ in FAMILIES[:3]],
        [switch("Targets", *[name for _, name in TARGETS])],
        x={"name": "parameters", "values": sizes_fit, "scale": "log"}, unit="", scale="log", source=source,
        subtitle="The largest error of the best fit, median of 16 targets, in lengths of the interval. Both axes are logarithmic.",
    )

    found = {(row["targets"], row["family"]): 100 * row["recovered"] for row in data["optimisation"]}
    kinds = [
        ("CPA flow, closed form", "CPA flow, steps (the default)"),
        ("piecewise linear", "piecewise linear"),
        ("rational-quadratic spline", "rational-quadratic spline"),
        ("CPA flow, vertex velocities", "CPA flow, vertex velocities"),
    ]
    chart(
        "families-recovery", "rows", "Warps recovered by gradient descent",
        series(*[(name, "c%d" % (i + 1)) for i, (_, name) in enumerate(kinds)]),
        lambda: [[found[key, kind] for key, _ in TARGETS] for kind, _ in kinds],
        rows=["smooth, mild targets", "smooth, medium targets", "smooth, strong targets", "targets with corners"], unit="%", scale="linear", max=100, source=source,
        subtitle="Share of 16 targets found from a signal and its warped copy, by Adam from the identity, with 16 parameters. One target is 6 %.",
    )


# ---------------------------------------------------------------------------------------------
# Which parameters are recovered (recovery_study.json)

PARAMETERS = [
    ("flow, vertex velocities", "flow, vertex velocities · each acts locally"),
    ("piecewise linear, knot values", "piecewise linear, values at the knots · locally"),
    ("flow, sines", "flow, sines · everywhere"),
    ("flow, sines / j", "flow, sines divided by their frequency · everywhere"),
    ("flow, steps", "flow, steps (the default) · to one side"),
    ("piecewise linear, logits", "piecewise linear, logits · to one side"),
    ("spline, logits", "spline, logits · to one side"),
]
FOUR = [
    ("flow, steps", "flow, steps (the default)"),
    ("piecewise linear, logits", "piecewise linear, logits"),
    ("spline, logits", "spline, logits"),
    ("flow, vertex velocities", "flow, vertex velocities"),
]
SETS = ["mild", "medium"]


def parameters():
    data = load("recovery_study.json")
    source = ["benchmarks/results/recovery_study.json"]

    def recovered(measure):
        if measure == 0:
            values = [[100 * data["parametrisation"][key][kind]["recovered"] for key, _ in PARAMETERS] for kind in SETS]
            return {"values": values, "unit": "%", "max": 100}
        values = [[data["first step"][key][kind]["Adam"] for key, _ in PARAMETERS] for kind in SETS]
        return {"values": values, "unit": "", "max": 1}

    chart(
        "recovery-parameters", "rows", "The same maps, optimised in other coordinates",
        series(("mild targets", "o1"), ("medium targets", "o3")),
        recovered,
        [switch("Measure", "recovered", "first step: cosine with the true displacement")],
        rows=[name for _, name in PARAMETERS], scale="linear", source=source,
        subtitle="32 targets per set, Adam for 600 steps from the identity, the best of six learning rates.",
    )

    chart(
        "recovery-signal", "lines", "Recovered, against how fast the signal varies",
        series(*[(name, "c%d" % (i + 1)) for i, (_, name) in enumerate(FOUR)]),
        lambda kind: [[100 * data["signal"][key]["%d components, %s" % (n, SETS[kind])] for n in (1, 2, 3)] for key, _ in FOUR],
        [switch("Targets", "mild", "medium")],
        x={"name": "components of the signal, from the slowest", "values": [1, 2, 3], "scale": "linear"},
        unit="%", scale="linear", max=100, source=source,
        subtitle="The signal has periods 0.5, 0.2 and 0.11: only the slowest, the two slowest, all three.",
    )

    remedies = [
        ("as above", "plain Adam, as above"),
        ("slow components first", "the slow components of the signal first"),
        ("fading penalty 0.03", "a penalty that fades, 0.03"),
        ("fading penalty 0.3", "a penalty that fades, 0.3"),
        ("both (penalty 0.3)", "both: slow components first, penalty 0.3"),
    ]
    chart(
        "recovery-remedies", "rows", "What helps the parameters that get trapped",
        series(*[(name, "c%d" % (i + 1)) for i, (_, name) in enumerate(FOUR)]),
        lambda kind: [[100 * data["remedies"][key][remedy][SETS[kind]] for remedy, _ in remedies] for key, _ in FOUR],
        [switch("Targets", "mild", "medium")],
        rows=[name for _, name in remedies], unit="%", scale="linear", max=100, source=source,
        subtitle="Recovered out of 32 targets. The penalty is on the mean squared log-derivative of the map, and fades to zero.",
    )


# ---------------------------------------------------------------------------------------------
# Memory, and the measurement of FG-CPAB (measure_resources*.json, fgcpab_protocol_*.json)

MEMORY_ROWS = [
    ("CPA flow, 16 cells", "CPA flow, gradients of autograd"),
    ("CPA flow, 16 cells, periodic", "the same, periodic"),
    ("two CPA flows composed, 16 cells", "two CPA flows composed"),
    ("CPA flow, 16 cells, gradient in closed form", 'CPA flow, gradient="closed_form"'),
    ("CPA flow, 16 cells, gradient in closed form, blocks of 1024 points", "the same, block_size=1024"),
    ("CPA flow, 16 cells, compiled kernel", 'CPA flow, gradient="kernel"'),
    ("CPA flow, 16 cells, periodic, compiled kernel", "the same, periodic"),
    ("piecewise linear, 16 segments", "piecewise linear"),
    ("rational-quadratic spline, 5 bins", "rational-quadratic spline"),
]
PROTOCOL = [
    ("diffwarp", "diffwarp, gradients of autograd"),
    ("diffwarp, gradient in closed form", 'diffwarp, gradient="closed_form"'),
    ("diffwarp, compiled kernel", 'diffwarp, gradient="kernel"'),
    ("diffwarp + torch.compile", "diffwarp with torch.compile"),
    ("difw", "difw"),
    ("libcpab", "libcpab"),
    ("FG-CPAB", "FG-CPAB"),
]
CELLS = [2, 5, 10, 20, 30, 40, 50]
RESULT_ALONE = 16 * 125000 * 4 / MIB


def memory():
    def large(name):
        return {row["family"]: row for row in load(name)["memory"] if row["points"] == 125000}

    cpu, low, cuda = large("measure_resources.json"), large("measure_resources_low_power.json"), large("measure_resources_cuda.json")
    # The CPU run of the table has no compiled kernel: its two rows are of the later run on battery
    tables = [{**low, **cpu}, cuda]
    chart(
        "memory-peak", "rows", "Peak memory of one evaluation",
        series(("inference", "o1"), ("forward and backward", "o3")),
        lambda machine: {
            "values": [[tables[machine][key][what] / MIB for key, _ in MEMORY_ROWS] for what in ("inference", "training")],
            "reference": {"name": "the result alone", "value": RESULT_ALONE},
        },
        [switch("Machine", "CPU of an Apple laptop", "NVIDIA T4")],
        rows=[name for _, name in MEMORY_ROWS], unit="MiB", scale="linear",
        source=["benchmarks/results/measure_resources.json", "benchmarks/results/measure_resources_low_power.json", "benchmarks/results/measure_resources_cuda.json"],
        subtitle="16 maps of 125,000 points, float32, 16 cells, each figure measured in a process of its own.",
        note='On the CPU the two rows of gradient="kernel" are of a later run, of 13 December 2026, with the laptop on battery in low power mode; its memory figures for the other rows are those of the chart to about 2 MiB.',
    )

    runs = []
    for name in ("fgcpab_protocol_cpu.json", "fgcpab_protocol_cuda.json"):
        table = {}
        for row in load(name)["results"]:
            table[row["implementation"], row["cells"]] = row
        runs.append(table)
    fields = [("forward_ms", "ms"), ("gradient_ms", "ms"), ("memory_mib", "MiB")]

    def protocol(measure, machine):
        field, unit = fields[measure]
        values = [[runs[machine].get((key, cells), {}).get(field) for cells in CELLS] for key, _ in PROTOCOL]
        view = {"values": values, "unit": unit, "axis": fields[measure][0]}  # the two machines on one axis, each measure on its own
        if measure == 2:
            view["reference"] = {"name": "the result alone", "value": RESULT_ALONE}
        return view

    chart(
        "protocol", "lines", "The one-dimensional measurement of FG-CPAB",
        series(*[(name, "c%d" % (i + 1)) for i, (_, name) in enumerate(PROTOCOL)]),
        protocol,
        [switch("Measure", "forward", "backward()", "memory"), switch("Machine", "CPU of an Apple laptop", "NVIDIA T4")],
        x={"name": "cells", "values": CELLS, "scale": "linear"}, scale="log",
        source=["benchmarks/results/fgcpab_protocol_cpu.json", "benchmarks/results/fgcpab_protocol_cuda.json"],
        subtitle="16 maps of 125,000 points, float32. The vertical axis is logarithmic.",
        note="FG-CPAB runs on NVIDIA GPUs only. The memory of torch.compile was not measured, and libcpab was not run with 30 and 40 cells on the CPU. The saved results have three more rows: the closed-form gradient with all the points in one block, the kernel without the checks of the inputs, and FG-CPAB with the defaults of its script.",
    )


# ---------------------------------------------------------------------------------------------
# BoxWarp against scaling and squaring (bench_box.txt, fit_box.json and .txt, metal_box.txt)

BOX_SIZES = [
    ("256x256, 8x8", "256 × 256 pixels, 8 × 8 cells"),
    ("512x512, 16x16", "512 × 512, 16 × 16"),
    ("64x64x64, 8x8x8", "64 × 64 × 64, 8 × 8 × 8"),
    ("128x128x128, 16x16x16", "128 × 128 × 128, 16 × 16 × 16"),
]


def box():
    lines = text("bench_box.txt")
    timing = {}
    row = re.compile(r"^(\S+, \S+)\s+(cpu|mps)\s+(.*?)\s+(\d+)\s+([\d.]+)\s+([\d.]+)")
    for line in lines:
        found = row.match(line)
        if found:
            size, device, method, _, forward, both = found.groups()
            timing[size, device, re.sub(r" \(.*\)", "", method)] = (float(forward), float(both))
    methods = [("BoxWarp, 2 steps", "BoxWarp"), ("BoxWarp, 2 steps, compiled", "BoxWarp, compiled"), ("scaling and squaring, 7 squarings", "scaling and squaring")]
    chart(
        "box-times", "rows", "Time of the map at every pixel",
        series(*[(name, "c%d" % (i + 1)) for i, (_, name) in enumerate(methods)]),
        lambda device, measure: [[timing[size, ("cpu", "mps")[device], key][measure] for size, _ in BOX_SIZES] for key, _ in methods],
        [switch("Device", "CPU", "Apple GPU"), switch("Measure", "forward", "forward and gradient")],
        rows=[name for _, name in BOX_SIZES], unit="ms", scale="log", source=["benchmarks/results/bench_box.txt"],
        subtitle="BoxWarp with 2 steps against scaling and squaring with 7 squarings, float32. The axis is logarithmic.",
    )

    trips = {}
    row = re.compile(r"^(\S+, \S+)\s+(float32|float64)\s+([\d.]+)\s+(\S+)\s+(\S+)\s+(\S+)\s+([\d.]+)$")
    for line in lines:
        found = row.match(line)
        if found:
            size, precision, velocity, _, two, squaring, _ = found.groups()
            trips[size, precision, velocity] = (float(two), float(squaring))
    velocities = ["0.05", "0.15", "0.40"]
    images = ["256x256, 8x8", "64x64x64, 8x8x8"]
    chart(
        "box-round-trip", "rows", "Where a pixel is after the map and its inverse",
        series(("BoxWarp", "c1"), ("scaling and squaring", "c3")),
        lambda image, precision: [[trips[images[image], ("float32", "float64")[precision], v][which] for v in velocities] for which in (0, 1)],
        [switch("Image", "256 × 256", "64 × 64 × 64"), switch("Numbers", "float32", "float64")],
        rows=["largest velocity %s" % v for v in ("0.05", "0.15", "0.4")], unit="px", scale="log", source=["benchmarks/results/bench_box.txt"],
        subtitle="The largest distance to where it started, in pixels. Velocities are in sides of the box per unit of time. The axis is logarithmic.",
    )

    fit = load("fit_box.json")["rows"]
    before = [float(found.group(1)) for found in (re.search(r"distance to the true one is ([\d.]+) pixels", line) for line in text("fit_box.txt")) if found]
    assert len(before) == 2, before
    displacements = [4, 10]

    def fitted(displacement, method, cells=""):
        rows = [r for r in fit if r["displacement"] == displacement and r["method"] == method and r["cells"] == cells]
        return rows

    def fit_rows(displacement):
        dense = fitted(displacement, "dense field, S&S")
        best = min((r for r in dense if r["penalty"] > 0), key=lambda r: r["map"])
        plain = next(r for r in dense if r["penalty"] == 0)
        return [
            fitted(displacement, "BoxWarp step", "8x8")[0],
            fitted(displacement, "BoxWarp nodal", "8x8")[0],
            fitted(displacement, "BoxWarp step", "16x16")[0],
            fitted(displacement, "BoxWarp nodal", "16x16")[0],
            fitted(displacement, "same field, S&S", "8x8")[0],
            fitted(displacement, "same field, S&S", "16x16")[0],
            best,
            plain,
        ]

    def fit_view(measure, displacement):
        rows = fit_rows(displacements[displacement])
        if measure == 0:
            return {"values": [[r["map"] for r in rows]], "scale": "linear", "axis": str(displacement), "reference": {"name": "before fitting", "value": before[displacement]}}
        return {"values": [[r["round_trip"] for r in rows]], "scale": "log"}

    chart(
        "box-fit", "rows", "Recovering a known deformation of an image",
        series(("pixels", "c1")),
        fit_view,
        [switch("Measure", "distance to the true map", "round trip"), switch("Largest displacement", "4 pixels", "10 pixels")],
        rows=[
            "BoxWarp, 8 × 8 cells, steps",
            "BoxWarp, 8 × 8, vertex velocities",
            "BoxWarp, 16 × 16, steps",
            "BoxWarp, 16 × 16, vertex velocities",
            "the same field, scaling and squaring, 8 × 8",
            "the same field, scaling and squaring, 16 × 16",
            "a velocity per pixel, the best penalty",
            "a velocity per pixel, no penalty",
        ],
        unit="px", source=["benchmarks/results/fit_box.json", "benchmarks/results/fit_box.txt"],
        subtitle="Images of 128 × 128, 400 iterations of Adam from the identity, mean of three images. The round trip is on a logarithmic axis.",
    )

    kernel = {}
    row = re.compile(r"^(\d+x\d+)\s+(\d+x\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)")
    for line in text("metal_box.txt"):
        found = row.match(line)
        if found and found.group(3) == "0.15":
            kernel[found.group(1)] = [float(found.group(i)) for i in (5, 6, 7, 4)]
    sizes = ["256x256", "512x512", "2048x2048"]
    chart(
        "box-kernel", "rows", "A sub-step as one kernel written by hand",
        series(("BoxWarp", "c1"), ("BoxWarp, compiled", "c2"), ("scaling and squaring", "c3"), ("the kernel by hand", "c4")),
        lambda: [[kernel[size][which] for size in sizes] for which in range(4)],
        rows=["%s pixels" % times(size) for size in sizes], unit="ms", scale="log", source=["benchmarks/results/metal_box.txt"],
        subtitle="Forward only, at every pixel, on the Apple GPU, float32, largest velocity 0.15. The axis is logarithmic.",
    )


# ---------------------------------------------------------------------------------------------
# TriangleWarp against fixed steps (bench_triangle.txt)

def triangle():
    blocks, block = {}, None
    exact = re.compile(r"^float64, (\S+) pixels, (\S+) cells, largest velocity ([\d.]+)")
    single = re.compile(r"^(\S+) pixels, (\S+) cells \(\d+ parameters\), largest velocity ([\d.]+):.*\[(cpu|mps), float32\]")
    row = re.compile(r"^  (\S.*?)\s{2,}(\S+)\s+(\S+)\s+(\S+)(?:\s+(\S+)\s+(\S+))?\s*$")

    def value(cell):
        return None if cell in (None, "-") else float(cell)

    for line in text("bench_triangle.txt"):
        found = exact.match(line)
        if found:
            block = blocks.setdefault(("float64",) + found.groups(), {})
            continue
        found = single.match(line)
        if found:
            pixels, cells, velocity, device = found.groups()
            block = blocks.setdefault((device, pixels, cells, velocity), {})
            continue
        found = row.match(line)
        if found and block is not None and not found.group(1).startswith("error"):
            block[found.group(1)] = [value(cell) for cell in found.groups()[1:]]

    source = ["benchmarks/results/bench_triangle.txt"]
    steps = [10, 50, 200, 1000]
    fields = ["0.10", "0.30"]

    def stepped(measure):
        column = (1, 0, 2)[measure]
        values = [[blocks["float64", "256x256", "16x16", v]["fixed steps, %d" % n][column] for n in steps] for v in fields]
        strong = blocks["float64", "256x256", "16x16", "0.30"]
        level = strong["exact (TriangleWarp)"][2] if measure == 2 else strong["exact, in two stretches of time"][column]
        name = "TriangleWarp, round trip" if measure == 2 else "TriangleWarp, in two stretches of time"
        return {"values": values, "reference": {"name": "%s, velocity 0.3" % name, "value": level}}

    chart(
        "triangle-steps", "lines", "Fixed steps against the flow, with the rounding out of the way",
        series(("fixed steps, largest velocity 0.1", "o1"), ("fixed steps, largest velocity 0.3", "o3")),
        stepped,
        [switch("Measure", "largest error", "mean error", "round trip")],
        x={"name": "steps", "values": steps, "scale": "log"}, unit="px", scale="log", source=source,
        subtitle="float64, 256 × 256 pixels, 16 × 16 cells; the error is the distance to TriangleWarp. Both axes are logarithmic.",
    )

    methods = [
        ("exact (TriangleWarp)", "TriangleWarp"),
        ("fixed steps, 10", "fixed steps, 10"),
        ("fixed steps, 50", "fixed steps, 50"),
        ("fixed steps, 200", "fixed steps, 200"),
        ("scaling and squaring, 7", "scaling and squaring, 7 squarings"),
    ]
    chart(
        "triangle-float32", "rows", "The same in float32, where every step rounds",
        series(("mean error", "o1"), ("largest error", "o2"), ("round trip", "o3")),
        lambda field: [[blocks["cpu", "512x512", "16x16", fields[field]][key][column] for key, _ in methods] for column in (0, 1, 2)],
        [switch("Field", "largest velocity 0.1", "largest velocity 0.3")],
        rows=[name for _, name in methods], unit="px", scale="log", source=source,
        subtitle="512 × 512 pixels, 16 × 16 cells; the error is the distance to the flow in float64. The axis is logarithmic.",
    )

    cases = [("512x512", "16x16", "0.10"), ("512x512", "16x16", "0.30"), ("512x512", "32x32", "0.10")]
    timed = methods + [("BoxWarp, 2 steps (another field)", "BoxWarp, 2 steps (another map)")]
    chart(
        "triangle-times", "rows", "Time of the map at every pixel",
        series(("forward", "o1"), ("forward and gradient", "o3")),
        lambda case, device: [[blocks[(("cpu", "mps")[device],) + cases[case]][key][column] for key, _ in timed] for column in (3, 4)],
        [switch("Case", "velocity 0.1", "velocity 0.3", "velocity 0.1, 32 × 32 cells"), switch("Device", "CPU", "Apple GPU")],
        rows=[name for _, name in timed], unit="ms", scale="log", source=source,
        subtitle="512 × 512 pixels, 16 × 16 cells unless said, float32. The axis is logarithmic.",
    )


def check():
    """Every view has a number or a gap for every series and every row, and nothing is negative."""
    for name, spec in CHARTS.items():
        width = len(spec["rows"]) if spec["form"] == "rows" else len(spec["x"]["values"])
        assert spec["views"], name
        for view in spec["views"]:
            assert len(view["values"]) == len(spec["series"]), name
            for values in view["values"]:
                assert len(values) == width, (name, view["key"])
                assert all(v is None or v >= 0 for v in values), (name, view["key"])
            assert any(v is not None for values in view["values"] for v in values), (name, view["key"])


def main():
    families()
    parameters()
    memory()
    box()
    triangle()
    check()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"charts": CHARTS}, indent=1, ensure_ascii=False) + "\n")
    views = sum(len(spec["views"]) for spec in CHARTS.values())
    print("%d charts, %d views, in %s" % (len(CHARTS), views, OUT))


if __name__ == "__main__":
    main()
