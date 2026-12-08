"""Compares the families of warps on the same footing, with the same number of parameters:

  cost            time of a forward pass, of a forward and backward pass, and of the inverse
  invertibility   how well inverse() undoes forward(), on warps of the same strength
  expressivity    how close each family gets to warps that belong to none of them (least squares)
  optimisation    how often a warp is recovered from a signal and its warped copy, by gradient
                  descent from the identity, with no regularisation

    python benchmarks/compare_families.py [--quick] [--device mps] [--json results.json]

Run it from the root of the repository, or with the package installed.
"""
import argparse
import json
import math
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from diffwarp import CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, nodal_basis  # noqa: E402

BUDGETS = (7, 16, 31)  # numbers of parameters that the three exact families can all have
N_SAMPLES = 401  # points where the warps are compared


def sine_basis(n_cells):
    """The fields of the default (nodal) basis in other coordinates: sums of sin(pi j x) / j,
    sampled at the vertices. Same warps, another parametrisation."""
    k = torch.arange(n_cells + 1, dtype=torch.float64)[:, None] / n_cells
    j = torch.arange(1, n_cells, dtype=torch.float64)[None, :]
    basis = torch.sin(math.pi * j * k) / j
    basis[0] = 0.0
    basis[-1] = 0.0
    return basis


def families(budget, numeric=False, other_basis=False):
    """One warp of each family with `budget` parameters."""
    made = {
        "CPA flow, closed form": CPAWarp(budget + 1),
        "piecewise linear": PiecewiseLinearWarp(budget),
        "rational-quadratic spline": RationalQuadraticWarp((budget - 1) // 3),
    }
    if other_basis:
        made["CPA flow, vertex velocities"] = CPAWarp(budget + 1, basis=nodal_basis(budget + 1, dtype=torch.float64))
    if numeric:
        made["CPA flow, RK4 50 steps"] = NumericCPAWarp(budget + 1, n_steps=50)
        made["CPA flow, Euler 50 steps"] = NumericCPAWarp(budget + 1, n_steps=50, method="euler")
    assert all(warp.n_params == budget for warp in made.values())
    return made


# ---------------------------------------------------------------- targets


def smooth_targets(n, amplitude, seed, n_modes=4, refine=16):
    """Increasing maps of [0, 1] onto itself that are in none of the families: the normalised
    integral of exp(s), with s a random trigonometric polynomial. Returns their values on
    N_SAMPLES equally spaced points, [n, N_SAMPLES]. `amplitude` sets how far from the identity."""
    generator = torch.Generator().manual_seed(seed)
    coefficients = torch.randn(n, n_modes, 2, generator=generator, dtype=torch.float64)
    k = torch.arange(1, n_modes + 1, dtype=torch.float64)[:, None]
    u = torch.linspace(0, 1, (N_SAMPLES - 1) * refine + 1, dtype=torch.float64)
    phase = 2 * math.pi * k * u  # [modes, points]
    s = amplitude * ((coefficients[:, :, :1] * phase.cos() + coefficients[:, :, 1:] * phase.sin()) / k).sum(1)
    f = s.exp()
    # Composite Simpson rule, accumulated: the integral at every second point
    h = u[1] - u[0]
    pairs = h / 3 * (f[:, :-2:2] + 4 * f[:, 1:-1:2] + f[:, 2::2])
    integral = torch.cat([torch.zeros(n, 1, dtype=torch.float64), pairs.cumsum(1)], 1)
    return (integral / integral[:, -1:])[:, :: refine // 2]


def kinked_targets(n, seed, n_pieces=6):
    """Increasing piecewise-linear maps with unequally spaced knots, as a DTW path is."""
    generator = torch.Generator().manual_seed(seed)

    def knots():
        steps = 0.15 + torch.rand(n, n_pieces, generator=generator, dtype=torch.float64)
        inner = (steps / steps.sum(1, keepdim=True)).cumsum(1)[:, :-1]
        return torch.cat([torch.zeros(n, 1, dtype=torch.float64), inner, torch.ones(n, 1, dtype=torch.float64)], 1)

    X, Y = knots(), knots()
    x = torch.linspace(0, 1, N_SAMPLES, dtype=torch.float64).expand(n, -1).contiguous()
    k = (torch.searchsorted(X, x, right=True) - 1).clamp(0, n_pieces - 1)
    x0, x1, y0, y1 = X.gather(1, k), X.gather(1, k + 1), Y.gather(1, k), Y.gather(1, k + 1)
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def target_sets(n):
    return {
        "smooth, mild": smooth_targets(n, 0.25, seed=1),
        "smooth, medium": smooth_targets(n, 0.5, seed=1),
        "smooth, strong": smooth_targets(n, 1.0, seed=1),
        "kinked (DTW-like)": kinked_targets(n, seed=3),
    }


# ---------------------------------------------------------------- measurements


def timed(function, repeats, device):
    """Milliseconds of one call: the best of `repeats` batches of calls."""

    def wait():
        if device.type == "mps":
            torch.mps.synchronize()

    function()
    wait()
    start = time.perf_counter()
    function()
    wait()
    calls = max(1, min(50, int(0.05 / max(time.perf_counter() - start, 1e-6))))
    best = math.inf
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(calls):
            function()
        wait()
        best = min(best, (time.perf_counter() - start) / calls)
    return 1e3 * best


def measure_cost(budget, shapes, device, repeats):
    rows = []
    for name, warp in families(budget, numeric=True).items():
        warp = warp.to(device)
        row = {"family": name}
        for n_batch, n_points in shapes:
            generator = torch.Generator().manual_seed(0)
            params = (0.1 * torch.randn(n_batch, warp.n_params, generator=generator)).to(device).requires_grad_()
            x = torch.rand(n_batch, n_points, generator=generator).to(device)

            def forward():
                with torch.no_grad():
                    warp(x, params)

            def inverse():
                with torch.no_grad():
                    warp.inverse(x, params)

            def forward_backward():
                y, log_derivative = warp.forward_with_log_derivative(x, params)
                params.grad = None
                (y.sum() + log_derivative.sum()).backward()

            key = "%dx%d" % (n_batch, n_points)
            row[key] = {"forward": timed(forward, repeats, device), "inverse": timed(inverse, repeats, device), "forward+backward": timed(forward_backward, repeats, device)}
        rows.append(row)
    return rows


def parameters_of_strength(warp, strength, n_batch):
    """Normal parameters, scaled so that the warps they give have a largest |log derivative| of
    `strength` (in the median over the batch): what makes the families comparable, because the
    same parameter values mean very different warps in each of them."""
    noise = torch.randn(n_batch, warp.n_params, generator=torch.Generator().manual_seed(4), dtype=torch.float64)
    x = warp.grid(1000, torch.float64)
    low, high = 1e-4, 1e4
    for _ in range(50):
        scale = math.sqrt(low * high)
        reached = warp.forward_with_log_derivative(x, scale * noise)[1].abs().amax(1).median()
        low, high = (scale, high) if reached < strength else (low, scale)
    return math.sqrt(low * high) * noise


def measure_invertibility(budget, strengths, n_batch=64, n_points=1000):
    made = families(budget, numeric=True)
    rows = []
    for name, warp in made.items():
        row = {"family": name}
        for strength in strengths:
            # The numerical integrators get the fields of the closed form
            reference = made["CPA flow, closed form"] if isinstance(warp, NumericCPAWarp) else warp
            params = parameters_of_strength(reference, strength, n_batch)
            x = warp.grid(n_points, torch.float64)
            entry = {}
            for dtype in (torch.float64, torch.float32):
                p, points = params.to(dtype), x.to(dtype)
                y = warp(points, p)
                finite = bool(torch.isfinite(y).all())
                entry[str(dtype).split(".")[1]] = float((warp.inverse(y, p) - points).abs().max()) if finite else math.nan
                if dtype == torch.float64:
                    # Steps down of one rounding error, between points that a contraction brings
                    # together, do not count
                    entry["increasing"] = finite and bool((y[:, 1:] - y[:, :-1] >= -1e-12).all())
                    entry["inside"] = finite and bool(((y >= 0) & (y <= 1)).all())
            row["strength %g" % strength] = entry
        rows.append(row)
    return rows


def fit(warp, x, targets, max_iter):
    """Least-squares fit of each target, one at a time, from the identity. Returns the largest
    error of each fit, the number of evaluations of the loss, and the seconds it took."""
    errors, evaluations = [], 0
    start = time.perf_counter()
    for target in targets:
        target = target[None]
        params = warp.identity_params(1, torch.float64).requires_grad_()
        optimiser = torch.optim.LBFGS([params], max_iter=max_iter, max_eval=4 * max_iter, tolerance_grad=1e-14, tolerance_change=1e-16, history_size=40, line_search_fn="strong_wolfe")

        def closure():
            nonlocal evaluations
            evaluations += 1
            optimiser.zero_grad()
            loss = (warp(x, params) - target).square().mean()
            loss.backward()
            return loss

        optimiser.step(closure)
        with torch.no_grad():
            errors.append(float((warp(x, params) - target).abs().max()))
    return torch.tensor(errors), evaluations / len(targets), time.perf_counter() - start


def measure_expressivity(sets, budgets, max_iter):
    x = torch.linspace(0, 1, N_SAMPLES, dtype=torch.float64)
    rows = []
    for set_name, targets in sets.items():
        for budget in budgets:
            for name, warp in families(budget).items():
                errors, evaluations, seconds = fit(warp, x, targets, max_iter)
                rows.append({"targets": set_name, "parameters": budget, "family": name, "median": float(errors.median()), "worst": float(errors.max()), "evaluations": evaluations, "seconds": seconds})
    return rows


def signal(u):
    return torch.sin(4 * math.pi * u) + 0.6 * torch.sin(10 * math.pi * u + 0.7) + 0.3 * torch.cos(18 * math.pi * u)


def measure_optimisation(sets, budget, rates, steps, checkpoints):
    """A signal and its warped copy are given; the warp is recovered by minimising the squared
    difference of the signals with Adam, from the identity. Each family with its best rate."""
    x = torch.linspace(0, 1, N_SAMPLES, dtype=torch.float64)
    rows = []
    for set_name, targets in sets.items():
        observed = signal(targets)
        for name, warp in families(budget, other_basis=True).items():
            best = None
            for rate in rates:
                params = warp.identity_params(targets.shape[0], torch.float64).requires_grad_()
                optimiser = torch.optim.Adam([params], lr=rate)
                history = {}
                for step in range(1, steps + 1):
                    optimiser.zero_grad()
                    (signal(warp(x, params)) - observed).square().mean(1).sum().backward()
                    optimiser.step()
                    if step in checkpoints:
                        with torch.no_grad():
                            history[step] = (warp(x, params) - targets).abs().amax(1)
                errors = history[steps]
                result = {"rate": rate, "median": float(errors.median()), "recovered": float((errors < 0.01).double().mean()), "after": {step: float(e.median()) for step, e in history.items()}}
                if best is None or (result["recovered"], -result["median"]) > (best["recovered"], -best["median"]):
                    best = result
            rows.append({"targets": set_name, "parameters": budget, "family": name, **best})
    return rows


# ---------------------------------------------------------------- report


def table(header, rows):
    widths = [max(len(str(row[i])) for row in [header] + rows) for i in range(len(header))]
    lines = ["  ".join(str(cell).ljust(width) if i == 0 else str(cell).rjust(width) for i, (cell, width) in enumerate(zip(row, widths))) for row in [header] + rows]
    lines.insert(1, "  ".join("-" * width for width in widths))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="a few targets and iterations, to check that it runs")
    parser.add_argument("--device", default="cpu", help="device of the cost measurements (the rest runs on the CPU in float64)")
    parser.add_argument("--json", help="also write the numbers to this file")
    args = parser.parse_args()
    device = torch.device(args.device)
    n_targets, max_iter, steps, repeats = (3, 60, 60, 2) if args.quick else (16, 1000, 600, 7)
    budgets = BUDGETS[:2] if args.quick else BUDGETS
    shapes = [(32, 1000), (1024, 500), (16, 20000)]
    results = {"torch": torch.__version__, "threads": torch.get_num_threads(), "device": str(device)}

    print("torch %s, %d threads; cost on %s in float32, the rest on the CPU in float64\n" % (torch.__version__, torch.get_num_threads(), device))

    results["cost"] = {budget: measure_cost(budget, shapes, device, repeats) for budget in budgets[1:2]}
    for budget, rows in results["cost"].items():
        print("COST, milliseconds, %d parameters (batch x points: forward / inverse / forward+backward)" % budget)
        keys = ["%dx%d" % shape for shape in shapes]
        print(table(["family"] + keys, [[row["family"]] + ["%.2f / %.2f / %.2f" % (row[key]["forward"], row[key]["inverse"], row[key]["forward+backward"]) for key in keys] for row in rows]))
        print()

    strengths = (1.0, 3.0, 6.0)
    results["invertibility"] = measure_invertibility(16, strengths)
    print("INVERTIBILITY, 16 parameters: largest |inverse(forward(x)) - x|, float64 / float32")
    print("(strength: the largest |log derivative| of the warps; exp of it is how much they stretch or squeeze)")
    rows = []
    for row in results["invertibility"]:
        cells = [row["family"]]
        for strength in strengths:
            entry = row["strength %g" % strength]
            flags = ("" if entry["increasing"] else " not increasing") + ("" if entry["inside"] else " leaves [0, 1]")
            cells.append("%.1e / %.1e%s" % (entry["float64"], entry["float32"], flags))
        rows.append(cells)
    print(table(["family"] + ["strength %g" % strength for strength in strengths], rows))
    print()

    sets = target_sets(n_targets)
    results["expressivity"] = measure_expressivity(sets, budgets, max_iter)
    print("EXPRESSIVITY: largest error of the least-squares fit of %d targets, median (worst); loss evaluations; seconds" % n_targets)
    print(table(["targets", "parameters", "family", "median", "worst", "evaluations", "seconds"], [[r["targets"], r["parameters"], r["family"], "%.1e" % r["median"], "%.1e" % r["worst"], "%.0f" % r["evaluations"], "%.1f" % r["seconds"]] for r in results["expressivity"]]))
    print()

    checkpoints = sorted({steps // 6, steps // 2, steps})
    x = torch.linspace(0, 1, N_SAMPLES, dtype=torch.float64)
    results["displacement"] = {name: float((targets - x).abs().amax(1).median()) for name, targets in sets.items()}
    results["optimisation"] = measure_optimisation(sets, 16, (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1), steps, checkpoints)
    print("OPTIMISATION: warp recovered from a signal and its warped copy, Adam, %d steps, 16 parameters, best rate of each family" % steps)
    print("(median over %d targets of the largest error of the warp; recovered = error below 0.01)" % n_targets)
    print("(the signal has periods 0.5, 0.2 and 0.11; median largest displacement of the targets: %s)" % ", ".join("%s %.2f" % item for item in results["displacement"].items()))
    print(table(["targets", "family", "rate"] + ["after %d" % step for step in checkpoints] + ["recovered"], [[r["targets"], r["family"], r["rate"]] + ["%.1e" % r["after"][step] for step in checkpoints] + ["%.0f%%" % (100 * r["recovered"])] for r in results["optimisation"]]))

    if args.json:
        with open(args.json, "w") as file:
            json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
