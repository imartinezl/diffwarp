"""Why is the closed-form flow recovered less often than the other families when a warp is found
from a signal and its warped copy by gradient descent (see compare_families.py)?

The study separates the family of maps from the coordinates in which it is optimised: the same
flows in several bases, and the same piecewise-linear maps with two sets of parameters. In each
case the parameters either act locally (one vertex, one knot) or move everything to one side of
a point, as the cumulative sums of the piecewise-linear and spline families do.

    python benchmarks/recovery_study.py [--quick] [--json results.json]
"""
import argparse
import json
import math
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from compare_families import N_SAMPLES, sine_basis, smooth_targets, table  # noqa: E402
from compare_families import signal as full_signal  # noqa: E402
from diffwarp import CPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, nodal_basis  # noqa: E402
from diffwarp import functional as F  # noqa: E402

RATES = (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)
COMPONENTS = ((1.0, 2, 0.0), (0.6, 5, 0.7), (0.3, 9, math.pi / 2))  # amplitude, cycles, phase


def signal(u, n_components=3):
    """The signal of compare_families.py, or its first (slowest) components."""
    return sum(amplitude * torch.sin(2 * math.pi * cycles * u + phase) for amplitude, cycles, phase in COMPONENTS[:n_components])


# ---------------------------------------------------------------- parametrisations


class KnotValues:
    """Piecewise-linear maps with the values at the interior knots as parameters (as offsets from
    the identity). Nothing keeps them increasing: it is here only as the local counterpart of
    PiecewiseLinearWarp, whose parameters are the logits of the heights."""

    def __init__(self, n_segments):
        self.n_segments, self.n_params = n_segments, n_segments - 1

    def knot_values(self, params):
        identity = torch.linspace(0, 1, self.n_segments + 1, dtype=params.dtype)
        return identity + torch.nn.functional.pad(params, (1, 1))

    def __call__(self, x, params):
        return F.piecewise_linear(x, self.knot_values(params))[0]


def parametrisations(which="all"):
    """name -> (model, acts): 16 parameters each (15 for the knot values)."""
    made = {
        "flow, vertex velocities": (CPAWarp(17, basis=nodal_basis(17, dtype=torch.float64)), "locally"),
        "flow, sines": (CPAWarp(17, basis=sine_basis(17) * torch.arange(1, 17, dtype=torch.float64)), "everywhere"),
        "flow, sines / j": (CPAWarp(17, basis=sine_basis(17)), "everywhere"),
        "flow, steps": (CPAWarp(17), "to one side"),  # step_basis, the default
        "piecewise linear, knot values": (KnotValues(16), "locally"),
        "piecewise linear, logits": (PiecewiseLinearWarp(16), "to one side"),
        "spline, logits": (RationalQuadraticWarp(5), "to one side"),
    }
    if which == "main":
        made = {name: made[name] for name in ("flow, vertex velocities", "flow, steps", "piecewise linear, logits", "spline, logits")}
    return made


# ---------------------------------------------------------------- measurements


def recover(model, x, targets, rate, stages, penalty=0.0):
    """Adam from the identity on the squared difference of the signals. `stages` is a list of
    (number of components of the signal, steps). `penalty` weighs the mean squared log-derivative
    of the map, and fades to zero along the run."""
    params = torch.zeros(targets.shape[0], model.n_params, dtype=torch.float64, requires_grad=True)
    optimiser = torch.optim.Adam([params], lr=rate)
    total, done = sum(steps for _, steps in stages), 0
    for n_components, steps in stages:
        observed = signal(targets, n_components)
        for _ in range(steps):
            optimiser.zero_grad()
            if penalty:
                y, log_derivative = model.forward_with_log_derivative(x, params)
                extra = penalty * (1 - done / total) ** 2 * log_derivative.square().mean(1)
            else:
                y, extra = model(x, params), 0.0
            ((signal(y, n_components) - observed).square().mean(1) + extra).sum().backward()
            optimiser.step()
            done += 1
    with torch.no_grad():
        return model(x, params), params.detach()


def best_rate(model, x, targets, stages, penalty=0.0):
    """The run, over the learning rates, that recovers most targets (then, the smallest error)."""
    best = None
    for rate in RATES:
        y, params = recover(model, x, targets, rate, stages, penalty)
        errors = (y - targets).abs().amax(1)
        result = {"rate": rate, "recovered": float((errors < 0.01).double().mean()), "median": float(errors.median()), "y": y, "params": params, "errors": errors}
        if best is None or (result["recovered"], -result["median"]) > (best["recovered"], -best["median"]):
            best = result
    return best


def fixed_points(displacement):
    """Number of sign changes of each row, ignoring what is smaller than 0.001."""
    counts = []
    for row in displacement:
        signs = torch.sign(row[row.abs() >= 1e-3])
        counts.append(int((signs[1:] != signs[:-1]).sum()))
    return torch.tensor(counts)


def describe_failures(x, targets, result):
    """What the fits that were not recovered look like."""
    failed = result["errors"] >= 0.01
    if not failed.any():
        return {"failed": 0}
    truth, found = (targets - x)[failed], (result["y"] - x)[failed]
    wrong_way = ((truth * found < 0) & (truth.abs() > 0.01) & (found.abs() > 0.01)).double().mean(1)
    steepest = lambda y: ((y[:, 1:] - y[:, :-1]) * (N_SAMPLES - 1)).clamp(min=1e-300).log().amin(1)  # noqa: E731
    return {
        "failed": int(failed.sum()),
        "extra fixed points": float((fixed_points(found) > fixed_points(truth)).double().mean()),
        "wrong way": float(wrong_way.median()),
        "squeeze found": float(steepest(result["y"][failed]).median()),
        "squeeze target": float(steepest(targets[failed]).median()),
    }


def first_step(model, x, targets):
    """Cosine between the true displacement and the displacement that the first step produces:
    a step along minus the gradient, and the first step of Adam (minus the sign of the gradient)."""
    params = torch.zeros(targets.shape[0], model.n_params, dtype=torch.float64, requires_grad=True)
    (gradient,) = torch.autograd.grad((signal(model(x, params)) - signal(targets)).square().mean(1).sum(), params)
    truth = targets - x
    with torch.no_grad():
        steps = {"gradient": -gradient / gradient.norm(dim=1, keepdim=True), "Adam": -gradient.sign()}
        return {name: float(torch.nn.functional.cosine_similarity(model(x, 1e-3 * step) - x, truth, dim=1).median()) for name, step in steps.items()}


# ---------------------------------------------------------------- report


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--quick", action="store_true", help="few targets and steps, to check that it runs")
    parser.add_argument("--json", help="also write the numbers to this file")
    args = parser.parse_args()
    n_targets, steps = (4, 60) if args.quick else (32, 600)
    x = torch.linspace(0, 1, N_SAMPLES, dtype=torch.float64)
    assert torch.allclose(signal(x), full_signal(x), rtol=0, atol=1e-12)
    sets = {"mild": smooth_targets(n_targets, 0.25, seed=1), "medium": smooth_targets(n_targets, 0.5, seed=1)}
    displacement = {name: float((targets - x).abs().amax(1).median()) for name, targets in sets.items()}
    percent = lambda value: "%.0f%%" % (100 * value)  # noqa: E731
    results = {"targets": n_targets, "steps": steps, "displacement": displacement}

    print("%d targets per set, Adam for %d steps from the identity, best of the rates %s" % (n_targets, steps, ", ".join("%g" % rate for rate in RATES)))
    print("signal: periods 0.5, 0.2 and 0.11; median largest displacement of the targets: mild %.2f, medium %.2f" % (displacement["mild"], displacement["medium"]))
    print("recovered: largest error of the warp below 0.01\n")

    # 1. The same maps in other coordinates
    plain = [(3, steps)]
    runs = {name: {set_name: best_rate(model, x, targets, plain) for set_name, targets in sets.items()} for name, (model, _) in parametrisations().items()}
    rows = []
    for name, (model, acts) in parametrisations().items():
        mild, medium = runs[name]["mild"], runs[name]["medium"]
        rows.append([name, acts, percent(mild["recovered"]), percent(medium["recovered"]), "%.1e" % mild["median"], "%.1e" % medium["median"], "%g / %g" % (mild["rate"], medium["rate"])])
    print("1. PARAMETRISATION: the same maps, optimised in other coordinates")
    print(table(["parameters", "each one acts", "mild", "medium", "median error, mild", "medium", "rates"], rows))
    knots = {set_name: parametrisations()["piecewise linear, knot values"][0].knot_values(runs["piecewise linear, knot values"][set_name]["params"]) for set_name in sets}
    increasing = {set_name: float((Y[:, 1:] > Y[:, :-1]).all(1).double().mean()) for set_name, Y in knots.items()}
    print("(the knot values stay increasing in %s of the mild fits and %s of the medium ones)\n" % (percent(increasing["mild"]), percent(increasing["medium"])))
    results["parametrisation"] = {name: {set_name: {key: run[key] for key in ("rate", "recovered", "median")} for set_name, run in by_set.items()} for name, by_set in runs.items()}
    results["knot values increasing"] = increasing

    # 2. The first step
    rows, results["first step"] = [], {}
    for name, (model, _) in parametrisations().items():
        cosines = {set_name: first_step(model, x, targets) for set_name, targets in sets.items()}
        results["first step"][name] = cosines
        rows.append([name] + ["%.2f" % cosines[set_name][kind] for kind in ("gradient", "Adam") for set_name in sets])
    print("2. FIRST STEP: cosine between the displacement it produces and the true one (median over the targets)")
    print(table(["parameters", "gradient, mild", "gradient, medium", "Adam, mild", "Adam, medium"], rows))
    print()

    # 3. What the failures look like
    rows, results["failures"] = [], {}
    for name in parametrisations():
        pooled = {key: torch.cat([runs[name][set_name][key] for set_name in sets]) for key in ("y", "errors")}
        described = describe_failures(x, torch.cat(list(sets.values())), pooled)
        results["failures"][name] = described
        squeeze = lambda value: "not increasing" if value < -100 else "%.1f" % value  # noqa: E731
        rows.append([name, described["failed"]] + ([percent(described["extra fixed points"]), percent(described["wrong way"]), squeeze(described["squeeze found"]), squeeze(described["squeeze target"])] if described["failed"] else ["", "", "", ""]))
    print("3. FAILURES, both sets together: fits that are not recovered")
    print("(extra fixed points: the fit crosses the identity more often than the target; wrong way: share of the")
    print(" interval that moves against the target, median; squeeze: smallest log-derivative, of the fit / of the target)")
    print(table(["parameters", "failed", "with extra fixed points", "wrong way", "squeeze, fit", "target"], rows))
    print()

    # 4. How much of it is the fastest component of the signal
    rows, results["signal"] = [], {}
    for name, (model, _) in parametrisations("main").items():
        row, results["signal"][name] = [name], {}
        for n_components in (1, 2, 3):
            for set_name, targets in sets.items():
                recovered = runs[name][set_name]["recovered"] if n_components == 3 else best_rate(model, x, targets, [(n_components, steps)])["recovered"]
                results["signal"][name]["%d components, %s" % (n_components, set_name)] = recovered
                row.append(percent(recovered))
        rows.append(row)
    print("4. SIGNAL: recovered when the signal has only its slowest components (periods 0.5; 0.5 and 0.2; all three)")
    print(table(["parameters", "1, mild", "1, medium", "2, mild", "2, medium", "3, mild", "3, medium"], rows))
    print()

    # 5. What helps, and whom
    remedies = {
        "as above": (plain, 0.0),
        "slow components first": ([(1, steps // 3), (2, steps // 3), (3, steps - 2 * (steps // 3))], 0.0),
        "fading penalty 0.03": (plain, 0.03),
        "fading penalty 0.3": (plain, 0.3),
        "both (penalty 0.3)": ([(1, steps // 3), (2, steps // 3), (3, steps - 2 * (steps // 3))], 0.3),
    }
    rows, results["remedies"] = [], {}
    for name, (model, _) in parametrisations("main").items():
        row, results["remedies"][name] = [name], {}
        for remedy, (stages, penalty) in remedies.items():
            recovered = [runs[name][set_name]["recovered"] if remedy == "as above" else best_rate(model, x, targets, stages, penalty)["recovered"] for set_name, targets in sets.items()]
            results["remedies"][name][remedy] = dict(zip(sets, recovered))
            row.append("%s / %s" % tuple(percent(value) for value in recovered))
        rows.append(row)
    print("5. REMEDIES: recovered, mild / medium (penalty: on the mean squared log-derivative of the map, fading to zero)")
    print(table(["parameters"] + list(remedies), rows))

    if args.json:
        with open(args.json, "w") as file:
            json.dump(results, file, indent=1)


if __name__ == "__main__":
    main()
