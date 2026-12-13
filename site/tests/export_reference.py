"""Reference values for the JavaScript port of the warps (site/src/lib), from the library itself.

    PYTHONPATH=src python site/tests/export_reference.py

run from the root of the repository, writes site/tests/reference.json. `npm test`, in site/,
compares the port with it. Run it again when the library changes what a warp computes.
"""
import json
import math
import sys
from pathlib import Path

import torch

from diffwarp import CPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, losses, nodal_basis
from diffwarp.box import box_flow, box_velocity, split_schedule
from diffwarp.functional import cpa_flow, cpa_flow_numeric, increasing_knots
from diffwarp.triangle import triangle_flow, triangle_mesh, triangle_velocity

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))
from compare_families import signal, smooth_targets  # noqa: E402  (the maps and the signal of the studies)

torch.manual_seed(0)
f64 = torch.float64
N_POINTS = 24
cases = []


def numbers(tensor):
    """A row of a tensor as a list for JSON: NaN and infinities, which JSON does not have, as null."""
    return [v if math.isfinite(v) else None for v in tensor.reshape(-1).tolist()]


def field(n, scale, still_ends=True):
    V = scale * torch.randn(1, n + 1, dtype=f64)
    if still_ends:
        V[:, 0] = 0
        V[:, -1] = 0
    return V


# The closed-form flow: cells of equal and of different widths, still and free ends
for n in (2, 8, 16):
    for scale in (0.3, 2.0, 8.0):
        x = torch.rand(N_POINTS, dtype=f64)
        V = field(n, scale)
        widths = torch.rand(n, dtype=f64) + 0.1
        vertices = torch.cat([torch.zeros(1, dtype=f64), torch.cumsum(widths, 0)]) / widths.sum()
        vertices[-1] = 1.0
        for name, W, X, times in (
            ("flow", V, None, (1.0, 0.37, -1.0, 2.5)),
            ("flow, cells of different widths", V, vertices, (1.0, -0.8)),
            ("flow, free ends", field(n, scale, still_ends=False), None, (0.2 / scale, 1.0)),
        ):
            for t in times:
                y, log = cpa_flow(x, W, t=t, log_derivative=True, vertices=X)
                cases.append(dict(kind=name, V=numbers(W), X=None if X is None else numbers(X), x=numbers(x), t=t, y=numbers(y), log=numbers(log)))

        # The same field with steps: an approximation, which the port must repeat step by step.
        # Steps that are too long for the field are unstable and multiply the rounding, so two
        # correct implementations then differ (by 1e-6 with slope x step = 8, in a first try):
        # the field is weakened until its largest slope times the step is at most 1.
        steepest = ((V[:, 1:] - V[:, :-1]).abs().max() * n).item()
        for method, n_steps in (("euler", 1), ("euler", 7), ("rk4", 3), ("rk4", 50)):
            W = V * min(1.0, n_steps / steepest)
            for t in (1.0, -1.0):
                y, log = cpa_flow_numeric(x, W, t=t, n_steps=n_steps, method=method, log_derivative=True)
                cases.append(dict(kind="flow in steps", V=numbers(W), x=numbers(x), t=t, n_steps=n_steps, method=method, y=numbers(y), log=numbers(log)))

# The two bases of the flow: the vertex velocities that the parameters stand for
for n in (2, 5, 16):
    theta = torch.randn(1, n - 1, dtype=f64)
    cases.append(dict(kind="step basis", theta=numbers(theta), V=numbers(CPAWarp(n).vertex_velocities(theta))))
    cases.append(dict(kind="nodal basis", theta=numbers(theta), V=numbers(CPAWarp(n, basis=nodal_basis(n)).vertex_velocities(theta))))

# Knots out of unconstrained numbers
for K in (2, 5, 16):
    for min_step in (0.0, 1e-3):
        logits = 2 * torch.randn(1, K, dtype=f64)
        cases.append(dict(kind="increasing knots", logits=numbers(logits), min_step=min_step, knots=numbers(increasing_knots(logits, min_step=min_step))))

# The piecewise-linear map and the spline, forwards and backwards, from their parameters
for name, make in (("piecewise linear", PiecewiseLinearWarp), ("rational quadratic", RationalQuadraticWarp)):
    for K in (2, 5, 16):
        for scale in (0.5, 2.0):
            warp = make(K)
            params = scale * torch.randn(1, warp.n_params, dtype=f64)
            x = torch.cat([torch.rand(N_POINTS, dtype=f64), torch.tensor([0.0, 1.0], dtype=f64)])
            y, log = warp.forward_with_log_derivative(x, params)
            back, log_back = warp.inverse_with_log_derivative(x, params)
            cases.append(dict(kind=name, params=numbers(params), x=numbers(x), y=numbers(y), log=numbers(log), back=numbers(back), log_back=numbers(log_back)))

# ---------------------------------------------------------------------------------------------
# What the lessons after the fourth add. New cases go after the ones above, so that the random
# numbers of those do not change.

# BoxWarp in two dimensions: the field at the vertices, the velocity at some points and the map
for n0, n1 in ((2, 2), (4, 4), (3, 5)):
    for scale in (0.1, 0.4):
        U0 = scale * torch.randn(1, n0 + 1, n1 + 1, dtype=f64)
        U1 = scale * torch.randn(1, n0 + 1, n1 + 1, dtype=f64)
        U0[:, 0] = U0[:, -1] = 0  # no component across a side
        U1[:, :, 0] = U1[:, :, -1] = 0
        points = torch.rand(1, N_POINTS, 2, dtype=f64)
        velocity = box_velocity(points, [U0, U1])
        for t, n_steps in ((1.0, 1), (1.0, 3), (-0.7, 2)):
            image, log_det = box_flow(points, [U0, U1], t=t, n_steps=n_steps)
            cases.append(dict(kind="box", U0=U0[0].tolist(), U1=U1[0].tolist(), points=numbers(points), velocity=numbers(velocity), t=t, n_steps=n_steps, image=numbers(image), log_det=numbers(log_det)))
for n_dims, n_steps in ((2, 1), (2, 3), (3, 2)):
    cases.append(dict(kind="split schedule", n_dims=n_dims, n_steps=n_steps, schedule=[list(pair) for pair in split_schedule(n_dims, n_steps)]))

# TriangleWarp: the mesh, the velocity at some points and the flow
for n0, n1 in ((1, 1), (3, 3), (2, 4)):
    mesh = triangle_mesh((n0, n1))
    cases.append(dict(kind="triangle mesh", n_cells=[n0, n1], vertices=numbers(mesh.vertices), triangles=mesh.triangles.reshape(-1).tolist(), neighbours=mesh.neighbours.reshape(-1).tolist()))
    for scale in (0.05, 0.3):
        velocities = scale * torch.randn(1, mesh.vertices.shape[0], 2, dtype=f64)
        velocities[0, :, 0] *= ((mesh.vertices[:, 0] > 0) & (mesh.vertices[:, 0] < 1)).to(f64)  # no component across a side
        velocities[0, :, 1] *= ((mesh.vertices[:, 1] > 0) & (mesh.vertices[:, 1] < 1)).to(f64)
        points = torch.rand(1, N_POINTS, 2, dtype=f64)
        velocity = triangle_velocity(points, velocities, (n0, n1))
        for t in (1.0, -0.6):
            image, log_det = triangle_flow(points, velocities, (n0, n1), t=t)
            cases.append(dict(kind="triangle", n_cells=[n0, n1], velocities=numbers(velocities), points=numbers(points), velocity=numbers(velocity), t=t, image=numbers(image), log_det=numbers(log_det)))

# Joint alignment: series read at warped positions, and the losses of one class
warp = CPAWarp(8, basis=nodal_basis(8))
for n, strength in ((60, 0.05), (150, 0.12)):
    x = warp.grid(n, dtype=f64)
    waves = torch.randn(5, 3, 2, dtype=f64)
    series = sum(waves[:, k, :1] * torch.sin(2 * math.pi * (k + 1) * x + 3 * waves[:, k, 1:]) for k in range(3))
    theta = strength * torch.randn(5, warp.n_params, dtype=f64)
    labels = torch.zeros(5, dtype=torch.long)
    aligned = warp.warp_signal(series, theta)
    cases.append(
        dict(
            kind="alignment",
            series=[numbers(row) for row in series],
            theta=[numbers(row) for row in theta],
            fields=[numbers(row) for row in warp.vertex_velocities(theta)],
            forward=[numbers(row) for row in warp(x, theta)],
            backward=[numbers(row) for row in warp.inverse(x, theta)],
            aligned=[numbers(row) for row in aligned],
            variance=float(losses.within_class_variance(aligned, labels, 1)),
            centred=[numbers(row) for row in losses.centred(theta, labels, 1)],
            priors=[dict(sigma=sigma, length=length, value=float(losses.smoothness_prior(warp, theta, sigma, length))) for sigma, length in ((0.1, 0.1), (0.5, 0.3))],
            inverse_consistency=float(losses.inverse_consistency(warp, series, theta, labels, 1)),
            square_root_velocity=[numbers(row) for row in losses.square_root_velocity(series)],
            elastic_variance=float(losses.elastic_variance(warp, series, theta, labels, 1)),
        )
    )

# The maps of the studies in benchmarks/, and a descent as the recovery study makes it: Adam from
# the identity on the squared difference between a signal read through the warp and through the target
for amplitude in (0.25, 0.5):
    coefficients = torch.randn(2, 4, 2, generator=torch.Generator().manual_seed(1), dtype=f64)  # as smooth_targets draws them
    targets = smooth_targets(2, amplitude, seed=1)
    for row in range(2):
        cases.append(dict(kind="smooth target", coefficients=coefficients[row].tolist(), amplitude=amplitude, values=numbers(targets[row])))
    x = torch.linspace(0, 1, 201, dtype=f64)
    target = targets[:1, ::2]
    for basis, model, rate in (("nodal", CPAWarp(17, basis=nodal_basis(17, dtype=f64)), 0.003), ("step", CPAWarp(17), 0.01)):
        params = torch.zeros(1, model.n_params, dtype=f64, requires_grad=True)
        optimiser = torch.optim.Adam([params], lr=rate)
        for _ in range(40):
            optimiser.zero_grad()
            loss = (signal(model(x, params)) - signal(target)).square().mean()
            loss.backward()
            optimiser.step()
        cases.append(dict(kind="descent", basis=basis, rate=rate, steps=40, target=numbers(target), params=numbers(params.detach()), loss=float((signal(model(x, params.detach())) - signal(target)).square().mean())))

# The alignment of lesson 7: five recordings of one template, each read through its own warp and
# with its own height, aligned by 300 steps of Adam from the identity with each of the three losses
bump = lambda x, mean, width: torch.exp(-0.5 * ((x - mean) / width) ** 2)  # noqa: E731
template = lambda x: 0.95 * bump(x, 0.2, 0.05) + 0.5 * bump(x, 0.48, 0.035) + 0.72 * bump(x, 0.77, 0.06)  # noqa: E731
recorded = CPAWarp(8, basis=nodal_basis(8))
fields = torch.tensor(
    [
        [0.1, 0.14, 0.08, 0.02, -0.03, -0.02, 0.02],
        [-0.08, -0.12, -0.1, -0.04, 0.03, 0.08, 0.05],
        [0.03, -0.02, -0.09, -0.12, -0.07, 0.02, 0.06],
        [-0.02, 0.05, 0.11, 0.09, 0.02, -0.07, -0.08],
        [0.05, 0.02, -0.03, 0.04, 0.1, 0.11, 0.06],
    ],
    dtype=f64,
)
heights = torch.tensor([1, 0.9, 1.1, 0.95, 1.05], dtype=f64)[:, None]
warp = CPAWarp(8)
x = warp.grid(120, dtype=f64)
series = heights * template(recorded(x, fields))
labels = torch.zeros(5, dtype=torch.long)
for loss_name in ("variance", "prior", "centred"):
    theta = torch.zeros(5, warp.n_params, dtype=f64, requires_grad=True)
    optimiser = torch.optim.Adam([theta], lr=0.01)
    used = (lambda: losses.centred(theta, labels, 1)) if loss_name == "centred" else (lambda: theta)
    for _ in range(300):
        optimiser.zero_grad()
        value = losses.within_class_variance(warp.warp_signal(series, used()), labels, 1)
        if loss_name == "prior":
            value = value + 1e-3 * losses.smoothness_prior(warp, used(), sigma=0.1, length=0.1)
        value.backward()
        optimiser.step()
    with torch.no_grad():
        after = float(losses.within_class_variance(warp.warp_signal(series, used()), labels, 1))
    cases.append(dict(kind="alignment descent", loss=loss_name, steps=300, rate=0.01, grid=numbers(x), series=[numbers(row) for row in series], before=float(losses.within_class_variance(series, labels, 1)), after=after))

out = Path(__file__).with_name("reference.json")
out.write_text(json.dumps(dict(torch=torch.__version__, cases=cases)))
print(len(cases), "cases,", out.stat().st_size // 1024, "KiB:", out)
