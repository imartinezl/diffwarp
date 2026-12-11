"""Recovering a known deformation of an image: BoxWarp next to scaling and squaring.

    python benchmarks/fit_box.py [--quick] [--pilot] [--json results.json]

An image with a closed formula is deformed by the flow of a smooth field that is none of the
fields the methods can represent (a few sines, integrated with many Runge-Kutta steps), so no
method is fitted to data of its own making. Each method then looks for the map w that makes
moving(w(p)) equal to fixed(p) at every pixel, by Adam on the mean squared difference, from
the identity. Since the true map is known, what counts is how far the recovered map is from
it, not only how well the images match.

Methods
  BoxWarp            the closed-form sub-steps, with the step or the nodal basis; "compiled" is
                     the same map with `compiled=True`
  same field, S&S    the field of a BoxWarp (nodal basis) at the pixels, integrated by scaling
                     and squaring: the same parameters, another integrator
  dense field, S&S   a velocity per pixel, with a penalty on its differences between pixels

Columns
  image      mean squared difference between the images at the end, relative to the start
  map        mean distance, in pixels, between the recovered map and the true one
  folds      pixels where the map turns over (determinant <= 0): exact for BoxWarp, by finite
             differences of the map for scaling and squaring
  round trip largest distance in pixels after the map and its inverse
  ms         per iteration (forward and gradient), CPU, float32
"""
import argparse
import json
import math
import time

import torch

from bench_box import pixel_field, read, scaling_squaring
from diffwarp import BoxWarp

SIZE = (128, 128)
# Learning rates of Adam, the best in final image difference among 0.0003 ... 0.03 on an image
# apart from those of the study (`--pilot`)
RATES = {"BoxWarp step": 0.003, "BoxWarp nodal": 0.01, "same field, S&S": 0.01, "dense field, S&S": 0.003}


def image_at(points, seed):
    """A smooth image with a closed formula at the points [..., 2] of the unit square: blobs
    of several sizes on a slow wave."""
    rng = torch.Generator().manual_seed(1000 + seed)
    value = torch.zeros(points.shape[:-1], dtype=points.dtype)
    for _ in range(14):
        centre = torch.rand(2, dtype=points.dtype, generator=rng)
        width = 0.04 + 0.07 * torch.rand(1, dtype=points.dtype, generator=rng)
        sign = 1.0 if torch.rand(1, generator=rng) < 0.7 else -0.6
        value = value + sign * torch.exp(-((points - centre) ** 2).sum(-1) / (2 * width**2))
    wave = torch.sin(2 * math.pi * (1.3 * points[..., 0] + 0.8 * points[..., 1])) + torch.cos(2 * math.pi * (0.7 * points[..., 0] - 1.6 * points[..., 1]))
    return value + 0.25 * wave


def true_map(points, seed, displacement):
    """The points [n, 2] after a unit of time along a smooth field of sines that keeps the
    square, scaled so that the largest displacement is `displacement` sides (float64, 200
    Runge-Kutta steps of order four)."""
    rng = torch.Generator().manual_seed(2000 + seed)
    waves = [(torch.rand(4, 2, dtype=torch.float64, generator=rng) * 3 - 1.5, torch.rand(4, dtype=torch.float64, generator=rng) * 6.28, torch.randn(4, dtype=torch.float64, generator=rng)) for _ in range(2)]

    def field(p):
        parts = []
        for k, (frequency, phase, weight) in enumerate(waves):
            inner = (torch.sin(2 * math.pi * p @ frequency.T + phase) * weight).sum(-1)
            parts.append(torch.sin(math.pi * p[:, k]) * inner)
        return torch.stack(parts, -1)

    def flow(scale, n=200):
        p, h = points.double(), 1.0 / n
        for _ in range(n):
            k1 = scale * field(p)
            k2 = scale * field(p + h / 2 * k1)
            k3 = scale * field(p + h / 2 * k2)
            k4 = scale * field(p + h * k3)
            p = (p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)).clamp(0, 1)
        return p

    scale = displacement
    for _ in range(6):  # the displacement grows almost in proportion to the field
        reached = (flow(scale, 50) - points.double()).norm(dim=-1).max()
        scale = scale * displacement / reached
    return flow(scale)


def finite_difference_folds(y):
    """Share of pixels where the map y [H, W, 2] turns over, by forward differences."""
    a, b = y[1:, :-1] - y[:-1, :-1], y[:-1, 1:] - y[:-1, :-1]
    return (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0] <= 0).double().mean().item()


def fit(method, cells, penalty, moving, fixed, truth, steps, rate=None):
    """One fit; the measurements of the map at the end."""
    points = BoxWarp((2, 2)).grid(SIZE)
    identity = points.reshape(1, *SIZE, 2)
    pixels = points.new_tensor([n - 1 for n in SIZE])
    start = ((moving - fixed) ** 2).mean().item()
    if method.startswith("BoxWarp"):
        warp = BoxWarp(cells, n_steps=2, basis=method.split()[1].strip(","), validate=False, compiled="compiled" in method)
        if warp.compiled:  # the first calls compile: they are not part of the time of an iteration
            ((warp.warp_image(moving, warp.identity_params().requires_grad_()) - fixed) ** 2).mean().backward()
        theta = warp.identity_params().requires_grad_()

        def loss():
            return ((warp.warp_image(moving, theta) - fixed) ** 2).mean()
    elif method == "same field, S&S":
        warp = BoxWarp(cells, basis="nodal", validate=False)
        theta = warp.identity_params().requires_grad_()

        def displacement():
            return scaling_squaring(pixel_field(warp, theta, SIZE)[0], identity)
    else:
        theta = torch.zeros(1, 2, *SIZE, requires_grad=True)

        def displacement():
            return scaling_squaring(theta, identity)

    if not method.startswith("BoxWarp"):

        def loss():
            match = ((read(moving, identity + displacement().movedim(1, -1)) - fixed) ** 2).mean()
            if not penalty:
                return match
            v = theta * pixels.reshape(1, 2, 1, 1)  # in pixels per unit of time
            return match + penalty * ((v[:, :, 1:] - v[:, :, :-1]) ** 2).mean() + penalty * ((v[:, :, :, 1:] - v[:, :, :, :-1]) ** 2).mean()

    optimiser = torch.optim.Adam([theta], lr=rate or RATES[method.replace(", compiled", "")])
    began = time.perf_counter()
    for _ in range(steps):
        optimiser.zero_grad()
        loss().backward()
        optimiser.step()
    seconds = time.perf_counter() - began

    with torch.no_grad():
        if method.startswith("BoxWarp"):
            y, log_det = warp.forward_with_log_determinant(points, theta)
            y = y[0]
            folds = (log_det.exp() <= 0).double().mean().item()
            back = warp.inverse(y, theta)[0]
            image = ((warp.warp_image(moving, theta) - fixed) ** 2).mean().item()
        else:
            there = displacement()
            y = (identity + there.movedim(1, -1)).reshape(-1, 2)
            folds = finite_difference_folds(y.reshape(*SIZE, 2))
            field = pixel_field(warp, theta, SIZE)[0] if method == "same field, S&S" else theta
            back = y + read(scaling_squaring(-field, identity), y.reshape(1, *SIZE, 2)).movedim(1, -1).reshape(-1, 2)
            image = ((read(moving, y.reshape(1, *SIZE, 2)) - fixed) ** 2).mean().item()
    return {
        "method": method,
        "cells": "x".join(map(str, cells)) if cells else "",
        "penalty": penalty,
        "parameters": theta.numel(),
        "image": image / start,
        "map": ((y - truth) * pixels).norm(dim=-1).mean().item(),
        "folds": folds,
        "round_trip": ((back - points) * pixels).norm(dim=-1).max().item(),
        "ms": 1e3 * seconds / steps,
    }


def methods():
    rows = [(basis, cells, 0.0) for cells in ((8, 8), (16, 16)) for basis in ("BoxWarp step", "BoxWarp nodal", "BoxWarp nodal, compiled")]
    rows += [("same field, S&S", cells, 0.0) for cells in ((8, 8), (16, 16))]
    rows += [("dense field, S&S", None, penalty) for penalty in (0.0, 0.001, 0.01, 0.1)]
    return rows


def problem(seed, displacement):
    points = BoxWarp((2, 2)).grid(SIZE, torch.float64)
    truth = true_map(points, seed, displacement)
    moving = image_at(points, seed).reshape(1, 1, *SIZE).float()
    fixed = image_at(truth, seed).reshape(1, 1, *SIZE).float()
    return moving, fixed, truth.float()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="one image and fewer iterations")
    parser.add_argument("--pilot", action="store_true", help="try several learning rates on an image apart from those of the study")
    parser.add_argument("--json", help="also write the numbers to this file")
    args = parser.parse_args()
    torch.manual_seed(0)
    steps = 100 if args.quick else 400
    print("torch %s, %d CPU threads, images of %dx%d, %d iterations of Adam" % (torch.__version__, torch.get_num_threads(), *SIZE, steps))

    if args.pilot:
        moving, fixed, truth = problem(99, 8 / 127)
        for method, cells, penalty in methods():
            for rate in (0.0003, 0.001, 0.003, 0.01, 0.03):
                row = fit(method, cells, penalty, moving, fixed, truth, steps, rate)
                print("%-18s %-6s penalty %-5s rate %-7s image %.4f map %.3f" % (method, row["cells"], penalty, rate, row["image"], row["map"]), flush=True)
        return

    results = []
    for pixels in (4, 10):
        seeds = (0,) if args.quick else (0, 1, 2)
        runs = {}
        for seed in seeds:
            moving, fixed, truth = problem(seed, pixels / (SIZE[0] - 1))
            for key in methods():
                runs.setdefault(key, []).append(fit(*key, moving, fixed, truth, steps))
        points = BoxWarp((2, 2)).grid(SIZE)
        print("\nLargest displacement %d pixels; mean of %d images; without any map the distance to the true one is %.2f pixels" % (pixels, len(seeds), sum(((problem(seed, pixels / (SIZE[0] - 1))[2] - points) * (SIZE[0] - 1)).norm(dim=-1).mean().item() for seed in seeds) / len(seeds)))
        print("%-24s %-6s %8s %10s %9s %8s %8s %11s %7s" % ("method", "cells", "penalty", "parameters", "image", "map", "folds", "round trip", "ms"))
        for (method, cells, penalty), rows in runs.items():
            mean = {name: sum(row[name] for row in rows) / len(rows) for name in ("image", "map", "folds", "round_trip", "ms")}
            mean.update(method=method, cells=rows[0]["cells"], penalty=penalty, parameters=rows[0]["parameters"], displacement=pixels, worst_map=max(row["map"] for row in rows))
            results.append(mean)
            print("%-24s %-6s %8s %10d %9.4f %8.3f %7.2f%% %11.1e %7.1f" % (method, mean["cells"], penalty or "", mean["parameters"], mean["image"], mean["map"], 100 * mean["folds"], mean["round_trip"], mean["ms"]), flush=True)
    if args.json:
        with open(args.json, "w") as file:
            json.dump({"torch": torch.__version__, "size": SIZE, "steps": steps, "rates": RATES, "rows": results}, file, indent=1)


if __name__ == "__main__":
    main()
