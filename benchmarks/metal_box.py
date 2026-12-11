"""What one kernel per sub-step would give on the Apple GPU: a prototype, not part of the library.

    python benchmarks/metal_box.py

A sub-step of BoxWarp in two dimensions written by hand in the Metal shading language, where
every point walks through its cells in a loop of its own, and run with `torch.mps.compile_shader`.
One map, float32, forward only: there is no backward pass, so nothing can be trained with it.
It is here to measure how much of the time of BoxWarp is the map and how much is running it as
a few hundred tensor operations. Times are the best of several runs, in milliseconds, for the
map at every pixel with 2 steps (5 sub-steps).
"""
import time

import torch

from bench_box import pixel_field, scaling_squaring, smooth_theta
from diffwarp import BoxWarp
from diffwarp.box import box_flow, split_schedule

SOURCE = """
#include <metal_stdlib>
using namespace metal;

inline float lam(float u) {      // log(1 + u) / u
    if (fabs(u) < 0.1f) {
        return 1.0f + u * (-0.5f + u * (1.0f / 3.0f + u * (-0.25f + u * (0.2f + u * (-1.0f / 6.0f + u * (1.0f / 7.0f + u * (-0.125f + u / 9.0f)))))));
    }
    return log(1.0f + u) / u;
}

inline float phi1(float z) {     // (exp(z) - 1) / z
    if (fabs(z) < 0.1f) {
        return 1.0f + z * (0.5f + z * (1.0f / 6.0f + z * (1.0f / 24.0f + z * (1.0f / 120.0f + z * (1.0f / 720.0f + z / 5040.0f)))));
    }
    return (exp(z) - 1.0f) / z;
}

kernel void axis_flow_2d(device float* y, device float* logd, constant float* x, constant float* other, constant float* flat,
                         constant float& cells, constant float& vertices_across, constant float& time,
                         uint idx [[thread_position_in_grid]]) {
    int n = int(cells), m = int(vertices_across);
    float nf = float(n), h = 1.0f / nf, xi = x[idx];
    float s = clamp(other[idx], 0.0f, 1.0f) * float(m - 1);
    int i0 = clamp(int(floor(s)), 0, m - 2);
    float w = s - float(i0);
    int line0 = i0 * (n + 1), line1 = line0 + n + 1;
    #define FIELD(k) ((1.0f - w) * flat[line0 + (k)] + w * flat[line1 + (k)])

    int c = clamp(int(floor(xi * nf)), 0, n - 1);
    float v_lo = FIELD(c), v_hi = FIELD(c + 1);
    float a = (v_hi - v_lo) / h;
    float from_lo = xi - float(c) / nf, from_hi = xi - float(c + 1) / nf;
    float v = (from_lo <= -from_hi) ? v_lo + a * from_lo : v_hi + a * from_hi;
    bool right = v > 0.0f;
    int step = right ? 1 : -1;
    int k = c + (right ? 1 : 0);
    float v_ahead = right ? v_hi : v_lo;
    float dx = right ? -from_hi : -from_lo;

    float time_left = time, x0 = xi, v0 = v, a0 = a, log_d = 0.0f;
    int cell = c;
    bool moving = false;
    if (v_ahead * v > 0.0f && k > 0 && k < n) {
        float u = a * dx / v;
        if (u > -1.0f) {
            float tau = dx / v * lam(u);
            if (tau <= time_left) {
                moving = true; x0 = float(k) / nf; v0 = v_ahead; cell = c + step; log_d = a * tau; time_left -= tau;
            }
        }
    }
    for (int round = 0; round < n && moving; round++) {
        int k_far = clamp(k + step, 0, n);
        float v_far = FIELD(k_far);
        float a_in = (v_far - v0) / h * float(step);
        a0 = a_in;
        moving = false;
        if (v0 * v_far > 0.0f && k_far > 0 && k_far < n) {
            float crossing = fabs(h / v0) * lam((v_far - v0) / v0);
            if (crossing <= time_left) {
                log_d += a_in * crossing; time_left -= crossing; x0 = float(k_far) / nf; v0 = v_far; k = k_far; cell += step; moving = true;
            }
        }
    }
    float end = x0 + v0 * time_left * phi1(min(a0 * time_left, 80.0f));
    if (xi >= 0.0f && xi <= 1.0f) {
        end = clamp(end, float(cell) / nf, float(cell + 1) / nf);
    }
    y[idx] = end;
    logd[idx] = log_d + a0 * time_left;
}
"""

library = torch.mps.compile_shader(SOURCE)


def metal_flow(points, fields, t=1.0, n_steps=1):
    """points [n_points, 2] and fields [1, n_0 + 1, n_1 + 1] on the Apple GPU; one map, no gradients."""
    coords = [points[:, 0].contiguous(), points[:, 1].contiguous()]
    log_det = torch.zeros_like(coords[0])
    for axis, fraction in split_schedule(2, n_steps):
        U = fields[axis][0]
        flat = (U if t >= 0 else -U).movedim(axis, -1).contiguous().reshape(-1)
        y, log_d = torch.empty_like(coords[0]), torch.empty_like(coords[0])
        library.axis_flow_2d(y, log_d, coords[axis], coords[1 - axis], flat, float(U.shape[axis] - 1), float(U.shape[1 - axis]), abs(t) * fraction)
        coords[axis] = y
        log_det = log_det + log_d
    return torch.stack(coords, -1), log_det


def best(fn, reps=30):
    fn()
    torch.mps.synchronize()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        torch.mps.synchronize()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times)


def main():
    print("torch %s; forward, milliseconds, float32, 2 steps" % torch.__version__)
    print("%-12s %-7s %9s %7s %9s %9s %13s   %s" % ("pixels", "cells", "velocity", "Metal", "BoxWarp", "compiled", "scal. and sq.", "Metal against BoxWarp, and its round trip, in pixels"))
    for size, cells in (((256, 256), (8, 8)), ((512, 512), (16, 16)), ((2048, 2048), (16, 16))):
        warp = BoxWarp(cells, n_steps=2, basis="nodal", validate=False)
        compiled = BoxWarp(cells, n_steps=2, basis="nodal", validate=False, compiled=True)
        for amplitude in (0.15, 1.0):
            theta = smooth_theta(warp, amplitude).to("mps")
            points = warp.grid(size, device="mps")
            fields = warp.fields(theta)
            pixels = size[0] - 1
            with torch.no_grad():
                reference, _ = box_flow(points[None], fields, n_steps=2)
                y, _ = metal_flow(points, fields, n_steps=2)
                back, _ = metal_flow(y, fields, t=-1.0, n_steps=2)
                v, identity = pixel_field(warp, theta, size)
                times = (
                    best(lambda: metal_flow(points, fields, n_steps=2)),
                    best(lambda: warp(points, theta), 10),
                    best(lambda: compiled(points, theta), 10),
                    best(lambda: scaling_squaring(v, identity)),
                )
            differences = ((y - reference[0]).abs().max().item() * pixels, (back - points).abs().max().item() * pixels)
            print("%-12s %-7s %9.2f %7.2f %9.2f %9.2f %13.2f   %.0e, %.0e" % ("x".join(map(str, size)), "x".join(map(str, cells)), amplitude, *times, *differences), flush=True)


if __name__ == "__main__":
    main()
