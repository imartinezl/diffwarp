"""Timings of BoxWarp next to scaling and squaring of a field of pixels, and how well each
undoes itself.

    python benchmarks/bench_box.py [mps] [large] [compile]

`mps` adds the Apple GPU, `large` a volume of 128 x 128 x 128 and `compile` BoxWarp with
`compiled=True` (its first calls, which compile, are timed apart). Times are the best of several
runs, in milliseconds, float32, for the map on every pixel of the grid. "forward" runs without
autograd; "both" is forward plus the gradient of a loss on the positions with respect to what
each method optimises: the parameters of BoxWarp (velocities at the vertices of a coarse grid)
and the velocity at every pixel for scaling and squaring.

The two start from the same field, a smooth random one whose largest velocity is `amplitude`
(in sides of the box per unit of time), sampled at the pixels for scaling and squaring.

"round trip" is the largest distance, in pixels, between a pixel and where it returns after the
map and its inverse. The inverse of BoxWarp is the same sub-steps backwards; that of scaling and
squaring is scaling and squaring of the opposite field, read between pixels.
"""
import sys
import time

import torch
import torch.nn.functional as F

from diffwarp import BoxWarp

CASES = [  # (pixels, cells)
    ((256, 256), (8, 8)),
    ((512, 512), (16, 16)),
    ((64, 64, 64), (8, 8, 8)),
]
LARGE = [((128, 128, 128), (16, 16, 16))]


def smooth_theta(warp, amplitude, smooth=2.0, seed=0, dtype=torch.float32):
    """Parameters [1, n_params] of a smooth random field for a BoxWarp with the nodal basis:
    white noise at the vertices, blurred over `smooth` cells, tapered to zero on the two faces
    across the axis of each component and scaled so that the largest velocity is `amplitude`."""
    generator = torch.Generator().manual_seed(seed)
    pieces = []
    for k, n_k in enumerate(warp.n_cells):
        U = torch.randn([n + 1 for n in warp.n_cells], dtype=torch.float64, generator=generator)
        for axis, n in enumerate(warp.n_cells):
            i = torch.arange(n + 1, dtype=torch.float64)
            kernel = torch.exp(-0.5 * ((i[:, None] - i[None, :]) / smooth) ** 2)
            U = torch.tensordot(kernel / kernel.sum(1, keepdim=True), U.movedim(axis, 0), dims=1).movedim(0, axis)
        U = U.movedim(k, -1) * torch.sin(torch.pi * torch.linspace(0, 1, n_k + 1, dtype=torch.float64))
        pieces.append((amplitude * U / U.abs().max())[..., 1:-1].movedim(-1, k).reshape(-1))
    return torch.cat(pieces)[None].to(dtype)


def read(field, where):
    """`field` [n, c, *size] between its pixels, at the positions `where` [n, *size, d] of the
    unit box (first coordinate along the first axis of the pixels)."""
    return F.grid_sample(field, (2 * where - 1).flip(-1), mode="bilinear", padding_mode="border", align_corners=True)


def scaling_squaring(v, identity, n_squarings=7):
    """Displacement [n, d, *size] after a unit of time along the field of pixels v [n, d, *size]
    (in sides of the box, components in the order of the axes): the field divided by 2^n is
    taken as a small displacement, which is composed with itself n times."""
    u = v / 2**n_squarings
    for _ in range(n_squarings):
        u = u + read(u, identity + u.movedim(1, -1))
    return u


def pixel_field(warp, theta, size):
    """The field of a BoxWarp at the pixels: ([1, d, *size], the pixels [1, *size, d])."""
    points = warp.grid(size, theta.dtype, theta.device)
    v = warp.velocity(points, theta).reshape(1, *size, warp.n_dims)
    return v.movedim(-1, 1).contiguous(), points.reshape(1, *size, warp.n_dims)


def best(fn, reps, sync):
    for _ in range(2):
        fn()
    sync()
    times = []
    for _ in range(reps):
        start = time.perf_counter()
        fn()
        sync()
        times.append(time.perf_counter() - start)
    return 1e3 * min(times)


def timings(size, cells, device, amplitude, reps, compile_too):
    """Rows (method, numbers it optimises, forward, both, seconds of the first two calls or None)."""
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    d = len(size)
    rows = []
    reference = BoxWarp(cells, basis="nodal")
    theta = smooth_theta(reference, amplitude).to(device).requires_grad_()
    points = reference.grid(size, device=device)
    target = points + 0.01
    for n_steps, compiled in [(1, False), (2, False)] + [(2, True)] * compile_too:
        warp = BoxWarp(cells, n_steps=n_steps, basis="nodal", validate=False, compiled=compiled)

        def forward():
            with torch.no_grad():
                return warp(points, theta)

        def both():
            return torch.autograd.grad(((warp(points, theta) - target) ** 2).mean(), theta)

        first = None
        if compiled:
            start = time.perf_counter()
            forward(), both(), sync()
            first = time.perf_counter() - start
        name = "BoxWarp, %d step%s%s" % (n_steps, "s" * (n_steps > 1), ", compiled" if compiled else " (%d flows of one variable)" % (2 * (d - 1) * n_steps + 1))
        rows.append((name, theta.numel(), best(forward, reps, sync), best(both, reps, sync), first))

    v, identity = pixel_field(reference, theta.detach(), size)
    v.requires_grad_()

    def forward():
        with torch.no_grad():
            return scaling_squaring(v, identity)

    def both():
        y = identity + scaling_squaring(v, identity).movedim(1, -1)
        return torch.autograd.grad(((y.reshape(-1, d) - target) ** 2).mean(), v)

    rows.append(("scaling and squaring, 7 squarings", v.numel(), best(forward, reps, sync), best(both, reps, sync), None))
    return rows


def round_trips(size, cells, amplitude, dtype):
    """Largest round-trip error in pixels: (BoxWarp with 1 step, with 2, scaling and squaring),
    and the smallest Jacobian determinant of BoxWarp with 2 steps."""
    reference = BoxWarp(cells, basis="nodal")
    theta = smooth_theta(reference, amplitude, dtype=dtype)
    points = reference.grid(size, dtype)
    pixels = points.new_tensor([n - 1 for n in size])
    errors = []
    with torch.no_grad():
        for n_steps in (1, 2):
            warp = BoxWarp(cells, n_steps=n_steps, basis="nodal")
            y, log_det = warp.forward_with_log_determinant(points, theta)
            errors.append(((warp.inverse(y, theta)[0] - points) * pixels).norm(dim=-1).max().item())
        v, identity = pixel_field(reference, theta, size)
        there = scaling_squaring(v, identity)
        back = scaling_squaring(-v, identity)
        returned = there + read(back, identity + there.movedim(1, -1))
        errors.append((returned.movedim(1, -1) * pixels).norm(dim=-1).max().item())
    return errors, log_det.exp().min().item()


def main():
    devices = ["cpu"] + (["mps"] if "mps" in sys.argv and torch.backends.mps.is_available() else [])
    cases = CASES + (LARGE if "large" in sys.argv else [])
    amplitude = 0.15
    print("torch %s, %d CPU threads, devices %s" % (torch.__version__, torch.get_num_threads(), ", ".join(devices)))
    print("\nTime in milliseconds, float32, largest velocity %.2f" % amplitude)
    print("%-22s %-5s %-46s %10s %9s %9s" % ("pixels, cells", "", "method", "parameters", "forward", "both"))
    for size, cells in cases:
        n_pixels = 1
        for n in size:
            n_pixels *= n
        case = "%s, %s" % ("x".join(map(str, size)), "x".join(map(str, cells)))
        for device in devices:
            for name, n_params, forward, both, first in timings(size, cells, device, amplitude, 7 if n_pixels < 1e6 else 3, "compile" in sys.argv):
                note = "" if first is None else "   (first calls: %.1f s)" % first
                print("%-22s %-5s %-46s %10d %9.1f %9.1f%s" % (case, device, name, n_params, forward, both, note), flush=True)

    print("\nLargest round-trip error in pixels (CPU), and the smallest Jacobian determinant of BoxWarp")
    print("%-22s %-8s %9s %14s %14s %14s %12s" % ("pixels, cells", "numbers", "velocity", "BoxWarp 1 step", "BoxWarp 2", "scal. and sq.", "determinant"))
    for size, cells in (((256, 256), (8, 8)), ((64, 64, 64), (8, 8, 8))):
        case = "%s, %s" % ("x".join(map(str, size)), "x".join(map(str, cells)))
        for dtype in (torch.float32, torch.float64):
            for strength in (0.05, 0.15, 0.4):
                errors, determinant = round_trips(size, cells, strength, dtype)
                print("%-22s %-8s %9.2f %14.1e %14.1e %14.1e %12.3f" % (case, str(dtype).split(".")[-1], strength, *errors, determinant), flush=True)


if __name__ == "__main__":
    main()
