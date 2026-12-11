"""TriangleWarp next to the ways of integrating the same field that take steps.

    python benchmarks/bench_triangle.py [mps] [quick] [accuracy]

`mps` adds the Apple GPU, `quick` runs one small case and `accuracy` only the first table.

The field is the same for all: affine on each triangle of the mesh of a TriangleWarp, smooth,
with the largest velocity equal to `amplitude` (in sides of the square per unit of time). The
map is computed at every pixel of a grid.

  exact         TriangleWarp: each point followed from triangle to triangle.
  fixed steps   What libcpab and FG-CPAB do: the time is cut in equal steps and in each one a
                point moves with the exact flow of the triangle it starts the step in, as if it
                did not leave it. Written here on the tables of TriangleWarp.
  scaling and squaring
                The field sampled at the pixels and composed with itself 7 times, reading
                between pixels: what registration of images uses.
  BoxWarp       Another field of the same strength (one coordinate at a time, 2 steps): not the
                same map, only its cost.

"error" is the distance, in pixels, to the exact flow in float64 (which the tests check against
an ODE solver); "round trip" the largest distance between a pixel and where it comes back after
the map and its inverse, each method with its own inverse. The first table has them in float64,
where what is left is the error of each method and not the rounding. Times are the best of
several runs, in milliseconds, in float32: "forward" without autograd, "both" forward plus the
gradient of a loss on the positions with respect to the velocities at the vertices (at the
pixels, for scaling and squaring).
"""
import math
import sys

import torch

import diffwarp.triangle as triangle
from bench_box import best, read, scaling_squaring
from bench_box import smooth_theta as smooth_box
from diffwarp import BoxWarp, TriangleWarp

CASES = [  # (pixels, cells, amplitude)
    ((256, 256), (16, 16), 0.1),
    ((512, 512), (16, 16), 0.1),
    ((512, 512), (16, 16), 0.3),
    ((512, 512), (32, 32), 0.1),
]
QUICK = [((128, 128), (8, 8), 0.1)]


def smooth_theta(warp, amplitude, seed=0, waves=4):
    """Parameters [1, n_params], float64, of a smooth field: a few waves read at the vertices,
    tapered to zero at the sides, the largest velocity equal to `amplitude`."""
    generator = torch.Generator().manual_seed(seed)
    at = warp.vertices(torch.float64)
    V = torch.zeros(warp.n_vertices, 2, dtype=torch.float64)
    for k in range(2):
        for _ in range(waves):
            rate = (0.5 + 2.5 * torch.rand(2, generator=generator)) * 2 * math.pi
            phase = 2 * math.pi * torch.rand(2, generator=generator)
            V[:, k] += torch.randn((), generator=generator) * torch.sin(rate[0] * at[:, 0] + phase[0]) * torch.sin(rate[1] * at[:, 1] + phase[1])
    V = V * (torch.sin(math.pi * at[:, 0]) * torch.sin(math.pi * at[:, 1]))[:, None]
    V = amplitude * V / V.abs().max()
    n0, n1 = warp.n_cells
    corners = V[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    return torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), V[(n0 + 1) * (n1 + 1) :].reshape(-1)])[None]


def fixed_steps(points, velocities, n_cells, t=1.0, n_steps=50):
    """The scheme of libcpab and FG-CPAB on the same triangles: `n_steps` equal steps, each one
    the exact flow, for the length of the step, of the triangle the point is in when it starts."""
    n_batch, n_points = points.shape[:2]
    mesh = triangle.triangle_mesh(n_cells, points.dtype, points.device)
    a00, a01, a10, a11, u0, u1 = triangle._affine(velocities if t > 0 else -velocities, mesh).unbind(-1)
    m, d = 0.5 * (a00 + a11), 0.5 * (a00 - a11)
    delta = d * d + a01 * a10
    h = torch.full_like(m, abs(t) / n_steps)
    doublings = triangle._doublings((m.abs() + delta.abs().sqrt()).detach(), h)
    ec, es, ic, is_ = triangle._pair(m, delta, h, doublings, triangle._DEGREE[points.dtype])
    # x -> r + E (x - r) + P u, with E = exp(h A) and P its integral
    step = torch.stack(
        [ec + es * d, es * a01, es * a10, ec - es * d, (ic + is_ * d) * u0 + is_ * a01 * u1, is_ * a10 * u0 + (ic - is_ * d) * u1], -1
    )
    shift = (torch.arange(n_batch, device=points.device) * mesh.triangles.shape[0]).repeat_interleave(n_points)
    x = points.reshape(-1, 2)
    for _ in range(n_steps):
        where = triangle._locate(x.detach().clamp(0, 1), *n_cells)
        e00, e01, e10, e11, p0, p1 = step.index_select(0, shift + where).unbind(-1)
        r = mesh.geometry.index_select(0, where)[:, 6:]
        d0, d1 = x[:, 0] - r[:, 0], x[:, 1] - r[:, 1]
        x = torch.stack([r[:, 0] + e00 * d0 + e01 * d1 + p0, r[:, 1] + e10 * d0 + e11 * d1 + p1], -1)
    return x.reshape(n_batch, n_points, 2)


def pieces_per_point(points, velocities, n_cells):
    """How many pieces of trajectory the exact flow computes for each point, on average."""
    count, exit_ = [0], triangle._exit

    def counted(m, *rest):
        count[0] += m.numel()
        return exit_(m, *rest)

    triangle._exit = counted
    try:
        triangle.triangle_flow(points, velocities, n_cells)
    finally:
        triangle._exit = exit_
    return count[0] / points.shape[1]


def case(size, cells, amplitude, device, reps):
    """Rows (method, error mean, error max, round trip, forward ms, both ms), and a header."""
    sync = torch.mps.synchronize if device == "mps" else (lambda: None)
    warp = TriangleWarp(cells)
    theta64 = smooth_theta(warp, amplitude)
    grid64 = warp.grid(size, torch.float64)[None]
    exact = warp(grid64, theta64)
    scale = torch.tensor([n - 1.0 for n in size], dtype=torch.float64)
    moved = ((exact - grid64) * scale).norm(dim=-1)
    pieces = pieces_per_point(grid64, warp.velocities(theta64), cells)
    header = "%s pixels, %s cells (%d parameters), largest velocity %.2f: displacement mean %.1f px, max %.1f px (a cell is %.0f px); %.2f pieces per point" % (
        "x".join(map(str, size)), "x".join(map(str, cells)), warp.n_params, amplitude, moved.mean(), moved.max(), (size[0] - 1) / cells[0], pieces)

    theta = theta64.float().to(device)
    grid = grid64.float().to(device)
    V = warp.velocities(theta)

    def errors(y):
        distance = ((y.detach().cpu().double() - exact) * scale).norm(dim=-1)
        return distance.mean().item(), distance.max().item()

    def trip(back):
        return ((back.detach().cpu().double() - grid64) * scale).norm(dim=-1).max().item()

    def timed(forward, wrt):
        def both():
            leaf = wrt.detach().clone().requires_grad_()
            forward(leaf).square().sum().backward()

        with torch.no_grad():
            alone = best(lambda: forward(wrt), reps, sync)
        return alone, best(both, reps, sync)

    rows = []
    flow = lambda v, t=1.0: triangle.triangle_flow(grid, v, cells, t)[0]
    y = flow(V)
    rows.append(("exact (TriangleWarp)", *errors(y), trip(triangle.triangle_flow(y, V, cells, -1.0)[0]), *timed(flow, V)))
    for n_steps in (10, 50, 200):
        stepped = lambda v, n=n_steps: fixed_steps(grid, v, cells, 1.0, n)
        y = stepped(V)
        back = fixed_steps(y.clamp(0, 1), V, cells, -1.0, n_steps)
        rows.append(("fixed steps, %d" % n_steps, *errors(y), trip(back), *timed(stepped, V)))

    identity = grid.reshape(1, *size, 2)
    pixels = warp.velocity(grid, theta).reshape(1, *size, 2).movedim(-1, 1).contiguous()
    squared = lambda v: (identity + scaling_squaring(v, identity).movedim(1, -1)).reshape(1, -1, 2)
    y = squared(pixels)
    back = y + read(scaling_squaring(-pixels, identity), y.reshape(1, *size, 2)).movedim(1, -1).reshape(1, -1, 2)
    rows.append(("scaling and squaring, 7", *errors(y), trip(back), *timed(squared, pixels)))

    box = BoxWarp(cells, n_steps=2, basis="nodal")
    theta_box = smooth_box(box, amplitude).to(device)
    rows.append(("BoxWarp, 2 steps (another field)", None, None, None, *timed(lambda th: box(grid, th), theta_box)))
    return header, rows


def accuracy(size, cells, amplitude):
    """In float64: what each method is off by, with no rounding in the way."""
    warp = TriangleWarp(cells)
    theta = smooth_theta(warp, amplitude)
    grid = warp.grid(size, torch.float64)[None]
    V = warp.velocities(theta)
    exact = warp(grid, theta)
    scale = torch.tensor([n - 1.0 for n in size], dtype=torch.float64)
    px = lambda a, b: ((a - b) * scale).norm(dim=-1)
    print("\nfloat64, %s pixels, %s cells, largest velocity %.2f (displacement mean %.1f px, max %.1f px)" % (
        "x".join(map(str, size)), "x".join(map(str, cells)), amplitude, px(exact, grid).mean(), px(exact, grid).max()))
    print("  %-34s %12s %12s %12s" % ("", "error mean", "error max", "round trip"))
    print("  %-34s %12s %12s %12.2e" % ("exact (TriangleWarp)", "-", "-", px(warp.inverse(exact, theta), grid).max()))
    whole = warp(warp(grid, theta, t=0.3), theta, t=0.7)
    print("  %-34s %12.2e %12.2e %12s" % ("exact, in two stretches of time", px(whole, exact).mean(), px(whole, exact).max(), "-"))
    for n_steps in (10, 50, 200, 1000):
        y = fixed_steps(grid, V, cells, 1.0, n_steps)
        back = fixed_steps(y.clamp(0, 1), V, cells, -1.0, n_steps)
        print("  %-34s %12.2e %12.2e %12.2e" % ("fixed steps, %d" % n_steps, px(y, exact).mean(), px(y, exact).max(), px(back, grid).max()))
    identity = grid.reshape(1, *size, 2)
    pixels = warp.velocity(grid, theta).reshape(1, *size, 2).movedim(-1, 1).contiguous()
    for n_squarings in (7, 10):
        y = (identity + scaling_squaring(pixels, identity, n_squarings).movedim(1, -1)).reshape(1, -1, 2)
        back = y + read(scaling_squaring(-pixels, identity, n_squarings), y.reshape(1, *size, 2)).movedim(1, -1).reshape(1, -1, 2)
        print("  %-34s %12.2e %12.2e %12.2e" % ("scaling and squaring, %d" % n_squarings, px(y, exact).mean(), px(y, exact).max(), px(back, grid).max()))


def main():
    devices = ["cpu"] + (["mps"] if "mps" in sys.argv[1:] else [])
    cases = QUICK if "quick" in sys.argv[1:] else CASES
    torch.manual_seed(0)
    print("torch %s, %d threads" % (torch.__version__, torch.get_num_threads()))
    for amplitude in (0.1, 0.3):
        accuracy(*cases[0][:2], amplitude)
    if "accuracy" in sys.argv[1:]:
        return
    for size, cells, amplitude in cases:
        for device in devices:
            header, rows = case(size, cells, amplitude, device, reps=3 if device == "cpu" else 10)
            print("\n%s  [%s, float32]" % (header, device))
            print("  %-34s %12s %12s %12s %10s %10s" % ("", "error mean", "error max", "round trip", "forward", "both"))
            for name, mean, worst, back, forward, both in rows:
                numbers = "%12s %12s %12s" % ("-", "-", "-") if mean is None else "%12.2e %12.2e %12.2e" % (mean, worst, back)
                print("  %-34s %s %10.1f %10.1f" % (name, numbers, forward, both))


if __name__ == "__main__":
    main()
