"""Numerical core, as plain functions on tensors. Nothing here holds state, and nothing is
compiled but the kernels that `cpa_flow(gradient="kernel")` asks for (`_kernels`).

`cpa_flow` integrates, in closed form and without a loop over cells, the ordinary differential
equation dx/dt = v(x) for a velocity field v that is continuous and affine on each of `nc` cells:
of equal width, or between any increasing `vertices`.

How it works. In one dimension the flow is a translation in the coordinate F(x) = int dx / v(x):
F(phi^t(x)) = F(x) + t wherever v keeps its sign, and F has a closed form in every cell. So

  1. the time needed to cross each cell is computed once per batch element (nc values);
  2. its running sum Q is the clock of a point that travels through the cells: the difference of Q
     between two vertices is the time to go from one to the other;
  3. one binary search per point finds the cell in which it runs out of time;
  4. the closed form of that single cell gives the final position.

Cells that cannot be crossed within the integration time (v vanishes or changes sign in them, or
they are too slow) add nothing to Q and stop the search: a point that enters one stays in it.
Leaving the slow cells out also keeps Q of the order of the integration time, which float32 needs.

The field is given by its values at the vertices, V[b, k] = v(x_k), with x_k = xmin + k h unless
`vertices` are given. Inside cell c v(x) = V[c] + a_c (x - x_c) with a_c = (V[c + 1] - V[c]) /
(x_{c+1} - x_c), and the first and last cells extend beyond [xmin, xmax]. Gradients come from
autograd: every step is an ordinary tensor operation and the indices found by the search are
locally constant.

With `periodic` the interval is a circle: the field has the same velocity at both ends and a
point that leaves through one end comes back through the other. The same search runs on three
copies of the interval side by side, after taking out the whole turns of the fields that never
vanish (a turn takes the sum of the crossing times of all the cells).

The other functions are the maps of the remaining families: `cpa_flow_numeric` (the same flow
by numerical integration), `piecewise_linear` and `rational_quadratic`.

Inputs must be finite and float32 or float64; the classes of `diffwarp` check that, these
functions do not.
"""
import functools
import math
import types

import torch

from . import _kernels

__all__ = [
    "cpa_flow",
    "cpa_flow_numeric",
    "cpa_velocity",
    "increasing_knots",
    "piecewise_linear",
    "rational_quadratic",
    "resample",
    "pad_series",
]

# (threshold, coefficients) of the series used near zero for expm1(z) / z and log1p(u) / u, and
# for the three functions of the gradient in closed form (`_psi`, `_alpha`, `_beta`).
# The thresholds are large on purpose: autograd differentiates whichever branch is active, and the
# derivative obtained from the closed expression loses eps / |z| of relative accuracy.
_SERIES = {
    torch.float32: (
        (0.1, tuple(1.0 / math.factorial(n + 1) for n in range(7))),
        (0.05, tuple((-1.0) ** n / (n + 1) for n in range(8))),
        (0.1, tuple((n + 1.0) / math.factorial(n + 2) for n in range(7))),
        (0.05, tuple((-1.0) ** n / (n + 2) for n in range(8))),
        (0.05, tuple((-1.0) ** n * (n + 1) / (n + 2) for n in range(8))),
    ),
    torch.float64: (
        (0.01, tuple(1.0 / math.factorial(n + 1) for n in range(8))),
        (0.01, tuple((-1.0) ** n / (n + 1) for n in range(9))),
        (0.01, tuple((n + 1.0) / math.factorial(n + 2) for n in range(8))),
        (0.01, tuple((-1.0) ** n / (n + 2) for n in range(9))),
        (0.01, tuple((-1.0) ** n * (n + 1) / (n + 2) for n in range(9))),
    ),
}
_MAX_EXPONENT = {torch.float32: 80.0, torch.float64: 700.0}  # exp() of these is still finite
_BLOCK = 1 << 18  # values of every tensor of a block, with gradient="closed_form"
_EMPTY_CPU = {torch.float32: torch.empty(0, dtype=torch.float32), torch.float64: torch.empty(0, dtype=torch.float64)}


_VERTS_CPU_CACHE = {}


def _cached_vertices_cpu(xmin, xmax, nc, dtype, device=None):
    """`_vertices` as [1, nc + 1], made once per domain, precision and device: the same
    `torch.linspace` on the device itself, so the same numbers as the path without the cache."""
    key = (xmin, xmax, nc, dtype, device)
    v = _VERTS_CPU_CACHE.get(key)
    if v is None:
        if len(_VERTS_CPU_CACHE) >= 64:
            _VERTS_CPU_CACHE.clear()
        with torch.inference_mode(False), torch.no_grad():
            v = torch.linspace(xmin, xmax, nc + 1, dtype=dtype, device=device).reshape(1, nc + 1).contiguous()
        _VERTS_CPU_CACHE[key] = v
    return v


def _empty_like_device(V):
    return _EMPTY_CPU[V.dtype] if V.device.type == "cpu" else V.new_empty(0)


def _series(dtype, which):
    try:
        return _SERIES[dtype][which]
    except KeyError:
        raise TypeError("diffwarp supports float32 and float64, not %s" % dtype) from None


def _horner(z, coeffs):
    out = z * coeffs[-1] + coeffs[-2]
    for c in reversed(coeffs[:-2]):
        out = out * z + c
    return out


def _guarded(z, closed, threshold, coeffs):
    """Series for |z| < threshold and `closed` elsewhere, with neither branch seeing the inputs of
    the other: a branch that is not used but overflows would still turn the gradient into NaN."""
    small = z.abs() < threshold
    series = _horner(torch.where(small, z, torch.zeros_like(z)), coeffs)
    return torch.where(small, series, closed(torch.where(small, torch.ones_like(z), z)))


def _phi1(z):
    """expm1(z) / z, equal to 1 at z = 0."""
    return _guarded(z, lambda s: torch.expm1(s) / s, *_series(z.dtype, 0))


def _lam(u):
    """log1p(u) / u for u > -1, equal to 1 at u = 0. The caller masks the entries with u <= -1."""
    return _guarded(u, lambda s: torch.log1p(s) / s, *_series(u.dtype, 1))


def _psi(z):
    """The derivative of `_phi1`: (z exp(z) - expm1(z)) / z^2, equal to 1/2 at z = 0."""
    return _guarded(z, lambda s: (s * torch.exp(s) - torch.expm1(s)) / (s * s), *_series(z.dtype, 2))


def _alpha(u):
    """(u - log1p(u)) / u^2 for u > -1, equal to 1/2 at u = 0."""
    return _guarded(u, lambda s: (s - torch.log1p(s)) / (s * s), *_series(u.dtype, 3))


def _beta(u):
    """(log1p(u) - u / (1 + u)) / u^2 for u > -1, equal to 1/2 at u = 0."""
    return _guarded(u, lambda s: (torch.log1p(s) - s / (1 + s)) / (s * s), *_series(u.dtype, 4))


def _cell(x, xmin, h, nc):
    return ((x.detach() - xmin) / h).floor().clamp(0, nc - 1).long()


def _per_batch(x, n_batch):
    return x.expand(n_batch, -1) if x.dim() == 1 else x


def _vertices(xmin, xmax, nc, like):
    """Coordinates of the vertices; linspace returns xmin and xmax themselves at the two ends."""
    return torch.linspace(xmin, xmax, nc + 1, dtype=like.dtype, device=like.device)


class _Cells:
    """The cells of a field: where their vertices are and which one holds a point.

    verts: [nc + 1], shared by the batch, or [n_batch, nc + 1].
    width: of each cell, with the layout of verts; a number when the cells are of equal width.
    """

    def __init__(self, V, xmin, xmax, vertices):
        self.nc = V.shape[1] - 1
        self.uniform = vertices is None
        if self.uniform:
            self.xmin = xmin
            self.verts = _vertices(xmin, xmax, self.nc, V)
            self.width = (xmax - xmin) / self.nc
        else:
            self.verts = vertices
            self.width = vertices[..., 1:] - vertices[..., :-1]
        self.lo, self.hi = self.verts[..., :1], self.verts[..., -1:]  # the ends, [1] or [n_batch, 1]

    def of(self, x):
        """Index of the cell of each point; the first and last cells extend beyond the ends."""
        if self.uniform:
            return _cell(x, self.xmin, self.width, self.nc)
        return (torch.searchsorted(self.verts.detach().contiguous(), x.detach().contiguous(), right=True) - 1).clamp(0, self.nc - 1)

    def vertex(self, k):
        """Coordinates of the vertices with indices k [n_batch, n_points]."""
        return self.verts[k] if self.verts.dim() == 1 else self.verts.gather(1, k)


def _velocity_in_cell(x, c, V, slope, cells):
    """(v(x), slope) for points x in cells c. The velocity is measured from the nearer vertex, so
    that a point on a vertex has exactly the velocity of that vertex: a point on an end of the
    interval that should not move, does not."""
    a = slope.gather(1, c)
    from_left, from_right = x - cells.vertex(c), x - cells.vertex(c + 1)
    return torch.where(from_left <= -from_right, V.gather(1, c) + a * from_left, V.gather(1, c + 1) + a * from_right), a


def _wrap(x, cells):
    """(x brought into the interval by whole periods, how many periods it was away, the period)."""
    length = cells.hi - cells.lo
    away = ((x.detach() - cells.lo) / length).floor()
    return x - away * length, away, length


def _same_ends(V):
    """A periodic field has one velocity at its two ends: that of the first vertex."""
    return torch.cat([V[:, :-1], V[:, :1]], 1)


def cpa_velocity(x, V, xmin=0.0, xmax=1.0, vertices=None, periodic=False):
    """v(x) for the field with vertex values V [n_batch, nc + 1].

    x: [n_batch, n_points], or [n_points] shared by the batch. Returns [n_batch, n_points].
    vertices, periodic: as in `cpa_flow`.
    """
    cells = _Cells(V, xmin, xmax, vertices)
    x = _per_batch(x, V.shape[0])
    if periodic:
        V, x = _same_ends(V), _wrap(x, cells)[0]
    slope = (V[:, 1:] - V[:, :-1]) / cells.width
    return _velocity_in_cell(x, cells.of(x), V, slope, cells)[0]


def cpa_flow(
    x, V, t=1.0, xmin=0.0, xmax=1.0, log_derivative=False, vertices=None, periodic=False, gradient="autograd", block_size=None,
    method="clock",
):
    """phi^t(x): where the points x are after flowing for a time t along the field V.

    x: [n_batch, n_points], or [n_points] shared by the batch.
    V: [n_batch, nc + 1], the velocity at the vertices of nc cells of equal width on [xmin, xmax].
    t: a number, or a tensor with one value per batch element ([n_batch] or [n_batch, 1]).
       Negative times integrate backwards: phi^-t is the inverse of phi^t.
    log_derivative: also return log(d phi^t / d x), computed exactly as the integral of the slope
       of v along the trajectory (the sum over the cells visited of slope times time spent).
    vertices: [nc + 1], or [n_batch, nc + 1] with one set per batch element: the coordinates of
       the vertices, increasing, when the cells are not of equal width. xmin and xmax are then
       not used: the interval is the one between the first and the last vertex.
    periodic: the interval is a circle. The velocity at the last vertex is not read: it is that
       of the first one. The result is not brought back into the interval: y - x is how far each
       point has travelled, whole turns included, so the map is increasing and
       phi(x + length) = phi(x) + length. Take it modulo the length for positions on the circle.

    gradient: "autograd" differentiates the operations of the closed form. "closed_form" uses
       gradients written by hand that keep no graph (see `_flow_gradients`): first derivatives
       only, in x, V and t, and none for the vertices. "kernel" computes the same map and the
       same gradients with a compiled function per point (see `_KernelFlow`): C++ on the CPU,
       CUDA on an NVIDIA GPU, compiled on the first call, which needs a compiler.
    block_size: with gradient="closed_form", the points of each map computed at a time, which is
       what bounds the memory: smaller blocks take less, and are slower where the operations
       run on several threads. By default as many as make 262,144 values among all the maps;
       0 for all at once.
    method: "clock" is the integrator described at the top of this file: the running sum of the
       crossing times and one binary search per point. "stepwise" walks the cells one at a time
       (`_flow_stepwise`), as the closed-form integrator of difw does. Both compute the same map;
       "stepwise" is here to measure one against the other, and has gradient="autograd" only.

    Returns y [n_batch, n_points], or (y, log_derivative). Differentiable in x, V, t and vertices.
    """
    x = _per_batch(x, V.shape[0])
    # Fast path of the compiled kernel (CPU or CUDA) with cells of equal width and a Python
    # number for the time: no torch.linspace of the vertices (cached) and no tensor for t, which
    # the kernels take by value; on CUDA that is two launches less, and fewer allocations.
    if (
        gradient == "kernel"
        and not periodic
        and method == "clock"
        and vertices is None
        and (V.device.type == "cpu" or (V.device.type == "cuda" and V.dtype in (torch.float32, torch.float64)))
        and isinstance(t, (int, float))
    ):
        V_in = -V if t < 0 else V
        nc = V.shape[1] - 1
        return _KernelFlowScalar.apply(x, V_in, float(abs(t)), float(xmin), float(xmax), float((xmax - xmin) / nc), log_derivative, True)
    # The flow of v for a time -t is the flow of -v for a time t
    if isinstance(t, (int, float)):  # its sign is known here, without an operation on the device
        V = -V if t < 0 else V
        t = V.new_full((1, 1), abs(t))
    else:
        t = torch.as_tensor(t, dtype=V.dtype, device=V.device).reshape(-1, 1)  # [1, 1] or [n_batch, 1]
        V = torch.where(t < 0, -V, V)
        t = t.abs()
    if not periodic:
        return _integrate(x, V, t, _Cells(V, xmin, xmax, vertices), log_derivative, True, gradient, block_size, method)

    nc = V.shape[1] - 1
    cells = _Cells(V, xmin, xmax, vertices)
    x, away, length = _wrap(x, cells)
    once = V[:, :-1]  # the nc velocities of one turn
    # Whole turns: a field that never vanishes carries every point around in the same time
    ahead = torch.roll(once, -1, 1)
    turns = (once * ahead > 0).all(1, keepdim=True)
    safe = torch.where(turns, once, torch.ones_like(once))
    period = ((cells.width / safe).abs() * _lam(torch.where(turns, (ahead - once) / safe, torch.zeros_like(once)))).sum(1, keepdim=True)
    n_turns = torch.where(turns, (t / period).detach().floor(), torch.zeros_like(period))
    rem = t - n_turns * period
    t = torch.where(rem < 0, torch.zeros_like(rem), rem)
    away = away + n_turns * torch.sign(once[:, :1])
    # What is left is less than a turn: the point stays within one period of where it starts
    three = torch.cat([once, once, once, once[:, :1]], 1)
    if vertices is None:
        tiled = _Cells(three, xmin - (xmax - xmin), xmax + (xmax - xmin), None)
    else:
        tiled = _Cells(three, None, None, torch.cat([vertices[..., :-1] - length, vertices[..., :-1], vertices + length], -1))
    out = _integrate(x, three, t, tiled, log_derivative, False, gradient, block_size, method)
    if log_derivative:
        return out[0] + away * length, out[1]  # a whole turn has derivative 1
    return out + away * length


def _cell_tables(V, t, cells):
    """What the flow of V for the time t needs of every cell, [n_batch, nc]: `slope`, the time
    `T` to cross it (zero when it is not crossed), whether it is `crossable`, and the velocity
    `v_ref` of its slower vertex (the left one if `ref_left`) with `u_cell`, how much faster the
    other vertex is, relative to it. And of every vertex, [n_batch, nc + 1]: the clock `Q`, and
    the cells `stop_left` and `stop_right` where a point that goes through it is stopped.
    """
    n_batch, nc = V.shape[0], V.shape[1] - 1
    h = cells.width
    slope = (V[:, 1:] - V[:, :-1]) / h  # [n_batch, nc]
    zero = torch.zeros(n_batch, 1, dtype=V.dtype, device=V.device)

    # ---- per cell: time to cross it, and whether it can be crossed within t
    v_left, v_right = V[:, :-1], V[:, 1:]
    crossable = v_left * v_right > 0  # no zero of v in the closed cell
    # The time is the same in both directions. It is measured from the slower vertex, where
    # u >= 0: from the faster one u is close to -1 and, when one velocity is more than 1 / eps
    # times the other, it rounds to -1 and the cell would be taken for one that cannot be crossed
    ref_left = v_left.abs() <= v_right.abs()
    v_ref = torch.where(crossable, torch.where(ref_left, v_left, v_right), torch.ones_like(v_left))
    u_cell = torch.where(crossable, (torch.where(ref_left, v_right, v_left) - v_ref) / v_ref, torch.zeros_like(v_left))
    crossable = crossable & torch.isfinite(u_cell)
    T = (h / v_ref).abs() * _lam(torch.where(crossable, u_cell, torch.zeros_like(u_cell)))
    index = torch.arange(nc, device=V.device)
    interior = (index > 0) & (index < nc - 1)  # the two end cells have nothing behind them
    crossable = crossable & (T <= t) & interior
    T = torch.where(crossable, T, torch.zeros_like(T))
    u_cell = torch.where(crossable, u_cell, torch.zeros_like(u_cell))
    Q = torch.cat([zero, T.cumsum(1)], 1)  # [n_batch, nc + 1], the clock at every vertex
    blocked_before = torch.cat([zero, (~crossable).to(V.dtype).cumsum(1)], 1)
    # For every vertex k: first cell >= k that cannot be crossed, and last cell <= k - 1 that cannot
    stop_right = torch.searchsorted(blocked_before, blocked_before + 0.5) - 1
    stop_left = torch.searchsorted(blocked_before, blocked_before - 0.5) - 1
    return types.SimpleNamespace(
        slope=slope, T=T, crossable=crossable, ref_left=ref_left, v_ref=v_ref, u_cell=u_cell, zero=zero, Q=Q, stop_left=stop_left, stop_right=stop_right
    )  # fmt: skip


def _route(x, V, t, cells):
    """Where the flow of V takes every point x in the time t: the first half of `_flow`.

    Of every cell, what `_cell_tables` gives. Of every point: its cell `c`, its velocity `v`
    and the slope `a` there, whether it moves to the `right`, the vertex `k_ahead` it is heading
    to, the time `tau` to reach it and whether it `leaves` its cell; and, where it ends, the
    cell `m`, the vertex `k_entry` it came in through and the time `since_entry`. `x0`, `v0`,
    `t0` and `a0` are the start, velocity, time and slope of the stretch inside that last cell.
    """
    k = _cell_tables(V, t, cells)
    nc, slope, Q, stop_left, stop_right = V.shape[1] - 1, k.slope, k.Q, k.stop_left, k.stop_right

    # ---- per point: time to leave its own cell
    c = cells.of(x)
    v, a = _velocity_in_cell(x, c, V, slope, cells)
    right = v > 0
    k_ahead = c + right.long()  # vertex the point is heading to
    dx = cells.vertex(k_ahead) - x
    can = (v != 0) & (V.gather(1, k_ahead) * v > 0) & torch.where(right, c < nc - 1, c > 0)
    vs = torch.where(can, v, torch.ones_like(v))
    u = a * dx / vs
    can = can & (u > -1)
    tau = dx / vs * _lam(torch.where(can, u, torch.zeros_like(u)))
    leaves = can & (tau <= t)

    # ---- per point: cell in which the remaining time runs out, by binary search on the clock
    spare = torch.where(leaves, t - tau, torch.zeros_like(tau))
    Q_ahead = Q.gather(1, k_ahead)
    clock = torch.where(right, Q_ahead + spare, Q_ahead - spare)
    m = torch.searchsorted(Q.detach(), clock.detach(), right=True) - 1
    lowest = torch.where(right, c + 1, stop_left.gather(1, c))
    highest = torch.where(right, stop_right.gather(1, (c + 1).clamp(max=nc)), c - 1)
    m = torch.where(leaves, torch.maximum(torch.minimum(m, highest), lowest), c)

    # ---- per point: closed form of the last cell, from where the point enters it
    k_entry = m + (~right).long()
    Q_entry = Q.gather(1, k_entry)
    raw_since = torch.where(right, clock - Q_entry, Q_entry - clock)
    since_entry = torch.where(raw_since < 0, torch.zeros_like(raw_since), raw_since)
    x0 = torch.where(leaves, cells.vertex(k_entry), x)
    v0 = torch.where(leaves, V.gather(1, k_entry), v)
    t0 = torch.where(leaves, since_entry, t.expand_as(x))
    a0 = slope.gather(1, m)
    return types.SimpleNamespace(
        slope=slope, T=k.T, crossable=k.crossable, ref_left=k.ref_left, v_ref=k.v_ref, u_cell=k.u_cell, zero=k.zero, c=c, v=v, a=a, right=right,
        k_ahead=k_ahead, tau=tau, leaves=leaves, m=m, k_entry=k_entry, since_entry=since_entry, x0=x0, v0=v0, t0=t0, a0=a0,
    )  # fmt: skip


def _flow(x, V, t, cells, log_derivative, contained):
    """The flow of V for the times t >= 0, [1, 1] or [n_batch, 1], on the points x
    [n_batch, n_points]. `contained` keeps inside the interval the points that cannot leave it."""
    r = _route(x, V, t, cells)
    x0, v0, t0, a0 = r.x0, r.v0, r.t0, r.a0
    # exp(a0 t0) overflows when the expansion is more than the precision can hold. A point that
    # stays that long in an expanding cell is closer to a zero of the field than the precision
    # resolves, and the bound leaves it there (on the zero itself, 0 times infinity would be NaN)
    y = x0 + v0 * t0 * _phi1((a0 * t0).clamp(max=_MAX_EXPONENT[V.dtype]))
    # A trajectory that starts inside the interval cannot leave it through an end where the field
    # does not point outwards. Rounding can, after a strong contraction towards that end
    if contained:
        y = torch.where((V[:, :1] >= 0) & (x >= cells.lo) & (y < cells.lo), cells.lo, y)
        y = torch.where((V[:, -1:] <= 0) & (x <= cells.hi) & (y > cells.hi), cells.hi, y)
    if not log_derivative:
        return y

    # log dy/dx = integral of the slope along the trajectory: own cell, cells crossed, last cell
    W = torch.cat([r.zero, (r.slope * r.T).cumsum(1)], 1)
    W_ahead, W_entry = W.gather(1, r.k_ahead), W.gather(1, r.k_entry)
    crossed = torch.where(r.right, W_entry - W_ahead, W_ahead - W_entry)
    in_own_cell = r.a * torch.where(r.leaves, r.tau, t.expand_as(x))
    return y, in_own_cell + torch.where(r.leaves, crossed + a0 * r.since_entry, torch.zeros_like(y))


def _flow_gradients(x, V, t, cells, contained, gy, gl, dV, dx, dt):
    """The gradients of sum(gy * y + gl * log_derivative), for the outputs (y, log_derivative) of
    `_flow` on the points x, written by hand: added to dV [n_batch, nc + 1] and to dt
    [n_batch, 1], and written in dx [n_batch, n_points] if it is not None. gy and gl are
    [n_batch, n_points] or None.

    A change dv of the field moves the end of a trajectory by the integral, along the trajectory,
    of dv at each point times the derivative of the flow from that point to the end. For dv the
    hat function of a vertex and a field that is affine in each cell, the integral has a closed
    form in each cell; with s the time spent in the cell from a point where the velocity is v_s,
    a the slope, z = a s, and the hat equal to N_s at that point and of slope n,

        N_s s phi1(z) + n v_s s^2 psi(z)                                       (phi1' = psi)

    and it is carried to the end by v(y) / v(where the cell is left). The trajectory has three
    stretches: the cell of the point, the cells it crosses whole, and the cell where it ends.
    For a cell crossed whole the integral depends on the cell alone (`whole_left`, `whole_right`
    below, for its two vertices), so the points only have to be counted: each one adds its weight
    to a range of cells, which is two entries of a difference array and one running sum. Nothing
    of size [n_points, nc] is built, and nothing is kept from the forward pass.

    The log-derivative is log|v(y)| - log|v(x)|. For a point that leaves its cell this is
    log|V_entry| - log|v(x)| + a_last since_entry, and since_entry is the time left after the
    stretches before, whose derivatives are the same integrals: it adds gl a_last to the weight.
    """
    r = _route(x, V, t, cells)
    leaves, right, c, m = r.leaves, r.right, r.c, r.m
    zero, one = torch.zeros_like(r.v), torch.ones_like(r.v)

    def width(k):
        if cells.uniform:
            return cells.width
        return cells.width[k] if cells.width.dim() == 1 else cells.width.gather(1, k)

    h_own, h_last = width(c), width(m)
    z_last = (r.a0 * r.t0).clamp(max=_MAX_EXPONENT[V.dtype])
    growth = torch.exp(z_last)
    v_end = r.v0 * growth  # v(y)
    if gy is None:
        gy = zero
    elif contained:  # the points that `_flow` holds on an end of the interval do not move
        y = r.x0 + r.v0 * r.t0 * _phi1(z_last)
        held = ((V[:, :1] >= 0) & (x >= cells.lo) & (y < cells.lo)) | ((V[:, -1:] <= 0) & (x <= cells.hi) & (y > cells.hi))
        gy = gy.masked_fill(held, 0.0)
    weight = gy * v_end if gl is None else gy * v_end + gl * r.a0
    dt += weight.sum(1, keepdim=True)
    v_start = torch.where(leaves, r.v, one)

    # ---- the cell of the point: until it leaves it, or all the time
    s = torch.where(leaves, r.tau, t.expand_as(x))
    z = (r.a * s).clamp(max=_MAX_EXPONENT[V.dtype])
    flat, tilt = s * _phi1(z), r.v / h_own * s * s * _psi(z)
    from_left, from_right = (x - cells.vertex(c)) / h_own, (cells.vertex(c + 1) - x) / h_own
    carried = torch.where(leaves, weight / torch.where(leaves, V.gather(1, r.k_ahead), one), gy)
    to_left, to_right = carried * (from_right * flat - tilt), carried * (from_left * flat + tilt)
    if gl is not None:
        there = gl / v_start
        stays = gl * t / h_own
        to_left = to_left - torch.where(leaves, there * from_right, stays)
        to_right = to_right - torch.where(leaves, there * from_left, -stays)
    dV.scatter_add_(1, c, to_left)
    dV.scatter_add_(1, c + 1, to_right)

    # ---- the cell where it ends, from the vertex it came in through
    flat, tilt = r.t0 * _phi1(z_last), r.v0 / h_last * r.t0 * r.t0 * _psi(z_last)
    to_left, to_right = gy * (torch.where(right, flat, zero) - tilt), gy * (torch.where(right, zero, flat) + tilt)
    if gl is not None:
        entry = gl / torch.where(leaves, r.v0, one)
        stays = gl * r.t0 / h_last
        to_left = to_left + torch.where(right, entry, zero) - stays
        to_right = to_right + torch.where(right, zero, entry) + stays
    dV.scatter_add_(1, m, torch.where(leaves, to_left, zero))
    dV.scatter_add_(1, m + 1, torch.where(leaves, to_right, zero))

    # ---- the cells crossed whole: c + 1 ... m - 1 to the right, m + 1 ... c - 1 to the left
    signed = torch.where(leaves, torch.where(right, weight, -weight), zero)
    ends = torch.zeros_like(V)
    ends.scatter_add_(1, torch.where(right, c + 1, m + 1), signed)
    ends.scatter_add_(1, torch.where(right, m, c), -signed)
    _add_whole_cells(dV, ends, r, cells)

    if dx is not None:
        out = gy * torch.where(leaves, v_end / v_start, growth)
        if gl is not None:
            out = out + torch.where(leaves, gl * (r.a0 - r.a) / v_start, zero)
        dx.copy_(out)


def _add_whole_cells(dV, ends, k, cells):
    """Adds to dV what the cells that are crossed whole give. `ends` [n_batch, nc + 1] holds, for
    every point, its weight at the first cell that it crosses whole and minus its weight after
    the last one; `k` is what `_cell_tables` gives."""
    through = ends.cumsum(1)[:, :-1]  # of every cell, the weight of the points that cross it
    # measured, like the crossing time, from the slower vertex of the cell (`v_ref`, with u >= 0)
    scale = torch.where(k.crossable, through * cells.width / k.v_ref, torch.zeros_like(k.T)) / k.v_ref
    to_ref, to_other = scale * _alpha(k.u_cell), scale * _beta(k.u_cell)
    dV[:, :-1] += torch.where(k.ref_left, to_ref, to_other)
    dV[:, 1:] += torch.where(k.ref_left, to_other, to_ref)


def _first_derivatives_only(gradient, *tensors):
    """Refuses, in a backward pass that keeps no graph, what `torch.func` would otherwise get
    wrong: the gradient of a gradient, which would come out as zero without a word, and a batch
    of backward passes (jacrev), whose tensors have one dimension more than the pass expects."""
    functorch = torch._C._functorch
    for a in tensors:
        levels = 0
        while isinstance(a, torch.Tensor) and functorch.is_functorch_wrapped_tensor(a):
            if functorch.is_batchedtensor(a):
                raise RuntimeError("gradient=%r does not run under torch.func.vmap, nor under jacrev, which uses it: use gradient='autograd'" % (gradient,))
            levels += functorch.is_gradtrackingtensor(a)
            a = functorch.get_unwrapped(a)
        if levels > 1:
            raise RuntimeError("gradient=%r has first derivatives only: use gradient='autograd' for the gradient of a gradient" % (gradient,))


class _Refused(torch.autograd.Function):
    """Gives back `found`, the gradients that a backward pass computed without a graph, as the
    outputs of a node whose inputs are the tensors they came from, and which has no derivative."""

    @staticmethod
    def forward(gradient, found, *sources):
        return tuple(found)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.gradient = inputs[0]

    @staticmethod
    def backward(ctx, *grads):
        raise RuntimeError("gradient=%r has first derivatives only: use gradient='autograd' for the gradient of a gradient" % (ctx.gradient,))


def _no_graph(gradient):
    """For the backward pass of a `torch.autograd.Function` that computes its gradients without
    a graph: it runs without one, and the derivative of what it returns raises.

    `torch.autograd.function.once_differentiable` is made for this, but the node that raises
    hangs from a leaf of its own. `backward()` runs it; `torch.autograd.grad` only runs the
    nodes that lead to the tensors it is asked about, so with it the second derivatives through
    the flow were left out of the sum without a word whenever the loss reached the parameters
    some other way too. Here the node hangs from the inputs of the pass. Under `torch.func`
    the tensors are wrappers and the passes check them themselves (`_first_derivatives_only`)."""

    def decorate(backward):
        once = torch.autograd.function.once_differentiable(backward)

        @functools.wraps(backward)
        def wrapper(ctx, *grads):
            sources = [a for a in (*grads, *ctx.saved_tensors) if isinstance(a, torch.Tensor) and a.requires_grad]
            if not torch.is_grad_enabled() or not sources or any(torch._C._functorch.is_functorch_wrapped_tensor(a) for a in sources):
                return once(ctx, *grads)
            with torch.no_grad():
                found = backward(ctx, *grads)
            tied = iter(_Refused.apply(gradient, [a for a in found if a is not None], *sources))
            return tuple(None if a is None else next(tied) for a in found)

        return wrapper

    return decorate


def _points_per_block(block_size, n_batch, n_points):
    if block_size is None:
        return max(1, _BLOCK // n_batch)
    return n_points if block_size <= 0 else block_size


class _ClosedFormFlow(torch.autograd.Function):
    """`_flow` with the gradients of `_flow_gradients` in place of those of autograd. Neither
    pass keeps a graph, so the points can go in blocks: the memory is that of the inputs, the
    outputs and one block."""

    @staticmethod
    def forward(x, V, t, cells, log_derivative, contained, block_size):
        n_points = x.shape[1]
        step = _points_per_block(block_size, V.shape[0], n_points)
        if step >= n_points:
            return _flow(x, V, t, cells, log_derivative, contained)
        outputs = [torch.empty(x.shape, dtype=V.dtype, device=V.device) for _ in range(1 + log_derivative)]
        for start in range(0, n_points, step):
            block = _flow(x[:, start : start + step], V, t, cells, log_derivative, contained)
            for output, values in zip(outputs, block if log_derivative else (block,)):
                output[:, start : start + step] = values
        return tuple(outputs) if log_derivative else outputs[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, V, t, cells, _, contained, block_size = inputs
        ctx.save_for_backward(x, V, t)
        ctx.set_materialize_grads(False)
        ctx.options = (cells, contained, block_size)

    @staticmethod
    @_no_graph("closed_form")
    def backward(ctx, gy, gl=None):
        x, V, t = ctx.saved_tensors
        cells, contained, block_size = ctx.options
        need_x, need_V, need_t = ctx.needs_input_grad[:3]
        if gy is None and gl is None:
            return (None,) * 7
        _first_derivatives_only("closed_form", gy, gl, x, V, t)
        n_points = x.shape[1]
        step = _points_per_block(block_size, V.shape[0], n_points)
        dV = torch.zeros_like(V)
        dt = torch.zeros(V.shape[0], 1, dtype=V.dtype, device=V.device)
        dx = torch.empty(x.shape, dtype=V.dtype, device=V.device) if need_x else None
        for start in range(0, n_points, step):
            block = slice(start, start + step)
            _flow_gradients(
                x[:, block], V, t, cells, contained,
                None if gy is None else gy[:, block], None if gl is None else gl[:, block],
                dV, None if dx is None else dx[:, block], dt,
            )  # fmt: skip
        if t.shape[0] == 1:
            dt = dt.sum(0, keepdim=True)
        return dx, dV if need_V else None, dt if need_t else None, None, None, None, None


def _kernel_inputs(x, V, t, cells, contained):
    """The arguments of the compiled kernels, but the last ones."""
    shared = V.shape[0] > 1 and x.stride(0) == 0  # one row of points for all the batch
    x_in = x[:1] if shared else x
    if x_in.dtype != V.dtype:
        x_in = x_in.to(V.dtype)
    if not x_in.is_contiguous():
        x_in = x_in.contiguous()
    V_in = V if V.is_contiguous() else V.contiguous()
    verts_in = cells.verts.reshape(-1, cells.nc + 1)
    if verts_in.dtype != V.dtype:
        verts_in = verts_in.to(V.dtype)
    if not verts_in.is_contiguous():
        verts_in = verts_in.contiguous()
    t_in = t.reshape(-1)
    if not t_in.is_contiguous():
        t_in = t_in.contiguous()
    return (
        x_in, V_in, verts_in, t_in, cells.uniform,
        float(cells.xmin) if cells.uniform else 0.0, float(cells.width) if cells.uniform else 0.0,
        contained,
    )  # fmt: skip


class _KernelFlowScalar(torch.autograd.Function):
    """Fast path of `_KernelFlow` (CPU and CUDA) with uniform cells and a Python number t >= 0."""

    @staticmethod
    def forward(x, V, t_scalar, xmin, xmax, width, log_derivative, contained):
        shared = V.shape[0] > 1 and x.stride(0) == 0
        x_in = x[:1] if shared else x
        if x_in.dtype != V.dtype:
            x_in = x_in.to(V.dtype)
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()
        V_in = V if V.is_contiguous() else V.contiguous()
        verts = _cached_vertices_cpu(xmin, xmax, V.shape[1] - 1, V.dtype, None if V.device.type == "cpu" else V.device)
        out = _kernels.module(V.device).flow_scalar(
            x_in, V_in, verts, t_scalar, True, xmin, width, contained, log_derivative
        )
        return tuple(out) if log_derivative else out[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, V, t_scalar, xmin, xmax, width, _, contained = inputs
        ctx.save_for_backward(x, V)
        ctx.set_materialize_grads(False)
        ctx.options = (t_scalar, xmin, xmax, width, contained)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gy, gl=None):
        x, V = ctx.saved_tensors
        t_scalar, xmin, xmax, width, contained = ctx.options
        need_x, need_V = ctx.needs_input_grad[:2]
        if gy is None and gl is None:
            return (None,) * 8
        if any(a is not None and torch._C._functorch.is_functorch_wrapped_tensor(a) for a in (gy, gl, x, V)):
            raise RuntimeError("gradient='kernel' has no gradients under the transforms of torch.func: use gradient='closed_form' there")
        shared = V.shape[0] > 1 and x.stride(0) == 0
        x_in = x[:1] if shared else x
        if x_in.dtype != V.dtype:
            x_in = x_in.to(V.dtype)
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()
        V_in = V if V.is_contiguous() else V.contiguous()
        verts = _cached_vertices_cpu(xmin, xmax, V.shape[1] - 1, V.dtype, None if V.device.type == "cpu" else V.device)
        none = _empty_like_device(V)
        gy_in = none if gy is None else (gy if gy.is_contiguous() else gy.contiguous())
        gl_in = none if gl is None else (gl if gl.is_contiguous() else gl.contiguous())
        dV, _, dx = _kernels.module(V.device).gradients_scalar(
            x_in, V_in, verts, t_scalar, True, xmin, width, contained,
            gy_in, gy is not None, gl_in, gl is not None, need_x,
        )
        return dx if need_x else None, dV if need_V else None, None, None, None, None, None, None


class _KernelFlow(torch.autograd.Function):
    """`_flow` with the gradients of `_flow_gradients`, computed by compiled functions
    (`_kernels`: C++ on the CPU, CUDA on an NVIDIA GPU) in place of chains of tensor operations:
    one fills the tables of the cells of every map (`_cell_tables`), one follows each point, and
    in the backward pass a last one adds what the cells that are crossed whole give
    (`_add_whole_cells`). Nothing of the size of the points is built but the outputs, and
    neither pass keeps a graph.

    The backward pass does not run under the transforms of `torch.func`: there every tensor
    is a wrapper without memory of its own, which compiled code cannot read."""

    @staticmethod
    def forward(x, V, t, cells, log_derivative, contained):
        from . import _kernels

        out = _kernels.module(V.device).flow(*_kernel_inputs(x, V, t, cells, contained), log_derivative)
        return tuple(out) if log_derivative else out[0]

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, V, t, cells, _, contained = inputs
        ctx.save_for_backward(x, V, t)
        ctx.set_materialize_grads(False)
        ctx.options = (cells, contained)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gy, gl=None):
        from . import _kernels

        x, V, t = ctx.saved_tensors
        cells, contained = ctx.options
        need_x, need_V, need_t = ctx.needs_input_grad[:3]
        if gy is None and gl is None:
            return (None,) * 6
        if any(a is not None and torch._C._functorch.is_functorch_wrapped_tensor(a) for a in (gy, gl, x, V, t)):
            raise RuntimeError("gradient='kernel' has no gradients under the transforms of torch.func: use gradient='closed_form' there")
        none = V.new_empty(0)
        dV, dt, dx = _kernels.module(V.device).gradients(
            *_kernel_inputs(x, V, t, cells, contained),
            none if gy is None else gy.contiguous(), gy is not None, none if gl is None else gl.contiguous(), gl is not None, need_x,
        )  # fmt: skip
        dt = dt.reshape(-1, 1)
        if t.shape[0] == 1:
            dt = dt.sum(0, keepdim=True)
        return dx if need_x else None, dV if need_V else None, dt if need_t else None, None, None, None


def _flow_stepwise(x, V, t, cells, log_derivative, contained):
    """The map of `_flow`, computed by walking the cells one at a time: in every pass each point
    that can reach the vertex ahead of it within the time it has left is moved to that vertex, and
    the time of that stretch is taken from what it has left; the closed form of the cell where it
    is when no time is left to leave gives the end. There are as many passes as cells the
    farthest-travelling point crosses, each one over all the points.

    The conventions are those of `_route`: a point leaves its cell only through a vertex whose
    velocity has the sign of its own, and never out of the first or the last cell.
    """
    nc = V.shape[1] - 1
    slope = (V[:, 1:] - V[:, :-1]) / cells.width
    c = cells.of(x)
    v, a = _velocity_in_cell(x, c, V, slope, cells)
    position, left = x, t.expand_as(x)
    log_d = torch.zeros_like(v)
    for _ in range(nc):
        right = v > 0
        k_ahead = c + right.long()
        ahead = cells.vertex(k_ahead)
        dx = ahead - position
        can = (v != 0) & (V.gather(1, k_ahead) * v > 0) & torch.where(right, c < nc - 1, c > 0)
        vs = torch.where(can, v, torch.ones_like(v))
        u = a * dx / vs
        can = can & (u > -1)
        tau = dx / vs * _lam(torch.where(can, u, torch.zeros_like(u)))
        leaves = can & (tau <= left)
        if not bool(leaves.any()):
            break
        left = torch.where(leaves, left - tau, left)
        if log_derivative:
            log_d = log_d + torch.where(leaves, a * tau, torch.zeros_like(tau))
        position = torch.where(leaves, ahead, position)
        v = torch.where(leaves, V.gather(1, k_ahead), v)
        c = torch.where(leaves, torch.where(right, c + 1, c - 1), c)
        a = slope.gather(1, c)
    y = position + v * left * _phi1((a * left).clamp(max=_MAX_EXPONENT[V.dtype]))
    if contained:
        y = torch.where((V[:, :1] >= 0) & (x >= cells.lo) & (y < cells.lo), cells.lo, y)
        y = torch.where((V[:, -1:] <= 0) & (x <= cells.hi) & (y > cells.hi), cells.hi, y)
    return (y, log_d + a * left) if log_derivative else y


def _integrate(x, V, t, cells, log_derivative, contained, gradient, block_size, method="clock"):
    if method == "stepwise":
        if gradient != "autograd":
            raise ValueError("method='stepwise' has gradient='autograd' only")
        return _flow_stepwise(x, V, t, cells, log_derivative, contained)
    if method != "clock":
        raise ValueError("method must be 'clock' or 'stepwise', got %r" % (method,))
    if gradient == "autograd":
        return _flow(x, V, t, cells, log_derivative, contained)
    if gradient not in ("closed_form", "kernel"):
        raise ValueError("gradient must be 'autograd', 'closed_form' or 'kernel', got %r" % (gradient,))
    if cells.verts.requires_grad:
        raise ValueError("gradient=%r has no gradient for the vertices: use gradient='autograd' to learn them" % (gradient,))
    if gradient == "kernel":
        return _KernelFlow.apply(x, V, t, cells, log_derivative, contained)
    return _ClosedFormFlow.apply(x, V, t, cells, log_derivative, contained, block_size)


def cpa_flow_numeric(
    x, V, t=1.0, xmin=0.0, xmax=1.0, n_steps=50, method="rk4", log_derivative=False, vertices=None, periodic=False
):
    """The same flow as `cpa_flow`, integrated with `n_steps` steps of a fixed-step method
    ("rk4" or "euler") instead of in closed form. It is here as the baseline that numerical
    integration of a velocity field gives: an approximation whose cost grows with `n_steps`, whose
    inverse (a negative t) is only approximate, and which is increasing only if the steps are
    small enough.

    With `log_derivative`, also returns the logarithm of the derivative of the map that is
    actually computed (the steps differentiated one by one), NaN where it is not increasing.
    Its value converges to that of the flow as the steps shrink, but its gradient with respect
    to V does not: the slope of the field jumps from one cell to the next, and the steps do not
    see how the moment of the jump moves with V. With 8 steps or with 400 the gradient of a mean
    log-derivative is off by tens of per cent, so this function cannot train a density.
    """
    if method not in ("rk4", "euler"):
        raise ValueError("method must be 'rk4' or 'euler', got %r" % (method,))
    cells = _Cells(V, xmin, xmax, vertices)
    x = _per_batch(x, V.shape[0])
    dt = torch.as_tensor(t, dtype=V.dtype, device=V.device).reshape(-1, 1) / n_steps
    if periodic:
        V = _same_ends(V)
    slope = (V[:, 1:] - V[:, :-1]) / cells.width

    def field(p):
        if periodic:
            p = _wrap(p, cells)[0]
        return _velocity_in_cell(p, cells.of(p), V, slope, cells)

    tangent = torch.ones_like(x) if log_derivative else None
    for _ in range(n_steps):
        k1, a1 = field(x)
        if method == "euler":
            if log_derivative:
                tangent = tangent * (1 + dt * a1)
            x = x + dt * k1
            continue
        k2, a2 = field(x + 0.5 * dt * k1)
        k3, a3 = field(x + 0.5 * dt * k2)
        k4, a4 = field(x + dt * k3)
        if log_derivative:
            g1 = a1 * tangent
            g2 = a2 * (tangent + 0.5 * dt * g1)
            g3 = a3 * (tangent + 0.5 * dt * g2)
            g4 = a4 * (tangent + dt * g3)
            tangent = tangent + dt / 6 * (g1 + 2 * g2 + 2 * g3 + g4)
        x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (x, tangent.log()) if log_derivative else x


def increasing_knots(logits, xmin=0.0, xmax=1.0, min_step=0.0):
    """Increasing coordinates from xmin to xmax, both exact, out of unconstrained numbers.

    logits: [..., K]. The K steps between consecutive knots are softmax(logits) times the length
        of the interval, each kept above `min_step` times the average step. Zeros give knots
        equally spaced.
    Returns [..., K + 1]. It is how the piecewise-linear map and the spline get their knots, and
    a way to make the vertices of `cpa_flow` learnable.
    """
    n = logits.shape[-1]
    steps = min_step / n + (1 - min_step) * torch.softmax(logits, dim=-1)
    inner = xmin + (xmax - xmin) * steps.cumsum(-1)[..., :-1]
    return torch.cat([torch.full_like(steps[..., :1], xmin), inner, torch.full_like(steps[..., :1], xmax)], -1)


def piecewise_linear(x, Y, xmin=0.0, xmax=1.0, inverse=False):
    """Increasing piecewise-linear map with its K + 1 knots equally spaced on [xmin, xmax].

    Y: [n_batch, K + 1], the values at the knots: increasing, from xmin to xmax.
    Returns (y, log dy/dx). With `inverse`, x holds values and the result is the positions that
    map to them, with the log-derivative of the inverse map.
    Outside the interval, and on its two ends, the map is the identity.
    """
    n_batch, K = Y.shape[0], Y.shape[1] - 1
    width = (xmax - xmin) / K
    x = _per_batch(x, n_batch)
    knots = _vertices(xmin, xmax, K, Y)
    inside = (x > xmin) & (x < xmax)
    xs = torch.where(inside, x, torch.full_like(x, 0.5 * (xmin + xmax)))
    slope = (Y[:, 1:] - Y[:, :-1]) / width
    # Positions and values are measured from the nearer knot, which makes the knots exact
    if inverse:
        c = (torch.searchsorted(Y.detach(), xs.detach(), right=True) - 1).clamp(0, K - 1)
        s = slope.gather(1, c)
        from_left, from_right = xs - Y.gather(1, c), xs - Y.gather(1, c + 1)
        out = torch.where(from_left <= -from_right, knots[c] + from_left / s, knots[c + 1] + from_right / s)
        log_derivative = -s.log()
    else:
        c = _cell(xs, xmin, width, K)
        s = slope.gather(1, c)
        from_left, from_right = xs - knots[c], xs - knots[c + 1]
        out = torch.where(from_left <= -from_right, Y.gather(1, c) + s * from_left, Y.gather(1, c + 1) + s * from_right)
        log_derivative = s.log()
    return torch.where(inside, out, x), torch.where(inside, log_derivative, torch.zeros_like(x))


def rational_quadratic(x, X, Y, D, inverse=False):
    """Increasing rational-quadratic spline (Gregory and Delbourgo, 1982), the map used by neural
    spline flows (Durkan et al., 2019). In each bin it is a quotient of two quadratics, with an
    inverse and a derivative in closed form.

    X, Y: [n_batch, K + 1], positions and values of the knots, both increasing.
    D: [n_batch, K + 1], the derivative at each knot, positive.
    Returns (y, log dy/dx). With `inverse`, x holds values and the result is the positions that
    map to them, with the log-derivative of the inverse map.
    Outside the knots, and on the two end knots, the map is the identity.
    """
    n_batch, K = X.shape[0], X.shape[1] - 1
    x = _per_batch(x, n_batch)
    grid = Y if inverse else X
    lo, hi = grid[:, :1], grid[:, -1:]
    inside = (x > lo) & (x < hi)
    xs = torch.where(inside, x, (0.5 * (lo + hi)).expand_as(x))
    k = (torch.searchsorted(grid.detach().contiguous(), xs.detach(), right=True) - 1).clamp(0, K - 1)
    x0, y0, d0, d1 = X.gather(1, k), Y.gather(1, k), D.gather(1, k), D.gather(1, k + 1)
    width, height = X.gather(1, k + 1) - x0, Y.gather(1, k + 1) - y0
    s = height / width
    curvature = d0 + d1 - 2 * s
    if inverse:
        dy = xs - y0
        a = height * (s - d0) + dy * curvature
        b = height * d0 - dy * curvature
        c = -s * dy
        xi = 2 * c / (-b - (b * b - 4 * a * c).clamp(min=0).sqrt())
        out = x0 + xi * width
    else:
        xi = (xs - x0) / width
    rest = 1 - xi
    denominator = s + curvature * xi * rest
    if not inverse:
        out = y0 + height * (s * xi * xi + d0 * xi * rest) / denominator
    log_derivative = 2 * s.log() + (d1 * xi * xi + 2 * s * xi * rest + d0 * rest * rest).log() - 2 * denominator.log()
    if inverse:
        log_derivative = -log_derivative
    return torch.where(inside, out, x), torch.where(inside, log_derivative, torch.zeros_like(x))


def resample(signal, positions, xmin=0.0, xmax=1.0, lengths=None, periodic=False):
    """Linear interpolation of signals sampled on a uniform grid of [xmin, xmax].

    signal: [n_batch, length] or [n_batch, channels, length], with length >= 2.
    positions: [n_batch, n_points], shared by the channels, or [n_batch, channels, n_points].
    lengths: [n_batch] integers, for series of different lengths stored in one tensor: series b
        is the first lengths[b] samples of its row, and they cover the whole interval.
    periodic: the samples are at xmin + k (xmax - xmin) / length, without the end, and the signal
        repeats: positions are taken modulo the length of the interval. Otherwise the samples
        include both ends, and positions outside the interval take the value at the nearest end.
    Returns [n_batch, n_points] or [n_batch, channels, n_points]. Differentiable in signal and
    positions.
    """
    n = signal.shape[-1] if lengths is None else torch.as_tensor(lengths, device=signal.device).reshape(-1, *[1] * (positions.dim() - 1))
    u = (positions - xmin) / (xmax - xmin)
    if periodic:
        p = (u - u.detach().floor()) * n
        i = p.detach().floor().long()
        i = torch.where(i >= n, i - n, i)  # p == n after rounding
        after = torch.where(i + 1 >= n, i + 1 - n, i + 1)
    else:
        p = u.clamp(0, 1) * (n - 1)
        i = torch.minimum(p.detach().floor(), torch.as_tensor(n - 2, dtype=p.dtype, device=p.device)).long()
        after = i + 1
    w = p - i.to(p.dtype)
    if signal.dim() == 3 and positions.dim() == 2:
        i, after = (index.unsqueeze(1).expand(-1, signal.shape[1], -1) for index in (i, after))
        w = w.unsqueeze(1)
    left = signal.gather(-1, i)
    return left + w * (signal.gather(-1, after) - left)


def pad_series(series):
    """Stacks series of different lengths, given as a list of tensors [length] or
    [channels, length], into one tensor padded with zeros and the tensor of their lengths, which
    `resample` and `Warp.warp_signal` take as `lengths`."""
    lengths = torch.tensor([s.shape[-1] for s in series], device=series[0].device)
    padded = series[0].new_zeros(len(series), *series[0].shape[:-1], int(lengths.max()))
    for row, s in zip(padded, series):
        row[..., : s.shape[-1]] = s
    return padded, lengths
