"""Numerical core, as plain functions on tensors. Nothing here is compiled and nothing holds state.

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
import math

import torch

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

# (threshold, coefficients) of the series used near zero for expm1(z) / z and log1p(u) / u.
# The thresholds are large on purpose: autograd differentiates whichever branch is active, and the
# derivative obtained from the closed expression loses eps / |z| of relative accuracy.
_SERIES = {
    torch.float32: (
        (0.1, tuple(1.0 / math.factorial(n + 1) for n in range(7))),
        (0.05, tuple((-1.0) ** n / (n + 1) for n in range(8))),
    ),
    torch.float64: (
        (0.01, tuple(1.0 / math.factorial(n + 1) for n in range(8))),
        (0.01, tuple((-1.0) ** n / (n + 1) for n in range(9))),
    ),
}
_MAX_EXPONENT = {torch.float32: 80.0, torch.float64: 700.0}  # exp() of these is still finite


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


def cpa_flow(x, V, t=1.0, xmin=0.0, xmax=1.0, log_derivative=False, vertices=None, periodic=False):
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

    Returns y [n_batch, n_points], or (y, log_derivative). Differentiable in x, V, t and vertices.
    """
    x = _per_batch(x, V.shape[0])
    t = torch.as_tensor(t, dtype=V.dtype, device=V.device).reshape(-1, 1)  # [1, 1] or [n_batch, 1]
    V = torch.where(t < 0, -V, V)  # the flow of v for a time -t is the flow of -v for a time t
    t = t.abs()
    if not periodic:
        return _flow(x, V, t, _Cells(V, xmin, xmax, vertices), log_derivative, contained=True)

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
    t = (t - n_turns * period).clamp(min=0)
    away = away + n_turns * torch.sign(once[:, :1])
    # What is left is less than a turn: the point stays within one period of where it starts
    three = torch.cat([once, once, once, once[:, :1]], 1)
    if vertices is None:
        tiled = _Cells(three, xmin - (xmax - xmin), xmax + (xmax - xmin), None)
    else:
        tiled = _Cells(three, None, None, torch.cat([vertices[..., :-1] - length, vertices[..., :-1], vertices + length], -1))
    out = _flow(x, three, t, tiled, log_derivative, contained=False)
    if log_derivative:
        return out[0] + away * length, out[1]  # a whole turn has derivative 1
    return out + away * length


def _flow(x, V, t, cells, log_derivative, contained):
    """The flow of V for the times t >= 0, [1, 1] or [n_batch, 1], on the points x
    [n_batch, n_points]. `contained` keeps inside the interval the points that cannot leave it."""
    n_batch, nc = V.shape[0], V.shape[1] - 1
    h = cells.width
    slope = (V[:, 1:] - V[:, :-1]) / h  # [n_batch, nc]
    zero = torch.zeros(n_batch, 1, dtype=V.dtype, device=V.device)

    # ---- per cell: time to cross it, and whether it can be crossed within t
    v_left, v_right = V[:, :-1], V[:, 1:]
    crossable = v_left * v_right > 0  # no zero of v in the closed cell
    vl = torch.where(crossable, v_left, torch.ones_like(v_left))
    u = (v_right - v_left) / vl
    crossable = crossable & (u > -1)
    T = (h / vl).abs() * _lam(torch.where(crossable, u, torch.zeros_like(u)))
    index = torch.arange(nc, device=V.device)
    interior = (index > 0) & (index < nc - 1)  # the two end cells have nothing behind them
    crossable = crossable & (T <= t) & interior
    T = torch.where(crossable, T, torch.zeros_like(T))
    Q = torch.cat([zero, T.cumsum(1)], 1)  # [n_batch, nc + 1], the clock at every vertex
    blocked_before = torch.cat([zero, (~crossable).to(V.dtype).cumsum(1)], 1)
    # For every vertex k: first cell >= k that cannot be crossed, and last cell <= k - 1 that cannot
    stop_right = torch.searchsorted(blocked_before, blocked_before + 0.5) - 1
    stop_left = torch.searchsorted(blocked_before, blocked_before - 0.5) - 1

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
    since_entry = torch.where(right, clock - Q_entry, Q_entry - clock).clamp(min=0)
    x0 = torch.where(leaves, cells.vertex(k_entry), x)
    v0 = torch.where(leaves, V.gather(1, k_entry), v)
    t0 = torch.where(leaves, since_entry, t.expand_as(x))
    a0 = slope.gather(1, m)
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
    W = torch.cat([zero, (slope * T).cumsum(1)], 1)
    W_ahead, W_entry = W.gather(1, k_ahead), W.gather(1, k_entry)
    crossed = torch.where(right, W_entry - W_ahead, W_ahead - W_entry)
    in_own_cell = a * torch.where(leaves, tau, t.expand_as(x))
    return y, in_own_cell + torch.where(leaves, crossed + a0 * since_entry, torch.zeros_like(y))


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
