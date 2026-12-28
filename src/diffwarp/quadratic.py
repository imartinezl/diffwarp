"""Flows of C1 piecewise-quadratic velocity fields of one variable, in closed form for the whole map.

The field is a quadratic B-spline on n cells of equal width (clamped knots, so its first and last
coefficients are its values at the two ends), zero at both ends. Inside a cell it is a quadratic,
and the flow of a quadratic for a time tau is a Moebius map of tau with a closed-form time to
reach the end of the cell (the functions `_segment` and `_transit` of `diffwarp.box`, written as
one expression across every sign of the local discriminant D = q'^2 - 4 A q). With zero curvature
in every cell it is the flow of a CPA field.

`box._flow_tables` follows a point from cell to cell, one crossing per round, as many rounds as
cells the farthest point crosses. Here, as in `functional.cpa_flow`, every point costs the same
whatever the number of cells it crosses:

1. per cell, the time to cross it, in the one direction the field allows, and whether it can be
   crossed within the time (no zero of the field in the closed cell, nor on the way); the running
   sum of those times is a clock at the knots, increasing, constant across the cells that cannot
   be crossed, and those cells are where the points stop;
2. per point, the time to leave its own cell (one step of `box._leave`), then the cell in which
   its time runs out, by a binary search of the clock (`torch.searchsorted`), kept between its
   own cell and the first cell it cannot cross;
3. one closed-form step inside that cell, from the knot through which the point enters it
   (`box._finish`).

The log-derivative along a 1D flow is log |q(y)| - log |q(x)| while q has no zero on the way, so
across the cells crossed it telescopes to log |q(entry knot)| - log |q(x)|; the last stretch adds
the log-derivative of its Moebius map.

Exact: the group law phi^s o phi^t = phi^(s + t), the inverse (the flow for -t) and the
log-derivative, to rounding. The map is C1 in x, and so is its log-derivative where q != 0.
"""
import math

import torch

from .basis import nodal_basis
from .box import _finish, _knots, _leave, _local, _spline_step_basis, _spline_weights, _transit
from .warps import Warp

__all__ = ["QuadraticWarp", "quadratic_flow", "quadratic_velocity", "spline_tables"]

_BASIS_CACHE = {}


def spline_tables(coefficients):
    """(V, G) of the clamped quadratic B-spline with `coefficients` [..., n + 2] on n cells of equal
    width: its values at the n + 1 knots, V [..., n + 1], and G [..., n], such that in cell c, with
    local coordinate u in [0, 1], the field is (1 - u) V[c] + u V[c + 1] + u (u - 1) G[c]. Each
    knot value is computed once, so neighbouring cells share it exactly."""
    n = coefficients.shape[-1] - 2
    c = torch.arange(n, device=coefficients.device)
    L, R, G = _knots(c, coefficients[..., :-2], coefficients[..., 1:-1], coefficients[..., 2:], n)
    return torch.cat([L[..., :1], R], -1), G


def _unit(x, xmin, xmax):
    """x in the unit interval, and the length of the domain (None when it is already (0, 1))."""
    if xmin == 0.0 and xmax == 1.0:
        return x, None
    length = xmax - xmin
    return (x - xmin) / length, length


def quadratic_velocity(x, V, G, xmin=0.0, xmax=1.0):
    """v(x) [n_batch, n_points] of the continuous piecewise-quadratic field with knot values V
    [n_batch, n + 1] and curvatures G [n_batch, n] on n cells of equal width of [xmin, xmax]
    (see `spline_tables`); x is [n_batch, n_points] or [n_points]."""
    n = G.shape[-1]
    x = x.expand(V.shape[0], -1) if x.dim() == 1 else x
    u, _ = _unit(x, xmin, xmax)
    c = (u.detach() * n).floor().clamp(0, n - 1).long()
    w = u * n - c.to(u.dtype)
    q, _ = _local(w, V.gather(1, c), V.gather(1, c + 1), G.gather(1, c), n)
    return q


def _cell_clock(V, G, t):
    """Of every cell of the field (V, G) in the unit interval, for the times t >= 0 [1 or n_batch,
    1]: the clock Q at the knots [n_batch, n + 1] (the running sum of the times to cross the cells,
    zero for those that cannot be crossed within t), and for every knot k the cells `stop_right`
    (the first cell >= k that cannot be crossed) and `stop_left` (the last cell <= k - 1 that
    cannot). The time across a cell is that of `box._leave` from the knot where the field enters
    it, with the same operations, so it is the time the walk of `box._flow_tables` finds."""
    n_batch, n = G.shape
    dtype = V.dtype
    L, R = V[:, :-1], V[:, 1:]
    right = L > 0  # the only direction a cell with no zero can be crossed in
    w = torch.where(right, 0.0, 1.0).to(dtype)  # the knot where the field enters the cell
    p, pp = _local(w, L, R, G, n)  # exactly L or R
    A = G * (n * n)
    sign = torch.where(right, 1.0, -1.0).to(dtype)
    N = torch.where(right, 1 - w, w) * (1.0 / n)
    speed = p.abs()
    v_ahead = sign * torch.where(right, R, L)
    M = speed + v_ahead - sign * A * N * N
    index = torch.arange(n, device=V.device)
    exit_inside = torch.where(right, index < n - 1, index > 0)  # an end of the domain is not crossed
    ok = (speed > 0) & (v_ahead > 0) & exit_inside
    D = pp * pp - 4 * A * p
    theta, reached = _transit(torch.where(ok, N, 0.0), torch.where(ok, M, 1.0), torch.where(ok, D, 0.0))
    T = 2 * theta
    # cells that take longer than t are not crossed by anyone, and would only cost precision
    crossable = ok & reached & (T <= t)
    T = torch.where(crossable, T, torch.zeros_like(T))
    zero = torch.zeros(n_batch, 1, dtype=dtype, device=V.device)
    Q = torch.cat([zero, T.cumsum(1)], 1)
    blocked_before = torch.cat([zero, (~crossable).to(dtype).cumsum(1)], 1)
    stop_right = torch.searchsorted(blocked_before, blocked_before + 0.5) - 1
    stop_left = torch.searchsorted(blocked_before, blocked_before - 0.5) - 1
    return Q, stop_left, stop_right


def _flow_unit(u, V, G, t):
    """(y, log dy/dx) of the flow for the times t >= 0 [1 or n_batch, 1] of the field (V, G) of the
    unit interval, from the points u [n_batch, n_points]. No loop: see the top of the module."""
    n = G.shape[1]
    dtype = u.dtype
    L, R = V[:, :-1], V[:, 1:]
    Q, stop_left, stop_right = _cell_clock(V, G, t)
    time = t.expand_as(u)

    # ---- per point: its own cell, and whether it leaves it within the time
    c = (u.detach() * n).floor().clamp(0, n - 1).long()
    w = u * n - c.to(dtype)
    at = [T.gather(1, c) for T in (L, R, G)]
    _, _, _, time_left, log_d, cross, right = _leave(u, w, c, *at, time, torch.zeros_like(u), torch.ones_like(u, dtype=torch.bool), n)

    # ---- per point: the cell in which the time runs out, by binary search on the clock
    k = c + right.long()  # the knot through which it leaves its cell
    Q_k = Q.gather(1, k)
    clock = torch.where(right, Q_k + time_left, Q_k - time_left)
    m = torch.searchsorted(Q.detach().contiguous(), clock.detach().contiguous(), right=True) - 1
    lowest = torch.where(right, c + 1, stop_left.gather(1, c))
    highest = torch.where(right, stop_right.gather(1, (c + 1).clamp(max=n)), c - 1)
    m = torch.where(cross, torch.maximum(torch.minimum(m, highest), lowest), c)
    k_entry = m + (~right).long()  # the knot through which it enters the last cell
    Q_entry = Q.gather(1, k_entry)
    since = torch.where(right, clock - Q_entry, Q_entry - clock)
    since = torch.where(since < 0, torch.zeros_like(since), since)
    # the cells crossed after the first: log |q| at the knot of entry minus at the knot of exit
    V_entry, V_k = (torch.where(cross, V.gather(1, j), torch.ones_like(u)).abs() for j in (k_entry, k))
    log_d = log_d + torch.where(cross, torch.log(V_entry) - torch.log(V_k), torch.zeros_like(u))

    # ---- per point: one closed-form step in the last cell
    x0 = torch.where(cross, k_entry.to(dtype) / n, u)
    w = torch.where(cross, torch.where(right, 0.0, 1.0).to(dtype), w)
    time = torch.where(cross, since, time)
    return _finish(x0, w, m, *[T.gather(1, m) for T in (L, R, G)], time, log_d, n)


def quadratic_flow(x, V, G, t=1.0, xmin=0.0, xmax=1.0, log_derivative=False):
    """phi^t(x) for the continuous piecewise-quadratic field with knot values V and curvatures G.

    x: [n_batch, n_points], or [n_points] shared by the batch, inside [xmin, xmax].
    V: [n_batch, n + 1], the velocity at the knots of n cells of equal width of [xmin, xmax],
       zero at both ends (V[:, 0] = V[:, -1] = 0).
    G: [n_batch, n]: in cell c, with local coordinate u in [0, 1], the velocity is
       (1 - u) V[c] + u V[c + 1] + u (u - 1) G[c]. `spline_tables` gives (V, G) of a quadratic
       B-spline, which is C1; any (V, G) is a continuous field, and G = 0 is the CPA field with
       vertex velocities V (`functional.cpa_flow`).
    t: a number, or one time per batch element ([n_batch] or [n_batch, 1]); phi^-t is the inverse.
    log_derivative: also return log d phi^t / dx, exact.

    The work per point does not depend on how many cells it crosses: one binary search on a clock
    of the cells, then one closed-form step (see the top of the module). Differentiable in x, V, G
    and t by autograd. Returns y, or (y, log_derivative), each [n_batch, n_points].
    """
    x = x.expand(V.shape[0], -1) if x.dim() == 1 else x
    if isinstance(t, (int, float)):  # the flow of v for a time -t is the flow of -v for a time t
        if t < 0:
            V, G = -V, -G
        t = V.new_full((1, 1), abs(t))
    else:
        t = torch.as_tensor(t, dtype=V.dtype, device=V.device).reshape(-1, 1)
        V, G = torch.where(t < 0, -V, V), torch.where(t < 0, -G, G)
        t = t.abs()
    u, length = _unit(x, xmin, xmax)
    if length is not None:
        V, G = V / length, G / length
    y, log_d = _flow_unit(u, V, G, t)
    if length is not None:
        # the displacement, so that a point that does not move stays exactly where it is
        y = x + (y - u) * length
        y = torch.where(y < xmin, torch.full_like(y, xmin), torch.where(y > xmax, torch.full_like(y, xmax), y))
    return (y, log_d) if log_derivative else y


class QuadraticWarp(Warp):
    """Flows of C1 piecewise-quadratic velocity fields (quadratic B-splines), in closed form.

    y = phi^t(x) solves dx/dt = v(x) from x for a time t, where v is a quadratic B-spline on
    `n_cells` cells of equal width (clamped knots), zero at both ends of the domain. As with
    `CPAWarp`: the maps of one field form a one-parameter group (phi^0 is the identity, phi^-t
    is the inverse of phi^t, phi^(s + t) = phi^s o phi^t), the log-derivative is exact, and every
    point costs the same, whatever the number of cells it crosses (see `diffwarp.quadratic`).
    Unlike `CPAWarp`, the field is C1, and so is the map, everywhere, zeros of the field
    included. The closed form contains CPA's: `quadratic_flow` with no curvature in any cell is
    `functional.cpa_flow` (a C1 spline cannot have that and vanish at both ends, unless zero).

    It is the one-variable piece of `BoxWarp(field="quadratic")`: on (0, 1) the same parameters
    give the same map as `BoxWarp((n_cells,), field="quadratic")`.

    n_cells: cells of the spline, at least 1.
    basis: what the parameters are. The field has n_cells + 2 B-spline coefficients, the first
        and last zero. "step" (the default, as in `CPAWarp` and `BoxWarp`): parameter j adds one
        to the coefficients j, ..., n_cells + 1, a smooth step of the field, minus the straight
        line, so that the field vanishes at both ends. "nodal": the n_cells free coefficients
        themselves. Either way there are n_cells parameters.
    domain: the interval (xmin, xmax); (0, 1) by default. Velocities are in units of x per unit
        of time, as in `CPAWarp`. Points must lie inside it.
    """

    _params_name = "theta"

    def __init__(self, n_cells, basis="step", domain=(0.0, 1.0), validate=True):
        super().__init__()
        if isinstance(n_cells, bool) or not isinstance(n_cells, int) or n_cells < 1:
            raise ValueError("n_cells must be a number of cells, at least 1, got %r" % (n_cells,))
        if basis not in ("step", "nodal"):
            raise ValueError("basis must be 'step' or 'nodal', got %r" % (basis,))
        self._set_domain(domain, validate)
        self.n_cells = self.n_params = n_cells
        self.basis = basis

    def extra_repr(self):
        return "n_cells=%d, n_params=%d, basis=%s, domain=%s" % (self.n_cells, self.n_params, self.basis, self.domain)

    def basis_matrix(self, dtype=torch.float32, device=None):
        """[n_cells + 2, n_params]: the B-spline coefficients of each parameter."""
        key = (self.n_cells, self.basis, dtype, device)
        if torch.compiler.is_compiling() or key not in _BASIS_CACHE:
            with torch.inference_mode(False):
                if self.basis == "step":
                    matrix = _spline_step_basis(self.n_cells, torch.float64).to(dtype=dtype, device=device)
                else:
                    matrix = nodal_basis(self.n_cells + 1, True, dtype).to(device)
            if torch.compiler.is_compiling():
                return matrix
            if len(_BASIS_CACHE) >= 64:
                _BASIS_CACHE.clear()
            _BASIS_CACHE[key] = matrix
        return _BASIS_CACHE[key]

    def coefficients(self, theta):
        """The B-spline coefficients of the field of each row of parameters, [..., n_cells + 2],
        the first and last zero."""
        return theta @ self.basis_matrix(theta.dtype, theta.device).T

    def tables(self, theta):
        """(V, G) of the field of each row (see `spline_tables`): its values at the knots
        [..., n_cells + 1] and its curvatures [..., n_cells]."""
        return spline_tables(self.coefficients(theta))

    def velocity(self, x, theta):
        """v(x), with the leading dimensions of theta: [..., n_points]."""
        if self.validate:
            self._check_inputs(x, theta)
        lead = theta.shape[:-1]
        if x.dim() > 1:
            x = x.expand(*lead, x.shape[-1]).reshape(-1, x.shape[-1])
        e = self.coefficients(theta.reshape(-1, self.n_params))
        x = x.expand(e.shape[0], -1) if x.dim() == 1 else x
        u, length = _unit(x, *self.domain)
        c, weights = _spline_weights(u, self.n_cells)
        v = sum(weights[i] * e.gather(1, c + i) for i in range(3))
        return v.reshape(*lead, -1)

    def forward(self, x, theta, t=1.0):
        """y = phi^t(x). t is a number, or a tensor with one time per map: with the leading
        dimensions of theta, or those and a last one of size 1."""
        return self._call(x, theta, False, False, {"t": t})

    def forward_with_log_derivative(self, x, theta, t=1.0):
        """(phi^t(x), log d phi^t / dx), the second one exact."""
        return self._call(x, theta, False, True, {"t": t})

    def inverse(self, y, theta, t=1.0):
        """x such that phi^t(x) == y, which is phi^-t(y)."""
        return self._call(y, theta, True, False, {"t": t})

    def inverse_with_log_derivative(self, y, theta, t=1.0):
        """(x, log dx/dy), with x such that phi^t(x) == y."""
        return self._call(y, theta, True, True, {"t": t})

    def _map(self, x, theta, inverse, log_derivative, t=1.0):
        if inverse:
            t = t.neg() if torch.is_tensor(t) else -t
        V, G = self.tables(theta)
        return quadratic_flow(x, V, G, t, *self.domain, log_derivative=log_derivative)

    def _per_map(self, lead, options):
        t = options.get("t")
        if torch.is_tensor(t) and t.numel() > 1:
            if t.dim() == len(lead) + 1:
                t = t.squeeze(-1)
            options = dict(options, t=t.expand(lead).reshape(-1))
        return options

    def _check_inputs(self, x, params):
        super()._check_inputs(x, params)
        if not bool(((x >= self.domain[0]) & (x <= self.domain[1])).all()):
            raise ValueError("x must lie in the domain %s" % (self.domain,))

    def _check_options(self, theta, t=1.0):
        if torch.is_tensor(t):
            lead = theta.shape[:-1]
            shape = t.shape[:-1] if t.dim() == len(lead) + 1 and t.shape[-1] == 1 else t.shape
            try:
                fits = t.numel() == 1 or torch.broadcast_shapes(shape, lead) == lead
            except RuntimeError:
                fits = False
            if not fits:
                raise ValueError("t must be a number or have one value per map, %s, got %s" % (list(lead), tuple(t.shape)))
            if not torch.isfinite(t).all():
                raise ValueError("t must be finite")
        elif not math.isfinite(t):
            raise ValueError("t must be finite")
