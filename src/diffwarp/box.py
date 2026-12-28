"""Bijections of a box in two or three dimensions, built from the closed-form flow of one.

The velocity field lives on a grid of boxes that covers the unit box. Its component k is linear
along the axis k inside every box and interpolated linearly across the other axes, so on any line
parallel to the axis k it is a continuous piecewise-affine field of one variable: the kind of field
whose flow has a closed form. It vanishes on the two faces across its axis, so no point leaves.

`box_flow` moves one coordinate at a time. Each sub-step is the exact flow of the field that has
only that component: it is undone exactly by the same sub-step with the time negated, and the
determinant of its Jacobian is the derivative of a flow of one variable, which is positive and
known. The composition is therefore a bijection of the box onto itself with an exact, positive
Jacobian determinant, for any number of steps and any strength of the field. It is the flow of a
field that changes along the integration (one component at a time), and with more steps it
converges, with order 2, to the flow of the whole field.

Unlike `functional.cpa_flow`, where many points share one field and the route of all of them is
found with a running sum over the cells, here every point has its own field (it depends on its
other coordinates), so each one walks only through the cells it crosses: `axis_flow` loops as many
times as cells the farthest-travelling point can enter. A sub-step is four stages of plain tensor
operations (where the points are, their own cell, one more cell, the last stretch), which
`compiled=True` runs through `torch.compile`.

The map is continuous with a continuous inverse, and smooth inside the pieces cut by the grid
lines and their images; across those its first derivatives jump (the determinant does not).

With field="quadratic" every component is instead a quadratic B-spline on the grid, so the field
is C1, and so is the map. Each sub-step is then the closed-form flow of a C1 piecewise-quadratic
field of one variable (see the section on that field below). It has the same exact inverse and
log-determinant. Its rounds, each across at most one knot, are as many as a bound says, with no
data-dependent control (on the CPU, without `compiled`, only the points still crossing knots are
followed), and `compiled=True` runs them through `torch.compile` as with the affine field.
"""
import math
import types

import torch
from torch import nn

from .basis import nodal_basis, step_basis
from .functional import _MAX_EXPONENT, _lam, _phi1

__all__ = ["BoxWarp", "axis_flow", "box_flow", "box_velocity", "split_schedule"]


class _Read(torch.autograd.Function):
    """The flattened field at the indices `where` [..., n_points].

    Its backward pass adds the gradient of every point into the few numbers of the field. On the
    CPU that is slow when neighbouring points add into the same number, as the pixels of an
    image do: each addition has to wait for the one before. The points are therefore dealt
    into `_LANES` copies of the field, added up at the end.
    """

    @staticmethod
    def forward(ctx, flat, where):
        ctx.where, ctx.size = where, flat.shape[0]
        return torch.gather(flat, 0, where.reshape(-1)).reshape(where.shape)

    @staticmethod
    def backward(ctx, grad):
        where, size = ctx.where, ctx.size
        if grad.device.type != "cpu":
            return grad.new_zeros(size).scatter_add(0, where.reshape(-1), grad.reshape(-1)), None
        lane = torch.arange(where.shape[-1], device=where.device).remainder_(_LANES).mul_(size)
        added = grad.new_zeros(_LANES * size).scatter_add(0, (where + lane).reshape(-1), grad.reshape(-1))
        return added.reshape(_LANES, size).sum(0), None


_LANES = 16


def _read(flat, where):
    """Never inside a compiled stage: compiled, its backward pass is several times slower."""
    return _Read.apply(flat, where)


def _locate(x, others, sizes, n):
    """Where each point is on the grid, for a flow along the axis with coordinate x.

    others, sizes: the other coordinates of the points, each [n_batch, n_points], and the
        vertices of the grid along them. The field is flattened with the axis of the flow last.
    Returns
      index [C, n_batch, n_points or 1]: where the C = 2^(d-1) grid lines around each point's
          line start in the flattened field;
      weight [C, n_batch, n_points] (ones [1, 1, 1] in one dimension): the field at the vertex k
          of a point's line is the sum over C of weight * flat[index + k];
      c [n_batch, n_points]: the cell of each point along the axis;
      [2, C, n_batch, n_points]: the indices of the two vertices of that cell on every line.
    """
    stride, strides = n + 1, []
    for m in reversed(sizes):
        strides.insert(0, stride)
        stride = stride * m
    index = (torch.arange(x.shape[0], device=x.device) * stride)[None, :, None]
    weight = torch.ones(1, 1, 1, dtype=x.dtype, device=x.device)
    for coordinate, m, stride_j in zip(others, sizes, strides):
        s = coordinate.clamp(0, 1) * (m - 1)
        i0 = s.detach().floor().clamp(0, m - 2)
        w = s - i0
        low = index + i0.long() * stride_j
        index = torch.cat([low, low + stride_j])
        weight = (torch.stack([1 - w, w])[:, None] * weight[None]).flatten(0, 1)
    c = (x.detach() * n).floor().clamp(0, n - 1).long()
    low = index + c
    return index, weight, c, torch.stack([low, low + 1])


def _begin(x, time_left, values, weight, c, n):
    """Inside its own cell: the velocity of each point, and the time to reach the vertex ahead.

    values: the field at the two vertices of the cell on the C lines, [2, C, n_batch, n_points].
    Returns the stretch each point is on (where it starts, its velocity there, the slope, the
    cell), the vertex ahead and the direction, the log-derivative and the time left so far, the
    points that leave their cell, and the vertex at the far end of the cell they enter.
    """
    dtype = x.dtype
    h = 1.0 / n
    v_lo, v_hi = (values * weight).sum(1).unbind(0)
    a = (v_hi - v_lo) / h
    from_lo, from_hi = x - c.to(dtype) / n, x - (c + 1).to(dtype) / n
    # measured from the nearer vertex: a point on a vertex has exactly the velocity of that vertex
    v = torch.where(from_lo <= -from_hi, v_lo + a * from_lo, v_hi + a * from_hi)
    right = v > 0
    ahead = right.long()
    step = 2 * ahead - 1
    k = c + ahead  # the vertex ahead
    v_ahead = torch.where(right, v_hi, v_lo)
    dx = torch.where(right, -from_hi, -from_lo)
    can = (v_ahead * v > 0) & (k > 0) & (k < n)  # it has a velocity, the same way, and a cell beyond
    vs = torch.where(can, v, 1.0)
    u = a * dx / vs
    can = can & (u > -1)
    tau = dx / vs * _lam(torch.where(can, u, 0.0))
    moving = can & (tau <= time_left)  # the points that leave their cell
    x0 = torch.where(moving, k.to(dtype) / n, x)
    v0 = torch.where(moving, v_ahead, v)
    cell = torch.where(moving, c + step, c)
    log_d = torch.where(moving, a * tau, 0.0)
    time_left = torch.where(moving, time_left - tau, time_left)
    return x0, v0, a, cell, k, step, log_d, time_left, moving, (k + step).clamp(0, n)


def _cross(values, weight, n, k_far, x0, v0, a0, cell, k, step, log_d, time_left, moving):
    """One more cell: a point that has just entered one crosses it if it has the time.

    values: the field at the vertex `k_far`, the far end of that cell, on the C lines.
    """
    dtype = x0.dtype
    h = 1.0 / n
    v_far = (values * weight).sum(0)
    a_in = (v_far - v0) / h * step  # the slope of the cell entered
    a0 = torch.where(moving, a_in, a0)
    ok = moving & (v0 * v_far > 0) & (k_far > 0) & (k_far < n)  # the end cells have nothing behind
    vs = torch.where(ok, v0, 1.0)
    T = (h / vs).abs() * _lam(torch.where(ok, (v_far - v0) / vs, 0.0))
    crosses = ok & (T <= time_left)
    log_d = log_d + torch.where(crosses, a_in * T, 0.0)
    time_left = torch.where(crosses, time_left - T, time_left)
    x0 = torch.where(crosses, k_far.to(dtype) / n, x0)
    v0 = torch.where(crosses, v_far, v0)
    k = torch.where(crosses, k_far, k)
    cell = torch.where(crosses, cell + step, cell)
    return x0, v0, a0, cell, k, log_d, time_left, crosses, (k + step).clamp(0, n)


def _end(x, x0, v0, a0, cell, log_d, time_left, n):
    """The last stretch, in closed form: (where each point ends, its log-derivative)."""
    dtype = x.dtype
    # exp() overflows when a point stays in an expanding cell longer than the precision can
    # hold: it is then closer to a zero of the field than the precision resolves, and the bound
    # leaves it there
    y = x0 + v0 * time_left * _phi1((a0 * time_left).clamp(max=_MAX_EXPONENT[dtype]))
    # a point does not leave the cell in which its time runs out; rounding can, after a strong
    # contraction towards one of its vertices
    inside = (x >= 0) & (x <= 1)
    lo, hi = cell.to(dtype) / n, (cell + 1).to(dtype) / n
    y = torch.where(inside & (y < lo), lo, y)
    y = torch.where(inside & (y > hi), hi, y)
    return y, log_d + a0 * time_left


_STAGES = (_locate, _begin, _cross, _end)
_COMPILED = {}
_METAL_BUFFERS = 20


def _stages(compiled, kind=None, field="affine"):
    """The four stages of a sub-step, or their compiled versions for one kind of input; those of
    the quadratic field with field="quadratic"."""
    stages = _STAGES if field == "affine" else _QUADRATIC_STAGES
    if not compiled:
        return stages
    if (field, kind) not in _COMPILED:
        # PyTorch compiles a function again for every kind of input it meets, up to a limit, and
        # then stops compiling it: each kind gets a copy of the stages to itself
        copies = [types.FunctionType(stage.__code__.replace(), globals(), stage.__name__) for stage in stages]
        # Metal allows 31 buffers per kernel, which the fused backward pass of a quadratic round
        # exceeds: on the Apple GPU no fused kernel is given more than _METAL_BUFFERS of them
        options = {"max_fusion_unique_io_buffers": _METAL_BUFFERS} if field == "quadratic" and kind is not None and kind[0] == "mps" else None
        _COMPILED[field, kind] = tuple(torch.compile(copy, options=options) for copy in copies)
    return _COMPILED[field, kind]


def _cells_ahead(fastest, longest, n):
    """A bound on the cells a point can enter after its own along an axis with n cells: no
    point is faster than the fastest vertex, and it takes a whole cell to enter the next one."""
    cells = fastest * longest * n * (1 + 1e-6)
    return int(cells) + 1 if cells < n - 1 else n  # the comparison fails for NaN: then all of them


def _axis_flow(coords, U, axis, t, rounds, compiled=False):
    """`axis_flow` on the coordinates as a list, with t [1, 1] or [n_batch, 1] and `rounds` a
    bound on the cells a point can enter after its own."""
    x = coords[axis]
    n = U.shape[axis + 1] - 1
    others = [coordinate for j, coordinate in enumerate(coords) if j != axis]
    sizes = [m for j, m in enumerate(U.shape[1:]) if j != axis]
    back = (t < 0).reshape(-1, *[1] * (U.dim() - 1))  # the flow of v for a time -t is the flow of -v for a time t
    flat = torch.where(back, -U, U).movedim(axis + 1, -1).reshape(-1)
    locate, begin, cross, end = _stages(compiled, (x.device.type, x.dtype, len(coords), torch.is_grad_enabled()))

    index, weight, c, where = locate(x, others, sizes, n)
    x0, v0, a0, cell, k, step, log_d, time_left, moving, k_far = begin(x, t.abs().expand_as(x), _read(flat, where), weight, c, n)
    # Every round works on all the points. On the CPU it costs nothing to stop as soon as no
    # point is left crossing cells; on a GPU asking would wait for it, so the bound is run
    ask = x.device.type == "cpu" and not torch.compiler.is_compiling()
    for _ in range(rounds):
        if ask and not bool(moving.any()):
            break
        x0, v0, a0, cell, k, log_d, time_left, moving, k_far = cross(_read(flat, index + k_far), weight, n, k_far, x0, v0, a0, cell, k, step, log_d, time_left, moving)
    return end(x, x0, v0, a0, cell, log_d, time_left, n)


def _as_time(t, like, n_batch):
    if isinstance(t, (int, float)):  # filled on the device: no copy from the host, which waits for the GPU
        t = torch.full((), t, dtype=like.dtype, device=like.device)
    t = torch.as_tensor(t, dtype=like.dtype, device=like.device)
    return t.reshape(-1, 1) if t.numel() in (1, n_batch) else t


def axis_flow(points, U, axis, t=1.0, compiled=False, field="affine"):
    """Exact flow, for a time t, of the field whose only component is U along `axis`.

    points: [n_batch, n_points, d], in the unit box.
    U: [n_batch, n_0 + 1, ..., n_{d-1} + 1], the component at the vertices of the grid, indexed
        in the order of the coordinates. It must vanish on the two faces across `axis`.
        With field="quadratic": [n_batch, n_0 + 2, ..., n_{d-1} + 2], the coefficients of a
        tensor-product quadratic B-spline on the grid, whose first and last along `axis` must be
        zero (see `BoxWarp`).
    t: a number, or one time per batch element; negative times give the inverse.
    Returns (the coordinate `axis` of the image [n_batch, n_points], the logarithm of its
    derivative with respect to that coordinate [n_batch, n_points]); the other coordinates do
    not change. Differentiable in points, U and t. `compiled`: see `box_flow`.
    """
    quadratic = _field_kind(field)
    t = _as_time(t, points, points.shape[0])
    fastest, longest = torch.stack([U.detach().abs().amax(), t.detach().abs().amax()]).tolist()
    if quadratic:
        rounds = _quadratic_rounds(fastest, longest, U.shape[axis + 1] - 2, points.dtype)
        return _quadratic_axis_flow(list(points.unbind(-1)), U, axis, t, rounds, compiled)
    rounds = _cells_ahead(fastest, longest, U.shape[axis + 1] - 1)
    return _axis_flow(list(points.unbind(-1)), U, axis, t, rounds, compiled)


def _field_kind(field):
    """True for the quadratic field, False for the affine one; refuses anything else."""
    if field not in ("affine", "quadratic"):
        raise ValueError("field must be 'affine' or 'quadratic', got %r" % (field,))
    return field == "quadratic"


def split_schedule(n_dims, n_steps):
    """[(axis, fraction of the time), ...] of `n_steps` symmetric steps over `n_dims` axes: half a
    step along every axis but the last, a whole one along the last, and the halves again in
    reverse order. Neighbouring sub-steps along the same axis are merged, which is exact."""
    half = [(k, 0.5 / n_steps) for k in range(n_dims - 1)]
    merged = []
    for k, fraction in (half + [(n_dims - 1, 1.0 / n_steps)] + half[::-1]) * n_steps:
        if merged and merged[-1][0] == k:
            merged[-1] = (k, merged[-1][1] + fraction)
        else:
            merged.append((k, fraction))
    return merged


def box_flow(points, fields, t=1.0, n_steps=1, compiled=False, field="affine"):
    """The points after `n_steps` symmetric steps, one coordinate at a time, along the field.

    points: [n_batch, n_points, d], in the unit box.
    fields: the d components of the velocity at the vertices, each [n_batch, n_0 + 1, ...,
        n_{d-1} + 1]; the component k must vanish on the two faces across the axis k.
    t: a number, or one time per batch element. box_flow(., t=-s) is the exact inverse of
        box_flow(., t=s) for the same n_steps.
    compiled: run every stage of a sub-step through `torch.compile`, which fuses its operations:
        several times faster after a first call that takes seconds (see `BoxWarp`).
    field: "affine", or "quadratic" for fields given as the B-spline coefficients of
        `axis_flow`, each [n_batch, n_0 + 2, ..., n_{d-1} + 2].
    Returns (image [n_batch, n_points, d], log of the determinant of its Jacobian [n_batch,
    n_points]).
    """
    quadratic = _field_kind(field)
    coords = list(points.unbind(-1))
    t = _as_time(t, points, points.shape[0])
    log_det = torch.zeros_like(coords[0])
    # no point is faster than the largest vertex value, or B-spline coefficient
    *fastest, longest = torch.stack([U.detach().abs().amax() for U in fields] + [t.detach().abs().amax()]).tolist()
    for axis, fraction in split_schedule(len(fields), n_steps):
        if quadratic:
            rounds = _quadratic_rounds(fastest[axis], longest * fraction, fields[axis].shape[axis + 1] - 2, points.dtype)
            coords[axis], log_d = _quadratic_axis_flow(coords, fields[axis], axis, t * fraction, rounds, compiled)
        else:
            rounds = _cells_ahead(fastest[axis], longest * fraction, fields[axis].shape[axis + 1] - 1)
            coords[axis], log_d = _axis_flow(coords, fields[axis], axis, t * fraction, rounds, compiled)
        log_det = log_det + log_d
    return torch.stack(coords, -1), log_det


def box_velocity(points, fields, field="affine"):
    """The whole field at the points [n_batch, n_points, d]: [n_batch, n_points, d]. `field` as
    in `box_flow`."""
    coords = list(points.unbind(-1))
    out = []
    if _field_kind(field):
        for axis, C in enumerate(fields):
            n = C.shape[axis + 1] - 2
            x = coords[axis]
            others = [coordinate for j, coordinate in enumerate(coords) if j != axis]
            index, weight = _spline_lines(x, others, [m - 2 for j, m in enumerate(C.shape[1:]) if j != axis], n)
            flat = C.movedim(axis + 1, -1).reshape(-1)
            c = (x.detach() * n).floor().clamp(0, n - 1).long()
            e = [(_read(flat, index + c + m) * weight).sum(0) for m in range(3)]
            out.append(_local(x * n - c.to(x.dtype), *_knots(c, *e, n), n)[0])
        return torch.stack(out, -1)
    for axis, U in enumerate(fields):
        n = U.shape[axis + 1] - 1
        x = coords[axis].clamp(0, 1)
        others = [coordinate for j, coordinate in enumerate(coords) if j != axis]
        _, weight, c, where = _locate(x, others, [m for j, m in enumerate(U.shape[1:]) if j != axis], n)
        v_lo, v_hi = (_read(U.movedim(axis + 1, -1).reshape(-1), where) * weight).sum(1).unbind(0)
        w = x * n - c
        out.append((1 - w) * v_lo + w * v_hi)
    return torch.stack(out, -1)


# ---------------------------------------------------------------- the C1 field: quadratic B-splines
#
# With field="quadratic" the component k is a tensor-product quadratic B-spline on the same grid
# (clamped knots, coefficients [n_0 + 2, ..., n_{d-1} + 2]), whose first and last coefficients
# along the axis k are zero, so that it vanishes on the two faces across that axis. On a line
# parallel to the axis k it is a C1 piecewise-quadratic function of one variable, and the flow of
# such a function has a closed form in each cell: a Moebius map of the time, written below in one
# expression across the signs of the local discriminant D = q'^2 - 4 A q, with a closed-form time
# to reach the end of the cell. In cell c with local coordinate u in [0, 1] the field is
#     q = (1 - u) L + u R + u (u - 1) G,      G = A h^2,
# with L and R its values at the two knots, shared exactly with the neighbouring cells.

_Z_SMALL = 1e-3  # below it, series in z = D tau^2 / 4
_W_SMALL = 1e-4  # below it, series in w = D u^2 for the time to the end of a cell
_LOG_FORM = {torch.float32: 40.0, torch.float64: 300.0}  # exp(-2 r) underflows beyond these r


def _spline_weights(x, n):
    """(cell c, its three basis values [3, ...]) of the clamped quadratic B-spline on n cells at x:
    the coefficients c, c + 1 and c + 2 weigh the field there. Nonnegative, summing to one."""
    c = (x.detach() * n).floor().clamp(0, n - 1).long()
    u = x * n - c.to(x.dtype)
    first, last = c == 0, c == n - 1
    b0 = (1 - u) * (1 - u) * torch.where(first, 1.0, 0.5).to(x.dtype)
    b2 = u * u * torch.where(last, 1.0, 0.5).to(x.dtype)
    return c, torch.stack([b0, 1 - b0 - b2, b2])


def _knots(c, e0, e1, e2, n):
    """(L, R, G) of cell c from its three coefficients: the values at its knots and G = A h^2.
    The value at a knot is computed alike from either side, so neighbours share it exactly."""
    first, last = c == 0, c == n - 1
    L = torch.where(first, e0, (e0 + e1) / 2)
    R = torch.where(last, e2, (e1 + e2) / 2)
    slope_l = torch.where(first, 2 * (e1 - e0), e1 - e0)  # the derivative at the knots, times h
    slope_r = torch.where(last, 2 * (e2 - e1), e2 - e1)
    return L, R, (slope_r - slope_l) / 2


def _local(w, L, R, G, n):
    """q and dq/dx at the local coordinate w of cells (L, R, G), from the nearer knot, so that a
    point on a knot has exactly the value of that knot."""
    from_left = w <= 0.5
    q = torch.where(from_left, L + w * ((R - L) + G * (w - 1)), R + (w - 1) * ((R - L) + G * w))
    return q, n * ((R - L) + G * (2 * w - 1))


def _segment(p, pp, A, tau):
    """Displacement and log-derivative of the flow, for a time tau >= 0, of the quadratic with
    value p, slope pp and curvature A at the start: y = 2 p S / (C - pp S), log dy/dx =
    -2 log(C - pp S), with C = cosh r, S = tau sinh(r) / (2 r), r^2 = D tau^2 / 4 (cos and sin
    for D < 0). One expression for every sign of D, every p (zero included) and A = 0; no branch
    sees the inputs of another, and none puts inf or NaN into the gradient."""
    dtype = p.dtype
    zero, one = torch.zeros_like(p), torch.ones_like(p)
    D = pp * pp - 4 * A * p
    z = D * tau * tau / 4
    neg, big = z < -_Z_SMALL, z > _Z_SMALL
    small = ~neg & ~big
    # tanh(r) / r and log cosh(r): series near 0, closed form for z > small
    zs = torch.where(small, z, zero)
    tanhc = 1 + zs * (-1 / 3 + zs * (2 / 15 + zs * (-17 / 315 + zs * (62 / 2835))))  # by Horner: no pow()
    logcosh = zs * (1 / 2 + zs * (-1 / 12 + zs * (1 / 45 + zs * (-17 / 2520))))
    r = torch.where(big, z, one).sqrt()
    tanhc = torch.where(big, torch.tanh(r) / r, tanhc)
    logcosh = torch.where(big, r + torch.log1p(torch.exp(-2 * r)) - math.log(2.0), logcosh)
    T = tau / 2 * tanhc
    den_t = 1 - T * pp  # C - pp S = cosh(r) (1 - T pp)
    # for z > small: den = 1 - rho tanh(r), rho = pp / sqrt(D), as (1 - rho) + rho (1 - tanh r),
    # with 1 - rho = -4 A p / (sqrt(D) (sqrt(D) + pp)) when pp > 0, which does not cancel
    sqD = 2 * r / torch.where(big, tau, one)
    rho = pp / sqD
    one_m_rho = torch.where(pp > 0, -4 * A * p / (sqD * (sqD + torch.where(pp > 0, pp, zero))), 1 - rho)
    den_b = one_m_rho + rho * 2 * torch.sigmoid(-2 * r)
    # in logs only where exp(-2 r) underflows: elsewhere the direct form, whose gradient survives
    # where 1 - rho is exactly zero (p = 0 or A = 0)
    logs = big & (pp > 0) & (one_m_rho >= 0) & (r > _LOG_FORM[dtype])
    tail = torch.log(2 * torch.where(logs, rho, one)) - 2 * r - torch.log1p(torch.exp(-2 * r))
    lead = torch.log(torch.where(one_m_rho > 0, one_m_rho, one))
    log_tail = torch.where(one_m_rho > 0, torch.logaddexp(lead, tail), tail)
    log_b = torch.where(logs, log_tail, torch.log(torch.where(big & ~logs, den_b, one).abs()))
    log_den = torch.where(big, log_b, torch.log(torch.where(small, den_t, one).abs()))
    log_den = torch.where(neg, zero, log_den)
    y_t = 2 * p * T * torch.exp(-log_den.clamp(min=-_MAX_EXPONENT[dtype]))
    l_t = -2 * logcosh - 2 * log_den
    # cos and sin for z < -small
    rn = torch.where(neg, -z, one).sqrt()
    S = tau / 2 * torch.sin(rn) / rn
    den_c = torch.where(neg, torch.cos(rn) - pp * S, one)
    return torch.where(neg, 2 * p * S / den_c, y_t), torch.where(neg, -2 * torch.log(den_c.abs()), l_t)


def _transit(N, M, D):
    """(half the time to travel a distance N >= 0, whether the end is reached) for a quadratic
    normalised to p > 0, with M = 2 p + pp N and the end value of the sign of p:
    Theta = u h(D u^2), u = N / M, h(w) = artanh(sqrt w) / sqrt w (arctan for w < 0), and the
    form with atan2 for D < 0 and M <= 0 (the trajectory passes through infinity of the Moebius
    map). A double root on the way (D u^2 >= 1) is not reached, nor is one at a tangency that
    rounding puts at D >= 0. The time of the points not reached is zero, not inf: inf in the
    graph would turn their gradients into NaN."""
    zero, one = torch.zeros_like(N), torch.ones_like(N)
    positive = M > 0
    u = N / torch.where(positive, M, one)
    w = D * u * u
    small = w.abs() < _W_SMALL
    ws = torch.where(small, w, zero)
    h = 1 + ws * (1 / 3 + ws * (1 / 5 + ws * (1 / 7 + ws / 9)))
    pos_ok = (w > 0) & (w < 1) & ~small
    rp = torch.where(pos_ok, w, 0.25 * one).sqrt()
    neg_ok = (w < 0) & ~small
    rn = torch.where(neg_ok, -w, 0.25 * one).sqrt()
    h = torch.where(pos_ok, torch.atanh(rp) / rp, torch.where(neg_ok, torch.atan(rn) / rn, h))
    through = ~positive & (D < 0)
    sq = torch.where(through, -D, one).sqrt()
    theta_through = torch.atan2(sq * torch.where(through, N, zero), torch.where(through, M, one)) / sq
    reached = torch.where(positive, small | pos_ok | neg_ok, through)
    return torch.where(reached, torch.where(positive, u * h, theta_through), zero), reached


def _leave(x0, w, c, L, R, G, time_left, log_d, active, n):
    """One cell: the points `active` that reach the knot ahead before their time runs out move
    onto it, into the next cell. Returns the new state and (who crossed, rightwards)."""
    dtype = x0.dtype
    h = 1.0 / n
    p, pp = _local(w, L, R, G, n)
    A = G * (n * n)
    right = p > 0
    sign = torch.where(right, 1.0, -1.0).to(dtype)
    N = torch.where(right, 1 - w, w) * h  # the distance to the knot ahead
    speed = p.abs()
    v_ahead = sign * torch.where(right, R, L)  # exactly the value of that knot
    k = c + right.long()
    M = speed + v_ahead - sign * A * N * N  # 2 p + pp N, normalised
    ok = active & (speed > 0) & (v_ahead > 0) & (k > 0) & (k < n)
    D = pp * pp - 4 * A * p
    theta, reached = _transit(torch.where(ok, N, 0.0), torch.where(ok, M, 1.0), torch.where(ok, D, 0.0))
    tau = 2 * theta
    cross = ok & reached & (tau <= time_left)
    # along a 1D flow, log dy/dx = log q(y) - log q(x) while q has no zero on the way
    log_d = log_d + torch.where(cross, torch.log(torch.where(cross, v_ahead, 1.0)) - torch.log(torch.where(cross, speed, 1.0)), 0.0)
    time_left = torch.where(cross, time_left - torch.where(cross, tau, 0.0), time_left)
    x0 = torch.where(cross, k.to(dtype) / n, x0)
    w = torch.where(cross, torch.where(right, 0.0, 1.0).to(dtype), w)
    c = torch.where(cross, c + 2 * right.long() - 1, c)
    return x0, w, c, time_left, log_d, cross, right


def _finish(x0, w, c, L, R, G, time_left, log_d, n):
    """The last stretch, inside the cell in which the time runs out: (where each point ends, its
    log-derivative)."""
    p, pp = _local(w, L, R, G, n)
    dy, log_last = _segment(p, pp, G * (n * n), time_left)
    y = x0 + dy
    # rounding can push a point contracted onto a knot past it; clamp() would also stop the
    # gradient of a point on the bound
    lo, hi = c.to(y.dtype) / n, (c + 1).to(y.dtype) / n
    y = torch.where(y < lo, lo, torch.where(y > hi, hi, y))
    return y, log_d + log_last


def _flow_tables(x, L, R, G, t):
    """The flow of one variable, for a time t (a number), of the continuous piecewise-quadratic
    field with tables (L, R, G) [n_points or 1, n] on [0, 1], zero at both ends; x [n_points].
    The steps of `_quadratic_axis_flow` on given tables: with G = 0 it is the CPA field with
    vertex values (L[0], R). For tests. Returns (y, log dy/dx)."""
    n = G.shape[-1]
    if t < 0:  # the flow of q for a time -t is the flow of -q for a time t
        L, R, G, t = -L, -R, -G, -t
    L, R, G = (T.expand(x.shape[0], n) for T in (L, R, G))
    c = (x.detach() * n).floor().clamp(0, n - 1).long()
    w = x * n - c.to(x.dtype)
    x0, time_left, log_d, active = x, torch.full_like(x, t), torch.zeros_like(x), torch.ones_like(x, dtype=torch.bool)

    def at(c):
        return [T.gather(1, c[:, None])[:, 0] for T in (L, R, G)]

    for _ in range(n + 1):
        x0, w, c, time_left, log_d, active, _ = _leave(x0, w, c, *at(c), time_left, log_d, active, n)
        if not bool(active.any()):
            break
    return _finish(x0, w, c, *at(c), time_left, log_d, n)


def _spline_lines(x, others, cells, n):
    """Where the coefficient lines along the axis of the flow start in the flattened
    coefficients, and their weights: index [C, n_batch, n_points or 1] and weight [C, n_batch,
    n_points] (ones [1, 1, 1] in one dimension), C = 3^(d-1). The coefficient i of the line
    through each point is the sum over C of weight * flat[index + i]."""
    stride, strides = n + 2, []
    for m in reversed(cells):
        strides.insert(0, stride)
        stride = stride * (m + 2)
    index = (torch.arange(x.shape[0], device=x.device) * stride)[None, :, None]
    weight = torch.ones(1, 1, 1, dtype=x.dtype, device=x.device)
    for coordinate, m, stride_j in zip(others, cells, strides):
        i0, b = _spline_weights(coordinate, m)
        low = index + i0 * stride_j
        index = torch.cat([low, low + stride_j, low + 2 * stride_j])
        weight = (b[:, None] * weight[None]).flatten(0, 1)
    return index, weight


def _slack(n, dtype):
    """The relative slack of the bounds on the knots crossed, for rounding (`_quadratic_rounds`)."""
    return 1e-6 + 4 * (n + 16) * torch.finfo(dtype).eps


def _quadratic_rounds(fastest, longest, n, dtype):
    """How many cells a point can cross in a sub-step of time `longest` along an axis with n cells
    whose coefficients are at most `fastest` in absolute value: the number of rounds that
    `_quadratic_axis_flow` runs, each of which takes a point across at most one knot.

    Why it is a bound. (1) The B-spline basis functions are nonnegative and sum to one, along the
    axis and across it (`_spline_weights`), so on the line through any point the field is a convex
    combination of coefficients: |q| <= fastest everywhere. (2) The flow of one variable is
    monotone, and a point moves at the speed |q| <= fastest, so in a time tau it travels at most
    fastest * tau. (3) To cross K knots it travels at least to the first of them (a distance >= 0:
    a point on a knot that moves out of its cell crosses it at once) and then K - 1 whole cells of
    width 1/n, so (K - 1) / n <= fastest * tau, K <= 1 + fastest * tau * n, and the integer part
    plus one is enough. (4) It crosses only interior knots (`_leave` never crosses 0 or n), each at
    most once, so K <= n - 1 in any case. (5) Rounding: the times are computed, not exact. Each
    transit time carries a few roundings, and every crossing one more subtraction from the time
    left, so over at most n crossings the time spent is wrong by a few (n + 16) eps of tau at most
    (eps of the precision): the slack below covers four times that, so that a point that would
    exactly reach a knot when the time runs out is not crossed by rounding beyond the bound. Were
    it ever, the point would stop on that knot, a rounding away from where it should be. The
    comparison fails for NaN and inf: then n - 1, the most there can be."""
    cells = fastest * longest * n * (1 + _slack(n, dtype))
    return min(int(cells) + 1, n - 1) if cells < n else n - 1


def _quadratic_lines(x, others, cells, n):
    """First stage of a quadratic sub-step: where the coefficient lines through the points start
    ([C, n_batch, n_points or 1]) and their weights, the cell of each point and where it is in it,
    and the indices of the three coefficients of that cell [3, C, n_batch, n_points]."""
    index, weight = _spline_lines(x, others, cells, n)
    c = (x.detach() * n).floor().clamp(0, n - 1).long()
    first = index + c
    return index, weight, c, x * n - c.to(x.dtype), torch.stack([first, first + 1, first + 2])


def _quadratic_leave(x0, w, c, time_left, log_d, active, e0, e1, e2, n):
    """One round: `_leave` in the cell with coefficients (e0, e1, e2), and the coefficient that a
    point entering the next cell needs (c + 3 rightwards, c - 1 leftwards, from its old cell)."""
    moved = c
    x0, w, c, time_left, log_d, active, right = _leave(x0, w, c, *_knots(c, e0, e1, e2, n), time_left, log_d, active, n)
    ahead = torch.where(right, moved + 3, moved - 1).clamp(0, n + 1)
    return x0, w, c, time_left, log_d, active, right, e0, e1, e2, ahead


def _weigh(raw, weight):
    """The sum over the C lines of raw * weight [C, ...], added in a fixed order, so that a point
    gets the same number to the last bit however many points are computed with it."""
    # unbind(), not raw[line]: the backward pass of each indexing would fill a tensor as large as raw
    raw, weight = raw.unbind(0), weight.unbind(0)
    total = raw[0] * weight[0]
    for line in range(1, len(raw)):
        total = total + raw[line] * weight[line]
    return total


def _quadratic_shift(new, active, right, e0, e1, e2):
    """The coefficients of the cell entered by the points `active`: one along, `new` at the end."""
    s0, s1, s2 = torch.where(right, e1, new), torch.where(right, e2, e0), torch.where(right, new, e1)
    return torch.where(active, s0, e0), torch.where(active, s1, e1), torch.where(active, s2, e2)


def _quadratic_begin(x, time_left, raw, weight, c, w, n):
    """The first round, on every point. raw [3, C, ...]: the coefficients of the point's cell on
    the C lines around it."""
    e0, e1, e2 = (_weigh(coefficients, weight) for coefficients in raw.unbind(0))
    return _quadratic_leave(x, w, c, time_left, torch.zeros_like(x), torch.ones_like(x, dtype=torch.bool), e0, e1, e2, n)


def _quadratic_step(raw, weight, x0, w, c, time_left, log_d, active, right, e0, e1, e2, n):
    """One more round. raw [C, ...]: the coefficient `ahead` of the round before, on the C lines."""
    e0, e1, e2 = _quadratic_shift(_weigh(raw, weight), active, right, e0, e1, e2)
    return _quadratic_leave(x0, w, c, time_left, log_d, active, e0, e1, e2, n)


def _quadratic_end(raw, weight, x0, w, c, time_left, log_d, active, right, e0, e1, e2, n):
    """The last stretch, after the shift of the last round: (where each point ends, its log-derivative)."""
    e0, e1, e2 = _quadratic_shift(_weigh(raw, weight), active, right, e0, e1, e2)
    return _finish(x0, w, c, *_knots(c, e0, e1, e2, n), time_left, log_d, n)


_QUADRATIC_STAGES = (_quadratic_lines, _quadratic_begin, _quadratic_step, _quadratic_end)


def _early_stop(x, compiled):
    """Whether the rounds of a quadratic sub-step follow only the points still crossing cells:
    eager on the CPU, where asking how many are left costs nothing. Elsewhere (compiled, on a GPU,
    inside a compiled caller) the bound is run on every point, with no data-dependent control."""
    return not compiled and x.device.type == "cpu" and not torch.compiler.is_compiling()


def _quadratic_axis_flow(coords, C, axis, t, rounds, compiled=False):
    """`quadratic_axis_flow` on the coordinates as a list, with t [1, 1] or [n_batch, 1] and
    `rounds` from `_quadratic_rounds`: a bound on the knots a point can cross."""
    x = coords[axis]
    n = C.shape[axis + 1] - 2
    others = [coordinate for j, coordinate in enumerate(coords) if j != axis]
    cells = [m - 2 for j, m in enumerate(C.shape[1:]) if j != axis]
    back = (t < 0).reshape(-1, *[1] * (C.dim() - 1))  # the flow of q for a time -t is the flow of -q for a time t
    flat = torch.where(back, -C, C).movedim(axis + 1, -1).reshape(-1)
    early = _early_stop(x, compiled)
    lines, begin, step, end = _stages(compiled, (x.device.type, x.dtype, len(coords), torch.is_grad_enabled()), "quadratic")

    index, weight, c, w, where = lines(x, others, cells, n)
    if early:
        return _follow_crossing(flat, index, weight, _read(flat, where), x, t.abs().expand_as(x), c, w, rounds, n)
    # x0, w, c, time_left, log_d, active, right, e0, e1, e2, ahead: the same rounds on every point
    state = begin(x, t.abs().expand_as(x), _read(flat, where), weight, c, w, n)
    for _ in range(rounds - 1):
        state = step(_read(flat, index + state[-1]), weight, *state[:-1], n)
    return end(_read(flat, index + state[-1]), weight, *state[:-1], n)


def _follow_crossing(flat, index, weight, raw, x, time_left, c, w, rounds, n):
    """The rounds of a sub-step on the points that can still cross a knot only, gathered at each
    round and put back at the end, and the last stretch on all of them. On the CPU, where most
    points cross no knot or one, a fraction of the work of running every round on every point,
    and the same operations on each point (to the last bit, but for the vectorised and scalar
    code of a transcendental function).

    The first round is run only on the points that are no farther from the knot ahead than the
    fastest of the three coefficients of their cell would take them in their time: the field in
    a cell is a convex combination of those three, so the others cannot reach it (with the slack
    of `_quadratic_rounds` for rounding), and a round would leave them where they are. Every later
    round, on the points that crossed a knot in the round before."""
    shape = x.shape
    index = index.expand(-1, *shape).reshape(index.shape[0], -1)
    weight = weight.expand(-1, *shape).reshape(weight.shape[0], -1)
    x, time_left, c, w = (T.reshape(-1) for T in (x, time_left, c, w))
    e = [_weigh(coefficients.reshape(coefficients.shape[0], -1), weight) for coefficients in raw.unbind(0)]
    L, R, G = _knots(c, *e, n)
    p, _ = _local(w, L, R, G, n)
    reach = torch.maximum(torch.maximum(e[0].abs(), e[1].abs()), e[2].abs()) * time_left * (n * (1 + _slack(n, x.dtype)))
    rows = (torch.where(p > 0, 1 - w, w) <= reach).nonzero().squeeze(1)
    # where each point ends its rounds (x0, w, c, time_left, log_d) and the knots of its cell there
    state = [x, w, c, time_left, torch.zeros_like(x), L, R, G]
    tree = []  # (a state, which of its points go on)
    for r in range(rounds + 1):
        if rows.numel() == 0:
            break
        tree.append((state, rows))
        index, weight = index[:, rows], weight[:, rows]
        x0, w, c, time_left, log_d = (T[rows] for T in state[:5])
        if r == 0:
            e = [T[rows] for T in e]
        else:  # into the next cell: one coefficient along, as in `_quadratic_step`
            e = _quadratic_shift(_weigh(_read(flat, index + ahead[rows]), weight), torch.ones_like(rows, dtype=torch.bool), right[rows], *(T[rows] for T in e))
        L, R, G = _knots(c, *e, n)
        if r == rounds:  # the bound reached: the last round's points are in the cell they entered
            state = [x0, w, c, time_left, log_d, L, R, G]
            break
        moved = c
        x0, w, c, time_left, log_d, crossed, right = _leave(x0, w, c, L, R, G, time_left, log_d, torch.ones_like(x0, dtype=torch.bool), n)
        ahead = torch.where(right, moved + 3, moved - 1).clamp(0, n + 1)
        state = [x0, w, c, time_left, log_d, L, R, G]
        rows = crossed.nonzero().squeeze(1)
    for parent, rows in reversed(tree):  # the points that went on take their later state
        state = [T.index_put((rows,), V) for T, V in zip(parent, state)]
    x0, w, c, time_left, log_d, L, R, G = (T.reshape(shape) for T in state)
    return _finish(x0, w, c, L, R, G, time_left, log_d, n)


def _spline_step_basis(n_cells, dtype=torch.float32):
    """[n_cells + 2, n_cells]: along its own axis, the coefficients of a component made of steps.
    Parameter j adds one to the coefficients j, ..., n_cells + 1, which is a smooth step of the
    field, and subtracts the straight line from 0 to 1 (the Greville abscissae of the clamped
    knots), so that the field vanishes at both ends. The quadratic version of `step_basis`."""
    i = torch.arange(n_cells + 2, dtype=torch.float64)[:, None]
    j = torch.arange(1, n_cells + 1, dtype=torch.float64)[None, :]
    line = ((2 * i - 1) / (2 * n_cells)).clamp(0, 1)  # 0, 1/2n, 3/2n, ..., (2n - 1)/2n, 1
    return ((i >= j).double() - line).to(dtype)


class BoxWarp(nn.Module):
    """Bijections of a box in d dimensions onto itself, with exact inverse and Jacobian
    determinant: the flow of a velocity field given on a grid, integrated one coordinate at a
    time, each one in closed form (see the module `diffwarp.box`).

    n_cells: the cells of the grid along each axis, such as (16, 16) or (8, 8, 8). Each is at
        least 2.
    n_steps: symmetric steps of the splitting. Any number gives a bijection with an exact
        inverse; more of them bring it closer to the flow of the whole field (the error falls by
        4 when they double) and cost proportionally more. The calls can override it.
    basis: what the parameters are along the axis of each component. "step" (the default, as in
        `CPAWarp`): steps of the component at the interior vertices of its axis, each pushing
        everything on one side of a vertex one way. "nodal": the values at the vertices.
        Across the other axes the parameters are values at the vertices in both cases.
        With field="quadratic" the same two choices apply to B-spline coefficients.
    field: "affine" (the default): component k is linear along the axis k inside every cell and
        interpolated linearly across the other axes; the map is continuous, its first
        derivatives jump across the grid lines. "quadratic": component k is a tensor-product
        quadratic B-spline on the same grid (clamped knots), zero on the two faces across the
        axis k, so the field is C1, and each sub-step is the closed-form flow of a C1
        piecewise-quadratic field of one variable: the map is C1, and its log-determinant is
        smooth in the parameters. The parameters of component k are then its B-spline
        coefficients, n_k along its own axis (the n_k + 2 of the clamped spline minus the two
        that vanish on the faces) by n_j + 2 along each other axis j: with "nodal" the
        coefficients themselves, with "step" (default) steps of the coefficients along its own
        axis minus the straight line, as in `step_basis`. There are sum_k n_k prod_{j != k}
        (n_j + 2) of them instead of sum_k (n_k - 1) prod_{j != k} (n_j + 1). What is exact is
        the same as with "affine". On the CPU it takes about 1.6 (2D) to 2.4 (3D) times as long
        as "affine", and about twice as long compiled (see the README).
    domain: ((lo, hi), ...) along each axis; the unit box by default. Velocities are in units of
        the side of the box.
    compiled: run the stages of the map through `torch.compile`. The same map to rounding,
        several times faster, after a first call that takes seconds (and again when the kind of
        input changes: device, precision, with or without gradients, number of dimensions).
        Gradients of gradients are then not available.

    theta is [..., n_params], one row per map; points are [..., n_points, d] with the same
    leading dimensions, or [n_points, d], shared by all the maps. The coordinate k of a point
    runs along the axis k: for an image [.., H, W] the first coordinate is the row.
    """

    def __init__(self, n_cells, n_steps=1, basis="step", domain=None, validate=True, compiled=False, field="affine"):
        super().__init__()
        n_cells = (n_cells,) if isinstance(n_cells, int) else tuple(int(n) for n in n_cells)
        if not n_cells or any(n < 2 for n in n_cells):
            raise ValueError("n_cells must be the cells along each axis, at least 2 each, got %s" % (n_cells,))
        if basis not in ("step", "nodal"):
            raise ValueError("basis must be 'step' or 'nodal', got %r" % (basis,))
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError("n_steps must be a number of steps, at least 1, got %r" % (n_steps,))
        quadratic = _field_kind(field)
        domain = tuple((0.0, 1.0) for _ in n_cells) if domain is None else tuple((float(lo), float(hi)) for lo, hi in domain)
        if len(domain) != len(n_cells) or not all(hi > lo for lo, hi in domain):
            raise ValueError("domain must be ((lo, hi), ...) with hi > lo along each of the %d axes, got %s" % (len(n_cells), domain))
        self.n_cells, self.n_dims, self.n_steps, self.basis, self.domain = n_cells, len(n_cells), n_steps, basis, domain
        self.validate, self.compiled, self.field = bool(validate), bool(compiled), field
        # the free numbers of the component k: the interior vertices of its axis, all those of the
        # others; or the B-spline coefficients but the two on the faces, all those of the others
        if quadratic:
            self._shapes = [tuple(n if j == k else n + 2 for j, n in enumerate(n_cells)) for k in range(self.n_dims)]
        else:
            self._shapes = [tuple(n - 1 if j == k else n + 1 for j, n in enumerate(n_cells)) for k in range(self.n_dims)]
        self.n_params = sum(math.prod(shape) for shape in self._shapes)

    def extra_repr(self):
        text = "n_cells=%s, n_params=%d, n_steps=%d, basis=%s, domain=%s" % (self.n_cells, self.n_params, self.n_steps, self.basis, self.domain)
        return text + ", field=quadratic" * (self.field == "quadratic") + ", compiled=True" * self.compiled

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        """Parameters of the identity map: zeros. `n_batch` can be a tuple of leading dimensions."""
        lead = (n_batch,) if isinstance(n_batch, int) else tuple(n_batch)
        return torch.zeros(*lead, self.n_params, dtype=dtype, device=device)

    def grid(self, size, dtype=torch.float32, device=None):
        """The points of a regular grid with `size` points along each axis, ends included:
        [prod(size), d], the first axis the slowest, as the pixels of an image are stored."""
        if len(size) != self.n_dims:
            raise ValueError("size must have %d numbers, got %s" % (self.n_dims, tuple(size)))
        axes = [torch.linspace(lo, hi, n, dtype=dtype, device=device) for (lo, hi), n in zip(self.domain, size)]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, self.n_dims)

    def fields(self, theta):
        """The field of each row of parameters: its d components at the vertices of the grid,
        each [..., n_0 + 1, ..., n_{d-1} + 1]. With field="quadratic", their B-spline
        coefficients, each [..., n_0 + 2, ..., n_{d-1} + 2], the first and last along the axis
        of the component zero."""
        lead = theta.shape[:-1]
        out = []
        for k, (piece, shape) in enumerate(zip(theta.split([math.prod(s) for s in self._shapes], -1), self._shapes)):
            along = self._along(self.n_cells[k], theta.dtype).to(theta.device)
            free = piece.reshape(*lead, *shape).movedim(len(lead) + k, -1)
            out.append((free @ along.T).movedim(-1, len(lead) + k))
        return out

    def _along(self, n, dtype):
        """The basis along the axis of a component with n cells: [n + 1, n - 1] at the vertices,
        or [n + 2, n] of B-spline coefficients."""
        if self.field == "quadratic":
            return _spline_step_basis(n, dtype) if self.basis == "step" else nodal_basis(n + 1, True, dtype)
        return step_basis(n, True, dtype=dtype) if self.basis == "step" else nodal_basis(n, True, dtype)

    def velocity(self, points, theta):
        """The velocity at the points, [..., n_points, d]."""
        unit, fields, lead = self._prepare(points, theta)
        return box_velocity(unit, fields, self.field).reshape(*lead, -1, self.n_dims)

    def forward(self, points, theta, t=1.0, n_steps=None):
        """The images of the points. t is a number, or a tensor with one time per map."""
        return self._call(points, theta, t, n_steps)[0]

    def forward_with_log_determinant(self, points, theta, t=1.0, n_steps=None):
        """(images, log of the determinant of the Jacobian at each point [..., n_points]),
        the second one exact: the sum of the log-derivatives of the flows of one variable."""
        return self._call(points, theta, t, n_steps)

    def inverse(self, points, theta, t=1.0, n_steps=None):
        """The points whose images are `points`: the same sub-steps backwards, each undone exactly."""
        return self._call(points, theta, t.neg() if torch.is_tensor(t) else -t, n_steps)[0]

    def inverse_with_log_determinant(self, points, theta, t=1.0, n_steps=None):
        """(preimages, log of the determinant of the Jacobian of the inverse)."""
        return self._call(points, theta, t.neg() if torch.is_tensor(t) else -t, n_steps)

    def warp_image(self, image, theta, t=1.0, n_steps=None, size=None, mode="bilinear"):
        """Images read at the warped positions: out(p) = image(w(p)).

        image: [n_batch, channels, H, W] or [n_batch, channels, D, H, W], covering the domain
            with its first and last samples on the faces.
        theta: [n_batch, n_params], one map per image.
        size: of the output; by default that of the input.
        """
        spatial = tuple(image.shape[2:])
        if len(spatial) != self.n_dims or self.n_dims not in (2, 3):
            raise ValueError("image must be [n_batch, channels] + %d sizes (2 or 3), got %s" % (self.n_dims, tuple(image.shape)))
        size = spatial if size is None else tuple(size)
        y = self.forward(self.grid(size, image.dtype, image.device), theta, t, n_steps)
        lo = y.new_tensor([lo for lo, _ in self.domain])
        side = y.new_tensor([hi - lo for lo, hi in self.domain])
        where = (2 * (y - lo) / side - 1).flip(-1).reshape(image.shape[0], *size, self.n_dims)  # the last axis first
        return torch.nn.functional.grid_sample(image, where, mode=mode, padding_mode="border", align_corners=True)

    def _call(self, points, theta, t, n_steps):
        unit, fields, lead = self._prepare(points, theta, t, n_steps)
        if torch.is_tensor(t) and t.numel() > 1:
            t = t.expand(*lead, 1).reshape(-1, 1) if t.dim() == len(lead) + 1 else t.expand(lead).reshape(-1, 1)
        y, log_det = box_flow(unit, fields, t, self.n_steps if n_steps is None else n_steps, self.compiled, self.field)
        lo = y.new_tensor([lo for lo, _ in self.domain])
        side = y.new_tensor([hi - lo for lo, hi in self.domain])
        return (lo + y * side).reshape(*lead, -1, self.n_dims), log_det.reshape(*lead, -1)

    def _prepare(self, points, theta, t=1.0, n_steps=None):
        """(points in the unit box [n, n_points, d], fields [n, ...], leading dimensions)."""
        if self.validate:
            self._check(points, theta, t, n_steps)
        lead = theta.shape[:-1]
        n = math.prod(lead)
        lo = points.new_tensor([lo for lo, _ in self.domain])
        side = points.new_tensor([hi - lo for lo, hi in self.domain])
        unit = (points - lo) / side
        unit = unit.expand(n, -1, -1) if unit.dim() == 2 else unit.expand(*lead, -1, -1).reshape(n, -1, self.n_dims)
        fields = [U.reshape(n, *U.shape[len(lead) :]) for U in self.fields(theta)]
        return unit, fields, lead

    def _check(self, points, theta, t, n_steps):
        if not (torch.is_tensor(points) and torch.is_tensor(theta)):
            raise TypeError("points and theta must be tensors")
        if theta.dtype not in (torch.float32, torch.float64) or points.dtype != theta.dtype:
            raise TypeError("points and theta must both be float32 or both float64, got %s and %s" % (points.dtype, theta.dtype))
        if points.device != theta.device:
            raise ValueError("points (%s) and theta (%s) must be on the same device" % (points.device, theta.device))
        if theta.dim() < 2 or theta.shape[-1] != self.n_params:
            raise ValueError("theta must be [n_batch, ..., %d], got %s" % (self.n_params, tuple(theta.shape)))
        lead = tuple(theta.shape[:-1])
        fits = points.dim() == 2 or (points.dim() == theta.dim() + 1 and all(n in (1, m) for n, m in zip(points.shape[:-2], lead)))
        if points.dim() < 2 or points.shape[-1] != self.n_dims or not fits:
            raise ValueError("points must be [n_points, %d] or %s + [n_points, %d], got %s" % (self.n_dims, list(lead), self.n_dims, tuple(points.shape)))
        if not (torch.isfinite(points).all() and torch.isfinite(theta).all()):
            raise ValueError("points and theta must be finite")
        lo = points.new_tensor([lo for lo, _ in self.domain])
        hi = points.new_tensor([hi for _, hi in self.domain])
        if not ((points >= lo) & (points <= hi)).all():
            raise ValueError("points must be in the box %s" % (self.domain,))
        if n_steps is not None and (isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1):
            raise ValueError("n_steps must be a number of steps, at least 1, got %r" % (n_steps,))
        if torch.is_tensor(t):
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
