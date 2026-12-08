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
times as cells the farthest-travelling point enters.

The map is continuous with a continuous inverse, and smooth inside the pieces cut by the grid
lines and their images; across those its first derivatives jump (the determinant does not).
"""
import math

import torch
from torch import nn

from .basis import nodal_basis, step_basis
from .functional import _MAX_EXPONENT, _lam, _phi1

__all__ = ["BoxWarp", "axis_flow", "box_flow", "box_velocity", "split_schedule"]


class _Lines:
    """The field on the grid line through each point, parallel to `axis`.

    coords: the d coordinates of the points, each [n_batch, n_points], in the unit box.
    U: [n_batch, n_0 + 1, ..., n_{d-1} + 1], one component of the field at the vertices.
    The value at the vertex k of the line is interpolated across the other axes: `vertex(k)`
    reads the 2^(d-1) grid lines around the point and never builds the whole line.
    """

    def __init__(self, coords, U, axis):
        shape = U.shape[1:]
        strides = [math.prod(shape[j + 1 :]) for j in range(len(shape))]
        self.flat, self.stride, self.n = U.reshape(-1), strides[axis], shape[axis] - 1
        corners = [(torch.arange(U.shape[0], device=U.device)[:, None] * math.prod(shape), None)]
        for j, m in enumerate(shape):
            if j == axis:
                continue
            s = coords[j].clamp(0, 1) * (m - 1)
            i0 = s.detach().floor().clamp(0, m - 2).long()
            w = s - i0
            corners = [
                (offset + (i0 + bit) * strides[j], part if weight is None else weight * part)
                for offset, weight in corners
                for bit, part in ((0, 1 - w), (1, w))
            ]
        self.corners = corners

    def vertex(self, k):
        """The field at the vertices with indices k of each point's line."""
        out = None
        for offset, weight in self.corners:
            value = self.flat[offset + k * self.stride]
            value = value if weight is None else weight * value
            out = value if out is None else out + value
        return out


def _axis_flow(coords, U, axis, t):
    """`axis_flow` on the coordinates as a list, with t [1, 1] or [n_batch, 1]."""
    x = coords[axis]
    back = (t < 0).reshape(-1, *[1] * (U.dim() - 1))  # the flow of v for a time -t is the flow of -v for a time t
    lines = _Lines(coords, torch.where(back, -U, U), axis)
    n, dtype = lines.n, x.dtype
    h = 1.0 / n
    time_left = t.abs().expand_as(x)
    zeros, ones = torch.zeros_like(x), torch.ones_like(x)

    # ---- inside its own cell: the velocity of each point, and the time to reach the vertex ahead
    c = (x.detach() * n).floor().clamp(0, n - 1).long()
    v_lo, v_hi = lines.vertex(c), lines.vertex(c + 1)
    a = (v_hi - v_lo) / h
    from_lo, from_hi = x - c.to(dtype) / n, x - (c + 1).to(dtype) / n
    # measured from the nearer vertex: a point on a vertex has exactly the velocity of that vertex
    v = torch.where(from_lo <= -from_hi, v_lo + a * from_lo, v_hi + a * from_hi)
    right = v > 0
    step = 2 * right.long() - 1
    k = c + right.long()  # the vertex ahead
    v_ahead = torch.where(right, v_hi, v_lo)
    dx = torch.where(right, -from_hi, -from_lo)
    can = (v != 0) & (v_ahead * v > 0) & torch.where(right, c < n - 1, c > 0)
    vs = torch.where(can, v, ones)
    u = a * dx / vs
    can = can & (u > -1)
    tau = dx / vs * _lam(torch.where(can, u, zeros))
    moving = can & (tau <= time_left)  # the points that leave their cell

    # the stretch each point is on: where it starts, its velocity there, the slope, the cell
    x0 = torch.where(moving, k.to(dtype) / n, x)
    v0 = torch.where(moving, v_ahead, v)
    a0 = a
    cell = torch.where(moving, c + step, c)
    log_d = torch.where(moving, a * tau, zeros)
    time_left = torch.where(moving, time_left - tau, time_left)

    # ---- whole cells: a point that has just entered one crosses it if it has the time. Every
    # round works on all the points, and there are as many rounds as cells the farthest one enters
    for _ in range(n):
        if not bool(moving.any()):
            break
        k_far = (k + step).clamp(0, n)
        v_far = lines.vertex(k_far)
        a_in = (v_far - v0) / h * step  # the slope of the cell entered
        a0 = torch.where(moving, a_in, a0)
        ok = moving & (v0 * v_far > 0) & torch.where(right, k_far < n, k_far > 0)  # the end cells have nothing behind
        vs = torch.where(ok, v0, ones)
        T = (h / vs).abs() * _lam(torch.where(ok, (v_far - v0) / vs, zeros))
        crosses = ok & (T <= time_left)
        log_d = log_d + torch.where(crosses, a_in * T, zeros)
        time_left = torch.where(crosses, time_left - T, time_left)
        x0 = torch.where(crosses, k_far.to(dtype) / n, x0)
        v0 = torch.where(crosses, v_far, v0)
        k = torch.where(crosses, k_far, k)
        cell = torch.where(crosses, cell + step, cell)
        moving = crosses

    # ---- the last stretch, in closed form. exp() overflows when a point stays in an expanding
    # cell longer than the precision can hold: it is then closer to a zero of the field than the
    # precision resolves, and the bound leaves it there
    y = x0 + v0 * time_left * _phi1((a0 * time_left).clamp(max=_MAX_EXPONENT[dtype]))
    # a point does not leave the cell in which its time runs out; rounding can, after a strong
    # contraction towards one of its vertices
    inside = (x >= 0) & (x <= 1)
    lo, hi = cell.to(dtype) / n, (cell + 1).to(dtype) / n
    y = torch.where(inside & (y < lo), lo, y)
    y = torch.where(inside & (y > hi), hi, y)
    return y, log_d + a0 * time_left


def _as_time(t, like, n_batch):
    t = torch.as_tensor(t, dtype=like.dtype, device=like.device)
    return t.reshape(-1, 1) if t.numel() in (1, n_batch) else t


def axis_flow(points, U, axis, t=1.0):
    """Exact flow, for a time t, of the field whose only component is U along `axis`.

    points: [n_batch, n_points, d], in the unit box.
    U: [n_batch, n_0 + 1, ..., n_{d-1} + 1], the component at the vertices of the grid, indexed
        in the order of the coordinates. It must vanish on the two faces across `axis`.
    t: a number, or one time per batch element; negative times give the inverse.
    Returns (the coordinate `axis` of the image [n_batch, n_points], the logarithm of its
    derivative with respect to that coordinate [n_batch, n_points]); the other coordinates do
    not change. Differentiable in points, U and t.
    """
    return _axis_flow(list(points.unbind(-1)), U, axis, _as_time(t, points, points.shape[0]))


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


def box_flow(points, fields, t=1.0, n_steps=1):
    """The points after `n_steps` symmetric steps, one coordinate at a time, along the field.

    points: [n_batch, n_points, d], in the unit box.
    fields: the d components of the velocity at the vertices, each [n_batch, n_0 + 1, ...,
        n_{d-1} + 1]; the component k must vanish on the two faces across the axis k.
    t: a number, or one time per batch element. box_flow(., t=-s) is the exact inverse of
        box_flow(., t=s) for the same n_steps.
    Returns (image [n_batch, n_points, d], log of the determinant of its Jacobian [n_batch,
    n_points]).
    """
    coords = list(points.unbind(-1))
    t = _as_time(t, points, points.shape[0])
    log_det = torch.zeros_like(coords[0])
    for axis, fraction in split_schedule(len(fields), n_steps):
        coords[axis], log_d = _axis_flow(coords, fields[axis], axis, t * fraction)
        log_det = log_det + log_d
    return torch.stack(coords, -1), log_det


def box_velocity(points, fields):
    """The whole field at the points [n_batch, n_points, d]: [n_batch, n_points, d]."""
    coords = list(points.unbind(-1))
    out = []
    for axis, U in enumerate(fields):
        lines = _Lines(coords, U, axis)
        s = coords[axis].clamp(0, 1) * lines.n
        c = s.detach().floor().clamp(0, lines.n - 1).long()
        w = s - c
        out.append((1 - w) * lines.vertex(c) + w * lines.vertex(c + 1))
    return torch.stack(out, -1)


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
    domain: ((lo, hi), ...) along each axis; the unit box by default. Velocities are in units of
        the side of the box.

    theta is [..., n_params], one row per map; points are [..., n_points, d] with the same
    leading dimensions, or [n_points, d], shared by all the maps. The coordinate k of a point
    runs along the axis k: for an image [.., H, W] the first coordinate is the row.
    """

    def __init__(self, n_cells, n_steps=1, basis="step", domain=None, validate=True):
        super().__init__()
        n_cells = (n_cells,) if isinstance(n_cells, int) else tuple(int(n) for n in n_cells)
        if not n_cells or any(n < 2 for n in n_cells):
            raise ValueError("n_cells must be the cells along each axis, at least 2 each, got %s" % (n_cells,))
        if basis not in ("step", "nodal"):
            raise ValueError("basis must be 'step' or 'nodal', got %r" % (basis,))
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError("n_steps must be a number of steps, at least 1, got %r" % (n_steps,))
        domain = tuple((0.0, 1.0) for _ in n_cells) if domain is None else tuple((float(lo), float(hi)) for lo, hi in domain)
        if len(domain) != len(n_cells) or not all(hi > lo for lo, hi in domain):
            raise ValueError("domain must be ((lo, hi), ...) with hi > lo along each of the %d axes, got %s" % (len(n_cells), domain))
        self.n_cells, self.n_dims, self.n_steps, self.basis, self.domain = n_cells, len(n_cells), n_steps, basis, domain
        self.validate = bool(validate)
        # the free numbers of the component k: the interior vertices of its axis, all those of the others
        self._shapes = [tuple(n - 1 if j == k else n + 1 for j, n in enumerate(n_cells)) for k in range(self.n_dims)]
        self.n_params = sum(math.prod(shape) for shape in self._shapes)

    def extra_repr(self):
        return "n_cells=%s, n_params=%d, n_steps=%d, basis=%s, domain=%s" % (self.n_cells, self.n_params, self.n_steps, self.basis, self.domain)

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
        each [..., n_0 + 1, ..., n_{d-1} + 1]."""
        lead = theta.shape[:-1]
        make = step_basis if self.basis == "step" else nodal_basis
        out = []
        for k, (piece, shape) in enumerate(zip(theta.split([math.prod(s) for s in self._shapes], -1), self._shapes)):
            along = make(self.n_cells[k], True, dtype=theta.dtype).to(theta.device)  # [n_k + 1, n_k - 1]
            free = piece.reshape(*lead, *shape).movedim(len(lead) + k, -1)
            out.append((free @ along.T).movedim(-1, len(lead) + k))
        return out

    def velocity(self, points, theta):
        """The velocity at the points, [..., n_points, d]."""
        unit, fields, lead = self._prepare(points, theta)
        return box_velocity(unit, fields).reshape(*lead, -1, self.n_dims)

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
        y, log_det = box_flow(unit, fields, t, self.n_steps if n_steps is None else n_steps)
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
