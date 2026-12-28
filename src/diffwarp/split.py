"""Split flows: the axis-by-axis flow of `diffwarp.box`, with a velocity field that may change in
time and is written as a sum of fields on nested grids.

`SplitFlow` adds two things to `BoxWarp` and changes nothing in how a sub-step is computed (it
only calls `box_flow`):

- **Time.** With `n_blocks=1` (stationary) it is `BoxWarp`: one field, `n_steps` symmetric
  (Strang) steps. With `n_blocks=B > 1` (time-varying) the velocity is piecewise constant in time:
  on the unit time interval, block b holds on [b/B, (b + 1)/B), and each block runs its own
  `n_steps` Strang steps. Every sub-step is still the exact flow of a one-component field, so the
  inverse (the blocks in reverse order, each with its time negated) and the log-determinant (the
  sum over all sub-steps) are exact for the map that is computed, for any number of blocks and
  steps.
- **Scales.** The component k of each block is a sum of fields on a hierarchy of grids
  (`levels`, coarse to fine), each one parametrised as `BoxWarp` parametrises its own grid
  (`step_basis` or `_spline_step_basis` along the axis k, values or coefficients across the other
  axes). A continuous piecewise-linear function on a grid is one on any grid that refines it, and
  a clamped quadratic B-spline on a grid is one on any refining grid (knot insertion), so the sum
  is a field on the finest grid: the parameters of all levels are mapped to the coefficients of
  the finest grid by a fixed linear map (`prolongation`, axis by axis), and the flow runs on the
  finest grid as `BoxWarp` does. The multiscale parameters are redundant (any coarse field is
  also a fine one): they change the coordinates in which a field is described, not the set of
  fields.

`squared_norms` and `kinetic_energy` give the exact L2 norm of each block's field on the box, the
natural regulariser of a time-varying velocity field.
"""
import math

import torch
from torch import nn

from .basis import nodal_basis, step_basis
from .box import _spline_step_basis, _spline_weights, box_flow, box_velocity

__all__ = ["SplitFlow", "gram_matrix", "prolongation"]

_FIELDS = ("affine", "quadratic")


def _check_field(field):
    if field not in _FIELDS:
        raise ValueError("field must be 'affine' or 'quadratic', got %r" % (field,))
    return field == "quadratic"


def _design(x, n, field):
    """[len(x), n + 1] (affine: hat functions at the vertices) or [len(x), n + 2] (quadratic:
    clamped quadratic B-splines) of one axis with n cells, at the points x in [0, 1], float64."""
    rows = torch.arange(x.shape[0])
    if field == "quadratic":
        c, b = _spline_weights(x, n)
        out = torch.zeros(x.shape[0], n + 2, dtype=x.dtype)
        for m in range(3):
            out[rows, c + m] += b[m]
        return out
    c = (x * n).floor().clamp(0, n - 1).long()
    u = x * n - c.to(x.dtype)
    out = torch.zeros(x.shape[0], n + 1, dtype=x.dtype)
    out[rows, c] += 1 - u
    out[rows, c + 1] += u
    return out


def prolongation(coarse, fine, field="affine"):
    """The matrix, float64, that maps the coefficients of a field of one variable on `coarse`
    cells to those of the same field on `fine` cells, when `fine` is a multiple of `coarse`:
    [fine + 1, coarse + 1] of vertex values (affine: linear interpolation), or [fine + 2,
    coarse + 2] of clamped quadratic B-spline coefficients (knot insertion). The field is the
    same function, not an approximation of it. The entries are rationals whose denominator
    divides 4 (fine / coarse)^2, exact in binary when the factor is a power of 2."""
    _check_field(field)
    coarse, fine = int(coarse), int(fine)
    if coarse < 1 or fine % coarse:
        raise ValueError("fine (%d) must be a multiple of coarse (%d)" % (fine, coarse))
    r = fine // coarse
    if field == "affine":
        i = torch.arange(fine + 1, dtype=torch.float64)[:, None]
        j = torch.arange(coarse + 1, dtype=torch.float64)[None, :]
        return (r - (i - j * r).abs()).clamp(min=0) / r  # the coarse hat j at the fine vertex i
    # the fine spline that interpolates the coarse one at the Greville abscissae of the fine knots
    # (Schoenberg-Whitney holds there) is the coarse one, since the fine space contains it
    x = torch.tensor([0.0] + [(2 * i - 1) / (2 * fine) for i in range(1, fine + 1)] + [1.0], dtype=torch.float64)
    P = torch.linalg.solve(_design(x, fine, field), _design(x, coarse, field))
    snapped = torch.round(P * (4 * r * r)) / (4 * r * r)
    P = snapped if (snapped - P).abs().max() < 1e-12 else P
    return P + 0.0  # no negative zeros


def gram_matrix(n, field="affine"):
    """The Gram matrix, float64, of the basis of one axis with n cells on [0, 1]: the integral of
    the product of every two hat functions ([n + 1, n + 1]) or clamped quadratic B-splines
    ([n + 2, n + 2]). Computed by 3-point Gauss-Legendre quadrature on every cell, which is exact
    for these piecewise polynomials of degree at most 4."""
    _check_field(field)
    nodes = torch.tensor([0.5 - 0.5 * math.sqrt(0.6), 0.5, 0.5 + 0.5 * math.sqrt(0.6)], dtype=torch.float64)
    weights = torch.tensor([5.0, 8.0, 5.0], dtype=torch.float64) / 18
    x = ((torch.arange(n, dtype=torch.float64)[:, None] + nodes) / n).reshape(-1)
    B = _design(x, n, field)
    return B.T @ (B * (weights.repeat(n) / n)[:, None])


def _as_grid(level, d):
    grid = (level,) * d if isinstance(level, int) else tuple(int(m) for m in level)
    if len(grid) != d:
        raise ValueError("each level must have %d numbers of cells, got %s" % (d, grid))
    return grid


class SplitFlow(nn.Module):
    """Bijections of a box in d = 1, 2 or 3 dimensions onto itself: the axis-by-axis split flow
    of `BoxWarp`, with a velocity field that is stationary or piecewise constant in time, and a
    sum of fields on nested grids.

    n_cells: the cells of the finest grid along each axis, on which the flow runs, such as 16,
        (16, 16) or (8, 8, 8). Each is at least 2.
    levels: the grids whose fields are added up, coarse to fine. An integer L (default 1) means L
        grids halving from n_cells: levels=3 with n_cells=(8, 8) is (2, 2), (4, 4), (8, 8). Or a
        sequence of grids, each an integer (the same on every axis) or a tuple; every grid must
        divide n_cells axis by axis, have at least 2 cells per axis, and the last must be n_cells.
    n_blocks: 1 (default) for a stationary field; B > 1 for B fields, one per equal fraction of
        the time.
    n_steps: Strang steps per block. Calls can override it.
    field: "affine" or "quadratic", as in `BoxWarp`.
    basis: "step" (default) or "nodal", along the axis of each component on every level, as in
        `BoxWarp`.
    domain: ((lo, hi), ...) along each axis; the unit box by default. Velocities are in units of
        the side of the box.

    theta is [..., n_params], one row per map, with n_params = n_blocks * block_params. A row is
    block-major: the parameters of block 0, then block 1, ...; inside a block, level by level
    (coarse to fine), and inside a level component by component, each laid out as in `BoxWarp`.
    With one level and one block the parameters, fields and maps are exactly those of
    `BoxWarp(n_cells, n_steps, basis, domain, field=field)`.

    The time t of `forward`:
      - stationary (n_blocks=1): the time for which the field flows, as in `BoxWarp`. t=-s is the
        exact inverse of t=s, and -theta is the inverse of theta.
      - time-varying: every block flows for t / n_blocks, in order. t scales every block's
        duration (equivalently, every velocity): the map of t is that of the velocity t v(s) on
        the unit interval, not the map at an intermediate time s of the path. Neither t=-1 nor
        -theta is the inverse, because the inverse also reverses the order of the blocks: use
        `inverse`, which runs the blocks backwards, each with its time negated, exactly.
    """

    def __init__(self, n_cells, levels=1, n_blocks=1, n_steps=1, field="affine", basis="step", domain=None, validate=True):
        super().__init__()
        n_cells = (n_cells,) if isinstance(n_cells, int) else tuple(int(n) for n in n_cells)
        if not n_cells or len(n_cells) > 3 or any(n < 2 for n in n_cells):
            raise ValueError("n_cells must be the cells along each of 1 to 3 axes, at least 2 each, got %s" % (n_cells,))
        d = len(n_cells)
        quadratic = _check_field(field)
        if basis not in ("step", "nodal"):
            raise ValueError("basis must be 'step' or 'nodal', got %r" % (basis,))
        for name, value in (("n_blocks", n_blocks), ("n_steps", n_steps)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("%s must be an integer, at least 1, got %r" % (name, value))
        if isinstance(levels, int) and not isinstance(levels, bool):
            if levels < 1 or any(n % 2 ** (levels - 1) or n // 2 ** (levels - 1) < 2 for n in n_cells):
                raise ValueError("levels=%d needs n_cells divisible by %d with at least 2 cells left, got %s" % (levels, 2 ** max(levels - 1, 0), n_cells))
            levels = [tuple(n // 2 ** (levels - 1 - l) for n in n_cells) for l in range(levels)]
        else:
            levels = [_as_grid(level, d) for level in levels]
        if not levels or levels[-1] != n_cells:
            raise ValueError("the last level must be n_cells %s, got %s" % (n_cells, levels))
        if len(set(levels)) != len(levels) or any(m < 2 or n % m for grid in levels for m, n in zip(grid, n_cells)):
            raise ValueError("levels must be distinct grids that divide n_cells %s, with at least 2 cells per axis, got %s" % (n_cells, levels))
        domain = tuple((0.0, 1.0) for _ in n_cells) if domain is None else tuple((float(lo), float(hi)) for lo, hi in domain)
        if len(domain) != d or not all(hi > lo for lo, hi in domain):
            raise ValueError("domain must be ((lo, hi), ...) with hi > lo along each of the %d axes, got %s" % (d, domain))
        self.n_cells, self.n_dims, self.levels, self.n_blocks, self.n_steps = n_cells, d, tuple(levels), n_blocks, n_steps
        self.field, self.basis, self.domain, self.validate = field, basis, domain, bool(validate)
        # (level, component, shape of its free numbers), in the order of a block of parameters
        self._layout = []
        for l, grid in enumerate(levels):
            for k in range(d):
                shape = tuple((m if quadratic else m - 1) if j == k else m + 1 + quadratic for j, m in enumerate(grid))
                self._layout.append((l, k, shape))
        self._sizes = [math.prod(shape) for _, _, shape in self._layout]
        self.block_params = sum(self._sizes)
        self.n_params = n_blocks * self.block_params
        self._cache = {}
        # the exact L2 norm of a component: a tensor product of Gram matrices of the finest grid
        self._gram = [gram_matrix(n, field) for n in n_cells]

    def extra_repr(self):
        return "n_cells=%s, levels=%s, n_blocks=%d, n_steps=%d, field=%s, basis=%s, n_params=%d, domain=%s" % (
            self.n_cells, self.levels, self.n_blocks, self.n_steps, self.field, self.basis, self.n_params, self.domain)

    @property
    def stationary(self):
        return self.n_blocks == 1

    # ------------------------------------------------------------ parameters and fields

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        """Parameters of the identity map: zeros. `n_batch` can be a tuple of leading dimensions."""
        lead = (n_batch,) if isinstance(n_batch, int) else tuple(n_batch)
        return torch.zeros(*lead, self.n_params, dtype=dtype, device=device)

    def grid(self, size, dtype=torch.float32, device=None):
        """The points of a regular grid with `size` points along each axis, ends included:
        [prod(size), d], the first axis the slowest."""
        if len(size) != self.n_dims:
            raise ValueError("size must have %d numbers, got %s" % (self.n_dims, tuple(size)))
        axes = [torch.linspace(lo, hi, n, dtype=dtype, device=device) for (lo, hi), n in zip(self.domain, size)]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, self.n_dims)

    def _along(self, m, dtype):
        """The basis along the axis of a component with m cells, built as `BoxWarp` builds it."""
        if self.field == "quadratic":
            return _spline_step_basis(m, dtype) if self.basis == "step" else nodal_basis(m + 1, True, dtype)
        return step_basis(m, True, dtype=dtype) if self.basis == "step" else nodal_basis(m, True, dtype)

    def _matrices(self, l, k, dtype, device):
        """(along the axis k: finest coefficients from free numbers, [the prolongation of every
        axis j != k, None where level l has the finest grid along j]) of component k on level l."""
        key = (l, k, dtype, device)
        if key not in self._cache:
            grid = self.levels[l]
            if grid[k] == self.n_cells[k]:
                along = self._along(grid[k], dtype)  # exactly as `BoxWarp`: no product
            else:
                along = (prolongation(grid[k], self.n_cells[k], self.field) @ self._along(grid[k], torch.float64)).to(dtype)
            across = [None if j == k or m == n else prolongation(m, n, self.field).to(dtype).to(device) for j, (m, n) in enumerate(zip(grid, self.n_cells))]
            self._cache[key] = (along.to(device), across)
        return self._cache[key]

    def _pieces(self, theta):
        """The free numbers of every block, level and component: [block][(l, k, [..., shape])]."""
        lead = theta.shape[:-1]
        blocks = theta.reshape(*lead, self.n_blocks, self.block_params).unbind(-2)
        return [[(l, k, piece.reshape(*lead, *shape)) for (l, k, shape), piece in zip(self._layout, block.split(self._sizes, -1))] for block in blocks]

    def fields(self, theta):
        """The field of every block: [n_blocks][d] coefficients on the finest grid, each
        [..., n_0 + 1, ...] (vertex values) or [..., n_0 + 2, ...] (B-spline coefficients), as
        `BoxWarp.fields`: the sum over the levels of their prolongated fields."""
        n_lead = theta.dim() - 1
        out = []
        for block in self._pieces(theta):
            components = [None] * self.n_dims
            for l, k, free in block:
                along, across = self._matrices(l, k, theta.dtype, theta.device)
                U = (free.movedim(n_lead + k, -1) @ along.T).movedim(-1, n_lead + k)
                for j, P in enumerate(across):
                    if P is not None:
                        U = (U.movedim(n_lead + j, -1) @ P.T).movedim(-1, n_lead + j)
                components[k] = U if components[k] is None else components[k] + U
            out.append(components)
        return out

    def level_fields(self, theta, level, block=0):
        """The field of one level of one block on that level's own grid: d coefficient arrays,
        [..., m_0 + 1, ...] or [..., m_0 + 2, ...] for its grid m. For checking the prolongation:
        `prolongate(level_fields(theta, l), l)` summed over l is `fields(theta)[block]`."""
        n_lead = theta.dim() - 1
        grid = self.levels[level]
        out = [None] * self.n_dims
        for l, k, free in self._pieces(theta)[block]:
            if l == level:
                along = self._along(grid[k], torch.float64).to(theta.dtype).to(theta.device)
                out[k] = (free.movedim(n_lead + k, -1) @ along.T).movedim(-1, n_lead + k)
        return out

    def prolongate(self, coefficients, level):
        """The d coefficient arrays of a field on the grid of `level`, written on the finest grid."""
        grid = self.levels[level]
        out = []
        for U in coefficients:
            n_lead = U.dim() - self.n_dims
            for j, (m, n) in enumerate(zip(grid, self.n_cells)):
                if m != n:
                    P = prolongation(m, n, self.field).to(U.dtype).to(U.device)
                    U = (U.movedim(n_lead + j, -1) @ P.T).movedim(-1, n_lead + j)
            out.append(U)
        return out

    def velocity(self, points, theta, block=None):
        """The velocity at the points: [..., n_points, d] for one block, or [..., n_blocks,
        n_points, d] with block=None (also when stationary, with n_blocks = 1)."""
        unit, lead = self._prepare(points, theta)
        fields = self.fields(theta.reshape(-1, self.n_params))
        blocks = range(self.n_blocks) if block is None else [block]
        v = torch.stack([box_velocity(unit, fields[b], self.field) for b in blocks], 1)
        v = v.reshape(*lead, len(blocks), -1, self.n_dims)
        return v if block is None else v.select(-3, 0)

    def squared_norms(self, theta):
        """The squared L2 norm of the field of every block on the box, [..., n_blocks]: the
        integral over the unit box of |v|^2, with velocities in units of the side of the box (so
        it is the mean of |v|^2 over the domain, whatever its size). Exact: the coefficients of
        every component on the finest grid contracted with the tensor product of the Gram
        matrices of the axes (`gram_matrix`)."""
        n_lead = theta.dim() - 1
        out = []
        for components in self.fields(theta):
            total = 0.0
            for U in components:
                W = U
                for j, G in enumerate(self._gram):
                    W = (W.movedim(n_lead + j, -1) @ G.to(U.dtype).to(U.device)).movedim(-1, n_lead + j)
                total = total + (W * U).flatten(n_lead).sum(-1)
            out.append(total)
        return torch.stack(out, -1)

    def kinetic_energy(self, theta):
        """The kinetic energy of the path on the unit time interval, sum over the blocks of
        ||v_b||^2 dt with dt = 1 / n_blocks, [...]; ||v||^2 when stationary. The map of
        `forward(t=s)` is the path of s v on the unit interval, whose energy is s^2 times this."""
        return self.squared_norms(theta).mean(-1)

    # ------------------------------------------------------------ the maps

    def forward(self, points, theta, t=1.0, n_steps=None):
        """The images of the points. t: a number, or one time per map (see the class)."""
        return self._call(points, theta, t, n_steps, False)[0]

    def forward_with_log_determinant(self, points, theta, t=1.0, n_steps=None):
        """(images, log of the determinant of the Jacobian at each point [..., n_points]), the
        second one exact for the computed map: the sum of the log-derivatives of all sub-steps."""
        return self._call(points, theta, t, n_steps, False)

    def inverse(self, points, theta, t=1.0, n_steps=None):
        """The exact inverse of `forward(., theta, t, n_steps)`: the blocks in reverse order, each
        with its time negated."""
        return self._call(points, theta, t, n_steps, True)[0]

    def inverse_with_log_determinant(self, points, theta, t=1.0, n_steps=None):
        """(preimages, log of the determinant of the Jacobian of the inverse)."""
        return self._call(points, theta, t, n_steps, True)

    def _call(self, points, theta, t, n_steps, inverse):
        unit, lead = self._prepare(points, theta, t, n_steps)
        n_steps = self.n_steps if n_steps is None else n_steps
        if torch.is_tensor(t) and t.numel() > 1:
            t = t.expand(*lead, 1).reshape(-1, 1) if t.dim() == len(lead) + 1 else t.expand(lead).reshape(-1, 1)
        if self.n_blocks > 1:
            t = t / self.n_blocks
        if inverse:
            t = t.neg() if torch.is_tensor(t) else -t
        fields = self.fields(theta.reshape(-1, self.n_params))
        y, log_det = unit, None
        for b in (reversed(range(self.n_blocks)) if inverse else range(self.n_blocks)):
            y, log_d = box_flow(y, fields[b], t, n_steps, field=self.field)
            log_det = log_d if log_det is None else log_det + log_d
        lo = y.new_tensor([lo for lo, _ in self.domain])
        side = y.new_tensor([hi - lo for lo, hi in self.domain])
        return (lo + y * side).reshape(*lead, -1, self.n_dims), log_det.reshape(*lead, -1)

    def _prepare(self, points, theta, t=1.0, n_steps=None):
        """(points in the unit box [n, n_points, d], leading dimensions)."""
        if self.validate:
            self._check(points, theta, t, n_steps)
        lead = theta.shape[:-1]
        n = math.prod(lead)
        lo = points.new_tensor([lo for lo, _ in self.domain])
        side = points.new_tensor([hi - lo for lo, hi in self.domain])
        unit = (points - lo) / side
        unit = unit.expand(n, -1, -1) if unit.dim() == 2 else unit.expand(*lead, -1, -1).reshape(n, -1, self.n_dims)
        return unit, lead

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
