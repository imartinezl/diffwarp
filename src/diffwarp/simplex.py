"""Maps of a rectangle or of a box: a field that is affine on each triangle or tetrahedron of a
mesh, integrated with fixed steps, as libcpab and FG-CPAB do.

In two dimensions the unit square is cut into n_0 x n_1 rectangles and each of them into four
triangles around its centre: the mesh of `TriangleWarp`. In three, the unit cube is cut into
n_0 x n_1 x n_2 boxes and each of them into five tetrahedra: one in the middle, on four corners
no two of which share an edge, and one on each of the other four corners. The corners that are
cut off alternate from a box to the next, so that the diagonals of the faces agree. These are
the meshes of libcpab and FG-CPAB. The velocity is given at the vertices and interpolated
linearly inside each piece, so it is continuous and affine on each piece; its component across
the boundary vanishes there.

The time is cut into `n_steps` equal steps. In each one a point moves with the map of the piece
it is in when the step starts, as if it did not leave it during the step: the exact flow of the
affine field of that piece for the length of the step (`step="exp"`, what libcpab and FG-CPAB
do), or its expansion to second order in the length of the step, which is a midpoint step
(`step="midpoint"`). The first is exact for a point that stays in its piece, and both are off by
the square of the step where a point changes piece: the error of the map falls by four when the
steps double. `TriangleWarp` follows the same field in the plane with no steps.

The map of a step is the same for all the points of a piece: x -> x + D (x - o) + p, with o a
corner of the box of the piece. `_steps` computes D and p for every piece with tensor
operations; they are small, so their gradients are those of autograd. What is left is to take
the steps: with `gradient="autograd"`, a loop of tensor operations over all the points, which
keeps every step for the backward pass; with `gradient="kernel"`, one compiled function per
point (`_kernels`: C++ on the CPU, CUDA on an NVIDIA GPU), which keeps nothing: in the backward
pass each point goes through its steps again, then back through them, and adds to the sums of
each piece it was in. The gradients are, in both, those of the steps that are taken: the
derivative of the map that is computed and not an approximation to that of the flow.

That map is not continuous, in the points or in the parameters. The maps of two pieces that
share a side agree on it to first order in the step and no further, so the end of a trajectory
jumps, by something of the order of the square of the step, when one of its steps starts on
the other side. The gradients are those on each side of a jump and have no term for it.

The logarithm of the determinant of the Jacobian (`log_determinant=True`,
`SimplexWarp.forward_with_log_determinant`) is that of the flow approached along the steps: the
integral along the trajectory of the divergence of the field, which is constant on each piece,
the trace of its A. It comes in two versions. Without the crossing term it is the length of a
step times the sum, over the steps, of the divergence of the piece where each one starts. With
`step="exp"` that is exactly the log-determinant of the map that is computed (each step is the
exponential of the step times the A of a piece), and its value converges to that of the flow as the step; its gradient with respect to the
velocities does not. The time a point spends in each piece is then a whole number of steps, so
the sum has no term for how that time changes with the field, and its gradient stayed 45 to 90 %
off whatever the number of steps in the trials. With the crossing term (the default) each step
is taken as the straight segment between its ends, run at uniform speed, and the divergence is
integrated along it piece by piece, with the fractions at which the segment crosses the faces
given by barycentric coordinates, which are differentiable. Its value is off from that of the
flow by the square of the step, and its gradient by the step. It is not the log-determinant of
the map that is computed: the two differ by something of the order of the step (0.4 at 13
steps and 0.02 at 200 in a trial in the plane), and it is the closer of the two to the flow.
`BoxWarp` and `TriangleWarp` have an exact one. A step that leaves the domain gives a value
that means nothing.

A step can leave a point outside the square or the cube; it then moves with the map of the
piece next to it, and so does any point given outside. With short steps it is out by something
of the order of the square of the step, and it comes back. With steps that are long for the
field it may not: outside, the field of a piece keeps growing with the distance, and it can
carry the point away, to outputs that are far from the domain or not finite. What counts is the
length of a step times the largest sum of a row of the Jacobian of the field in a piece (the
change of the velocity per unit of length): under 0.2 no point ended outside in the trials,
near 1 a few in ten thousand did, by 1e-3 at most, and from 2 on some ended farther than the
side of the domain. More steps, or a weaker field, bring it down; `TriangleWarp` and `BoxWarp`
follow the field exactly and have no such limit.
"""
import math
import types

import torch
from torch import nn

from .box import _as_time
from .functional import _no_graph
from .triangle import triangle_mesh

__all__ = ["SimplexWarp", "simplex_flow", "simplex_mesh", "simplex_velocity"]

MAX_KERNEL_STEPS = 256  # of the compiled kernels: STEP_LIMIT in _kernels/steps.h
_MAX_HALVINGS = 64  # of `_exp_minus_one`: beyond a row sum of 2^63 the result is not a number anyway
_MESHES = {}
_NEIGHBOURS = {}  # (n_cells, device) -> (neighbours, back), computed lazily on first access


class _SimplexMesh:
    """Mesh data returned by `simplex_mesh`, computing face adjacency lazily when first needed."""

    def __init__(self, n_cells, vertices, cells, slopes, consts, at_corner, sides):
        self.n_cells = n_cells
        self.vertices = vertices
        self.cells = cells
        self.slopes = slopes
        self.consts = consts
        self.at_corner = at_corner
        self.sides = sides

    @property
    def neighbours(self):
        return _simplex_neighbours(self.n_cells, self.cells)[0]

    @property
    def back(self):
        return _simplex_neighbours(self.n_cells, self.cells)[1]


def _tetrahedra(n_cells):
    """(vertices [n_vertices, 3], tetrahedra [5 n_0 n_1 n_2, 4]) of the unit cube, in float64."""
    n0, n1, n2 = n_cells
    axes = [torch.arange(n + 1, dtype=torch.float64) / n for n in n_cells]
    vertices = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    i, j, k = (index.reshape(-1) for index in torch.meshgrid(torch.arange(n0), torch.arange(n1), torch.arange(n2), indexing="ij"))
    parity = (i + j + k) % 2

    def corner(a, b, c):
        return ((i + a) * (n1 + 1) + (j + b)) * (n2 + 1) + (k + c)

    pieces = [None] * 5
    middle, cut = [], []
    for q in range(4):
        a, b = q & 1, q >> 1
        middle.append(corner(a, b, a ^ b ^ parity))
        c = a ^ b ^ 1 ^ parity  # the corner that is cut off, with the three next to it
        cut.append(torch.stack([corner(1 - a, b, c), corner(a, 1 - b, c), corner(a, b, 1 - c), corner(a, b, c)], -1))
    pieces[0] = torch.stack(middle, -1)
    pieces[1:] = cut
    return vertices, torch.stack(pieces, 1).reshape(-1, 4)


def _build_neighbours(cells):
    """(neighbours [n_pieces, d + 1], back [n_pieces, d + 1]) of the mesh: across face f
    (opposite vertex f) lies `neighbours[c, f]` (-1 on the boundary), whose face `back[c, f]`
    is the same face. Vectorized via stable lexicographic sort (zero Python loops, no int64 overflow)."""
    n_pieces, dp1 = cells.shape
    c_cpu = cells.detach().cpu()
    # Extract the d vertices of each face f (opposite vertex f) and sort each face's vertices
    faces = torch.stack([torch.cat([c_cpu[:, :f], c_cpu[:, f + 1 :]], dim=1) for f in range(dp1)], dim=1)  # [n_pieces, dp1, d]
    faces = faces.sort(dim=-1).values.reshape(-1, dp1 - 1)  # [n_pieces * dp1, d]
    order = torch.arange(faces.shape[0], dtype=torch.long)
    for col in range(dp1 - 2, -1, -1):
        sub = faces[order, col].argsort(stable=True)
        order = order[sub]
    sorted_faces = faces[order]
    same = (sorted_faces[1:] == sorted_faces[:-1]).all(dim=-1)
    idx_a = order[:-1][same]
    idx_b = order[1:][same]
    nbrs = torch.full((n_pieces * dp1,), -1, dtype=torch.long)
    back = torch.full((n_pieces * dp1,), -1, dtype=torch.long)
    nbrs[idx_a] = idx_b // dp1
    nbrs[idx_b] = idx_a // dp1
    back[idx_a] = idx_b % dp1
    back[idx_b] = idx_a % dp1
    return nbrs.reshape(n_pieces, dp1), back.reshape(n_pieces, dp1)


def _simplex_neighbours(n_cells, cells):
    """Cached (neighbours, back) keyed by (n_cells, device), independent of dtype."""
    dev = cells.device
    key = (n_cells, dev)
    if key not in _NEIGHBOURS:
        cpu_key = (n_cells, torch.device("cpu"))
        if cpu_key not in _NEIGHBOURS:
            if len(n_cells) == 2:
                flat = triangle_mesh(n_cells, torch.float64)
                nbrs = flat.neighbours
                back = torch.tensor([1, 0, 2], dtype=torch.long).expand_as(nbrs).clone()
                back = torch.where(nbrs >= 0, back, -1)
                _NEIGHBOURS[cpu_key] = (nbrs, back)
            else:
                _NEIGHBOURS[cpu_key] = _build_neighbours(cells)
        if dev.type != "cpu":
            n_cpu, b_cpu = _NEIGHBOURS[cpu_key]
            _NEIGHBOURS[key] = (n_cpu.to(dev), b_cpu.to(dev))
    return _NEIGHBOURS[key]


def simplex_mesh(n_cells, dtype=torch.float64, device=None):
    """The mesh of the unit square, `n_cells` = (n_0, n_1), or of the unit cube, (n_0, n_1, n_2).

    vertices [n_vertices, d]: the corners of the boxes, the first index the slowest, and in two
        dimensions the centres of the rectangles after them.
    cells [n_pieces, d + 1]: the vertices of each triangle or tetrahedron. Those of the box
        (i, j) or (i, j, k) come together, the boxes in the order of the corners: four triangles
        (those on the sides second coordinate low, first high, second high, first low), or five
        tetrahedra (the one in the middle, then those on the corners that are cut off).
    slopes [n_pieces, d + 1, d]: the gradient of the barycentric coordinate of each vertex.
    consts [n_pieces, d + 1]: the constant term of each barycentric coordinate (slopes . x + consts).
    at_corner [n_pieces, d + 1]: the barycentric coordinates, in the piece, of the lowest corner
        of its box, which is outside most pieces: the field of a piece there is what its affine
        expression gives.
    neighbours [n_pieces, d + 1]: the piece across face f (opposite vertex f), or -1 on the border.
    back [n_pieces, d + 1]: the face index of `neighbours[c, f]` that points back to piece c.
    """
    n_cells = tuple(int(n) for n in n_cells)
    if len(n_cells) not in (2, 3) or any(n < 1 for n in n_cells):
        raise ValueError("n_cells must be the cells along each of two or three axes, at least 1 each, got %s" % (n_cells,))
    key = (n_cells, dtype, torch.device("cpu" if device is None else device))
    if key not in _MESHES:
        d = len(n_cells)
        if d == 2:
            flat = triangle_mesh(n_cells, torch.float64)
            vertices, cells = flat.vertices, flat.triangles
            boxes = torch.stack(torch.meshgrid(torch.arange(n_cells[0]), torch.arange(n_cells[1]), indexing="ij"), -1).reshape(-1, 2)
        else:
            vertices, cells = _tetrahedra(n_cells)
            boxes = torch.stack(torch.meshgrid(*(torch.arange(n) for n in n_cells), indexing="ij"), -1).reshape(-1, 3)
        per_box = cells.shape[0] // boxes.shape[0]
        corner = (boxes.double() / torch.tensor(n_cells, dtype=torch.float64)).repeat_interleave(per_box, 0)
        system = torch.cat([vertices[cells], torch.ones(len(cells), d + 1, 1, dtype=torch.float64)], -1)
        inverse = torch.linalg.inv(system).transpose(1, 2)  # row k: the barycentric coordinate k is (slope, constant) . (x, 1)
        slopes = inverse[:, :, :d]
        consts = inverse[:, :, d]
        at_corner = (slopes @ corner[:, :, None])[:, :, 0] + consts
        _MESHES[key] = _SimplexMesh(
            n_cells=n_cells,
            vertices=vertices.to(dtype=dtype, device=device),
            cells=cells.to(device),
            slopes=slopes.to(dtype=dtype, device=device),
            consts=consts.to(dtype=dtype, device=device),
            at_corner=at_corner.to(dtype=dtype, device=device),
            sides=torch.tensor([1.0 / n for n in n_cells], dtype=dtype, device=device),
        )
    return _MESHES[key]


def _locate(x, n_cells):
    """(piece [n], coordinates [n, d] of each point [n, d] within the box of its piece: in units
    of the sides of the box, from its lowest corner).

    A point outside the square or the cube is given the piece of the nearest point of the
    border, and coordinates within that box that are not between 0 and 1.

    `_kernels/steps.h` does the same operations in the same order, so that the two choose the
    same piece for a point that is on a side.
    """
    d = len(n_cells)
    n = x.new_tensor(n_cells)
    s = x * n
    inside = torch.minimum(s.detach().clamp(min=0), n)
    low = torch.minimum(inside.floor(), n - 1)
    u = s - low
    w = (inside - low).unbind(-1)
    index = low.long().unbind(-1)
    if d == 2:
        below, anti = w[1] <= w[0], w[1] <= 1 - w[0]
        local = torch.where(below, torch.where(anti, 0, 1), torch.where(anti, 3, 2))
        return 4 * (index[0] * n_cells[1] + index[1]) + local, u
    parity = (index[0] + index[1] + index[2]) % 2
    local = torch.zeros_like(parity)
    for q in (3, 2, 1, 0):  # the lowest of those that hold the point
        a, b = q & 1, q >> 1
        c = (a ^ b ^ 1) ^ parity
        far = (w[0] - a).abs() + (w[1] - b).abs() + (w[2] - c).abs()
        local = torch.where(far <= 1, q + 1, local)
    return 5 * ((index[0] * n_cells[1] + index[1]) * n_cells[2] + index[2]) + local, u


def _field(velocities, mesh):
    """(A [n_batch, n_pieces, d, d], v [n_batch, n_pieces, d]): the velocity in each piece is
    v + A (x - o), with o the lowest corner of the box of the piece."""
    at = velocities[:, mesh.cells]  # [n_batch, n_pieces, d + 1, d]
    return torch.einsum("bcki,ckj->bcij", at, mesh.slopes), torch.einsum("bcki,ck->bci", at, mesh.at_corner)


def _exp_minus_one(generator):
    """exp(G) - 1 of each matrix G [..., m, m]: the series of G / 2^s, with s the least for which
    the largest sum of a row of |G| / 2^s is 0.5 at most, and then s times E -> 2 E + E E, which
    takes exp(X) - 1 to exp(2 X) - 1. Each matrix has its own s, so its result does not depend
    on the others.

    This is in the place of `torch.linalg.matrix_exp` for two reasons. Its backward pass is the
    exponential of matrices twice as large that hold the incoming gradient, so its cost grows
    with the size of that gradient, and on the CPU without bound: with 16 maps of 20 x 20
    rectangles and 125,000 points it did not end in half an hour. Here it is the backward pass
    of these products. And the 1 does not have to be taken away from exp(G), which loses the
    digits of a short step."""
    terms = 8 if generator.dtype == torch.float32 else 14  # 0.5^(terms + 1) / (terms + 1)! is under the rounding
    size = generator.detach().abs().sum(-1).amax(-1)
    halvings = torch.nan_to_num(torch.log2(2 * size).ceil(), nan=0.0, posinf=_MAX_HALVINGS).clamp(0, _MAX_HALVINGS)
    scaled = generator * (0.5**halvings)[..., None, None]
    term = total = scaled
    for k in range(2, terms + 1):
        term = term @ scaled / k
        total = total + term
    for k in range(int(halvings.max()) if halvings.numel() else 0):
        total = torch.where((halvings > k)[..., None, None], 2 * total + total @ total, total)
    return total


_EXP_CHUNK = 65536  # matrices per chunk in _BlockExpMinusOne so intermediates stay L2-resident


def _block_exp_fwd_chunk(hA, hv, halvings, terms):
    """Forward block-triangular exp([[hA, hv], [0, 0]]) - I on a flat chunk [m, d, d], [m, d, 1].
    Packs [sA | sv] into [m, d, d+1] so each Taylor term and squaring runs in ONE matmul."""
    d = hA.shape[-1]
    scale = (0.5**halvings)[:, None, None]
    S = torch.cat([hA, hv], -1) * scale  # [m, d, d+1]
    T = E = S
    for k in range(2, terms + 1):
        T = (T[..., :d] @ S) * (1.0 / k)
        E = E + T
    max_s = int(halvings.max()) if halvings.numel() else 0
    for q in range(max_s):
        mask = (halvings > q)[:, None, None]
        E = torch.where(mask, 2 * E + E[..., :d] @ E, E)
    return E[..., :d], E[..., d:]


def _block_exp_bwd_chunk(hA, hv, halvings, gEA, gEv, terms):
    """Exact reverse-mode adjoint of `_block_exp_fwd_chunk` on one flat chunk [m, d, d], [m, d, 1],
    using fused [m, d, d+1] matmuls (2 matmuls per Taylor term instead of 4)."""
    d = hA.shape[-1]
    scale = (0.5**halvings)[:, None, None]
    S = torch.cat([hA, hv], -1) * scale  # [m, d, d+1]
    tA_list = [S[..., :d]]
    T = E = S
    for k in range(2, terms + 1):
        T = (T[..., :d] @ S) * (1.0 / k)
        tA_list.append(T[..., :d])
        E = E + T
    max_s = int(halvings.max()) if halvings.numel() else 0
    sq_E = []
    for q in range(max_s):
        sq_E.append(E)
        mask = (halvings > q)[:, None, None]
        E = torch.where(mask, 2 * E + E[..., :d] @ E, E)
    gE = torch.cat([gEA, gEv], -1)  # [m, d, d+1]
    # Reverse squarings: E' = 2 E + E_A @ E
    for q in range(max_s - 1, -1, -1):
        Eq = sq_E[q]
        mask = (halvings > q)[:, None, None]
        gE_new = 2 * gE + Eq[..., :d].transpose(-1, -2) @ gE
        gE_new[..., :d] = gE_new[..., :d] + gE @ Eq.transpose(-1, -2)
        gE = torch.where(mask, gE_new, gE)
    gEA = gE[..., :d]
    gEv = gE[..., d:]
    # Reverse Taylor series: T_k = (T_{k-1,A} @ S) / k
    gTA = gEA
    gS = torch.zeros_like(S)
    gS[..., d:] = gEv
    S_t = S.transpose(-1, -2)  # [m, d+1, d]
    for k in range(terms, 1, -1):
        Gk = torch.cat([gTA, gEv], -1) * (1.0 / k)  # [m, d, d+1]
        prev_tA = tA_list[k - 2]
        gS = gS + prev_tA.transpose(-1, -2) @ Gk
        gTA = gEA + Gk @ S_t
    gS[..., :d] = gS[..., :d] + gTA
    gS = gS * scale
    return gS[..., :d], gS[..., d:]


class _BlockExpMinusOne(torch.autograd.Function):
    """Low-memory block-triangular exp([[hA, hv], [0, 0]]) - I, chunked so intermediates never
    scale with n_batch * n_pieces (crucial on fine 3D meshes where 8 Taylor matmuls otherwise
    retain >400 MiB of autograd activations)."""

    @staticmethod
    def forward(hA, hv):
        terms = 8 if hA.dtype == torch.float32 else 14
        shape = hA.shape[:-2]
        d = hA.shape[-1]
        hA_f = hA.reshape(-1, d, d)
        hv_f = hv.reshape(-1, d, 1)
        m = hA_f.shape[0]
        size = (hA_f.abs().sum(-1) + hv_f.abs().squeeze(-1)).amax(-1)
        halvings = torch.nan_to_num(torch.log2(2 * size).ceil(), nan=0.0, posinf=_MAX_HALVINGS).clamp(0, _MAX_HALVINGS)
        if m <= _EXP_CHUNK:
            eA, ev = _block_exp_fwd_chunk(hA_f, hv_f, halvings, terms)
        else:
            eA = torch.empty_like(hA_f)
            ev = torch.empty_like(hv_f)
            for s in range(0, m, _EXP_CHUNK):
                e = min(s + _EXP_CHUNK, m)
                eA[s:e], ev[s:e] = _block_exp_fwd_chunk(hA_f[s:e], hv_f[s:e], halvings[s:e], terms)
        return eA.reshape(*shape, d, d), ev.reshape(*shape, d, 1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        hA, hv = inputs
        ctx.save_for_backward(hA, hv)
        ctx.set_materialize_grads(True)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gEA, gEv):
        hA, hv = ctx.saved_tensors
        terms = 8 if hA.dtype == torch.float32 else 14
        shape = hA.shape[:-2]
        d = hA.shape[-1]
        hA_f = hA.reshape(-1, d, d)
        hv_f = hv.reshape(-1, d, 1)
        gEA_f = gEA.reshape(-1, d, d)
        gEv_f = gEv.reshape(-1, d, 1)
        m = hA_f.shape[0]
        size = (hA_f.abs().sum(-1) + hv_f.abs().squeeze(-1)).amax(-1)
        halvings = torch.nan_to_num(torch.log2(2 * size).ceil(), nan=0.0, posinf=_MAX_HALVINGS).clamp(0, _MAX_HALVINGS)
        if m <= _EXP_CHUNK:
            ghA, ghv = _block_exp_bwd_chunk(hA_f, hv_f, halvings, gEA_f, gEv_f, terms)
        else:
            ghA = torch.empty_like(hA_f)
            ghv = torch.empty_like(hv_f)
            for s in range(0, m, _EXP_CHUNK):
                e = min(s + _EXP_CHUNK, m)
                ghA[s:e], ghv[s:e] = _block_exp_bwd_chunk(hA_f[s:e], hv_f[s:e], halvings[s:e], gEA_f[s:e], gEv_f[s:e], terms)
        return ghA.reshape(*shape, d, d), ghv.reshape(*shape, d, 1)


def _halvings(hA_f, hv_f):
    size = (hA_f.abs().sum(-1) + hv_f.abs().squeeze(-1)).amax(-1)
    return torch.nan_to_num(torch.log2(2 * size).ceil(), nan=0.0, posinf=_MAX_HALVINGS).clamp(0, _MAX_HALVINGS)


class _BlockExpKernel(torch.autograd.Function):
    """`_BlockExpMinusOne` in one compiled kernel per pass (`_kernels/blockexp.h`), one thread per
    piece, with the operations of `_block_exp_fwd_chunk` and `_block_exp_bwd_chunk` in their
    order: the same function and its exact gradient, in two launches in place of hundreds."""

    @staticmethod
    def forward(hA, hv):
        from . import _kernels

        shape, d = hA.shape[:-2], hA.shape[-1]
        hA_f, hv_f = hA.reshape(-1, d, d).contiguous(), hv.reshape(-1, d, 1).contiguous()
        eA, ev = _kernels.module(hA.device, "autograd").block_exp(hA_f, hv_f, _halvings(hA_f, hv_f).contiguous())
        return eA.reshape(*shape, d, d), ev.reshape(*shape, d, 1)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(*inputs)
        ctx.set_materialize_grads(True)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gEA, gEv):
        from . import _kernels

        hA, hv = ctx.saved_tensors
        shape, d = hA.shape[:-2], hA.shape[-1]
        hA_f, hv_f = hA.reshape(-1, d, d).contiguous(), hv.reshape(-1, d, 1).contiguous()
        ghA, ghv = _kernels.module(hA.device, "autograd").block_exp_back(
            hA_f, hv_f, _halvings(hA_f, hv_f).contiguous(), gEA.reshape(-1, d, d).contiguous(), gEv.reshape(-1, d, 1).contiguous()
        )
        return ghA.reshape(*shape, d, d), ghv.reshape(*shape, d, 1)


def _incidence(mesh):
    """(order, offsets): the slots c (d + 1) + k of `mesh.cells` that hold each vertex, grouped
    by vertex in ascending order (CSR), for the reverse of the gather in `_TableKernel`."""
    kept = mesh.__dict__.get("_incidence")
    if kept is None:
        flat = mesh.cells.reshape(-1)
        order = torch.sort(flat, stable=True).indices.contiguous()
        counts = torch.bincount(flat, minlength=mesh.vertices.shape[0])
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).contiguous()
        kept = mesh.__dict__["_incidence"] = (order, offsets)
    return kept


def _table_mesh(mesh):
    """(cells, slopes, at_corner, sides) of the mesh, contiguous, as the table kernel takes them
    (kept as copies: the mesh's own tensors, views in float64, are left as they are)."""
    kept = mesh.__dict__.get("_table_mesh")
    if kept is None:
        kept = mesh.__dict__["_table_mesh"] = tuple(a.contiguous() for a in (mesh.cells, mesh.slopes, mesh.at_corner, mesh.sides))
    return kept


class _TableKernel(torch.autograd.Function):
    """The whole table of exact steps (`_steps` with step="exp") in one compiled kernel per pass
    (`_kernels/table.h`): the gather of the vertex velocities, `_field`, the products by h, the
    halvings, the block exponential and the scaling by the sides, one thread per piece; the
    reverse is the derivative of that forward, and the reverse of the gather a fixed sum per
    vertex over the pieces that hold it. Used on CUDA only: on the CPU the tensor code stays the
    reference, bit for bit."""

    @staticmethod
    def forward(velocities, h, mesh):
        from . import _kernels

        return _kernels.module(velocities.device, "autograd").table_steps(
            velocities.contiguous(), h.reshape(-1).contiguous(), *_table_mesh(mesh)
        )

    @staticmethod
    def setup_context(ctx, inputs, output):
        velocities, h, mesh = inputs
        ctx.save_for_backward(velocities, h)
        ctx.mesh = mesh
        ctx.set_materialize_grads(False)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, g_table):
        from . import _kernels

        velocities, h = ctx.saved_tensors
        need_v, need_h = ctx.needs_input_grad[:2]
        if g_table is None or not (need_v or need_h):
            return None, None, None
        mesh = ctx.mesh
        g_vel, gh = _kernels.module(velocities.device, "autograd").table_steps_back(
            velocities.contiguous(), h.reshape(-1).contiguous(), *_table_mesh(mesh),
            g_table.contiguous(), *_incidence(mesh), need_h,
        )
        if need_h:
            gh = gh.sum(1)
            gh = (gh.sum() if h.numel() == 1 else gh).reshape(h.shape)
        return g_vel if need_v else None, gh if need_h else None, None


def _functorch(*tensors):
    return any(torch._C._functorch.is_functorch_wrapped_tensor(a) for a in tensors)


def _steps(velocities, mesh, h, step, low_mem=False):
    """What a step of length h adds to a point, as a function of its coordinates u within its
    box (`_locate`): (D, p) [n_batch, n_pieces, d, d + 1], for D u + p. h is [1 or n_batch, 1];
    a negative one is a step backwards."""
    if low_mem and step == "exp" and velocities.device.type == "cuda" and not _functorch(velocities, h):
        return _TableKernel.apply(velocities, h, mesh)  # on the CPU the tensor code is kept: it is the reference, bit for bit
    A, v = _field(velocities, mesh)
    d = A.shape[-1]
    h = h.reshape(-1, 1, 1, 1)
    hA = h * A
    hv = h * v[..., None]
    if step == "midpoint":
        D, p = hA + 0.5 * hA @ hA, hv + 0.5 * hA @ hv
    elif low_mem and hA.device.type == "cuda" and not (  # on the CPU the tensor code is kept: it is the reference, bit for bit
        torch._C._functorch.is_functorch_wrapped_tensor(hA) or torch._C._functorch.is_functorch_wrapped_tensor(hv)
    ):
        D, p = _BlockExpKernel.apply(hA, hv)
    elif (
        low_mem
        and (hA.requires_grad or hv.requires_grad)
        and not torch._C._functorch.is_functorch_wrapped_tensor(hA)
        and not torch._C._functorch.is_functorch_wrapped_tensor(hv)
    ):
        D, p = _BlockExpMinusOne.apply(hA, hv)
    else:
        terms = 8 if hA.dtype == torch.float32 else 14
        shape = hA.shape[:-2]
        hA_f, hv_f = hA.reshape(-1, d, d), hv.reshape(-1, d, 1)
        size = (hA_f.detach().abs().sum(-1) + hv_f.detach().abs().squeeze(-1)).amax(-1)
        halvings = torch.nan_to_num(torch.log2(2 * size).ceil(), nan=0.0, posinf=_MAX_HALVINGS).clamp(0, _MAX_HALVINGS)
        if not (hA.requires_grad or hv.requires_grad) and hA_f.shape[0] > _EXP_CHUNK:
            D_f = torch.empty_like(hA_f)
            p_f = torch.empty_like(hv_f)
            for s in range(0, hA_f.shape[0], _EXP_CHUNK):
                e = min(s + _EXP_CHUNK, hA_f.shape[0])
                D_f[s:e], p_f[s:e] = _block_exp_fwd_chunk(hA_f[s:e], hv_f[s:e], halvings[s:e], terms)
        else:
            D_f, p_f = _block_exp_fwd_chunk(hA_f, hv_f, halvings, terms)
        D, p = D_f.reshape(*shape, d, d), p_f.reshape(*shape, d, 1)
    return torch.cat([D * mesh.sides, p], -1)


def _step_inputs(x, table):
    shared = table.shape[0] > 1 and x.stride(0) == 0  # one set of points for all the maps
    return (x[:1] if shared else x).contiguous(), table.contiguous()


def _boxes(n_cells):
    """The boxes along three axes, as the kernels take them."""
    return (*n_cells, 0)[:3]


class _StepKernel(torch.autograd.Function):
    """The steps of `simplex_flow`, taken by compiled functions, one per point (`_kernels`): the
    forward one keeps nothing but the end, and the backward one takes the steps again, keeping
    a position every few of them, goes back through them and adds to the sums of every piece
    that the point was in. The gradient in the tables of the steps has their shape, so nothing
    of the size of the points is built but the outputs.

    The backward pass does not run under the transforms of `torch.func`: there every tensor is
    a wrapper without memory of its own, which compiled code cannot read."""

    @staticmethod
    def forward(x, table, n_cells, n_steps):
        from . import _kernels

        return _kernels.module(table.device, "autograd").steps(*_step_inputs(x, table), *_boxes(n_cells), n_steps)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, table, n_cells, n_steps = inputs
        ctx.save_for_backward(x, table)
        ctx.set_materialize_grads(False)
        ctx.options = (n_cells, n_steps)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gy):
        from . import _kernels

        x, table = ctx.saved_tensors
        n_cells, n_steps = ctx.options
        need_x, need_table = ctx.needs_input_grad[:2]
        if gy is None or not (need_x or need_table):
            return None, None, None, None
        if any(torch._C._functorch.is_functorch_wrapped_tensor(a) for a in (gy, x, table)):
            raise RuntimeError("gradient='kernel' has no gradients under the transforms of torch.func: use gradient='autograd' there")
        d_table, dx = _kernels.module(table.device, "autograd").steps_back(
            *_step_inputs(x, table), *_boxes(n_cells), n_steps, gy.contiguous(), need_x, need_table
        )
        return dx if need_x else None, d_table if need_table else None, None, None


class _StepLogDetKernel(torch.autograd.Function):
    """Compiled fixed-step forward + log-determinant (with optional differentiable crossing term)
    and its O(1)-memory checkpointed reverse-mode adjoint."""

    @staticmethod
    def forward(x, table, div, h_1d, slopes, consts, neighbours, back, n_cells, n_steps, crossing_term):
        from . import _kernels

        x_in, table_in = _step_inputs(x, table)
        y, ld = _kernels.module(table.device, "autograd").steps_ld(
            x_in, table_in, div.contiguous(), h_1d.contiguous(),
            slopes.contiguous(), consts.contiguous(), neighbours.contiguous(), back.contiguous(),
            *_boxes(n_cells), n_steps, bool(crossing_term),
        )
        return y, ld

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, table, div, h_1d, slopes, consts, neighbours, back, n_cells, n_steps, crossing_term = inputs
        ctx.save_for_backward(x, table, div, h_1d, slopes, consts, neighbours, back)
        ctx.set_materialize_grads(False)
        ctx.options = (n_cells, n_steps, bool(crossing_term))

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gy, gl):
        from . import _kernels

        x, table, div, h_1d, slopes, consts, neighbours, back = ctx.saved_tensors
        n_cells, n_steps, crossing_term = ctx.options
        need_x, need_table, need_div, need_h = ctx.needs_input_grad[:4]
        has_gy, has_gl = gy is not None, gl is not None
        if (not has_gy and not has_gl) or not (need_x or need_table or need_div or need_h):
            return (None,) * 11
        tensors = [t for t in (gy, gl, x, table, div, h_1d) if t is not None]
        if any(torch._C._functorch.is_functorch_wrapped_tensor(a) for a in tensors):
            raise RuntimeError("gradient='kernel' has no gradients under the transforms of torch.func: use gradient='autograd' there")
        x_in, table_in = _step_inputs(x, table)
        empty = table.new_empty(0)
        d_table, d_div, d_h, dx = _kernels.module(table.device, "autograd").steps_ld_back(
            x_in, table_in, div.contiguous(), h_1d.contiguous(),
            slopes.contiguous(), consts.contiguous(), neighbours.contiguous(), back.contiguous(),
            *_boxes(n_cells), n_steps, crossing_term,
            gy.contiguous() if has_gy else empty, has_gy,
            gl.contiguous() if has_gl else empty, has_gl,
            need_x, need_table, need_div, need_h,
        )
        if need_h and d_h.shape != h_1d.shape:
            d_h = d_h.sum(0, keepdim=True)
        return (
            dx if need_x else None,
            d_table if need_table else None,
            d_div if need_div else None,
            d_h if need_h else None,
            None, None, None, None, None, None, None,
        )


def _crossing_log_det(x, x_next, piece, piece_next, shift, h_pt, div, mesh):
    """Exact integral of the piecewise-constant divergence along each straight step [x, x_next].

    For points that stay in one simplex (piece == piece_next), returns h * div[piece].
    For points that cross one or more faces, walks the ray x(s) = x + s (x_next - x) through
    the simplex mesh using closed-form differentiable barycentric crossing fractions
    s_j = lam_j(x) / (lam_j(x) - lam_j(x_next)), accumulating h * (s_next - s_cur) * div[c].
    """
    step_ld = h_pt * div.index_select(0, shift + piece)
    changed = piece_next != piece
    if not bool(changed.any()):
        return step_ld
    d = x.shape[-1]
    eps = torch.finfo(x.dtype).eps
    active_idx = changed.nonzero().squeeze(1)
    xa = x.index_select(0, active_idx)
    xb = x_next.index_select(0, active_idx)
    cur_c = piece.index_select(0, active_idx)
    dst_c = piece_next.index_select(0, active_idx)
    sh_a = shift.index_select(0, active_idx)
    h_a = h_pt.index_select(0, active_idx)
    s_cur = torch.zeros(active_idx.shape[0], dtype=x.dtype, device=x.device)
    entry_f = torch.full((active_idx.shape[0],), -1, dtype=torch.long, device=x.device)
    acc_ld = torch.zeros_like(s_cur)
    local_ids = active_idx
    done_ids, done_vals = [], []
    faces_idx = torch.arange(d + 1, device=x.device)[None]
    max_ray = 4 * sum(mesh.n_cells) + 8

    for _ in range(max_ray):
        sl = mesh.slopes.index_select(0, cur_c)   # [m, d+1, d]
        co = mesh.consts.index_select(0, cur_c)   # [m, d+1]
        lam_a = (sl @ xa[:, :, None])[:, :, 0] + co
        lam_b = (sl @ xb[:, :, None])[:, :, 0] + co
        d_lam = lam_a - lam_b
        nb = mesh.neighbours.index_select(0, cur_c)
        valid = (nb >= 0) & (faces_idx != entry_f[:, None]) & (d_lam > eps) & (lam_b < 0)
        safe_d = torch.where(valid, d_lam, torch.ones_like(d_lam))
        s_cand = torch.where(valid, lam_a / safe_d, torch.full_like(lam_a, 2.0))
        s_min, f_best = s_cand.min(dim=-1)
        exits = (cur_c != dst_c) & (s_min < 1.0)
        s_next = torch.where(s_min > s_cur, s_min, s_cur)
        div_c = div.index_select(0, sh_a + cur_c)
        acc_ld = acc_ld + h_a * torch.where(exits, s_next - s_cur, 1.0 - s_cur) * div_c

        finished = ~exits
        if bool(finished.any()):
            done_ids.append(local_ids[finished])
            done_vals.append(acc_ld[finished])
            keep = exits.nonzero().squeeze(1)
            if keep.numel() == 0:
                break
            next_c = nb.gather(1, f_best[:, None])[:, 0]
            next_entry = mesh.back.index_select(0, cur_c).gather(1, f_best[:, None])[:, 0]
            local_ids = local_ids[keep]
            xa, xb = xa[keep], xb[keep]
            cur_c, dst_c = next_c[keep], dst_c[keep]
            sh_a, h_a = sh_a[keep], h_a[keep]
            s_cur = s_next[keep]
            entry_f = next_entry[keep]
            acc_ld = acc_ld[keep]
        else:
            next_c = nb.gather(1, f_best[:, None])[:, 0]
            next_entry = mesh.back.index_select(0, cur_c).gather(1, f_best[:, None])[:, 0]
            cur_c, entry_f, s_cur = next_c, next_entry, s_next
    else:
        div_c = div.index_select(0, sh_a + cur_c)
        done_ids.append(local_ids)
        done_vals.append(acc_ld + h_a * (1.0 - s_cur) * div_c)

    return step_ld.scatter(0, torch.cat(done_ids), torch.cat(done_vals))


def simplex_flow(points, velocities, n_cells, t=1.0, n_steps=50, step="exp", gradient="autograd", log_determinant=False, crossing_term=True):
    """Where the fixed steps take each point, and optionally its log-determinant.

    points: [n_batch, n_points, d], d = 2 or 3, in the unit square or cube.
    velocities: [n_batch, n_vertices, d], at the vertices of `simplex_mesh(n_cells)`, in sides
        of the square or the cube per unit of time.
    t: the time of the flow, a number or [n_batch, 1]; a negative one goes backwards, which
        undoes the map up to the error of the steps.
    n_steps, step, gradient: see `SimplexWarp`.
    log_determinant: if True, returns `(images, log_det)` with `log_det` of shape
        `[n_batch, n_points]`.
    crossing_term: when `log_determinant=True`, if True (default), integrates the piecewise-
        constant divergence along each step segment with differentiable barycentric face-crossing
        fractions, so that the value approaches that of the exact flow as h^2 and the gradient wrt
        the velocities as h; the value is then O(h) away from the log-determinant of the map that
        is computed. If False, uses the plain per-step sum `h * tr(A_{c_k})`, which with
        `step="exp"` is exactly the log-determinant of the computed map but whose gradient misses
        the crossing terms and stays biased however many steps are taken.

    Returns `[n_batch, n_points, d]`, or `([n_batch, n_points, d], [n_batch, n_points])` when
    `log_determinant=True`. Differentiable in the points, the velocities and the time.
    """
    n_batch, n_points, d = points.shape
    if step not in ("exp", "midpoint"):
        raise ValueError("step must be 'exp' or 'midpoint', got %r" % (step,))
    if gradient not in ("autograd", "kernel"):
        raise ValueError("gradient must be 'autograd' or 'kernel', got %r" % (gradient,))
    if gradient == "kernel" and n_steps > MAX_KERNEL_STEPS:
        raise ValueError("gradient='kernel' takes %d steps at most, got %d" % (MAX_KERNEL_STEPS, n_steps))
    mesh = simplex_mesh(n_cells, velocities.dtype, velocities.device)
    h_vec = _as_time(t, velocities, n_batch) / n_steps
    table = _steps(velocities, mesh, h_vec, step, low_mem=(gradient == "kernel"))
    if gradient == "kernel" and not log_determinant:
        return _StepKernel.apply(points, table, mesh.n_cells, n_steps)
    if gradient == "kernel" and log_determinant:
        if n_batch * n_points == 0:
            return points, points.new_zeros(n_batch, n_points)
        A, _ = _field(velocities, mesh)
        div = A.diagonal(dim1=-2, dim2=-1).sum(-1)  # [n_batch, n_pieces]
        return _StepLogDetKernel.apply(
            points, table, div, h_vec.reshape(-1),
            mesh.slopes, mesh.consts, mesh.neighbours, mesh.back,
            mesh.n_cells, n_steps, crossing_term,
        )
    rows = table.reshape(-1, d * (d + 1))
    shift = (torch.arange(n_batch, device=points.device) * mesh.cells.shape[0]).repeat_interleave(n_points)
    x = points.reshape(-1, d)
    if not log_determinant:
        for _ in range(n_steps):
            piece, u = _locate(x, mesh.n_cells)
            row = rows.index_select(0, shift + piece).unbind(-1)
            u = u.unbind(-1)
            add = []
            for k in range(d):  # the operations of `step` in _kernels/steps.h, in its order
                total = row[k * (d + 1)] * u[0]
                for j in range(1, d):
                    total = total + row[k * (d + 1) + j] * u[j]
                add.append(total + row[k * (d + 1) + d])
            x = x + torch.stack(add, -1)
        return x.reshape(n_batch, n_points, d)

    A, _ = _field(velocities, mesh)
    div = A.diagonal(dim1=-2, dim2=-1).sum(-1).reshape(-1)
    h_pt = h_vec.expand(n_batch, n_points).reshape(-1)
    log_det = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
    if x.shape[0] == 0:
        return x.reshape(n_batch, n_points, d), log_det.reshape(n_batch, n_points)
    piece, u = _locate(x, mesh.n_cells)
    for _ in range(n_steps):
        row = rows.index_select(0, shift + piece).unbind(-1)
        u_ub = u.unbind(-1)
        add = []
        for k in range(d):
            total = row[k * (d + 1)] * u_ub[0]
            for j in range(1, d):
                total = total + row[k * (d + 1) + j] * u_ub[j]
            add.append(total + row[k * (d + 1) + d])
        x_next = x + torch.stack(add, -1)
        piece_next, u_next = _locate(x_next, mesh.n_cells)
        if crossing_term:
            log_det = log_det + _crossing_log_det(x, x_next, piece, piece_next, shift, h_pt, div, mesh)
        else:
            log_det = log_det + h_pt * div.index_select(0, shift + piece)
        x, piece, u = x_next, piece_next, u_next
    return x.reshape(n_batch, n_points, d), log_det.reshape(n_batch, n_points)


def simplex_velocity(points, velocities, n_cells):
    """The field at the points [n_batch, n_points, d]: [n_batch, n_points, d]."""
    n_batch, n_points, d = points.shape
    mesh = simplex_mesh(n_cells, velocities.dtype, velocities.device)
    A, v = _field(velocities, mesh)
    shift = (torch.arange(n_batch, device=points.device) * mesh.cells.shape[0]).repeat_interleave(n_points)
    piece, u = _locate(points.reshape(-1, d), mesh.n_cells)
    A, v = A.reshape(-1, d, d).index_select(0, shift + piece), v.reshape(-1, d).index_select(0, shift + piece)
    return (v + (A @ (u * mesh.sides)[:, :, None])[:, :, 0]).reshape(n_batch, n_points, d)


class SimplexWarp(nn.Module):
    """Maps of a rectangle or of a box: the flow of a velocity field that is continuous and
    affine on each triangle (two dimensions) or tetrahedron (three) of a mesh, integrated with
    fixed steps, as libcpab and FG-CPAB do (see the module `diffwarp.simplex`). The map is close
    to a bijection, not one: its inverse is the same number of steps backwards, which undoes it
    up to the error of the steps. `forward_with_log_determinant` gives a log-determinant whose
    value and gradient approach those of the flow; it is close to, but not exactly, that of the
    map that is computed (see the module).

    n_cells: (n_0, n_1) or (n_0, n_1, n_2), the boxes of the mesh along each axis; each one is
        four triangles or five tetrahedra.
    n_steps: the steps the time is cut into. The error falls by four when they double, and the
        cost doubles. They have to be short for the field: the time of a step by the largest
        change of the velocity per unit of length well under 1, or points can leave the domain
        and not come back (see the module).
    step: "exp", the exact flow of the piece where a point starts each step (the default), or
        "midpoint", its expansion to second order, which is cheaper to prepare.
    gradient: "autograd" takes the steps with tensor operations, on any device, and keeps all
        of them for the backward pass. "kernel" takes them in a compiled function, one point at
        a time, and its gradients are those of the same steps, to rounding. It keeps nothing
        of the size of the points but the outputs; the table of the steps, one row per piece
        and per map, is what grows with the mesh. It is compiled the first time it is used (a
        C++ compiler and `ninja` are needed, and `nvcc` for an NVIDIA GPU), takes %d steps at
        most, gives first derivatives only, not under the transforms of `torch.func`, and
        there is none for the GPU of Apple.
    domain: ((lo, hi), ...) along each axis; the unit square or cube by default. Velocities are
        in units of its sides.

    The parameters are the velocities at the vertices that are free: every component at the
    vertices inside, the components along the border at those on it, and in two dimensions both
    at the centres of the rectangles. With the same parameters, in two dimensions, the field is
    that of `TriangleWarp`. theta is [..., n_params], one row per map; points are
    [..., n_points, d] with the same leading dimensions, or [n_points, d], shared by all the
    maps. For an image [.., H, W] the first coordinate is the row.
    """

    __doc__ = __doc__ % MAX_KERNEL_STEPS

    def __init__(self, n_cells, n_steps=50, step="exp", gradient="autograd", domain=None, validate=True):
        super().__init__()
        n_cells = (n_cells,) if isinstance(n_cells, int) else tuple(int(n) for n in n_cells)
        if len(n_cells) not in (2, 3) or any(n < 1 for n in n_cells):
            raise ValueError("n_cells must be the cells along each of two or three axes, at least 1 each, got %s" % (n_cells,))
        if isinstance(n_steps, bool) or not isinstance(n_steps, int) or n_steps < 1:
            raise ValueError("n_steps must be a number of steps, at least 1, got %r" % (n_steps,))
        if step not in ("exp", "midpoint"):
            raise ValueError("step must be 'exp' or 'midpoint', got %r" % (step,))
        if gradient not in ("autograd", "kernel"):
            raise ValueError("gradient must be 'autograd' or 'kernel', got %r" % (gradient,))
        if gradient == "kernel" and n_steps > MAX_KERNEL_STEPS:
            raise ValueError("gradient='kernel' takes %d steps at most, got %d" % (MAX_KERNEL_STEPS, n_steps))
        d = len(n_cells)
        domain = ((0.0, 1.0),) * d if domain is None else tuple((float(lo), float(hi)) for lo, hi in domain)
        if len(domain) != d or not all(hi > lo for lo, hi in domain):
            raise ValueError("domain must be %d pairs (lo, hi) with hi > lo, got %s" % (d, domain))
        self.n_cells, self.n_dims, self.domain = n_cells, d, domain
        self.n_steps, self.step, self.gradient, self.validate = n_steps, step, gradient, bool(validate)
        # Of the component k, the corners that are not on the two faces across the axis k
        self._shapes = [tuple(n - 1 if axis == k else n + 1 for axis, n in enumerate(n_cells)) for k in range(d)]
        self._sizes = [math.prod(shape) for shape in self._shapes] + ([2 * n_cells[0] * n_cells[1]] if d == 2 else [])
        self.n_params = sum(self._sizes)
        self.n_vertices = math.prod(n + 1 for n in n_cells) + (n_cells[0] * n_cells[1] if d == 2 else 0)

    def extra_repr(self):
        return "n_cells=%s, n_steps=%d, step=%r, gradient=%r, n_params=%d, domain=%s" % (
            self.n_cells, self.n_steps, self.step, self.gradient, self.n_params, self.domain,
        )  # fmt: skip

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

    def vertices(self, dtype=torch.float32, device=None):
        """The vertices of the mesh in the domain, [n_vertices, d], in the order of `velocities`."""
        unit = simplex_mesh(self.n_cells, dtype, device).vertices
        return unit.new_tensor([lo for lo, _ in self.domain]) + unit * unit.new_tensor([hi - lo for lo, hi in self.domain])

    def velocities(self, theta):
        """The velocity at the vertices of each row of parameters: [..., n_vertices, d]."""
        d = self.n_dims
        lead = theta.shape[:-1]
        blocks = theta.split(self._sizes, -1)
        components = []
        for k, shape in enumerate(self._shapes):
            pad = [0, 0] * (d - 1 - k) + [1, 1]  # zeros on the two faces across the axis k
            components.append(torch.nn.functional.pad(blocks[k].reshape(*lead, *shape), pad))
        corners = torch.stack(components, -1).reshape(*lead, -1, d)
        return torch.cat([corners, blocks[d].reshape(*lead, -1, d)], -2) if d == 2 else corners

    def velocity(self, points, theta):
        """The velocity at the points, [..., n_points, d]."""
        unit, velocities, lead = self._prepare(points, theta)
        return simplex_velocity(unit, velocities, self.n_cells).reshape(*lead, -1, self.n_dims)

    def forward(self, points, theta, t=1.0):
        """The images of the points. t is a number, or a tensor with one time per map."""
        unit, velocities, lead = self._prepare(points, theta, t)
        if torch.is_tensor(t) and t.numel() > 1:
            t = t.expand(*lead, 1).reshape(-1, 1) if t.dim() == len(lead) + 1 else t.expand(lead).reshape(-1, 1)
        y = simplex_flow(unit, velocities, self.n_cells, t, self.n_steps, self.step, self.gradient)
        box = self._box(y)
        return (y if box is None else box[0] + y * box[1]).reshape(*lead, -1, self.n_dims)

    def forward_with_log_determinant(self, points, theta, t=1.0, crossing_term=True):
        """(images, log-determinant [..., n_points]). With `crossing_term=True` (default),
        splits each step across the faces it crosses using differentiable barycentric fractions:
        value and gradient approach those of the flow, and the value is O(h) away from the
        log-determinant of the map that is computed. With False, the plain sum over the steps:
        with `step="exp"` exactly that of the computed map, with a biased gradient (see
        `simplex_flow`)."""
        unit, velocities, lead = self._prepare(points, theta, t)
        if torch.is_tensor(t) and t.numel() > 1:
            t = t.expand(*lead, 1).reshape(-1, 1) if t.dim() == len(lead) + 1 else t.expand(lead).reshape(-1, 1)
        y, log_det = simplex_flow(
            unit, velocities, self.n_cells, t, self.n_steps, self.step, self.gradient,
            log_determinant=True, crossing_term=crossing_term,
        )
        box = self._box(y)
        return (y if box is None else box[0] + y * box[1]).reshape(*lead, -1, self.n_dims), log_det.reshape(*lead, -1)

    def inverse(self, points, theta, t=1.0):
        """Where the points come from, up to the error of the steps: the same steps backwards."""
        return self.forward(points, theta, t.neg() if torch.is_tensor(t) else -t)

    def inverse_with_log_determinant(self, points, theta, t=1.0, crossing_term=True):
        """(preimages, log-determinant of the inverse [..., n_points])."""
        return self.forward_with_log_determinant(points, theta, t.neg() if torch.is_tensor(t) else -t, crossing_term=crossing_term)

    def warp_image(self, image, theta, t=1.0, size=None, mode="bilinear"):
        """Images read at the warped positions: out(p) = image(w(p)).

        image: [n_batch, channels, H, W] or [n_batch, channels, D, H, W], covering the domain
            with its first and last samples on the faces.
        theta: [n_batch, n_params], one map per image.
        size: of the output; by default that of the input.
        """
        spatial = tuple(image.shape[2:])
        if len(spatial) != self.n_dims:
            raise ValueError("image must be [n_batch, channels] + %d sizes, got %s" % (self.n_dims, tuple(image.shape)))
        size = spatial if size is None else tuple(size)
        y = self.forward(self.grid(size, image.dtype, image.device), theta, t)
        box = self._box(y)
        lo, side = (0.0, 1.0) if box is None else box
        where = (2 * (y - lo) / side - 1).flip(-1).reshape(image.shape[0], *size, self.n_dims)  # the last axis first
        return torch.nn.functional.grid_sample(image, where, mode=mode, padding_mode="border", align_corners=True)

    def _box(self, like):
        """(lowest corner, sides) of the domain as tensors like `like`, kept from one call to the
        next (a tensor made from numbers is a copy from the host, which waits for the GPU), or
        None for the unit box."""
        if all(lo == 0.0 and hi == 1.0 for lo, hi in self.domain):
            return None
        key = (like.dtype, like.device)
        kept = self.__dict__.setdefault("_boxes", {})
        if key not in kept:
            kept[key] = (like.new_tensor([lo for lo, _ in self.domain]), like.new_tensor([hi - lo for lo, hi in self.domain]))
        return kept[key]

    def _prepare(self, points, theta, t=1.0):
        """(points in the unit box [n, n_points, d], velocities [n, n_vertices, d], leading dimensions)."""
        if self.validate:
            self._check(points, theta, t)
        lead = theta.shape[:-1]
        n = math.prod(lead)
        box = self._box(points)
        unit = points if box is None else (points - box[0]) / box[1]
        unit = unit.expand(n, -1, -1) if unit.dim() == 2 else unit.expand(*lead, -1, -1).reshape(n, -1, self.n_dims)
        return unit, self.velocities(theta).reshape(n, -1, self.n_dims), lead

    def _check(self, points, theta, t):
        d = self.n_dims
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
        if points.dim() < 2 or points.shape[-1] != d or not fits:
            raise ValueError("points must be [n_points, %d] or %s + [n_points, %d], got %s" % (d, list(lead), d, tuple(points.shape)))
        if not bool(torch.isfinite(points).all() & torch.isfinite(theta).all()):  # one synchronisation on a GPU, not two
            raise ValueError("points and theta must be finite")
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
