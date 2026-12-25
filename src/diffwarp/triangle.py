"""Bijections of a rectangle: the exact flow of a field that is affine on each triangle of a mesh.

The unit square is cut into n_0 x n_1 rectangles and each of them into four triangles around its
centre. The velocity is given at the vertices (the corners of the rectangles and their centres)
and interpolated linearly inside each triangle, so it is continuous and affine on each piece; its
component across the boundary vanishes there, so no point leaves the square.

Inside a triangle the velocity is v(x) = u + A (x - r) and the trajectory has a closed form,
x(s) = x + (integral of exp(w A) for w from 0 to s) v(x). `triangle_flow` follows each point from
triangle to triangle. The moment a point leaves a triangle through an edge is a root of a scalar
function of the time, a combination of 1 and of the two exponentials of the eigenvalues of A, which
has no closed form. What does have one, in two dimensions, are the moments at which that function
turns around (three cases, by the sign of the discriminant of A); between two of them it goes one
way only, so the first crossing is the one root of an increasing function in a known interval,
found with a few steps of Halley's or Newton's method kept inside it. Nothing is discretised in
time: the result is the flow of the field up to rounding, the flow backwards (the opposite field)
undoes it to rounding, and the logarithm of the determinant of its Jacobian is the sum of the
divergence of each triangle times the time spent in it.

Gradients do not go through the search of the roots. The velocity is continuous across the edges,
so the position reached does not depend, to first order, on the moments of the crossings: they
are constants for the positions. The time spent in each triangle does depend on them, and the
determinant with it; that dependence is the one of a root on its equation.

Points on a vertex or on an edge, and trajectories that touch an edge or run along it, are where
the sign of a rounding error would decide which triangle a point is in. There, what is within
rounding of zero is taken as zero and the next term decides: the slope across the edge, and if
there is none the curvature. At a vertex that does not move the determinant has one value for
each triangle around it, and the one returned is that of the triangle the point was found in.

In three dimensions the turning moments have no closed form (three exponentials), so this is for
the plane only.
"""
import math
import types

import torch
from torch import nn

from .box import _as_time
from .functional import _no_graph

__all__ = ["TriangleWarp", "triangle_flow", "triangle_mesh", "triangle_velocity"]

_INVERSE_FACTORIAL = [1.0 / math.factorial(k) for k in range(20)]
_DEGREE = {torch.float32: 7, torch.float64: 13}  # of the series, exact to rounding up to _REACH
_REACH = 0.5
_BACK = (1, 0, 2)  # the edge k of a triangle is this edge of the triangle across it
_AROUND = 8  # the triangles around a vertex, at most
_MAX_ITERATIONS = 200
_MESHES = {}


def triangle_mesh(n_cells, dtype=torch.float64, device=None):
    """The mesh of the unit square with `n_cells` = (n_0, n_1) rectangles, four triangles each.

    vertices [n_vertices, 2]: the (n_0 + 1)(n_1 + 1) corners, the first index the slowest, and
        then the n_0 n_1 centres.
    triangles [n_triangles, 3]: the vertices of each; the third is the centre of its rectangle.
        The triangles of the rectangle (i, j) are 4 (i n_1 + j) + (0, 1, 2, 3): the ones on its
        sides second coordinate low, first high, second high, first low.
    neighbours [n_triangles, 3]: the triangle across the edge k, the one opposite the vertex k;
        -1 on the boundary.
    geometry [n_triangles, 8]: three pairs (c_0, c_1), one per vertex k, and the centre r. The
        barycentric coordinate k at x, zero on the edge k and positive inside, is
        c_0 (x_0 - r_0) + c_1 (x_1 - r_1), plus 1 for the third.
    """
    n0, n1 = n_cells
    key = (n0, n1, dtype, torch.device("cpu" if device is None else device))
    if key not in _MESHES:
        i, j = (index.reshape(-1) for index in torch.meshgrid(torch.arange(n0), torch.arange(n1), indexing="ij"))
        a, b, c, d = i * (n1 + 1) + j, (i + 1) * (n1 + 1) + j, (i + 1) * (n1 + 1) + j + 1, i * (n1 + 1) + j + 1
        centre = (n0 + 1) * (n1 + 1) + i * n1 + j
        triangles = torch.stack([a, b, centre, b, c, centre, c, d, centre, d, a, centre], -1).reshape(-1, 3)
        p, q = torch.meshgrid(torch.arange(n0 + 1), torch.arange(n1 + 1), indexing="ij")
        corners = torch.stack([p.double() / n0, q.double() / n1], -1).reshape(-1, 2)
        vertices = torch.cat([corners, torch.stack([(i + 0.5) / n0, (j + 0.5) / n1], -1)])
        first = 4 * (i * n1 + j)
        local = torch.arange(4)
        across = torch.stack(
            [
                torch.where(j > 0, first - 2, -1),
                torch.where(i < n0 - 1, first + 4 * n1 + 3, -1),
                torch.where(j < n1 - 1, first + 4, -1),
                torch.where(i > 0, first - 4 * n1 + 1, -1),
            ],
            -1,
        )
        neighbours = torch.stack([first[:, None] + (local + 1) % 4, first[:, None] + (local - 1) % 4, across], -1).reshape(-1, 3)
        system = torch.cat([vertices[triangles], torch.ones(len(triangles), 3, 1, dtype=torch.float64)], -1)
        slopes = torch.linalg.inv(system).transpose(1, 2)[:, :, :2].reshape(-1, 6)
        geometry = torch.cat([slopes, vertices[triangles[:, 2]]], -1)
        _MESHES[key] = types.SimpleNamespace(
            n_cells=(n0, n1),
            vertices=vertices.to(dtype=dtype, device=device),
            triangles=triangles.to(device),
            neighbours=neighbours.to(device),
            geometry=geometry.to(dtype=dtype, device=device),
            third=torch.tensor([[0.0], [0.0], [1.0]], dtype=dtype, device=device),
            back=torch.tensor(_BACK, device=device),
        )
    return _MESHES[key]


def _locate(x, n0, n1):
    """The triangle of each point [n, 2] of the unit square."""
    s0, s1 = x[:, 0] * n0, x[:, 1] * n1
    i, j = s0.floor().clamp(0, n0 - 1), s1.floor().clamp(0, n1 - 1)
    u, w = s0 - i, s1 - j
    below, anti = w <= u, w <= 1 - u
    local = torch.where(below, torch.where(anti, 0, 1), torch.where(anti, 3, 2))
    return 4 * (i.long() * n1 + j.long()) + local


def _affine(velocities, mesh):
    """(a_00, a_01, a_10, a_11, u_0, u_1) of v(x) = u + A (x - r) in each triangle, r its third
    vertex: [n_batch * n_triangles, 6]. Measured from a vertex, nothing large cancels."""
    at = velocities[:, mesh.triangles]  # [n_batch, n_triangles, 3, 2]
    A = torch.einsum("btki,tkj->btij", at, mesh.geometry[:, :6].reshape(-1, 3, 2))
    return torch.cat([A.flatten(2), at[:, :, 2]], -1).reshape(-1, 6)


def _fixed_points(velocities, mesh):
    """Barycentric and Cartesian coordinates of the fixed point v(x*) = 0 of each triangle, via
    Cramer's rule on the three vertex velocities (exact zeros on corners and boundary sides).
    Returns (lam_star [n_batch * n_tri, 3], x_star [n_batch * n_tri, 2], valid [n_batch * n_tri])."""
    n_batch = velocities.shape[0]
    at = velocities[:, mesh.triangles].reshape(-1, 3, 2)
    v0, v1, v2 = at[:, 0], at[:, 1], at[:, 2]
    cr0 = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    cr1 = v2[:, 0] * v0[:, 1] - v2[:, 1] * v0[:, 0]
    cr2 = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    denom = cr0 + cr1 + cr2
    tiny_d = torch.finfo(velocities.dtype).tiny * 1e6
    cr_max = torch.maximum(torch.maximum(cr0.abs(), cr1.abs()), cr2.abs())
    valid = (denom.abs() > tiny_d) & (cr_max <= 2.0 * denom.abs())
    safe_d = torch.where(valid, denom, torch.ones_like(denom))
    lam_star = torch.stack(
        [
            torch.where(valid, cr0, torch.zeros_like(cr0)) / safe_d,
            torch.where(valid, cr1, torch.zeros_like(cr1)) / safe_d,
            torch.where(valid, cr2, torch.zeros_like(cr2)) / safe_d,
        ],
        -1,
    )
    corners = mesh.vertices[mesh.triangles].unsqueeze(0).expand(n_batch, -1, -1, -1).reshape(-1, 3, 2)
    x_star = torch.einsum("tk,tki->ti", lam_star, corners)
    return lam_star, x_star, valid


def _phi1(z):
    """(exp(z) - 1) / z, accurate near zero via Horner and away from zero via expm1."""
    small = z.abs() < (0.1 if z.dtype == torch.float32 else 0.01)
    zs = torch.where(small, z, torch.zeros_like(z))
    zl = torch.where(small, torch.ones_like(z), z)
    p = _INVERSE_FACTORIAL[8] + zs * _INVERSE_FACTORIAL[9]
    for k in range(7, 0, -1):
        p = _INVERSE_FACTORIAL[k] + zs * p
    return torch.where(small, p, torch.expm1(zl) / zl)


def _doublings(rho, t):
    reach = float((rho * t).amax()) if t.numel() else 0.0
    if not reach > _REACH:
        return 0
    return min(math.ceil(math.log2(reach / _REACH)), 64) if math.isfinite(reach) else 64


def _pair_taylor(m, delta, t, doublings, degree):
    """Taylor series on t / 2^doublings followed by `doublings` squarings.

    In float32 we propagate `em = ec - 1` so small-reach points keep full 24-bit mantissa precision
    even when batched with larger-reach points; in float64 53 bits suffice for `ec` directly."""
    s = t * 0.5**doublings if doublings else t
    xm, xd = m * s, delta * s
    pa, pb = _INVERSE_FACTORIAL[degree + 1] + 0 * s, 0 * s
    for k in range(degree, 0, -1):
        pa, pb = _INVERSE_FACTORIAL[k] + xm * pa + xd * pb, xm * pb + s * pa
    ic, is_ = s * pa, s * pb
    if t.dtype == torch.float64:
        ec, es = 1 + xm * pa + xd * pb, xm * pb + s * pa
        for _ in range(doublings):
            des = delta * es
            ic, is_ = ic + ec * ic + des * is_, is_ + ec * is_ + es * ic
            ec, es = ec * ec + des * es, 2 * ec * es
        return ec, es, ic, is_
    em, es = xm * pa + xd * pb, xm * pb + s * pa
    for _ in range(doublings):
        f = 2 + em
        des = delta * es
        ic, is_ = f * ic + des * is_, f * is_ + es * ic
        em, es = f * em + des * es, (f + em) * es
    return 1 + em, es, ic, is_


def _pair(m, delta, t, doublings=0, degree=12, det=None, known_doublings=None):
    """exp(t A) = ec I + es B and its integral from 0 to t, ic I + is B, for A = m I + B with
    B B = delta I (m is half the trace of A and delta a quarter of its discriminant).

    Per-dtype and per-point dispatch (no global field-wide switch):
    - float64: `_pair_taylor` in `em = ec - 1` form runs directly up to 8 doublings (rho * t <= 128),
      zero transcendentals and zero overhead.
    - float32: `_pair_taylor` in `em = ec - 1` form runs directly up to 6 doublings (rho * t <= 32),
      keeping full precision on calm points without per-step slicing; only steps with extreme reach
      (`known_doublings > 6`) or direct unit tests evaluate exact closed forms on outlier points.
    """
    if t.numel() == 0:
        return _pair_taylor(m, delta, t, 0, degree)
    is_f64 = t.dtype == torch.float64
    if known_doublings is not None and known_doublings <= (8 if is_f64 else 6):
        return _pair_taylor(m, delta, t, known_doublings, degree)

    fast_d = -1
    with torch.no_grad():
        md, dd, td = m.detach(), delta.detach(), t.detach()
        zm_d = md * td
        omega_t = (dd * td * td).abs().sqrt()
        rho_t = zm_d.abs() + omega_t
        if known_doublings is None:
            max_rho = float(rho_t.amax())
            if max_rho <= _REACH:
                fast_d = 0
        if fast_d < 0:
            if is_f64:
                outlier = (rho_t > 8.0) | (zm_d < -12.0)
            elif known_doublings is not None:
                outlier = (rho_t > 8.0) | (zm_d < -5.0)
            else:
                outlier = (omega_t > _REACH) | (zm_d.abs() > 1.0)
            if not bool(outlier.any()):
                max_rho = float(rho_t.amax())
                fast_d = 0 if max_rho <= _REACH else min(math.ceil(math.log2(max_rho / _REACH)), 64)
            else:
                all_out = bool(outlier.all())
                if not all_out:
                    max_non = float(rho_t[~outlier].amax())
                    base_d = 0 if max_non <= _REACH else min(math.ceil(math.log2(max_non / _REACH)), 64)
    if fast_d >= 0:
        return _pair_taylor(m, delta, t, fast_d, degree)

    if all_out:
        ec = torch.zeros_like(t)
        es = torch.zeros_like(t)
        ic = torch.zeros_like(t)
        is_ = torch.zeros_like(t)
    else:
        t_safe = torch.where(outlier, torch.zeros_like(t), t)
        ec, es, ic, is_ = _pair_taylor(m, delta, t_safe, base_d, degree)

    if det is None:
        det = m * m - delta
    max_exp = 80.0 if t.dtype == torch.float32 else 700.0

    # Evaluate exact closed forms ONLY on the outlier slice (rho_t > 4.0 in float32)
    near_big = outlier & (omega_t <= _REACH)
    if bool(near_big.any()):
        idx = near_big.nonzero().squeeze(1)
        m2, d2, t2, det2 = m[idx], delta[idx], t[idx], det[idx]
        zm2 = (m2 * t2).clamp(max=max_exp)
        zd2 = d2 * t2 * t2
        terms = 4 if t.dtype == torch.float32 else 7
        c_tail = zd2 * _INVERSE_FACTORIAL[2 * terms]
        s_ser = _INVERSE_FACTORIAL[2 * terms + 1] + 0 * zd2
        for k in range(terms - 1, 0, -1):
            c_tail = zd2 * (_INVERSE_FACTORIAL[2 * k] + c_tail)
            s_ser = _INVERSE_FACTORIAL[2 * k + 1] + zd2 * s_ser
        s_ser = 1 + zd2 * s_ser
        e2, em2 = torch.exp(zm2), torch.expm1(zm2)
        ec2, es2 = e2 * (1 + c_tail), t2 * e2 * s_ser
        ecm1_2 = em2 + e2 * c_tail
        ic2 = (m2 * ecm1_2 - d2 * es2) / det2
        is2 = (m2 * es2 - ecm1_2) / det2
        ec, es, ic, is_ = ec.index_copy(0, idx, ec2), es.index_copy(0, idx, es2), ic.index_copy(0, idx, ic2), is_.index_copy(0, idx, is2)

    real_pos = outlier & (omega_t > _REACH) & (dd > 0)
    if bool(real_pos.any()):
        idx = real_pos.nonzero().squeeze(1)
        m3, d3, t3, det3 = m[idx], delta[idx], t[idx], det[idx]
        w3 = d3.sqrt()
        lam_big = torch.where(m3 >= 0, m3 + w3, m3 - w3)
        lam_sml = det3 / lam_big
        lam1 = torch.where(m3 >= 0, lam_big, lam_sml)
        lam2 = torch.where(m3 >= 0, lam_sml, lam_big)
        z1 = (lam1 * t3).clamp(max=max_exp)
        z2 = (lam2 * t3).clamp(max=max_exp)
        e3_1, e3_2 = torch.exp(z1), torch.exp(z2)
        ec3 = 0.5 * (e3_1 + e3_2)
        es3 = (e3_1 - e3_2) / (2 * w3)
        p1, p2 = _phi1(z1), _phi1(z2)
        ic3 = 0.5 * t3 * (p1 + p2)
        both_neg = z1 <= -2.0
        det3_neg = torch.where(both_neg, det3, torch.ones_like(det3))
        is3_neg = (1 + (z2 * e3_1 - z1 * e3_2) / (2 * w3 * t3)) / det3_neg
        is3_gen = 0.5 * t3 * (p1 - p2) / w3
        is3 = torch.where(both_neg, is3_neg, is3_gen)
        ec, es, ic, is_ = ec.index_copy(0, idx, ec3), es.index_copy(0, idx, es3), ic.index_copy(0, idx, ic3), is_.index_copy(0, idx, is3)

    spiral = outlier & (omega_t > _REACH) & (dd < 0)
    if bool(spiral.any()):
        idx = spiral.nonzero().squeeze(1)
        m4, d4, t4 = m[idx], delta[idx], t[idx]
        w4 = (-d4).sqrt()
        wt4 = w4 * t4
        zm4 = (m4 * t4).clamp(max=max_exp)
        e4, em4 = torch.exp(zm4), torch.expm1(zm4)
        ec4, es4 = e4 * torch.cos(wt4), e4 * torch.sin(wt4) / w4
        sh4 = torch.sin(0.5 * wt4)
        ecm1_4 = em4 - 2 * e4 * sh4 * sh4
        det4 = m4 * m4 - d4
        ic4 = (m4 * ecm1_4 - d4 * es4) / det4
        is4 = (m4 * es4 - ecm1_4) / det4
        ec, es, ic, is_ = ec.index_copy(0, idx, ec4), es.index_copy(0, idx, es4), ic.index_copy(0, idx, ic4), is_.index_copy(0, idx, is4)

    return ec, es, ic, is_


def _first_root(m, delta, det, rho, g0, alpha, beta, rising, horizon, degree, fp_ctx=None):
    """The first time before `horizon` at which one of the rising edge functions
    g_k(t) = g0_k + alpha_k ic(t) + beta_k is(t) reaches zero, and which one (-1 if none does).

    All of them go one way only up to the horizon, so the largest of the rising ones is
    increasing and has one root at most. Steps of Halley's method on it (third order: two of
    them are usually enough), of Newton's if those leave the interval that holds the root, and
    halving that interval if both do. A point is done when the value is rounding, or when the
    step it is about to take leaves an error below rounding and no other edge is near; the
    points that are done drop out of the arrays when enough of them are.
    [n] and [3, n] -> tau [n], edge [n].
    """
    n = m.shape[0]
    eps = torch.finfo(m.dtype).eps
    tau, edge = horizon.clone(), torch.full((n,), -1, dtype=torch.long, device=m.device)
    rows = torch.arange(n, device=m.device)
    edges = torch.arange(3, device=m.device)[:, None]
    # where the parabola with the value, slope and curvature at zero crosses
    disc = alpha * alpha - 2 * (m * alpha + beta) * g0
    guess = torch.where(disc >= 0, -2 * g0 / (alpha + disc.clamp(min=0).sqrt()), -g0 / alpha)
    t = torch.where(rising, guess, math.inf).amin(0)
    t = torch.where(t < horizon, t, horizon)
    lo, hi = torch.zeros_like(t), horizon.clone()
    found, active, remaining = torch.zeros_like(t, dtype=torch.bool), torch.ones_like(t, dtype=torch.bool), n
    fp_thresh = -13.0 if m.dtype == torch.float32 else -14.0
    if fp_ctx is not None:
        use_fp, fp_row, fp_x0, fp_x1, fp_d, fp_a01, fp_a10, fp_c0, fp_c1, lam_star_d, x_star_d = fp_ctx
    for _ in range(_MAX_ITERATIONS):
        ec, es, ic, is_ = _pair(m, delta, t, 0, degree, det, known_doublings=_doublings(rho, t))
        g = g0 + alpha * ic + beta * is_
        fp_idx = None
        if fp_ctx is not None:
            fp_here = use_fp & (m * t <= fp_thresh)
            if bool(fp_here.any()):
                fp_idx = fp_here.nonzero().squeeze(1)
                r_f = fp_row[fp_idx]
                g_inf_f = -lam_star_d.index_select(0, r_f).T
                xs0_f, xs1_f = x_star_d.index_select(0, r_f).unbind(-1)
                dx0_f, dx1_f = fp_x0[fp_idx] - xs0_f, fp_x1[fp_idx] - xs1_f
                bx0_f = fp_d[fp_idx] * dx0_f + fp_a01[fp_idx] * dx1_f
                bx1_f = fp_a10[fp_idx] * dx0_f - fp_d[fp_idx] * dx1_f
                c0_f, c1_f = fp_c0[:, fp_idx], fp_c1[:, fp_idx]
                fp_p_f = -(c0_f * dx0_f + c1_f * dx1_f)
                fp_q_f = -(c0_f * bx0_f + c1_f * bx1_f)
                g_fp = g_inf_f + fp_p_f * ec[fp_idx] + fp_q_f * es[fp_idx]
                g = g.index_copy(1, fp_idx, g_fp)
        slopes = alpha * ec + beta * es
        top, k = torch.where(rising, g, -math.inf).max(0)
        k = k[None]
        alpha_k, beta_k = alpha.gather(0, k)[0], beta.gather(0, k)[0]
        slope = slopes.gather(0, k)[0]
        curve = alpha_k * (m * ec + delta * es) + beta_k * (ec + m * es)
        above = (top > 0) | ((top == 0) & (slope > 0))
        found = found | above
        hi, lo = torch.where(above, t, hi), torch.where(above, lo, t)
        missing = ~found & (t >= horizon)
        # Halley's step is Newton's over 1 + step * curvature / (2 slope); where that factor is
        # far from 1 the slope is nearly lost (the function is about to turn) and it would stall
        step = -top / slope
        factor = 1 + 0.5 * step * curve / slope
        new = t + torch.where((factor > 0.5) & (factor < 2), step / factor, step)
        inside = (slope > 0) & (new > lo) & (new < hi)
        new = torch.where(inside, new, torch.where(found, 0.5 * (lo + hi), horizon))
        jump = new - t
        tight = 4 * eps * hi
        scale = g0.gather(0, k)[0].abs() + (alpha_k * ic).abs() + (beta_k * is_).abs()
        if fp_idx is not None:
            kf = k[:, fp_idx]
            scale_fp = (
                g_inf_f.gather(0, kf)[0].abs()
                + (fp_p_f.gather(0, kf)[0] * ec[fp_idx]).abs()
                + (fp_q_f.gather(0, kf)[0] * es[fp_idx]).abs()
            )
            scale = scale.index_copy(0, fp_idx, scale_fp)
        rounding = (slope > 0) & (top.abs() <= 4 * eps * scale)
        # what a step of third order leaves, and the other edges still below zero after it
        leaves = (curve * curve / (slope * slope) + rho * rho) * jump.abs() ** 3
        alone = torch.where(rising & (edges != k), g + slopes * jump, -math.inf).amax(0) < 0
        settled = rounding | (found & ((jump.abs() <= tight) | (hi - lo <= tight))) | (inside & alone & (leaves <= tight))
        finished = (settled | missing) & active
        ended = int(finished.sum())
        if ended:
            out = rows[finished]
            tau[out] = torch.where(settled, torch.where(rounding, t, new), horizon)[finished]
            edge[out] = torch.where(settled, k[0], -1)[finished]
            remaining -= ended
            if remaining == 0:
                return tau, edge
            active = active & ~finished
            if 4 * remaining <= 3 * rows.numel():
                keep = active.nonzero().squeeze(1)
                rows, m, delta, det, rho, horizon, lo, hi, found, new, active = (
                    each[keep] for each in (rows, m, delta, det, rho, horizon, lo, hi, found, new, active)
                )
                g0, alpha, beta, rising = (each[:, keep] for each in (g0, alpha, beta, rising))
                if fp_ctx is not None:
                    use_fp, fp_row, fp_x0, fp_x1, fp_d, fp_a01, fp_a10 = (
                        each[keep] for each in (use_fp, fp_row, fp_x0, fp_x1, fp_d, fp_a01, fp_a10)
                    )
                    fp_c0, fp_c1 = fp_c0[:, keep], fp_c1[:, keep]
        t = new
    # the interval that holds the root is as good as the iterations got
    rows, found, hi, horizon = rows[active], found[active], hi[active], horizon[active]
    tau[rows] = torch.where(found, hi, horizon)
    edge[rows] = torch.where(found, torch.where(rising, g, -math.inf).argmax(0)[active], -1)
    return tau, edge


@torch.no_grad()
def _exit(m, delta, rho, g0, alpha, beta, live, barred, left, degree, det=None, fp_ctx=None):
    """How long each point stays on its piece of trajectory and how the piece ends.

    The edge function k is g0_k + alpha_k ic(t) + beta_k is(t): negative inside the triangle,
    zero on the edge k, with derivative exp(m t) (alpha_k c(t) + beta_k s(t)) where c and s are
    the hyperbolic or the circular cosine and sine of t sqrt|delta| (the sine over sqrt|delta|).
    The piece lasts until the first of: an edge function reaching zero, any of them turning
    around, the time left. `live` are the edges with a triangle across; a `barred` one cannot be
    crossed on this piece.
    [n] and [3, n] -> tau [n], the edge crossed [n] (-1: none), the edge that turns [n] (-1: none).
    """
    if det is None:
        det = m * m - delta
    rising = live & ~barred & ((alpha > 0) | ((alpha == 0) & (beta > 0)))
    omega = delta.abs().sqrt()
    t0 = -alpha / beta
    r = omega * t0
    z = delta * t0 * t0
    series = t0 * (1 + z * (1 / 3 + z / 5))
    near = r.abs() < 1e-3
    spiral = delta < 0
    angle = torch.atan(r)
    angle = torch.where(angle > 0, angle, angle + math.pi)
    turn = torch.where(
        spiral,
        torch.where(near & (t0 > 0), series, angle / omega),
        torch.where(near, series, torch.atanh(r) / omega),
    )
    turns = torch.where(spiral, (alpha != 0) | (beta != 0), (t0 > 0) & (r < 1))
    turn = torch.where(turns & live & (turn > 0), turn, math.inf)
    first, which = turn.min(0)
    stops = first < left
    horizon = torch.where(stops, first, left)
    # a point on an edge and going out is across it already (only when time left > 0)
    moving = left > 0
    there = rising & (g0 >= 0) & moving
    instant = there.any(0)
    edge = torch.where(instant, there.to(torch.uint8).argmax(0), -1)
    tau = torch.where(instant, 0, horizon)
    # a monotone approach to a sink on or inside an edge (g_inf <= 0, no turning point) never crosses it
    if fp_ctx is not None:
        use_fp, fp_row, fp_x0, fp_x1, fp_d, fp_a01, fp_a10, fp_c0, fp_c1, lam_star_d, x_star_d = fp_ctx
        can_cross = rising & moving
        fp_only = use_fp.nonzero().squeeze(1)
        if fp_only.numel():
            g_inf_sub = -lam_star_d.index_select(0, fp_row[fp_only]).T
            can_cross = can_cross.clone()
            can_cross[:, fp_only] = can_cross[:, fp_only] & ~((g_inf_sub <= 0) & ~turns[:, fp_only])
    else:
        can_cross = rising & moving
    search = (~instant & can_cross.any(0)).nonzero().squeeze(1)
    if search.numel():
        pick = lambda each: each[..., search]
        if fp_ctx is not None:
            fp_sub = (
                use_fp[search], fp_row[search], fp_x0[search], fp_x1[search],
                fp_d[search], fp_a01[search], fp_a10[search], fp_c0[:, search], fp_c1[:, search],
                lam_star_d, x_star_d,
            )
        else:
            fp_sub = None
        tau[search], edge[search] = _first_root(
            pick(m), pick(delta), None if det is None else pick(det), pick(rho),
            pick(g0), pick(alpha), pick(beta), pick(can_cross), pick(horizon), degree,
            fp_ctx=fp_sub,
        )
    return tau, edge, torch.where(stops & (edge < 0), which, -1)


def _tri_inputs(x, table):
    shared = table.shape[0] > 1 and x.stride(0) == 0
    return (x[:1] if shared else x).contiguous(), table.contiguous()


class _TriangleKernel(torch.autograd.Function):
    """The exact flow of `triangle_flow`, run per point in compiled C++ / CUDA (`_kernels`):
    forward keeps only the outputs; backward replays each point's trajectory with O(1) stack
    checkpointing and computes the exact adjoint (including the implicit crossing-time derivative
    on `log_det`, with zero differentiation through root-finding)."""

    @staticmethod
    def forward(x, table, t_abs, lam_star, x_star, fp_valid, geometry, neighbours, n_cells, max_crossings):
        from . import _kernels

        x_in, table_in = _tri_inputs(x, table)
        y, log_det = _kernels.triangle_module(table.device, "autograd").triangle_flow(
            x_in, table_in, lam_star.contiguous(), x_star.contiguous(), fp_valid.contiguous(),
            geometry.contiguous(), neighbours.contiguous(), t_abs.contiguous(),
            n_cells[0], n_cells[1], max_crossings,
        )
        return y, log_det

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, table, t_abs, lam_star, x_star, fp_valid, geometry, neighbours, n_cells, max_crossings = inputs
        ctx.save_for_backward(x, table, t_abs, lam_star, x_star, fp_valid, geometry, neighbours)
        ctx.set_materialize_grads(False)
        ctx.options = (n_cells, max_crossings)

    @staticmethod
    @_no_graph("kernel")
    def backward(ctx, gy, gl):
        from . import _kernels

        x, table, t_abs, lam_star, x_star, fp_valid, geometry, neighbours = ctx.saved_tensors
        n_cells, max_crossings = ctx.options
        need_x, need_table, need_t = ctx.needs_input_grad[:3]
        has_gy, has_gl = gy is not None, gl is not None
        if (not has_gy and not has_gl) or not (need_x or need_table or need_t):
            return (None,) * 10
        tensors = [t for t in (gy, gl, x, table, t_abs) if t is not None]
        if any(torch._C._functorch.is_functorch_wrapped_tensor(a) for a in tensors):
            raise RuntimeError("gradient='kernel' has no gradients under the transforms of torch.func: use gradient='autograd' there")
        x_in, table_in = _tri_inputs(x, table)
        empty = table.new_empty(0)
        d_table, d_t, dx = _kernels.triangle_module(table.device, "autograd").triangle_back(
            x_in, table_in, lam_star.contiguous(), x_star.contiguous(), fp_valid.contiguous(),
            geometry.contiguous(), neighbours.contiguous(), t_abs.contiguous(),
            n_cells[0], n_cells[1], max_crossings,
            gy.contiguous() if has_gy else empty, has_gy,
            gl.contiguous() if has_gl else empty, has_gl,
            need_x, need_table, need_t,
        )
        if need_t and d_t.shape != t_abs.shape:
            d_t = d_t.sum(0, keepdim=True)
        return (
            dx if need_x else None,
            d_table if need_table else None,
            d_t if need_t else None,
            None, None, None, None, None, None, None,
        )


def triangle_flow(points, velocities, n_cells, t=1.0, max_crossings=None, gradient="autograd"):
    """The points after a time t along the field: its exact flow, triangle by triangle.

    points: [n_batch, n_points, 2], in the unit square.
    velocities: [n_batch, n_vertices, 2], at the vertices of `triangle_mesh(n_cells)`. The first
        component must vanish on the two sides where the first coordinate is 0 or 1, and the
        second on the other two.
    t: a number, or one time per batch element. triangle_flow(., t=-s) is the inverse of
        triangle_flow(., t=s), to rounding.
    max_crossings: pieces of trajectory a point may need (a triangle crossed, or a stretch up to
        where the trajectory turns with respect to an edge). By default a bound that grows with
        the speed, the time and the number of cells; reaching it raises an error.
    gradient: "autograd" (default, pure PyTorch tensor loop) or "kernel" (compiled per-point
        C++/CUDA kernel with O(1)-memory exact adjoint).
    Returns (image [n_batch, n_points, 2], log of the determinant of its Jacobian [n_batch,
    n_points]). Differentiable in points, velocities and t.
    """
    if gradient not in ("autograd", "kernel"):
        raise ValueError("gradient must be 'autograd' or 'kernel', got %r" % (gradient,))
    n_batch, n_points = points.shape[:2]
    dtype, device = points.dtype, points.device
    mesh = triangle_mesh(n_cells, dtype, device)
    degree = _DEGREE[dtype]
    t = _as_time(t, points, n_batch)
    signed_v = torch.where((t < 0).reshape(-1, 1, 1), -velocities, velocities)
    table = _affine(signed_v, mesh)
    if max_crossings is None:
        fastest, longest = torch.stack([velocities.detach().abs().amax(), t.detach().abs().amax()]).tolist()
        est = 32.0 * fastest * longest * max(n_cells)
        max_crossings = 64 + (int(min(est, 1e6)) if math.isfinite(est) else 0)

    if n_batch * n_points == 0:
        return points, points.new_zeros(n_batch, n_points)

    if gradient == "kernel":
        n_tri = mesh.triangles.shape[0]
        with torch.no_grad():
            lam_star, x_star, fp_valid = _fixed_points(signed_v.detach(), mesh)
        return _TriangleKernel.apply(
            points,
            table.reshape(n_batch, n_tri, 6),
            t.abs().reshape(-1),
            lam_star.reshape(n_batch, n_tri, 3),
            x_star.reshape(n_batch, n_tri, 2),
            fp_valid.reshape(n_batch, n_tri).to(torch.uint8),
            mesh.geometry,
            mesh.neighbours,
            mesh.n_cells,
            max_crossings,
        )

    # Fixed-point tables are computed lazily (detached for root-finding; differentiable only on the
    # few points that actually contract past fp_thresh).
    fp_thresh = -13.0 if dtype == torch.float32 else -14.0
    lam_star_d = x_star_d = fp_valid_d = None
    x_star_grad = None
    start = points.reshape(-1, 2)
    x0, x1 = start.unbind(-1)
    left = t.abs().expand(n_batch, n_points).reshape(-1)
    ids = torch.arange(start.shape[0], device=device)
    triangle = _locate(start.detach(), *n_cells)
    shift = (torch.arange(n_batch, device=device) * mesh.triangles.shape[0]).repeat_interleave(n_points)
    log_det = late = torch.zeros_like(x0)
    entry = flat = torch.full_like(ids, -1)
    stalled, bounced = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    edges = torch.arange(3, device=device)[:, None]
    tiny = 8 * torch.finfo(dtype).eps
    done = []

    for _ in range(max_crossings + 1):
        row = shift + triangle
        a00, a01, a10, a11, u0, u1 = table.index_select(0, row).unbind(-1)
        geometry = mesh.geometry.index_select(0, triangle).unbind(-1)
        neighbours = mesh.neighbours.index_select(0, triangle).T  # [3, n]
        c0, c1 = torch.stack(geometry[0:6:2]), torch.stack(geometry[1:6:2])  # [3, n]
        r0, r1 = geometry[6], geometry[7]
        d0, d1 = x0 - r0, x1 - r1
        v0, v1 = u0 + a00 * d0 + a01 * d1, u1 + a10 * d0 + a11 * d1
        m, d = 0.5 * (a00 + a11), 0.5 * (a00 - a11)
        delta = d * d + a01 * a10
        # What rounding can make of a zero counts as zero. A velocity within it is none: the
        # point is where the field vanishes (a vertex that does not move, say) and stays, when
        # an unstable field would otherwise blow the rounding up.
        with torch.no_grad():
            size0 = u0.abs() + (a00 * d0).abs() + (a01 * d1).abs()
            size1 = u1.abs() + (a10 * d0).abs() + (a11 * d1).abs()
            still = (v0.abs() <= tiny * size0) & (v1.abs() <= tiny * size1)
            need_fp_step = bool((m * left <= fp_thresh).any())
            det = (a00 * a11 - a01 * a10) if need_fp_step else None
            if need_fp_step and fp_valid_d is None:
                lam_star_d, x_star_d, fp_valid_d = _fixed_points(signed_v.detach(), mesh)
        v0, v1 = torch.where(still, v0 - v0.detach(), v0), torch.where(still, v1 - v1.detach(), v1)
        w0, w1 = d * v0 + a01 * v1, a10 * v0 - d * v1  # (A - m I) v

        with torch.no_grad():
            g0 = -(c0 * d0 + c1 * d1 + mesh.third)
            alpha, beta = -(c0 * v0 + c1 * v1), -(c0 * w0 + c1 * w1)
            # In the same way, a point within rounding of an edge is on the edge, and a slope or
            # a curvature within it is none. Otherwise a point that starts on a vertex, or that
            # runs along an edge, would be sent across by the sign of the rounding.
            near_v = tiny * (c0.abs() * size0 + c1.abs() * size1)
            near_w = tiny * (c0.abs() * (d.abs() * size0 + a01.abs() * size1) + c1.abs() * (a10.abs() * size0 + d.abs() * size1))
            # the edge a point came in through: it is on it, and not going out through it
            came = edges == entry
            g0 = torch.where(came | (g0 >= -tiny * ((c0 * d0).abs() + (c1 * d1).abs() + mesh.third)), 0, g0)
            seen = torch.where(came, alpha.clamp(max=0), alpha)
            seen = torch.where((seen.abs() <= near_v) | (edges == flat), 0, seen)
            curved = torch.where(beta.abs() <= near_w, 0, beta)
            # a point sent back at once through the edge it came in by stays on this side
            barred = came & bounced
            rho = m.abs() + delta.abs().sqrt()
            if need_fp_step:
                use_fp = fp_valid_d.index_select(0, row) & (m < 0) & (det > 0) & (m * left <= fp_thresh)
                need_fp_exit = bool(use_fp.any())
            else:
                use_fp = None
                need_fp_exit = False
            fp_ctx = (
                (use_fp, row, x0, x1, d, a01, a10, c0, c1, lam_star_d, x_star_d)
                if need_fp_exit
                else None
            )
            tau, edge, turning = _exit(
                m, delta, rho, g0, seen, curved, neighbours >= 0, barred, left, degree,
                det=det, fp_ctx=fp_ctx,
            )
            crossing = edge >= 0
            frozen = stalled > _AROUND  # going round a vertex at no time: the velocity there is rounding
            ending = (~crossing & (turning < 0)) | frozen
            across = edge.clamp(min=0)[None]
            doublings = _doublings(rho, torch.where(ending, left, tau))

        time = torch.where(ending, left, tau)
        time = torch.where(frozen, torch.zeros_like(time), time)
        # `det` above is detached (it only steers _exit); the step itself divides by it, so it
        # must carry the gradient here.
        det_g = (a00 * a11 - a01 * a10) if need_fp_step else None
        ec, es, ic, is_ = _pair(m, delta, time, 0, degree, det_g, known_doublings=doublings)
        x0_new, x1_new = x0 + ic * v0 + is_ * w0, x1 + ic * v1 + is_ * w1
        if need_fp_exit:
            fp_step = use_fp & (m.detach() * time.detach() <= fp_thresh) & ~still
            if bool(fp_step.any()):
                fp_idx = fp_step.nonzero().squeeze(1)
                n_tri = mesh.triangles.shape[0]
                b_f = row[fp_idx] // n_tri
                t_f = row[fp_idx] % n_tri
                verts_f = mesh.triangles[t_f]  # [k, 3]
                at_f = signed_v[b_f[:, None], verts_f]  # [k, 3, 2]
                v0_f, v1_f, v2_f = at_f[:, 0], at_f[:, 1], at_f[:, 2]
                cr0 = v1_f[:, 0] * v2_f[:, 1] - v1_f[:, 1] * v2_f[:, 0]
                cr1 = v2_f[:, 0] * v0_f[:, 1] - v2_f[:, 1] * v0_f[:, 0]
                cr2 = v0_f[:, 0] * v1_f[:, 1] - v0_f[:, 1] * v1_f[:, 0]
                den = cr0 + cr1 + cr2
                corners_f = mesh.vertices[verts_f]  # [k, 3, 2]
                xs_f = (cr0[:, None] * corners_f[:, 0] + cr1[:, None] * corners_f[:, 1] + cr2[:, None] * corners_f[:, 2]) / den[:, None]
                xs0, xs1 = xs_f.unbind(-1)
                dx0, dx1 = x0[fp_idx] - xs0, x1[fp_idx] - xs1
                bx0 = d[fp_idx] * dx0 + a01[fp_idx] * dx1
                bx1 = a10[fp_idx] * dx0 - d[fp_idx] * dx1
                x0_new = x0_new.index_copy(0, fp_idx, xs0 + ec[fp_idx] * dx0 + es[fp_idx] * bx0)
                x1_new = x1_new.index_copy(0, fp_idx, xs1 + ec[fp_idx] * dx1 + es[fp_idx] * bx1)
        x0, x1 = x0_new, x1_new
        # the moment of the crossing as a function of what is differentiated: the root of the
        # coordinate of the edge, which is zero there, over its slope
        zero = c0.gather(0, across)[0] * (x0 - r0) + c1.gather(0, across)[0] * (x1 - r1)
        slope = (alpha.gather(0, across)[0] * ec + beta.gather(0, across)[0] * es).detach()
        valid_cross = crossing & (slope > torch.finfo(dtype).eps)
        safe_slope = torch.where(valid_cross, slope, torch.ones_like(slope))
        moment = torch.where(valid_cross, (zero - zero.detach()) / safe_slope, torch.zeros_like(zero))
        log_det = log_det + 2 * m * (time + moment - late)

        with torch.no_grad():
            instant = crossing & (tau == 0)
            stalled, bounced = torch.where(instant, stalled + 1, 0), instant & (edge == entry)
            triangle = torch.where(crossing, neighbours.gather(0, across)[0], triangle)
            entry = torch.where(crossing, mesh.back[across[0]], -1)
            flat = torch.where(crossing, -1, turning)
        left, late = left - tau, moment
        if bool(ending.any()):
            done.append((ids[ending], torch.stack([x0, x1], -1)[ending], log_det[ending]))
            keep = (~ending).nonzero().squeeze(1)
            if keep.numel() == 0:
                break
            ids, shift, triangle, entry, flat, stalled, bounced, x0, x1, left, late, log_det = (
                each[keep] for each in (ids, shift, triangle, entry, flat, stalled, bounced, x0, x1, left, late, log_det)
            )
    else:
        raise RuntimeError(
            "%d points have not finished after %d pieces of trajectory; pass a larger max_crossings" % (ids.numel(), max_crossings)
        )

    ids = torch.cat([part[0] for part in done])
    order = torch.empty_like(ids)
    order[ids] = torch.arange(ids.numel(), device=device)
    y = torch.cat([part[1] for part in done])[order]
    log_det = torch.cat([part[2] for part in done])[order]
    inside = ((start >= 0) & (start <= 1)).all(-1, keepdim=True)
    y = torch.where(inside, y.clamp(0, 1), y)
    # the sides are kept: a point on one has that coordinate still, to the last digit
    side = (start == 0) | (start == 1)
    y = torch.where(side, y + (start - y).detach(), y)
    return y.reshape(n_batch, n_points, 2), log_det.reshape(n_batch, n_points)


def triangle_velocity(points, velocities, n_cells):
    """The field at the points [n_batch, n_points, 2]: [n_batch, n_points, 2]."""
    n_batch, n_points = points.shape[:2]
    mesh = triangle_mesh(n_cells, points.dtype, points.device)
    x = points.reshape(-1, 2)
    shift = (torch.arange(n_batch, device=points.device) * mesh.triangles.shape[0]).repeat_interleave(n_points)
    triangle = _locate(x.detach(), *n_cells)
    row = _affine(velocities, mesh).index_select(0, shift + triangle)
    away = (x - mesh.geometry.index_select(0, triangle)[:, 6:])[:, :, None]
    return (row[:, 4:] + (row[:, :4].reshape(-1, 2, 2) @ away)[:, :, 0]).reshape(n_batch, n_points, 2)


class TriangleWarp(nn.Module):
    """Bijections of a rectangle onto itself: the flow of a velocity field that is continuous
    and affine on each triangle of a mesh, followed exactly from triangle to triangle (see the
    module `diffwarp.triangle`). The inverse is the flow backwards and the determinant of the
    Jacobian is exact, both to rounding, with no step size to choose.

    n_cells: (n_0, n_1), the rectangles of the mesh along each axis; each one is four triangles.
    domain: ((lo, hi), (lo, hi)); the unit square by default. Velocities are in units of the
        sides of the rectangle.
    max_crossings: see `triangle_flow`.

    The parameters are the velocities at the vertices that are free: both components at the
    interior corners and at the centres, and the component along the side at the corners on a
    side. theta is [..., n_params], one row per map; points are [..., n_points, 2] with the same
    leading dimensions, or [n_points, 2], shared by all the maps. For an image [.., H, W] the
    first coordinate is the row.
    """

    def __init__(self, n_cells, domain=None, validate=True, max_crossings=None, gradient="autograd"):
        super().__init__()
        n_cells = tuple(int(n) for n in n_cells) if not isinstance(n_cells, int) else (n_cells,)
        if len(n_cells) != 2 or any(n < 1 for n in n_cells):
            raise ValueError("n_cells must be the cells along each of the two axes, at least 1 each, got %s" % (n_cells,))
        domain = ((0.0, 1.0), (0.0, 1.0)) if domain is None else tuple((float(lo), float(hi)) for lo, hi in domain)
        if len(domain) != 2 or not all(hi > lo for lo, hi in domain):
            raise ValueError("domain must be ((lo, hi), (lo, hi)) with hi > lo, got %s" % (domain,))
        if max_crossings is not None and (isinstance(max_crossings, bool) or not isinstance(max_crossings, int) or max_crossings < 1):
            raise ValueError("max_crossings must be a number of pieces, at least 1, got %r" % (max_crossings,))
        if gradient not in ("autograd", "kernel"):
            raise ValueError("gradient must be 'autograd' or 'kernel', got %r" % (gradient,))
        self.n_cells, self.n_dims, self.domain = n_cells, 2, domain
        self.validate, self.max_crossings, self.gradient = bool(validate), max_crossings, gradient
        n0, n1 = n_cells
        self._sizes = [(n0 - 1) * (n1 + 1), (n0 + 1) * (n1 - 1), 2 * n0 * n1]
        self.n_params = sum(self._sizes)
        self.n_vertices = (n0 + 1) * (n1 + 1) + n0 * n1

    def extra_repr(self):
        return "n_cells=%s, n_params=%d, gradient=%r, domain=%s" % (self.n_cells, self.n_params, self.gradient, self.domain)

    def identity_params(self, n_batch=1, dtype=torch.float32, device=None):
        """Parameters of the identity map: zeros. `n_batch` can be a tuple of leading dimensions."""
        lead = (n_batch,) if isinstance(n_batch, int) else tuple(n_batch)
        return torch.zeros(*lead, self.n_params, dtype=dtype, device=device)

    def grid(self, size, dtype=torch.float32, device=None):
        """The points of a regular grid with `size` points along each axis, ends included:
        [prod(size), 2], the first axis the slowest, as the pixels of an image are stored."""
        if len(size) != 2:
            raise ValueError("size must have 2 numbers, got %s" % (tuple(size),))
        axes = [torch.linspace(lo, hi, n, dtype=dtype, device=device) for (lo, hi), n in zip(self.domain, size)]
        return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)

    def vertices(self, dtype=torch.float32, device=None):
        """The vertices of the mesh in the domain, [n_vertices, 2], in the order of `velocities`."""
        unit = triangle_mesh(self.n_cells, dtype, device).vertices
        return unit.new_tensor([lo for lo, _ in self.domain]) + unit * unit.new_tensor([hi - lo for lo, hi in self.domain])

    def velocities(self, theta):
        """The velocity at the vertices of each row of parameters: [..., n_vertices, 2]."""
        n0, n1 = self.n_cells
        lead = theta.shape[:-1]
        first, second, centres = theta.split(self._sizes, -1)
        first = torch.nn.functional.pad(first.reshape(*lead, n0 - 1, n1 + 1), (0, 0, 1, 1))
        second = torch.nn.functional.pad(second.reshape(*lead, n0 + 1, n1 - 1), (1, 1))
        corners = torch.stack([first, second], -1).reshape(*lead, -1, 2)
        return torch.cat([corners, centres.reshape(*lead, -1, 2)], -2)

    def velocity(self, points, theta):
        """The velocity at the points, [..., n_points, 2]."""
        unit, velocities, lead = self._prepare(points, theta)
        return triangle_velocity(unit, velocities, self.n_cells).reshape(*lead, -1, 2)

    def forward(self, points, theta, t=1.0):
        """The images of the points. t is a number, or a tensor with one time per map."""
        return self._call(points, theta, t)[0]

    def forward_with_log_determinant(self, points, theta, t=1.0):
        """(images, log of the determinant of the Jacobian at each point [..., n_points])."""
        return self._call(points, theta, t)

    def inverse(self, points, theta, t=1.0):
        """The points whose images are `points`: the flow backwards."""
        return self._call(points, theta, t.neg() if torch.is_tensor(t) else -t)[0]

    def inverse_with_log_determinant(self, points, theta, t=1.0):
        """(preimages, log of the determinant of the Jacobian of the inverse)."""
        return self._call(points, theta, t.neg() if torch.is_tensor(t) else -t)

    def warp_image(self, image, theta, t=1.0, size=None, mode="bilinear"):
        """Images read at the warped positions: out(p) = image(w(p)).

        image: [n_batch, channels, H, W], covering the domain with its first and last samples on
            the sides.
        theta: [n_batch, n_params], one map per image.
        size: of the output; by default that of the input.
        """
        if image.dim() != 4:
            raise ValueError("image must be [n_batch, channels, H, W], got %s" % (tuple(image.shape),))
        size = tuple(image.shape[2:]) if size is None else tuple(size)
        y = self.forward(self.grid(size, image.dtype, image.device), theta, t)
        lo = y.new_tensor([lo for lo, _ in self.domain])
        side = y.new_tensor([hi - lo for lo, hi in self.domain])
        where = (2 * (y - lo) / side - 1).flip(-1).reshape(image.shape[0], *size, 2)  # the last axis first
        return torch.nn.functional.grid_sample(image, where, mode=mode, padding_mode="border", align_corners=True)

    def _call(self, points, theta, t):
        unit, velocities, lead = self._prepare(points, theta, t)
        if torch.is_tensor(t) and t.numel() > 1:
            t = t.expand(*lead, 1).reshape(-1, 1) if t.dim() == len(lead) + 1 else t.expand(lead).reshape(-1, 1)
        y, log_det = triangle_flow(unit, velocities, self.n_cells, t, self.max_crossings, self.gradient)
        lo = y.new_tensor([lo for lo, _ in self.domain])
        side = y.new_tensor([hi - lo for lo, hi in self.domain])
        return (lo + y * side).reshape(*lead, -1, 2), log_det.reshape(*lead, -1)

    def _prepare(self, points, theta, t=1.0):
        """(points in the unit square [n, n_points, 2], velocities [n, n_vertices, 2], leading dimensions)."""
        if self.validate:
            self._check(points, theta, t)
        lead = theta.shape[:-1]
        n = math.prod(lead)
        lo = points.new_tensor([lo for lo, _ in self.domain])
        side = points.new_tensor([hi - lo for lo, hi in self.domain])
        unit = (points - lo) / side
        unit = unit.expand(n, -1, -1) if unit.dim() == 2 else unit.expand(*lead, -1, -1).reshape(n, -1, 2)
        return unit, self.velocities(theta).reshape(n, -1, 2), lead

    def _check(self, points, theta, t):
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
        if points.dim() < 2 or points.shape[-1] != 2 or not fits:
            raise ValueError("points must be [n_points, 2] or %s + [n_points, 2], got %s" % (list(lead), tuple(points.shape)))
        if not (torch.isfinite(points).all() and torch.isfinite(theta).all()):
            raise ValueError("points and theta must be finite")
        lo = points.new_tensor([lo for lo, _ in self.domain])
        hi = points.new_tensor([hi for _, hi in self.domain])
        if not ((points >= lo) & (points <= hi)).all():
            raise ValueError("points must be in the rectangle %s" % (self.domain,))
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
