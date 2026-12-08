"""Bases of the space of continuous piecewise-affine velocity fields on nc cells.

A basis is a matrix [nc + 1, d]: its columns are fields given by their values at the vertices, and
the parameters theta [n_batch, d] give the field V = theta @ basis.T.
"""
import torch

__all__ = ["nodal_basis", "step_basis", "basis_from_affine"]


def nodal_basis(n_cells, zero_boundary=True, dtype=torch.float32, periodic=False):
    """The parameters are the velocities at the vertices themselves.

    With `zero_boundary` the two ends of the interval do not move, and the parameters are the
    velocities at the nc - 1 interior vertices. Without it there are nc + 1 parameters.
    With `periodic` the two ends are one point of a circle, with one velocity: there are nc
    parameters, and `zero_boundary` is not used.
    Its entries are 0 and 1, exact in any precision.
    """
    if n_cells < 1 or (zero_boundary and not periodic and n_cells < 2):
        raise ValueError("n_cells must be at least 1, and at least 2 with zero_boundary")
    if periodic:
        eye = torch.eye(n_cells, dtype=dtype)
        return torch.cat([eye, eye[:1]], 0)
    eye = torch.eye(n_cells + 1, dtype=dtype)
    return eye[:, 1:-1].clone() if zero_boundary else eye


def step_basis(n_cells, zero_boundary=True, dtype=torch.float32, device=None, vertices=None, periodic=False):
    """Each parameter is a step of the field at one vertex, so it pushes everything on one side
    of that vertex one way. It is the default of `CPAWarp`: found by gradient descent, a warp is
    recovered much more often with these parameters than with the vertex velocities, which act
    locally (see benchmarks/recovery_study.py). The fields are those of `nodal_basis`.

    With `zero_boundary`, a ramp is subtracted from each step, so that the field vanishes at both
    ends: the nc - 1 parameters are the steps at the interior vertices. Without it, the first
    parameter is a constant field (a translation) and the other nc are the steps at vertices 1 to
    nc. With `periodic`, for the fields of a circle (the same velocity at both ends), the first
    parameter is a constant field, which turns the circle, and the other nc - 1 are the steps with
    their ramps; `zero_boundary` is not used.

    vertices: [..., nc + 1], the coordinates of the vertices when the cells are not of equal
        width. The basis then depends on them: the ramp is linear in the coordinate, and each
        step is as high as the cell it climbs is wide (relative to the average width), so that
        a parameter gives a narrow cell the slope it gives a wide one. The result is
        [..., nc + 1, n_params], in their precision and on their device; with cells of equal
        width it is the basis without `vertices`.
    """
    if n_cells < 1 or (zero_boundary and not periodic and n_cells < 2):
        raise ValueError("n_cells must be at least 1, and at least 2 with zero_boundary")
    if vertices is not None:
        dtype, device = vertices.dtype, vertices.device
    k = torch.arange(n_cells + 1, dtype=dtype, device=device)[:, None]
    j = torch.arange(1, n_cells, dtype=dtype, device=device)[None, :]
    fixed_ends = zero_boundary or periodic
    if vertices is None:
        if fixed_ends:
            basis = (k >= j).to(dtype) - k / n_cells  # zero at both ends: k = 0, and k = n_cells where 1 - 1
        else:
            return (k >= k.T).to(dtype)  # ones on and below the diagonal: the first column is the constant
    else:
        first, last = vertices[..., :1], vertices[..., -1:]
        width = (vertices[..., 1:] - vertices[..., :-1]) * (n_cells / (last - first))  # of each cell, 1 on average
        if fixed_ends:
            ramp = ((vertices - first) / (last - first))[..., None]
            basis = ((k >= j).to(dtype) - ramp) * width[..., None, :-1]  # the step at vertex j climbs cell j - 1
        else:
            return (k >= k.T).to(dtype) * torch.cat([torch.ones_like(first), width], -1)[..., None, :]
    if periodic:
        return torch.cat([torch.ones(*basis.shape[:-1], 1, dtype=dtype, device=device), basis], -1)
    return basis


def basis_from_affine(B, xmin=0.0, xmax=1.0, atol=1e-8):
    """Converts a basis written as affine coefficients per cell, B [2 nc, d] with rows
    (a_0, b_0, a_1, b_1, ...) and v(x) = a_c x + b_c, which is the layout of difw and libcpab.

    Returns a float64 matrix [nc + 1, d]. Entries that are zero up to rounding are set to zero,
    so that a basis whose fields vanish at the ends keeps the ends exactly fixed.
    Raises ValueError if the fields of B are not continuous at the interior vertices.
    """
    B = torch.as_tensor(B, dtype=torch.float64)
    if B.dim() != 2 or B.shape[0] % 2:
        raise ValueError("B must be [2 nc, d], got %s" % (tuple(B.shape),))
    nc = B.shape[0] // 2
    a, b = B[0::2], B[1::2]  # [nc, d]
    vertices = torch.linspace(xmin, xmax, nc + 1, dtype=torch.float64)[:, None]
    from_left = a * vertices[1:] + b  # the cell on the left of vertices 1..nc
    from_right = a * vertices[:-1] + b  # the cell on the right of vertices 0..nc-1
    jump = (from_left[:-1] - from_right[1:]).abs().max() if nc > 1 else torch.zeros(())
    if jump > atol:
        raise ValueError("the fields of B are not continuous: they jump by %.3g at a vertex" % float(jump))
    basis = torch.cat([from_right, from_left[-1:]], 0)
    return torch.where(basis.abs() < 1e-14 * basis.abs().max(), torch.zeros_like(basis), basis)
