---
title: "Bases"
description: "nodal_basis, step_basis and basis_from_affine: the parameters of a velocity field."
---

<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->

What the parameters of a `CPAWarp` are: a basis is a matrix whose columns are velocity fields, and the parameters say how much of each. [Which parameters to optimise](../../learn/parameters/) shows the difference between the first two.

## The module `diffwarp.basis`

Bases of the space of continuous piecewise-affine velocity fields on nc cells.

A basis is a matrix `[nc + 1, d]`: its columns are fields given by their values at the vertices, and the parameters theta `[n_batch, d]` give the field V = theta @ basis.T.

## `nodal_basis`

```python
diffwarp.nodal_basis(
    n_cells,
    zero_boundary=True,
    dtype=torch.float32,
    periodic=False,
)
```

The parameters are the velocities at the vertices themselves.

With `zero_boundary` the two ends of the interval do not move, and the parameters are the velocities at the nc - 1 interior vertices. Without it there are nc + 1 parameters. With `periodic` the two ends are one point of a circle, with one velocity: there are nc parameters, and `zero_boundary` is not used. Its entries are 0 and 1, exact in any precision.

## `step_basis`

```python
diffwarp.step_basis(
    n_cells,
    zero_boundary=True,
    dtype=torch.float32,
    device=None,
    vertices=None,
    periodic=False,
)
```

Each parameter is a step of the field at one vertex, so it pushes everything on one side of that vertex one way. It is the default of `CPAWarp`: found by gradient descent, a warp is recovered much more often with these parameters than with the vertex velocities, which act locally (see benchmarks/recovery\_study.py). The fields are those of `nodal_basis`.

With `zero_boundary`, a ramp is subtracted from each step, so that the field vanishes at both ends: the nc - 1 parameters are the steps at the interior vertices. Without it, the first parameter is a constant field (a translation) and the other nc are the steps at vertices 1 to nc. With `periodic`, for the fields of a circle (the same velocity at both ends), the first parameter is a constant field, which turns the circle, and the other nc - 1 are the steps with their ramps; `zero_boundary` is not used.

- **`vertices`**: `[..., nc + 1]`, the coordinates of the vertices when the cells are not of equal width. The basis then depends on them: the ramp is linear in the coordinate, and each step is as high as the cell it climbs is wide (relative to the average width), so that a parameter gives a narrow cell the slope it gives a wide one. The result is `[..., nc + 1, n_params]`, in their precision and on their device; with cells of equal width it is the basis without `vertices`.

## `basis_from_affine`

```python
diffwarp.basis_from_affine(B, xmin=0.0, xmax=1.0, atol=1e-08)
```

Converts a basis written as affine coefficients per cell, B `[2 nc, d]` with rows (a\_0, b\_0, a\_1, b\_1, ...) and v(x) = a\_c x + b\_c, which is the layout of difw and libcpab.

Returns a float64 matrix `[nc + 1, d]`. Entries that are zero up to rounding are set to zero, so that a basis whose fields vanish at the ends keeps the ends exactly fixed. Raises ValueError if the fields of B are not continuous at the interior vertices.
