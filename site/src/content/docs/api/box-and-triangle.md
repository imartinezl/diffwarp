---
title: "Two and three dimensions"
description: "BoxWarp and TriangleWarp, and the functions under them."
---

<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->

Maps of a square or of a box onto itself. They are not `Warp`s: their points have two or three coordinates, and what a `Warp` calls the log-derivative is here the logarithm of the determinant of the Jacobian.

## The module `diffwarp.box`

Bijections of a box in two or three dimensions, built from the closed-form flow of one.

The velocity field lives on a grid of boxes that covers the unit box. Its component k is linear along the axis k inside every box and interpolated linearly across the other axes, so on any line parallel to the axis k it is a continuous piecewise-affine field of one variable: the kind of field whose flow has a closed form. It vanishes on the two faces across its axis, so no point leaves.

`box_flow` moves one coordinate at a time. Each sub-step is the exact flow of the field that has only that component: it is undone exactly by the same sub-step with the time negated, and the determinant of its Jacobian is the derivative of a flow of one variable, which is positive and known. The composition is therefore a bijection of the box onto itself with an exact, positive Jacobian determinant, for any number of steps and any strength of the field. It is the flow of a field that changes along the integration (one component at a time), and with more steps it converges, with order 2, to the flow of the whole field.

Unlike `functional.cpa_flow`, where many points share one field and the route of all of them is found with a running sum over the cells, here every point has its own field (it depends on its other coordinates), so each one walks only through the cells it crosses: `axis_flow` loops as many times as cells the farthest-travelling point can enter. A sub-step is four stages of plain tensor operations (where the points are, their own cell, one more cell, the last stretch), which `compiled=True` runs through `torch.compile`.

The map is continuous with a continuous inverse, and smooth inside the pieces cut by the grid lines and their images; across those its first derivatives jump (the determinant does not).

## `BoxWarp`

```python
diffwarp.BoxWarp(
    n_cells,
    n_steps=1,
    basis='step',
    domain=None,
    validate=True,
    compiled=False,
)
```

Bijections of a box in d dimensions onto itself, with exact inverse and Jacobian determinant: the flow of a velocity field given on a grid, integrated one coordinate at a time, each one in closed form (see the module `diffwarp.box`).

- **`n_cells`**: the cells of the grid along each axis, such as (16, 16) or (8, 8, 8). Each is at least 2.
- **`n_steps`**: symmetric steps of the splitting. Any number gives a bijection with an exact inverse; more of them bring it closer to the flow of the whole field (the error falls by 4 when they double) and cost proportionally more. The calls can override it.
- **`basis`**: what the parameters are along the axis of each component. `"step"` (the default, as in `CPAWarp`): steps of the component at the interior vertices of its axis, each pushing everything on one side of a vertex one way. `"nodal"`: the values at the vertices. Across the other axes the parameters are values at the vertices in both cases.
- **`domain`**: ((lo, hi), ...) along each axis; the unit box by default. Velocities are in units of the side of the box.
- **`compiled`**: run the stages of the map through `torch.compile`. The same map to rounding, several times faster, after a first call that takes seconds (and again when the kind of input changes: device, precision, with or without gradients, number of dimensions). Gradients of gradients are then not available.

theta is `[..., n_params]`, one row per map; points are `[..., n_points, d]` with the same leading dimensions, or `[n_points, d]`, shared by all the maps. The coordinate k of a point runs along the axis k: for an image `[.., H, W]` the first coordinate is the row.

### `BoxWarp.identity_params`

```python
BoxWarp.identity_params(n_batch=1, dtype=torch.float32, device=None)
```

Parameters of the identity map: zeros. `n_batch` can be a tuple of leading dimensions.

### `BoxWarp.grid`

```python
BoxWarp.grid(size, dtype=torch.float32, device=None)
```

The points of a regular grid with `size` points along each axis, ends included: `[prod(size), d]`, the first axis the slowest, as the pixels of an image are stored.

### `BoxWarp.fields`

```python
BoxWarp.fields(theta)
```

The field of each row of parameters: its d components at the vertices of the grid, each `[..., n_0 + 1, ..., n_{d-1} + 1]`.

### `BoxWarp.velocity`

```python
BoxWarp.velocity(points, theta)
```

The velocity at the points, `[..., n_points, d]`.

### `BoxWarp.forward`

```python
BoxWarp.forward(points, theta, t=1.0, n_steps=None)
```

The images of the points. t is a number, or a tensor with one time per map.

### `BoxWarp.forward_with_log_determinant`

```python
BoxWarp.forward_with_log_determinant(points, theta, t=1.0, n_steps=None)
```

(images, log of the determinant of the Jacobian at each point `[..., n_points]`), the second one exact: the sum of the log-derivatives of the flows of one variable.

### `BoxWarp.inverse`

```python
BoxWarp.inverse(points, theta, t=1.0, n_steps=None)
```

The points whose images are `points`: the same sub-steps backwards, each undone exactly.

### `BoxWarp.inverse_with_log_determinant`

```python
BoxWarp.inverse_with_log_determinant(points, theta, t=1.0, n_steps=None)
```

(preimages, log of the determinant of the Jacobian of the inverse).

### `BoxWarp.warp_image`

```python
BoxWarp.warp_image(
    image,
    theta,
    t=1.0,
    n_steps=None,
    size=None,
    mode='bilinear',
)
```

Images read at the warped positions: out(p) = image(w(p)).

- **`image`**: `[n_batch, channels, H, W]` or `[n_batch, channels, D, H, W]`, covering the domain with its first and last samples on the faces.
- **`theta`**: `[n_batch, n_params]`, one map per image.
- **`size`**: of the output; by default that of the input.

## `axis_flow`

```python
diffwarp.box.axis_flow(points, U, axis, t=1.0, compiled=False)
```

Exact flow, for a time t, of the field whose only component is U along `axis`.

- **`points`**: `[n_batch, n_points, d]`, in the unit box.
- **`U`**: `[n_batch, n_0 + 1, ..., n_{d-1} + 1]`, the component at the vertices of the grid, indexed in the order of the coordinates. It must vanish on the two faces across `axis`.
- **`t`**: a number, or one time per batch element; negative times give the inverse.

Returns (the coordinate `axis` of the image `[n_batch, n_points]`, the logarithm of its derivative with respect to that coordinate `[n_batch, n_points]`); the other coordinates do not change. Differentiable in points, U and t. `compiled`: see `box_flow`.

## `box_flow`

```python
diffwarp.box.box_flow(points, fields, t=1.0, n_steps=1, compiled=False)
```

The points after `n_steps` symmetric steps, one coordinate at a time, along the field.

- **`points`**: `[n_batch, n_points, d]`, in the unit box.
- **`fields`**: the d components of the velocity at the vertices, each `[n_batch, n_0 + 1, ..., n_{d-1} + 1]`; the component k must vanish on the two faces across the axis k.
- **`t`**: a number, or one time per batch element. box\_flow(., t=-s) is the exact inverse of box\_flow(., t=s) for the same n\_steps.
- **`compiled`**: run every stage of a sub-step through `torch.compile`, which fuses its operations: several times faster after a first call that takes seconds (see `BoxWarp`).

Returns (image `[n_batch, n_points, d]`, log of the determinant of its Jacobian `[n_batch, n_points]`).

## `box_velocity`

```python
diffwarp.box.box_velocity(points, fields)
```

The whole field at the points `[n_batch, n_points, d]`: `[n_batch, n_points, d]`.

## `split_schedule`

```python
diffwarp.box.split_schedule(n_dims, n_steps)
```

`[(axis, fraction of the time), ...]` of `n_steps` symmetric steps over `n_dims` axes: half a step along every axis but the last, a whole one along the last, and the halves again in reverse order. Neighbouring sub-steps along the same axis are merged, which is exact.

## The module `diffwarp.triangle`

Bijections of a rectangle: the exact flow of a field that is affine on each triangle of a mesh.

The unit square is cut into n\_0 x n\_1 rectangles and each of them into four triangles around its centre. The velocity is given at the vertices (the corners of the rectangles and their centres) and interpolated linearly inside each triangle, so it is continuous and affine on each piece; its component across the boundary vanishes there, so no point leaves the square.

Inside a triangle the velocity is v(x) = u + A (x - r) and the trajectory has a closed form, x(s) = x + (integral of exp(w A) for w from 0 to s) v(x). `triangle_flow` follows each point from triangle to triangle. The moment a point leaves a triangle through an edge is a root of a scalar function of the time, a combination of 1 and of the two exponentials of the eigenvalues of A, which has no closed form. What does have one, in two dimensions, are the moments at which that function turns around (three cases, by the sign of the discriminant of A); between two of them it goes one way only, so the first crossing is the one root of an increasing function in a known interval, found with a few steps of Halley's or Newton's method kept inside it. Nothing is discretised in time: the result is the flow of the field up to rounding, the flow backwards (the opposite field) undoes it to rounding, and the logarithm of the determinant of its Jacobian is the sum of the divergence of each triangle times the time spent in it.

Gradients do not go through the search of the roots. The velocity is continuous across the edges, so the position reached does not depend, to first order, on the moments of the crossings: they are constants for the positions. The time spent in each triangle does depend on them, and the determinant with it; that dependence is the one of a root on its equation.

Points on a vertex or on an edge, and trajectories that touch an edge or run along it, are where the sign of a rounding error would decide which triangle a point is in. There, what is within rounding of zero is taken as zero and the next term decides: the slope across the edge, and if there is none the curvature. At a vertex that does not move the determinant has one value for each triangle around it, and the one returned is that of the triangle the point was found in.

In three dimensions the turning moments have no closed form (three exponentials), so this is for the plane only.

## `TriangleWarp`

```python
diffwarp.TriangleWarp(
    n_cells,
    domain=None,
    validate=True,
    max_crossings=None,
)
```

Bijections of a rectangle onto itself: the flow of a velocity field that is continuous and affine on each triangle of a mesh, followed exactly from triangle to triangle (see the module `diffwarp.triangle`). The inverse is the flow backwards and the determinant of the Jacobian is exact, both to rounding, with no step size to choose.

- **`n_cells`**: (n\_0, n\_1), the rectangles of the mesh along each axis; each one is four triangles.
- **`domain`**: ((lo, hi), (lo, hi)); the unit square by default. Velocities are in units of the sides of the rectangle.
- **`max_crossings`**: see `triangle_flow`.

The parameters are the velocities at the vertices that are free: both components at the interior corners and at the centres, and the component along the side at the corners on a side. theta is `[..., n_params]`, one row per map; points are `[..., n_points, 2]` with the same leading dimensions, or `[n_points, 2]`, shared by all the maps. For an image `[.., H, W]` the first coordinate is the row.

### `TriangleWarp.identity_params`

```python
TriangleWarp.identity_params(
    n_batch=1,
    dtype=torch.float32,
    device=None,
)
```

Parameters of the identity map: zeros. `n_batch` can be a tuple of leading dimensions.

### `TriangleWarp.grid`

```python
TriangleWarp.grid(size, dtype=torch.float32, device=None)
```

The points of a regular grid with `size` points along each axis, ends included: `[prod(size), 2]`, the first axis the slowest, as the pixels of an image are stored.

### `TriangleWarp.vertices`

```python
TriangleWarp.vertices(dtype=torch.float32, device=None)
```

The vertices of the mesh in the domain, `[n_vertices, 2]`, in the order of `velocities`.

### `TriangleWarp.velocities`

```python
TriangleWarp.velocities(theta)
```

The velocity at the vertices of each row of parameters: `[..., n_vertices, 2]`.

### `TriangleWarp.velocity`

```python
TriangleWarp.velocity(points, theta)
```

The velocity at the points, `[..., n_points, 2]`.

### `TriangleWarp.forward`

```python
TriangleWarp.forward(points, theta, t=1.0)
```

The images of the points. t is a number, or a tensor with one time per map.

### `TriangleWarp.forward_with_log_determinant`

```python
TriangleWarp.forward_with_log_determinant(points, theta, t=1.0)
```

(images, log of the determinant of the Jacobian at each point `[..., n_points]`).

### `TriangleWarp.inverse`

```python
TriangleWarp.inverse(points, theta, t=1.0)
```

The points whose images are `points`: the flow backwards.

### `TriangleWarp.inverse_with_log_determinant`

```python
TriangleWarp.inverse_with_log_determinant(points, theta, t=1.0)
```

(preimages, log of the determinant of the Jacobian of the inverse).

### `TriangleWarp.warp_image`

```python
TriangleWarp.warp_image(image, theta, t=1.0, size=None, mode='bilinear')
```

Images read at the warped positions: out(p) = image(w(p)).

- **`image`**: `[n_batch, channels, H, W]`, covering the domain with its first and last samples on the sides.
- **`theta`**: `[n_batch, n_params]`, one map per image.
- **`size`**: of the output; by default that of the input.

## `triangle_flow`

```python
diffwarp.triangle.triangle_flow(
    points,
    velocities,
    n_cells,
    t=1.0,
    max_crossings=None,
)
```

The points after a time t along the field: its exact flow, triangle by triangle.

- **`points`**: `[n_batch, n_points, 2]`, in the unit square.
- **`velocities`**: `[n_batch, n_vertices, 2]`, at the vertices of `triangle_mesh(n_cells)`. The first component must vanish on the two sides where the first coordinate is 0 or 1, and the second on the other two.
- **`t`**: a number, or one time per batch element. triangle\_flow(., t=-s) is the inverse of triangle\_flow(., t=s), to rounding.
- **`max_crossings`**: pieces of trajectory a point may need (a triangle crossed, or a stretch up to where the trajectory turns with respect to an edge). By default a bound that grows with the speed, the time and the number of cells; reaching it raises an error.

Returns (image `[n_batch, n_points, 2]`, log of the determinant of its Jacobian `[n_batch, n_points]`). Differentiable in points, velocities and t.

## `triangle_mesh`

```python
diffwarp.triangle.triangle_mesh(
    n_cells,
    dtype=torch.float64,
    device=None,
)
```

The mesh of the unit square with `n_cells` = (n\_0, n\_1) rectangles, four triangles each.

vertices `[n_vertices, 2]`: the (n\_0 + 1)(n\_1 + 1) corners, the first index the slowest, and then the n\_0 n\_1 centres. triangles `[n_triangles, 3]`: the vertices of each; the third is the centre of its rectangle. The triangles of the rectangle (i, j) are 4 (i n\_1 + j) + (0, 1, 2, 3): the ones on its sides second coordinate low, first high, second high, first low. neighbours `[n_triangles, 3]`: the triangle across the edge k, the one opposite the vertex k; -1 on the boundary. geometry `[n_triangles, 8]`: three pairs (c\_0, c\_1), one per vertex k, and the centre r. The barycentric coordinate k at x, zero on the edge k and positive inside, is c\_0 (x\_0 - r\_0) + c\_1 (x\_1 - r\_1), plus 1 for the third.

## `triangle_velocity`

```python
diffwarp.triangle.triangle_velocity(points, velocities, n_cells)
```

The field at the points `[n_batch, n_points, 2]`: `[n_batch, n_points, 2]`.

## The module `diffwarp.simplex`

Maps of a rectangle or of a box: a field that is affine on each triangle or tetrahedron of a mesh, integrated with fixed steps, as libcpab and FG-CPAB do.

In two dimensions the unit square is cut into n\_0 x n\_1 rectangles and each of them into four triangles around its centre: the mesh of `TriangleWarp`. In three, the unit cube is cut into n\_0 x n\_1 x n\_2 boxes and each of them into five tetrahedra: one in the middle, on four corners no two of which share an edge, and one on each of the other four corners. The corners that are cut off alternate from a box to the next, so that the diagonals of the faces agree. These are the meshes of libcpab and FG-CPAB. The velocity is given at the vertices and interpolated linearly inside each piece, so it is continuous and affine on each piece; its component across the boundary vanishes there.

The time is cut into `n_steps` equal steps. In each one a point moves with the map of the piece it is in when the step starts, as if it did not leave it during the step: the exact flow of the affine field of that piece for the length of the step (`step="exp"`, what libcpab and FG-CPAB do), or its expansion to second order in the length of the step, which is a midpoint step (`step="midpoint"`). The first is exact for a point that stays in its piece, and both are off by the square of the step where a point changes piece: the error of the map falls by four when the steps double. `TriangleWarp` follows the same field in the plane with no steps.

The map of a step is the same for all the points of a piece: x -> x + D (x - o) + p, with o a corner of the box of the piece. `_steps` computes D and p for every piece with tensor operations; they are small, so their gradients are those of autograd. What is left is to take the steps: with `gradient="autograd"`, a loop of tensor operations over all the points, which keeps every step for the backward pass; with `gradient="kernel"`, one compiled function per point (`_kernels`: C++ on the CPU, CUDA on an NVIDIA GPU), which keeps nothing: in the backward pass each point goes through its steps again, then back through them, and adds to the sums of each piece it was in. The gradients are, in both, those of the steps that are taken: the derivative of the map that is computed and not an approximation to that of the flow.

That map is not continuous, in the points or in the parameters. The maps of two pieces that share a side agree on it to first order in the step and no further, so the end of a trajectory jumps, by something of the order of the square of the step, when one of its steps starts on the other side. The gradients are those on each side of a jump and have no term for it.

There is no logarithm of the determinant here. Summed over the steps it converges to that of the flow, but its gradient does not: it misses what the crossings of the pieces give (`analisis/extension_2d_3d.md` of the project has the measurement). `BoxWarp` and `TriangleWarp` have an exact one.

A step can leave a point outside the square or the cube; it then moves with the map of the piece next to it, and so does any point given outside. With short steps it is out by something of the order of the square of the step, and it comes back. With steps that are long for the field it may not: outside, the field of a piece keeps growing with the distance, and it can carry the point away, to outputs that are far from the domain or not finite. What counts is the length of a step times the largest sum of a row of the Jacobian of the field in a piece (the change of the velocity per unit of length): under 0.2 no point ended outside in the trials, near 1 a few in ten thousand did, by 1e-3 at most, and from 2 on some ended farther than the side of the domain. More steps, or a weaker field, bring it down; `TriangleWarp` and `BoxWarp` follow the field exactly and have no such limit.

## `SimplexWarp`

```python
diffwarp.SimplexWarp(
    n_cells,
    n_steps=50,
    step='exp',
    gradient='autograd',
    domain=None,
    validate=True,
)
```

Maps of a rectangle or of a box: the flow of a velocity field that is continuous and affine on each triangle (two dimensions) or tetrahedron (three) of a mesh, integrated with fixed steps, as libcpab and FG-CPAB do (see the module `diffwarp.simplex`). The map is close to a bijection, not one: its inverse is the same number of steps backwards, which undoes it up to the error of the steps, and it has no determinant of the Jacobian.

- **`n_cells`**: (n\_0, n\_1) or (n\_0, n\_1, n\_2), the boxes of the mesh along each axis; each one is four triangles or five tetrahedra.
- **`n_steps`**: the steps the time is cut into. The error falls by four when they double, and the cost doubles. They have to be short for the field: the time of a step by the largest change of the velocity per unit of length well under 1, or points can leave the domain and not come back (see the module).
- **`step`**: `"exp"`, the exact flow of the piece where a point starts each step (the default), or `"midpoint"`, its expansion to second order, which is cheaper to prepare.
- **`gradient`**: `"autograd"` takes the steps with tensor operations, on any device, and keeps all of them for the backward pass. `"kernel"` takes them in a compiled function, one point at a time, and its gradients are those of the same steps, to rounding. It keeps nothing of the size of the points but the outputs; the table of the steps, one row per piece and per map, is what grows with the mesh. It is compiled the first time it is used (a C++ compiler and `ninja` are needed, and `nvcc` for an NVIDIA GPU), takes 256 steps at most, gives first derivatives only, not under the transforms of `torch.func`, and there is none for the GPU of Apple.
- **`domain`**: ((lo, hi), ...) along each axis; the unit square or cube by default. Velocities are in units of its sides.

The parameters are the velocities at the vertices that are free: every component at the vertices inside, the components along the border at those on it, and in two dimensions both at the centres of the rectangles. With the same parameters, in two dimensions, the field is that of `TriangleWarp`. theta is `[..., n_params]`, one row per map; points are `[..., n_points, d]` with the same leading dimensions, or `[n_points, d]`, shared by all the maps. For an image `[.., H, W]` the first coordinate is the row.

### `SimplexWarp.identity_params`

```python
SimplexWarp.identity_params(n_batch=1, dtype=torch.float32, device=None)
```

Parameters of the identity map: zeros. `n_batch` can be a tuple of leading dimensions.

### `SimplexWarp.grid`

```python
SimplexWarp.grid(size, dtype=torch.float32, device=None)
```

The points of a regular grid with `size` points along each axis, ends included: `[prod(size), d]`, the first axis the slowest, as the pixels of an image are stored.

### `SimplexWarp.vertices`

```python
SimplexWarp.vertices(dtype=torch.float32, device=None)
```

The vertices of the mesh in the domain, `[n_vertices, d]`, in the order of `velocities`.

### `SimplexWarp.velocities`

```python
SimplexWarp.velocities(theta)
```

The velocity at the vertices of each row of parameters: `[..., n_vertices, d]`.

### `SimplexWarp.velocity`

```python
SimplexWarp.velocity(points, theta)
```

The velocity at the points, `[..., n_points, d]`.

### `SimplexWarp.forward`

```python
SimplexWarp.forward(points, theta, t=1.0)
```

The images of the points. t is a number, or a tensor with one time per map.

### `SimplexWarp.inverse`

```python
SimplexWarp.inverse(points, theta, t=1.0)
```

Where the points come from, up to the error of the steps: the same steps backwards.

### `SimplexWarp.warp_image`

```python
SimplexWarp.warp_image(image, theta, t=1.0, size=None, mode='bilinear')
```

Images read at the warped positions: out(p) = image(w(p)).

- **`image`**: `[n_batch, channels, H, W]` or `[n_batch, channels, D, H, W]`, covering the domain with its first and last samples on the faces.
- **`theta`**: `[n_batch, n_params]`, one map per image.
- **`size`**: of the output; by default that of the input.

## `simplex_flow`

```python
diffwarp.simplex.simplex_flow(
    points,
    velocities,
    n_cells,
    t=1.0,
    n_steps=50,
    step='exp',
    gradient='autograd',
)
```

Where the fixed steps take each point.

- **`points`**: `[n_batch, n_points, d]`, d = 2 or 3, in the unit square or cube.
- **`velocities`**: `[n_batch, n_vertices, d]`, at the vertices of `simplex_mesh(n_cells)`, in sides of the square or the cube per unit of time.
- **`t`**: the time of the flow, a number or `[n_batch, 1]`; a negative one goes backwards, which undoes the map up to the error of the steps.
- **`n_steps`, `step`, `gradient`**: see `SimplexWarp`.

Returns `[n_batch, n_points, d]`. Differentiable in the points, the velocities and the time.

## `simplex_mesh`

```python
diffwarp.simplex.simplex_mesh(n_cells, dtype=torch.float64, device=None)
```

The mesh of the unit square, `n_cells` = (n\_0, n\_1), or of the unit cube, (n\_0, n\_1, n\_2).

vertices `[n_vertices, d]`: the corners of the boxes, the first index the slowest, and in two dimensions the centres of the rectangles after them. cells `[n_pieces, d + 1]`: the vertices of each triangle or tetrahedron. Those of the box (i, j) or (i, j, k) come together, the boxes in the order of the corners: four triangles (those on the sides second coordinate low, first high, second high, first low), or five tetrahedra (the one in the middle, then those on the corners that are cut off). slopes `[n_pieces, d + 1, d]`: the gradient of the barycentric coordinate of each vertex. at\_corner `[n_pieces, d + 1]`: the barycentric coordinates, in the piece, of the lowest corner of its box, which is outside most pieces: the field of a piece there is what its affine expression gives.

## `simplex_velocity`

```python
diffwarp.simplex.simplex_velocity(points, velocities, n_cells)
```

The field at the points `[n_batch, n_points, d]`: `[n_batch, n_points, d]`.
