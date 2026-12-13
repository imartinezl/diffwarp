---
title: "The flow on triangles: TriangleWarp"
description: "The flow of a field that is affine on each triangle of a mesh, followed from triangle to triangle with no steps in time."
---

`TriangleWarp` is the flow of its velocity field, in two dimensions, with no steps in time. Where [`BoxWarp`](../box-warp/) builds another map out of one-dimensional flows, this one follows the flow itself.

## A flow of the square

```python
import torch
from diffwarp import TriangleWarp

mesh = TriangleWarp(n_cells=(8, 8))             # 8 x 8 squares, four triangles each; 254 parameters
speeds = 0.03 * torch.randn(4, mesh.n_params)   # one field per row: the velocities at the vertices
pixels = mesh.grid((64, 48))                    # [64 * 48, 2]

carried = mesh(pixels, speeds)                  # [4, 3072, 2]: where each point is after one unit of time
returned = mesh.inverse(carried, speeds)        # the flow run backwards: the points again
carried, log_area = mesh.forward_with_log_determinant(pixels, speeds)
halfway = mesh(pixels, speeds, t=0.5)           # half the time; half again from there is `carried`
```

`warp_image` reads an image at the warped positions, as in `BoxWarp`.

## The mesh and its parameters

Every cell of the grid is cut into four triangles around its centre. The field has a velocity at every vertex, the corners of the cells and their centres. It is affine inside each triangle and continuous across the edges, and it has no component across the sides of the square, so that no point leaves.

The parameters are those velocities: both components at the corners inside the square and at the centres, and the component along the side at the corners on a side. `mesh.vertices()` gives the coordinates of the vertices and `mesh.velocities(speeds)` the velocity of each map at each of them.

## How a point is followed

Inside a triangle the flow has a closed form, the exponential of a 2 × 2 matrix. The time at which the path leaves the triangle does not. It is the root of a function of one variable that is known in closed form, and so are the times at which that function turns. Between two of those the function goes one way only, and the root is found to rounding by a few steps of a root finder kept inside a bracket.

A point is followed in this way from triangle to triangle until its time is used up. From that:

- It is **the flow**, to rounding, and not an approximation with a number of steps. Two stretches of time are their sum, and the inverse is the flow backwards.
- The **logarithm of the determinant** is the divergence added along the path: the trace of each triangle times the time spent in it. It is exact, and the map cannot fold.
- The **gradients** with respect to the velocities, the points and the time are exact. The search for the roots is not differentiated.
- A point **costs** what the triangles that it crosses cost. The map is slower for a stronger field and for a finer mesh.
- The first derivatives of the map are continuous where a path crosses an edge. They are not defined at a point that stays on an edge or at a vertex where the field is zero: each triangle around it gives its own.

It is for the plane only. In three dimensions the times at which the function turns have no closed form.

## Cost and precision

It is the slowest map of the library. Measured on a 512 × 512 image with 16 × 16 cells ([Benchmarks](../../benchmarks/triangle-warp/) has the tables):

- On the CPU it takes 3 to 4 times what `BoxWarp` takes, and what 75 to 150 fixed steps of the same field would take.
- It is right to the rounding where 50 fixed steps are off by 0.015 to 0.5 pixels, and its round trip returns within thousandths of a pixel where theirs is off by up to a pixel.
- It runs as plain tensor operations only. On the Apple GPU it gains less than a factor of two.

In `float32` its accuracy falls with the strength of the field: a point that stays long in a triangle that contracts strongly loses digits.

:::caution[What has not been measured]
Nothing has been fitted with `TriangleWarp`, so whether its exactness changes a result is not known. With `BoxWarp`, in the one fit measured, exactness did not change how well the deformation was recovered.
:::

## Next

- [Images and volumes: BoxWarp](../box-warp/)
- [`TriangleWarp`](../../api/box-and-triangle/) in the reference.
