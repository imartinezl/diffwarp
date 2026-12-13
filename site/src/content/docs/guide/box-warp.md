---
title: "Images and volumes: BoxWarp"
description: "Bijections of a box in two or three dimensions, with an exact inverse and an exact Jacobian determinant."
---

`BoxWarp` maps a box onto itself, in two or three dimensions: a square for images and a cube for volumes. Its inverse and the determinant of its Jacobian are exact. [Two and three dimensions](../../learn/two-dimensions/) shows how it is built, with figures.

## A map of the square

```python
import torch
from diffwarp import BoxWarp

box = BoxWarp(n_cells=(8, 8), n_steps=2)        # a grid of 8 x 8 cells on the unit square; 126 parameters
weights = 0.03 * torch.randn(4, box.n_params)   # one map per row
points = box.grid((64, 48))                     # [64 * 48, 2]: the pixels of an image, shared by the batch

moved = box(points, weights)                    # [4, 3072, 2]
back = box.inverse(moved, weights)              # the points again, to rounding
moved, log_det = box.forward_with_log_determinant(points, weights)   # [4, 3072]
```

A point is a pair of coordinates. The first runs along the first axis of an image, its rows, and the second along its columns. `grid((64, 48))` gives the points in the order in which the pixels of a 64 × 48 image are stored.

`log_det` is the logarithm of the determinant of the Jacobian: how much the map changes the area around each point. It is exact and the determinant is always positive, so the map cannot fold.

## Images and volumes

```python
images = torch.randn(4, 3, 64, 48)              # [batch, channels, height, width]
warped = box.warp_image(images, weights)        # the images, read at the warped positions
small = box.warp_image(images, weights, size=(32, 24))   # another size for the output
```

`warp_image` reads each image where the map sends each pixel of the output, as `warp_signal` does with a signal: *out*(*p*) = *image*(*w*(*p*)).

Three numbers make a map of the cube:

```python
cube = BoxWarp(n_cells=(8, 8, 8))               # 1,701 parameters
volumes = torch.randn(2, 1, 16, 16, 16)         # [batch, channels, depth, height, width]
warped = cube.warp_image(volumes, cube.identity_params(2))
```

## The field and the map

The velocity field is given on the grid. Its component along each axis has a value at every vertex, is zero on the two faces across that axis, so that no point leaves the box, is linear along its own axis inside a cell and is interpolated linearly across the other axes.

The flow of such a field has no closed form. So the map is not that flow: it moves **one coordinate at a time**. On every line parallel to an axis, the component along that axis is a field of one variable, and its flow is the closed form of `CPAWarp`. A step moves the coordinates in turn and then again in the opposite order, and `n_steps` of them make the map. From that:

- The **inverse** is the same moves backwards: exact for any number of steps and any strength of the field, at the cost of the map.
- The **determinant** is the product of the derivatives of the moves: exact and positive.
- With **more steps** the map comes closer to the flow of the whole field: the distance falls by four when the steps double. Any number of steps gives a valid map.
- `t` is a **time**, as in `CPAWarp`, and `t=-1` is the inverse. But with a fixed number of steps, two halves of the time are the whole time with twice the steps, and not with the same ones.
- The map is continuous. Its first derivatives jump across the lines of the grid and their images; the determinant does not.

`n_steps` can also be given in a call: `box(points, weights, n_steps=8)`.

## What the parameters are

With the default, `basis="step"`, the parameters of a component are steps along its own axis, as in `CPAWarp`, and values at the vertices across the other axes. `basis="nodal"` makes them the values at the vertices. In the one fit that the library has measured, the two did about as well as each other.

`box.fields(weights)` gives the field of each map: a list with one tensor per component, with its values at the vertices.

## Faster, compiled

```python
box = BoxWarp(n_cells=(8, 8), n_steps=2, compiled=True)
```

A step is a few hundred tensor operations, each a pass over all the points. `compiled=True` runs the stages of a step through `torch.compile`, which fuses them into a few loops. The map and its gradients are the same to rounding. Gradients of gradients are then not available.

The first calls compile: 5 to 30 seconds for each kind of input (device, precision, number of dimensions, with or without gradients). So it pays for images and volumes that are used many times. With a few thousand points it is no faster on the CPU.

## How it compares

The usual way of integrating a velocity field on the pixels of an image is *scaling and squaring*. Measured on synthetic images ([Benchmarks](../../benchmarks/box-warp/) has the tables):

- A known deformation is recovered as well with `BoxWarp` as with scaling and squaring of the same field.
- The round trip of `BoxWarp` ends within the rounding of `float32`, 0.0001 pixels. That of scaling and squaring ends 0.02 to 1.2 pixels away, depending on the strength of the field.
- It pays for that in time. As plain tensor operations it is 2 to 13 times slower than scaling and squaring on the CPU. Compiled, it is between twice as slow and on a par.

:::caution[What has not been measured]
Real images, fitting in three dimensions, and `compiled=True` on any machine other than the one where it was developed.
:::

## Next

- [The flow on triangles: TriangleWarp](../triangle-warp/): the flow itself, in two dimensions.
- [`BoxWarp`](../../api/box-and-triangle/) in the reference.
