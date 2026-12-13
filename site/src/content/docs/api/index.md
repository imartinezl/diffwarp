---
title: "API reference"
description: "Every public class and function of diffwarp, generated from the docstrings of the library."
---

<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->

Every public class and function of diffwarp 0.0.1, with its arguments. These pages are generated from the docstrings of the library, so they say what the code says. For an introduction, start with [Learn](../learn/what-is-a-warp/) or the [Quickstart](../guide/quickstart/).

## [Warps in one dimension](./warps/)

| | |
|---|---|
| [`Warp`](./warps/#warp) | Interface of a family of increasing maps y = w(x; params) of the interval `domain`. |
| [`CPAWarp`](./warps/#cpawarp) | Flows of continuous piecewise-affine (CPA) velocity fields, integrated in closed form. |
| [`NumericCPAWarp`](./warps/#numericcpawarp) | The fields of `CPAWarp`, integrated numerically with `n_steps` fixed steps of `method` (`"rk4"` or `"euler"`) instead of in closed form. |
| [`PiecewiseLinearWarp`](./warps/#piecewiselinearwarp) | Increasing piecewise-linear maps of the domain onto itself, with knots equally spaced. |
| [`RationalQuadraticWarp`](./warps/#rationalquadraticwarp) | Increasing rational-quadratic splines of the domain onto itself, the map of neural spline flows (Durkan et al., 2019): smooth, with inverse and derivative in closed form. |
| [`ComposedWarp`](./warps/#composedwarp) | Several warps applied one after another: y = w\_n(... w\_2(w\_1(x))). |

## [Two and three dimensions](./box-and-triangle/)

| | |
|---|---|
| [`BoxWarp`](./box-and-triangle/#boxwarp) | Bijections of a box in d dimensions onto itself, with exact inverse and Jacobian determinant: the flow of a velocity field given on a grid, integrated one coordinate at a time, each one in closed form (see the module `diffwarp.box`). |
| [`axis_flow`](./box-and-triangle/#axis_flow) | Exact flow, for a time t, of the field whose only component is U along `axis`. |
| [`box_flow`](./box-and-triangle/#box_flow) | The points after `n_steps` symmetric steps, one coordinate at a time, along the field. |
| [`box_velocity`](./box-and-triangle/#box_velocity) | The whole field at the points `[n_batch, n_points, d]`: `[n_batch, n_points, d]`. |
| [`split_schedule`](./box-and-triangle/#split_schedule) | `[(axis, fraction of the time), ...]` of `n_steps` symmetric steps over `n_dims` axes: half a step along every axis but the last, a whole one along the last, and the halves again in reverse order. |
| [`TriangleWarp`](./box-and-triangle/#trianglewarp) | Bijections of a rectangle onto itself: the flow of a velocity field that is continuous and affine on each triangle of a mesh, followed exactly from triangle to triangle (see the module `diffwarp.triangle`). |
| [`triangle_flow`](./box-and-triangle/#triangle_flow) | The points after a time t along the field: its exact flow, triangle by triangle. |
| [`triangle_mesh`](./box-and-triangle/#triangle_mesh) | The mesh of the unit square with `n_cells` = (n\_0, n\_1) rectangles, four triangles each. |
| [`triangle_velocity`](./box-and-triangle/#triangle_velocity) | The field at the points `[n_batch, n_points, 2]`: `[n_batch, n_points, 2]`. |
| [`SimplexWarp`](./box-and-triangle/#simplexwarp) | Maps of a rectangle or of a box: the flow of a velocity field that is continuous and affine on each triangle (two dimensions) or tetrahedron (three) of a mesh, integrated with fixed steps, as libcpab and FG-CPAB do (see the module `diffwarp.simplex`). |
| [`simplex_flow`](./box-and-triangle/#simplex_flow) | Where the fixed steps take each point. |
| [`simplex_mesh`](./box-and-triangle/#simplex_mesh) | The mesh of the unit square, `n_cells` = (n\_0, n\_1), or of the unit cube, (n\_0, n\_1, n\_2). |
| [`simplex_velocity`](./box-and-triangle/#simplex_velocity) | The field at the points `[n_batch, n_points, d]`: `[n_batch, n_points, d]`. |

## [Bases](./bases/)

| | |
|---|---|
| [`nodal_basis`](./bases/#nodal_basis) | The parameters are the velocities at the vertices themselves. |
| [`step_basis`](./bases/#step_basis) | Each parameter is a step of the field at one vertex, so it pushes everything on one side of that vertex one way. |
| [`basis_from_affine`](./bases/#basis_from_affine) | Converts a basis written as affine coefficients per cell, B `[2 nc, d]` with rows (a\_0, b\_0, a\_1, b\_1, ...) and v(x) = a\_c x + b\_c, which is the layout of difw and libcpab. |

## [Functional](./functional/)

| | |
|---|---|
| [`cpa_flow`](./functional/#cpa_flow) | phi^t(x): where the points x are after flowing for a time t along the field V. |
| [`cpa_flow_numeric`](./functional/#cpa_flow_numeric) | The same flow as `cpa_flow`, integrated with `n_steps` steps of a fixed-step method (`"rk4"` or `"euler"`) instead of in closed form. |
| [`cpa_velocity`](./functional/#cpa_velocity) | v(x) for the field with vertex values V `[n_batch, nc + 1]`. |
| [`increasing_knots`](./functional/#increasing_knots) | Increasing coordinates from xmin to xmax, both exact, out of unconstrained numbers. |
| [`piecewise_linear`](./functional/#piecewise_linear) | Increasing piecewise-linear map with its K + 1 knots equally spaced on `[xmin, xmax]`. |
| [`rational_quadratic`](./functional/#rational_quadratic) | Increasing rational-quadratic spline (Gregory and Delbourgo, 1982), the map used by neural spline flows (Durkan et al., 2019). |
| [`resample`](./functional/#resample) | Linear interpolation of signals sampled on a uniform grid of `[xmin, xmax]`. |
| [`pad_series`](./functional/#pad_series) | Stacks series of different lengths, given as a list of tensors `[length]` or `[channels, length]`, into one tensor padded with zeros and the tensor of their lengths, which `resample` and `Warp.warp_signal` take as `lengths`. |

## [Losses](./losses/)

| | |
|---|---|
| [`centred`](./losses/#centred) | The parameters minus their mean over the maps of the same class, `[n, n_params]`. |
| [`class_means`](./losses/#class_means) | The mean of the rows of every class, `[n_classes, ...]`; zeros for a class with no rows. |
| [`displacement`](./losses/#displacement) | How far each map takes the points from where they were: the mean of \|w(x) - x\| over `n_points` of the grid, as a fraction of the length of the domain. |
| [`elastic_variance`](./losses/#elastic_variance) | The within-class variance of the square-root velocities of the aligned series. |
| [`inverse_consistency`](./losses/#inverse_consistency) | The loss of ICAE (Shapira Weber and Freifeld, ICML 2023): the mean of the aligned series of each class, read through the inverse of the map of every series, against that series. |
| [`smoothness_prior`](./losses/#smoothness_prior) | How unlikely the fields are under a Gaussian process: for a `CPAWarp`, the mean over the maps of V K^-1 V / n\_vertices, where V are the velocities at the vertices divided by the length of the domain and `K[i, j]` = sigma^2 exp(-(x\_i - x\_j)^2 / (2 length^2)) is the covariance between vertices, with x from 0 to 1 along the domain. |
| [`square_root_velocity`](./losses/#square_root_velocity) | q = sign(f') sqrt\|f'\| of series sampled on a uniform grid that covers `length`. |
| [`within_class_variance`](./losses/#within_class_variance) | The mean squared distance of the aligned series to the mean of their class. |
