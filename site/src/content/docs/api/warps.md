---
title: "Warps in one dimension"
description: "Warp, CPAWarp, NumericCPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp and ComposedWarp."
---

<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->

The families of increasing maps of an interval. They share the interface of `Warp`, so what is said there holds for all of them: every warp has `n_params`, the number of parameters of one map, and `domain`, its interval.

## The module `diffwarp.warps`

Families of increasing maps of an interval ("warps"), behind one interface.

A warp does not own its parameters: they are an input, one row per map, so that they can come from a network, from an optimiser or from a sampler. A family only fixes how a row of parameters becomes a map.

## `Warp`

Interface of a family of increasing maps y = w(x; params) of the interval `domain`.

params is `[..., n_params]`, one row per map: `[n_batch, n_params]`, or with more leading dimensions, such as `[n_batch, n_channels, n_params]` for one map per channel. x and y are `[..., n_points]` with the same leading dimensions (those of size 1 in x are expanded), or `[n_points]`, shared by all the maps.

Subclasses implement `_map`. With `validate`, shapes, types and finiteness of the inputs are checked on every call.

### `Warp.forward`

```python
Warp.forward(x, params, **options)
```

y = w(x).

### `Warp.forward_with_log_derivative`

```python
Warp.forward_with_log_derivative(x, params, **options)
```

(y, log dy/dx).

### `Warp.inverse`

```python
Warp.inverse(y, params, **options)
```

x such that forward(x, params) == y.

### `Warp.inverse_with_log_derivative`

```python
Warp.inverse_with_log_derivative(y, params, **options)
```

(x, log dx/dy), with x such that forward(x, params) == y.

### `Warp.identity_params`

```python
Warp.identity_params(n_batch=1, dtype=torch.float32, device=None)
```

Parameters of the identity map: zeros, in every family. `n_batch` can be a tuple of leading dimensions, such as (n\_batch, n\_channels).

### `Warp.grid`

```python
Warp.grid(n_points, dtype=torch.float32, device=None)
```

n\_points equally spaced points covering the domain, ends included. In a periodic warp the last end is left out: it is the first point again.

### `Warp.warp_signal`

```python
Warp.warp_signal(signal, params, n_points=None, lengths=None, **options)
```

Signals read at the warped positions: out(x) = signal(w(x)).

- **`signal`**: `[n_batch, length]` or `[n_batch, channels, length]`, sampled on `grid(length)`. In a periodic warp it is one period, which repeats.
- **`params`**: `[n_batch, n_params]`, one map per signal, shared by its channels; or `[n_batch, channels, n_params]`, one map per channel.
- **`lengths`**: `[n_batch]`, for series of different lengths stored in one tensor: series b is the first `lengths[b]` samples of its row and covers the whole domain.

Returns the same layout with `n_points` samples (default: the length of the input).

## `CPAWarp`

```python
diffwarp.CPAWarp(
    n_cells=None,
    zero_boundary=True,
    domain=None,
    basis=None,
    vertices=None,
    periodic=False,
    validate=True,
    gradient='autograd',
    block_size=None,
)
```

Flows of continuous piecewise-affine (CPA) velocity fields, integrated in closed form.

y = phi^t(x) solves dx/dt = v(x) from x for a time t. These maps are diffeomorphisms and form a one-parameter group for each field: phi^0 is the identity, phi^-t is the inverse of phi^t and phi^(t+s) = phi^t o phi^s, all at the cost of one evaluation.

- **`n_cells`**: cells in which v is affine, of equal width unless `vertices` are given.
- **`zero_boundary`**: v vanishes at both ends, so the ends do not move and the domain maps onto itself.
- **`domain`**: the interval (xmin, xmax); (0, 1) by default, or the ends of `vertices`.
- **`basis`**: matrix `[n_cells + 1, n_params]` giving the vertex velocities of each parameter. The default is `step_basis`, computed in the precision and on the device of the parameters (`basis` is then None and the module has no state). `nodal_basis` makes the parameters the vertex velocities themselves; see also `basis_from_affine`. When given, `zero_boundary` is read from it. It is stored with the module in its own precision, and converted to that of the parameters on every call.
- **`vertices`**: increasing coordinates of the n\_cells + 1 vertices, for cells of different widths (narrow ones where the warps need more detail). `n_cells` can then be left out. The calls also take `vertices`, a tensor that replaces these: `[n_cells + 1]`, or one set per map with the leading dimensions of the parameters. Those can be learned or predicted (`functional.increasing_knots` makes them out of unconstrained numbers).
- **`periodic`**: the domain is a circle, for signals that repeat: the field has one velocity at the two ends, and points leave through one and come back through the other. There are n\_cells parameters, the first of which turns the circle, and `zero_boundary` is not used. The maps are not brought back into the domain: y - x is how far a point has travelled, whole turns included (`warp_signal` reads the signal modulo its period).
- **`gradient`**: `"autograd"`, the default, lets autograd differentiate the closed form of the flow. `"closed_form"` uses the gradients written by hand (`functional.cpa_flow`), which keep no graph: training takes the memory of the inputs, the outputs and one block of points, in place of tens of times the size of the result. In exchange there are only first derivatives (no gradient of a gradient), none for `vertices`, and the transforms of `torch.func` other than `grad` do not apply. `"kernel"` computes the same map and the same gradients in a compiled function per point: C++ on the CPU and CUDA on an NVIDIA GPU (not on the Apple GPU). It is compiled the first time it is used, which needs a C++ compiler and `ninja` (and `nvcc` for CUDA), and it keeps nothing of the size of the points but the outputs. Its limits are those of `"closed_form"`, and its gradients do not run under any transform of `torch.func`.
- **`block_size`**: with gradient=`"closed_form"`, the points of each map that are computed at a time. By default, as many as make 262,144 values among all the maps; 0 for all at once. Smaller blocks take less memory and, where the operations run on several threads, more time.

It has the methods of `Warp`, and these of its own or with something to add:

### `CPAWarp.basis_matrix`

```python
CPAWarp.basis_matrix(dtype=torch.float32, device=None, vertices=None)
```

The basis in use, `[n_cells + 1, n_params]`: the one given (where it is stored), or `step_basis` (on `device`) for the vertices of the warp, or for those given here.

### `CPAWarp.vertex_coordinates`

```python
CPAWarp.vertex_coordinates(dtype=torch.float32, device=None)
```

The `vertices` given to the warp as a tensor `[n_cells + 1]`; None for cells of equal width.

### `CPAWarp.identity_params`

```python
CPAWarp.identity_params(n_batch=1, dtype=torch.float32, device=None)
```

Parameters of the identity map: zeros, in every family. `n_batch` can be a tuple of leading dimensions, such as (n\_batch, n\_channels).

### `CPAWarp.vertex_velocities`

```python
CPAWarp.vertex_velocities(theta, vertices=None)
```

The field of each row of parameters, as its values at the vertices `[..., n_cells + 1]`.

### `CPAWarp.velocity`

```python
CPAWarp.velocity(x, theta, vertices=None)
```

v(x) `[n_batch, n_points]`.

### `CPAWarp.forward`

```python
CPAWarp.forward(x, theta, t=1.0, vertices=None)
```

y = phi^t(x). t is a number, or a tensor with one time per map: with the leading dimensions of theta, or those and a last one of size 1.

### `CPAWarp.forward_with_log_derivative`

```python
CPAWarp.forward_with_log_derivative(x, theta, t=1.0, vertices=None)
```

(phi^t(x), log d phi^t / dx), the second one exact and at almost no extra cost.

### `CPAWarp.inverse`

```python
CPAWarp.inverse(y, theta, t=1.0, vertices=None)
```

x such that phi^t(x) == y, which is phi^-t(y).

### `CPAWarp.inverse_with_log_derivative`

```python
CPAWarp.inverse_with_log_derivative(y, theta, t=1.0, vertices=None)
```

(x, log dx/dy), with x such that phi^t(x) == y.

## `NumericCPAWarp`

```python
diffwarp.NumericCPAWarp(
    n_cells=None,
    n_steps=50,
    method='rk4',
    **kwargs,
)
```

The fields of `CPAWarp`, integrated numerically with `n_steps` fixed steps of `method` (`"rk4"` or `"euler"`) instead of in closed form.

It stands for the warps defined as the numerical solution of an ODE. Its cost grows with `n_steps`, `inverse` is only approximately the inverse, and the map is increasing only if the steps are small enough for the field. The gradient of its log-derivative with respect to the parameters is wrong for any number of steps (see `functional.cpa_flow_numeric`): the maps can be trained, a density through their log-derivative cannot.

It has the methods of `CPAWarp`.

## `PiecewiseLinearWarp`

```python
diffwarp.PiecewiseLinearWarp(
    n_segments,
    domain=(0.0, 1.0),
    min_slope=0.0001,
    validate=True,
)
```

Increasing piecewise-linear maps of the domain onto itself, with knots equally spaced.

The parameters are the logits of the heights of the `n_segments` segments: the heights are positive and add up to the length of the domain, and their running sum gives the values at the knots. This is the family used, with small variations, by the warps built as "positive increments and a cumulative sum".

- **`min_slope`**: lowest slope a segment can have, which keeps the inverse finite.

It has the methods of `Warp`, and these of its own or with something to add:

### `PiecewiseLinearWarp.knot_values`

```python
PiecewiseLinearWarp.knot_values(params)
```

Values of the map at the knots `[n_batch, n_segments + 1]`, from xmin to xmax.

## `RationalQuadraticWarp`

```python
diffwarp.RationalQuadraticWarp(
    n_bins,
    domain=(0.0, 1.0),
    free_ends=True,
    min_bin=0.001,
    min_derivative=0.001,
    validate=True,
)
```

Increasing rational-quadratic splines of the domain onto itself, the map of neural spline flows (Durkan et al., 2019): smooth, with inverse and derivative in closed form.

The parameters are, in this order, the logits of the widths of the `n_bins` bins, the logits of their heights, and the unconstrained derivatives at the knots.

- **`free_ends`**: the derivatives at the two ends are parameters too (n\_params = 3 n\_bins + 1). Without it they are fixed to 1, as in neural spline flows (n\_params = 3 n\_bins - 1).
- **`min_bin`, `min_derivative`**: lowest relative width and height of a bin, and lowest derivative.

It has the methods of `Warp`, and these of its own or with something to add:

### `RationalQuadraticWarp.knots`

```python
RationalQuadraticWarp.knots(params)
```

(positions, values, derivatives) at the knots, each `[n_batch, n_bins + 1]`.

## `ComposedWarp`

```python
diffwarp.ComposedWarp(warps, validate=True)
```

Several warps applied one after another: y = w\_n(... w\_2(w\_1(x))).

The parameters are those of the warps, side by side in the same order, so n\_params is the sum of theirs. The inverse undoes them in reverse order and the log-derivatives add up. Composing K flows of `CPAWarp` gives, exactly, the flow of a field that changes K times along the integration: more maps than a single field reaches, still in closed form.

It has the methods of `Warp`, and these of its own or with something to add:

### `ComposedWarp.split`

```python
ComposedWarp.split(params)
```

The parameters of each warp, in order.
