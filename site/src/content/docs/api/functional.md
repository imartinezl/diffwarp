---
title: "Functional"
description: "The functions under the classes: flows, splines, resampling and padding."
---

<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->

The functions that the classes call, on plain tensors. They do not check their inputs: the classes do.

## The module `diffwarp.functional`

Numerical core, as plain functions on tensors. Nothing here holds state, and nothing is compiled but the kernels that `cpa_flow(gradient="kernel")` asks for (`_kernels`).

`cpa_flow` integrates, in closed form and without a loop over cells, the ordinary differential equation dx/dt = v(x) for a velocity field v that is continuous and affine on each of `nc` cells: of equal width, or between any increasing `vertices`.

How it works. In one dimension the flow is a translation in the coordinate F(x) = int dx / v(x): F(phi^t(x)) = F(x) + t wherever v keeps its sign, and F has a closed form in every cell. So

1. the time needed to cross each cell is computed once per batch element (nc values);
2. its running sum Q is the clock of a point that travels through the cells: the difference of Q between two vertices is the time to go from one to the other;
3. one binary search per point finds the cell in which it runs out of time;
4. the closed form of that single cell gives the final position.

Cells that cannot be crossed within the integration time (v vanishes or changes sign in them, or they are too slow) add nothing to Q and stop the search: a point that enters one stays in it. Leaving the slow cells out also keeps Q of the order of the integration time, which float32 needs.

The field is given by its values at the vertices, `V[b, k]` = v(x\_k), with x\_k = xmin + k h unless `vertices` are given. Inside cell c v(x) = `V[c]` + a\_c (x - x\_c) with a\_c = (`V[c + 1]` - `V[c]`) / (x\_{c+1} - x\_c), and the first and last cells extend beyond `[xmin, xmax]`. Gradients come from autograd: every step is an ordinary tensor operation and the indices found by the search are locally constant.

With `periodic` the interval is a circle: the field has the same velocity at both ends and a point that leaves through one end comes back through the other. The same search runs on three copies of the interval side by side, after taking out the whole turns of the fields that never vanish (a turn takes the sum of the crossing times of all the cells).

The other functions are the maps of the remaining families: `cpa_flow_numeric` (the same flow by numerical integration), `piecewise_linear` and `rational_quadratic`.

Inputs must be finite and float32 or float64; the classes of `diffwarp` check that, these functions do not.

## `cpa_flow`

```python
diffwarp.functional.cpa_flow(
    x,
    V,
    t=1.0,
    xmin=0.0,
    xmax=1.0,
    log_derivative=False,
    vertices=None,
    periodic=False,
    gradient='autograd',
    block_size=None,
    method='clock',
)
```

phi^t(x): where the points x are after flowing for a time t along the field V.

- **`x`**: `[n_batch, n_points]`, or `[n_points]` shared by the batch.
- **`V`**: `[n_batch, nc + 1]`, the velocity at the vertices of nc cells of equal width on `[xmin, xmax]`.
- **`t`**: a number, or a tensor with one value per batch element (`[n_batch]` or `[n_batch, 1]`). Negative times integrate backwards: phi^-t is the inverse of phi^t.
- **`log_derivative`**: also return log(d phi^t / d x), computed exactly as the integral of the slope of v along the trajectory (the sum over the cells visited of slope times time spent).
- **`vertices`**: `[nc + 1]`, or `[n_batch, nc + 1]` with one set per batch element: the coordinates of the vertices, increasing, when the cells are not of equal width. xmin and xmax are then not used: the interval is the one between the first and the last vertex.
- **`periodic`**: the interval is a circle. The velocity at the last vertex is not read: it is that of the first one. The result is not brought back into the interval: y - x is how far each point has travelled, whole turns included, so the map is increasing and phi(x + length) = phi(x) + length. Take it modulo the length for positions on the circle.
- **`gradient`**: `"autograd"` differentiates the operations of the closed form. `"closed_form"` uses gradients written by hand that keep no graph (see `_flow_gradients`): first derivatives only, in x, V and t, and none for the vertices. `"kernel"` computes the same map and the same gradients with a compiled function per point (see `_KernelFlow`): C++ on the CPU, CUDA on an NVIDIA GPU, compiled on the first call, which needs a compiler.
- **`block_size`**: with gradient=`"closed_form"`, the points of each map computed at a time, which is what bounds the memory: smaller blocks take less, and are slower where the operations run on several threads. By default as many as make 262,144 values among all the maps; 0 for all at once.
- **`method`**: `"clock"` is the integrator described at the top of this file: the running sum of the crossing times and one binary search per point. `"stepwise"` walks the cells one at a time (`_flow_stepwise`), as the closed-form integrator of difw does. Both compute the same map; `"stepwise"` is here to measure one against the other, and has gradient=`"autograd"` only.

Returns y `[n_batch, n_points]`, or (y, log\_derivative). Differentiable in x, V, t and vertices.

## `cpa_flow_numeric`

```python
diffwarp.functional.cpa_flow_numeric(
    x,
    V,
    t=1.0,
    xmin=0.0,
    xmax=1.0,
    n_steps=50,
    method='rk4',
    log_derivative=False,
    vertices=None,
    periodic=False,
)
```

The same flow as `cpa_flow`, integrated with `n_steps` steps of a fixed-step method (`"rk4"` or `"euler"`) instead of in closed form. It is here as the baseline that numerical integration of a velocity field gives: an approximation whose cost grows with `n_steps`, whose inverse (a negative t) is only approximate, and which is increasing only if the steps are small enough.

With `log_derivative`, also returns the logarithm of the derivative of the map that is actually computed (the steps differentiated one by one), NaN where it is not increasing. Its value converges to that of the flow as the steps shrink, but its gradient with respect to V does not: the slope of the field jumps from one cell to the next, and the steps do not see how the moment of the jump moves with V. With 8 steps or with 400 the gradient of a mean log-derivative is off by tens of per cent, so this function cannot train a density.

## `cpa_velocity`

```python
diffwarp.functional.cpa_velocity(
    x,
    V,
    xmin=0.0,
    xmax=1.0,
    vertices=None,
    periodic=False,
)
```

v(x) for the field with vertex values V `[n_batch, nc + 1]`.

- **`x`**: `[n_batch, n_points]`, or `[n_points]` shared by the batch. Returns `[n_batch, n_points]`.
- **`vertices`, `periodic`**: as in `cpa_flow`.

## `increasing_knots`

```python
diffwarp.functional.increasing_knots(
    logits,
    xmin=0.0,
    xmax=1.0,
    min_step=0.0,
)
```

Increasing coordinates from xmin to xmax, both exact, out of unconstrained numbers.

- **`logits`**: `[..., K]`. The K steps between consecutive knots are softmax(logits) times the length of the interval, each kept above `min_step` times the average step. Zeros give knots equally spaced.

Returns `[..., K + 1]`. It is how the piecewise-linear map and the spline get their knots, and a way to make the vertices of `cpa_flow` learnable.

## `piecewise_linear`

```python
diffwarp.functional.piecewise_linear(
    x,
    Y,
    xmin=0.0,
    xmax=1.0,
    inverse=False,
)
```

Increasing piecewise-linear map with its K + 1 knots equally spaced on `[xmin, xmax]`.

- **`Y`**: `[n_batch, K + 1]`, the values at the knots: increasing, from xmin to xmax.

Returns (y, log dy/dx). With `inverse`, x holds values and the result is the positions that map to them, with the log-derivative of the inverse map. Outside the interval, and on its two ends, the map is the identity.

## `rational_quadratic`

```python
diffwarp.functional.rational_quadratic(x, X, Y, D, inverse=False)
```

Increasing rational-quadratic spline (Gregory and Delbourgo, 1982), the map used by neural spline flows (Durkan et al., 2019). In each bin it is a quotient of two quadratics, with an inverse and a derivative in closed form.

- **`X`, `Y`**: `[n_batch, K + 1]`, positions and values of the knots, both increasing.
- **`D`**: `[n_batch, K + 1]`, the derivative at each knot, positive.

Returns (y, log dy/dx). With `inverse`, x holds values and the result is the positions that map to them, with the log-derivative of the inverse map. Outside the knots, and on the two end knots, the map is the identity.

## `resample`

```python
diffwarp.functional.resample(
    signal,
    positions,
    xmin=0.0,
    xmax=1.0,
    lengths=None,
    periodic=False,
)
```

Linear interpolation of signals sampled on a uniform grid of `[xmin, xmax]`.

- **`signal`**: `[n_batch, length]` or `[n_batch, channels, length]`, with length >= 2.
- **`positions`**: `[n_batch, n_points]`, shared by the channels, or `[n_batch, channels, n_points]`.
- **`lengths`**: `[n_batch]` integers, for series of different lengths stored in one tensor: series b is the first `lengths[b]` samples of its row, and they cover the whole interval.
- **`periodic`**: the samples are at xmin + k (xmax - xmin) / length, without the end, and the signal repeats: positions are taken modulo the length of the interval. Otherwise the samples include both ends, and positions outside the interval take the value at the nearest end.

Returns `[n_batch, n_points]` or `[n_batch, channels, n_points]`. Differentiable in signal and positions.

## `pad_series`

```python
diffwarp.functional.pad_series(series)
```

Stacks series of different lengths, given as a list of tensors `[length]` or `[channels, length]`, into one tensor padded with zeros and the tensor of their lengths, which `resample` and `Warp.warp_signal` take as `lengths`.
