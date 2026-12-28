# diffwarp

Differentiable increasing maps of an interval ("warps") in PyTorch. Early version.

`BoxWarp` builds, from the closed-form flow, bijections of a box in two or three dimensions with
an exact inverse and an exact Jacobian determinant, and `TriangleWarp` is the flow of a continuous
piecewise-affine field on a triangulated square, followed from triangle to triangle with no
steps in time. `SimplexWarp` integrates such a field with fixed steps, on triangles or on
tetrahedra, as libcpab and FG-CPAB do, with compiled kernels for the CPU and for NVIDIA GPUs:
see "Two and three dimensions".

Five families share one interface, and `ComposedWarp` chains them:

| class | the map | parameters | inverse | smoothness |
|---|---|---|---|---|
| `CPAWarp` | flow of a continuous piecewise-affine velocity field, integrated in closed form; cells of any widths, fixed or free ends, or a circle | `n_cells - 1` (steps of the field at the interior vertices), or any linear basis of fields | exact: the flow run backwards | bi-Lipschitz; C1 on the interior iff no interior vertex has zero velocity with a slope change |
| `QuadraticWarp` | flow of a C1 piecewise-quadratic velocity field (a quadratic B-spline), integrated in closed form; cells of equal width, fixed ends | `n_cells` (steps of the B-spline coefficients, or the coefficients) | exact: the flow run backwards | C1 |
| `PiecewiseLinearWarp` | increasing piecewise-linear map, knots equally spaced | `n_segments` | exact | C0 (kinks) |
| `RationalQuadraticWarp` | rational-quadratic spline, the map of neural spline flows | `3 n_bins + 1` | exact | C1 |
| `NumericCPAWarp` | the fields of `CPAWarp`, integrated with fixed steps of Runge-Kutta 4 or Euler | as `CPAWarp` | approximate | a baseline |

A `CPAWarp` flow is always a bi-Lipschitz homeomorphism; it is C1 on the interior of the domain if
and only if no interior vertex has zero velocity with a change of slope, and C1 in the parameters
wherever v(x) != 0 (at an interior vertex where v = 0 and the slope changes, only one-sided
derivatives exist).

Everything is written with plain tensor operations, so

- nothing is compiled, at install time or at import time (one option is, when it is first
  asked for: `gradient="kernel"`, see "The same gradients, compiled" and "The same field in
  fixed steps, compiled");
- gradients with respect to the points and the parameters come from autograd (or, for the flow,
  from formulas written by hand that take much less memory: see "Less memory when training");
- it runs wherever PyTorch runs, in `float32` or `float64`.

```python
import torch
from diffwarp import CPAWarp, RationalQuadraticWarp

warp = CPAWarp(n_cells=16)                      # 15 parameters: steps of the field at the interior vertices
theta = 0.5 * torch.randn(8, warp.n_params, requires_grad=True)
x = warp.grid(100)                              # 100 points on [0, 1], shared by the batch

y = warp(x, theta)                              # [8, 100], increasing in x
x_back = warp.inverse(y, theta)                 # same cost as the forward map
y, log_dydx = warp.forward_with_log_derivative(x, theta)
x_back, log_dxdy = warp.inverse_with_log_derivative(y, theta)

signals = torch.randn(8, 3, 100)                # [batch, channels, length]
aligned = warp.warp_signal(signals, theta)      # signals read at the warped positions

spline = RationalQuadraticWarp(n_bins=5)        # the same calls, with another family
y = spline(x, torch.zeros(8, spline.n_params))  # zero parameters are the identity in every family
```

Parameters are an input, one row per map, so they can come from a network.

Only `CPAWarp` and `QuadraticWarp` have a time: `warp(x, theta, t=0.5)` is the map that, applied
twice, gives `warp(x, theta)`, and `t=-1` is the inverse.

### One map per channel

Parameters can have more leading dimensions; the points follow them, or are shared:

```python
theta = 0.5 * torch.randn(8, 3, warp.n_params)  # [batch, channels, parameters]
y = warp(x, theta)                              # [8, 3, 100]
aligned = warp.warp_signal(signals, theta)      # each channel read through its own map
```

### Composition

```python
from diffwarp import ComposedWarp

both = ComposedWarp([CPAWarp(16), RationalQuadraticWarp(5)])   # the flow first, then the spline
params = torch.zeros(8, both.n_params)                         # those of each warp, side by side
y, log_dydx = both.forward_with_log_derivative(x, params)      # the log-derivatives add up
x_back = both.inverse(y, params)                               # undone in reverse order
```

Composing K flows of `CPAWarp` is the flow of a field that changes K times along the integration:
it reaches maps that the flow of a single field does not, and stays in closed form.

### Series of different lengths

```python
from diffwarp.functional import pad_series

series = [torch.randn(3, 80), torch.randn(3, 120), torch.randn(3, 95)]   # [channels, length] each
padded, lengths = pad_series(series)                                     # [3, 3, 120] and [80, 120, 95]
aligned = warp.warp_signal(padded, theta[:3], n_points=100, lengths=lengths)   # [3, 3, 100]
```

Each series covers the whole domain with its own number of samples; the padding is never read.

### Cells of different widths

The cells of `CPAWarp` can be narrow where the warps need detail and wide elsewhere:

```python
warp = CPAWarp(vertices=[0.0, 0.05, 0.1, 0.15, 0.2, 0.6, 1.0])    # 6 cells, 5 parameters
y = warp(x, torch.zeros(8, warp.n_params))
```

The vertices can also be an input, shared by the batch or one set per map, and then they can be
learned or predicted, as the parameters are:

```python
from diffwarp.functional import increasing_knots

warp = CPAWarp(n_cells=6)
logits = torch.zeros(8, 6, requires_grad=True)       # zeros are cells of equal width
vertices = increasing_knots(logits)                  # [8, 7], increasing from 0 to 1
y = warp(x, torch.zeros(8, warp.n_params), vertices=vertices)
```

With the default basis a parameter gives the same slope to the field whatever the width of its
cell, so the same parameter values are as strong a warp on any vertices.

### Signals that repeat

```python
warp = CPAWarp(n_cells=16, periodic=True)       # the domain is a circle; 16 parameters
theta = 0.5 * torch.randn(8, warp.n_params)
x = warp.grid(100)                              # 100 points, without the end: it is the first point again
y = warp(x, theta)                              # not brought back into [0, 1): y - x is the distance travelled
aligned = warp.warp_signal(signals, theta)      # one period per signal, read modulo its length
```

The field has one velocity at the two ends of the domain, and a point that leaves through one
end comes back through the other. The first parameter is a constant field, which turns the whole
circle (a shift of the signal); a field that never vanishes carries the points around as many
times as the time allows, still in closed form.

### A C1 field: `QuadraticWarp`

```python
from diffwarp import QuadraticWarp

smooth_1d = QuadraticWarp(n_cells=16)                    # 16 parameters
q_theta = 0.3 * torch.randn(8, smooth_1d.n_params)
q_points = smooth_1d.grid(100)
q_y, q_log_dydx = smooth_1d.forward_with_log_derivative(q_points, q_theta, t=2.0)
q_back = smooth_1d.inverse(q_y, q_theta, t=2.0)          # the flow for t = -2
```

The velocity field is a quadratic B-spline on `n_cells` cells of equal width (clamped knots),
zero at both ends, so it is C1, and so is the map, zeros of the field included; with no curvature
in a cell the field is affine there, as in `CPAWarp`. The parameters are B-spline coefficients:
with `basis="step"` (the default) steps of the coefficients minus the straight line, as in
`step_basis`, with `basis="nodal"` the coefficients themselves (`smooth_1d.coefficients(theta)`,
`smooth_1d.velocity(x, theta)`). It is the one-variable piece of `BoxWarp(field="quadratic")`:
on (0, 1) the same parameters give the same map. Velocities are in units of x, as in `CPAWarp`,
and the points must lie in the domain.

Inside a cell the flow of a quadratic is a Möbius map of the time, with a closed-form time to
reach the end of the cell (one expression for every sign of the discriminant D = q'² - 4 A q).
As `CPAWarp` does for its field, the whole map is computed with the same work for every point,
however many cells it crosses: the times to cross the cells are summed into a clock at the
knots, a binary search on that clock finds the cell where each point's time runs out, and one
closed-form step inside it gives the image. So the group law, the inverse for any time and the
log-derivative are exact to rounding, at the cost of one evaluation, where
`BoxWarp(field="quadratic")` in one dimension walks from cell to cell.

Indicative timing (one run, float32, CPU with 6 threads, on a machine shared with other jobs,
load average about 19; 64 maps of 1,024 points, 32 cells, autograd): `QuadraticWarp` took 27–32
ms forward and 59–68 ms forward and backward, against 12–14 ms and 23–27 ms for `CPAWarp` (about
2.2 to 2.6 times) and 430–510 ms and 1,050–1,130 ms for one-dimensional `BoxWarp(field="quadratic")`.
There is no compiled kernel and no `gradient="closed_form"` option for it, and it has not been
timed on a GPU (on the Apple GPU it gives the results of the CPU). Its numerical limits are those
of the quadratic field of `BoxWarp`: a point whose path passes a near-double zero that rounding
puts at D >= 0 is stopped there, and a point contracted by e^-40 onto a stable zero cannot be
brought back by the inverse in float64.

## Joint alignment

`diffwarp.losses` has what is minimised to align the series of a class, one map per series, and
what goes with it. They are functions of tensors and a warp, with no state:

```python
from diffwarp import losses

warp = CPAWarp(8)
series = torch.randn(12, 150)                                # [n, length], sampled on warp.grid(150)
labels = torch.randint(0, 3, (12,))                          # the class of each series
theta = torch.zeros(12, warp.n_params, requires_grad=True)   # or what a network predicts from the series

together = warp.warp_signal(series, theta)
loss = losses.within_class_variance(together, labels, 3) + losses.smoothness_prior(warp, theta, sigma=0.1, length=0.1)
loss = losses.inverse_consistency(warp, series, theta, labels, 3)
loss = losses.elastic_variance(warp, series, theta, labels, 3)

apart = losses.centred(theta, labels, 3)                     # the fields of each class add up to zero
moved = losses.displacement(warp, theta)                     # [12]: how far each map moves the points
```

| | what it is | to be set |
|---|---|---|
| `within_class_variance` | squared distance of the aligned series to the mean of their class (DTAN) | nothing; needs `smoothness_prior` or `centred` |
| `smoothness_prior` | how unlikely the velocity field is under a Gaussian process | `sigma`, `length` |
| `centred` | the parameters minus their mean in the class: the map that a class shares is taken out | nothing |
| `inverse_consistency` | the class mean, read back through the inverse of each map, against each series (ICAE) | nothing |
| `elastic_variance` | the variance of the square-root velocities of the aligned series (Fisher-Rao) | nothing |

Why the variance needs company, as `tests/test_losses.py` measures it: four series that differ
in the height of one bump, and one map for the four that reads the bump exp(s) times faster. The
map squeezes the bump away and the variance falls by exp(-s) (to 14 % with s = 2), with nothing
aligned. `centred` takes that map out exactly, since it is the same for the whole class. The
elastic variance stays within 1 %: in the continuum it does not change at all under a map that
the series share, and on samples it changes as much as the samples fail to resolve the series
and the maps (up to 8 % with 128 samples and 0.1 % with 2,000, for maps that move the points
6 % of the domain; the plain variance changes by 10 % at either resolution).

The limit of that: a map that crosses the bump between two consecutive samples (s = 8, with 400
samples or with 2,000) leaves no sample on it, and both variances go to zero, the elastic one
included. Gradient descent on either variance, from the identity and with no prior, can end at
such a map: with 400 samples and 300 steps of Adam, of 8 starts that differ by 1e-12, 4 ended
there for the plain variance and 6 for the elastic one, so where it ends is decided by rounding.

What this does not say: these are properties of the losses on synthetic series. How they compare
on real data is measured outside the library.

## Two and three dimensions

```python
from diffwarp import BoxWarp

box = BoxWarp(n_cells=(8, 8), n_steps=2)        # a grid of 8 x 8 cells on the unit square; 126 parameters
weights = 0.2 * torch.randn(4, box.n_params)    # one map per row
points = box.grid((64, 48))                     # [64 * 48, 2]: the pixels of an image, shared by the batch

moved = box(points, weights)                    # [4, 3072, 2]
back = box.inverse(moved, weights)              # the points again, to rounding
moved, log_det = box.forward_with_log_determinant(points, weights)   # log of the Jacobian determinant

images = torch.randn(4, 3, 64, 48)              # [batch, channels, height, width]
warped = box.warp_image(images, weights)        # images read at the warped positions
```

`BoxWarp` maps a box onto itself. `n_cells=(8, 8, 8)` does it for volumes, with images
`[batch, channels, depth, height, width]`. Its velocity field is given on a grid: the component
along each axis has a value at every vertex, is zero on the two faces across that axis, so that
no point leaves, is linear along its own axis inside a cell and is interpolated linearly across
the other axes.

The flow of such a field has no closed form: inside a cell it has one, but the time at which a
trajectory leaves the cell does not. So the map is not that flow. It moves one coordinate at a
time: on every line parallel to an axis, the component along that axis is a continuous
piecewise-affine field of one variable, and its flow is the closed form of `CPAWarp`. A step
moves the coordinates in turn and then again in the opposite order, and `n_steps` of them make
the map. From that:

- the inverse is the same moves backwards: exact for any number of steps and any strength of
  the field, and it costs what the forward map costs;
- the Jacobian determinant is the product of the derivatives of the moves: exact and positive,
  so the map cannot fold;
- with more steps the map converges to the flow of the whole field, with order two (the error
  falls by four when the steps double). `t` is a time as in `CPAWarp` and `t=-1` is the inverse,
  but with a fixed number of steps two halves of the time are the whole time with twice the
  steps, not with the same ones;
- the map is continuous, and its first derivatives jump across the lines of the grid and their
  images (the determinant does not).

The exact inverse is not special to these flows: any increasing map of one coordinate whose
parameters depend on the others gives it, as in the coupling layers of normalising flows. What
the closed form adds is that the parameters are a velocity field, with a time and a flow that
the map approaches.

### A C1 field

```python
smooth = BoxWarp(n_cells=(8, 8), n_steps=2, field="quadratic")   # 160 parameters
moved, log_det = smooth.forward_with_log_determinant(points, 0.2 * torch.randn(4, smooth.n_params))
```

With `field="quadratic"` the component along each axis is a tensor-product quadratic B-spline
on the same grid (clamped knots), whose coefficients on the two faces across its axis are zero,
so that it vanishes there. The field is C1. The parameters are B-spline coefficients: for the
component k, n_k along its own axis (the n_k + 2 of the spline minus the two on the faces) by
n_j + 2 along every other axis j. With `basis="step"` (the default) they are steps of the
coefficients along the component's own axis, minus the straight line, as in `step_basis`; with
`basis="nodal"` they are the coefficients themselves. `box.fields(theta)` returns the
coefficients, `box.velocity(points, theta)` the field.

On a line parallel to the axis k that component is a C1 piecewise-quadratic function of one
variable. Its flow also has a closed form inside each cell: a Möbius map of the time, written as
one expression for every sign of the local discriminant D = q'² - 4 A q (and for A = 0, where it
is the CPA flow), with a closed-form time to reach the end of the cell. Each sub-step is that
flow, and the schedule is the same as with the affine field. So:

- exact: each sub-step, which is the flow of its one-component field to rounding; the inverse,
  which is the same sub-steps backwards, for any number of steps and any strength of the field;
  the log-determinant, which is the sum of the log-derivatives of the sub-steps, so the
  determinant is positive;
- not exact: the composed map is not the flow of the field. The group law holds within a
  sub-step only, and the map converges to the flow of the whole field with order 2 (the error
  falls by four when the steps double);
- the map is C1: the jump of its Jacobian between neighbouring points falls with their distance,
  where with the affine field the Jacobian jumps across the grid lines and their images.

Measured on the prototype this option was ported from (float64, CPU, 28 December 2026), and
checked again by the tests:

- the order 2 is clean in both the map and the log-determinant (local orders 1.94 to 2.03 from
  32 steps on, in 2D and 3D). With the affine field the order is about 2 on average, but the
  local orders range from 0.45 to 4.7;
- the gradient of the mean log-determinant in the parameters converges with the steps, to
  between 8e-6 and 3e-4 relative at 1,024 steps. With the affine field it does not converge
  regularly, because the log-determinant of its true flow is itself rough in the parameters.

Caveats:

- bounded work: a sub-step runs in rounds, each of which takes a point across at most one knot,
  and runs as many as a bound allows: the field is a convex combination of B-spline coefficients,
  so no point is faster than the largest of them, and K knots need K - 1 whole cells of travel
  (the argument, with its slack for rounding, is in `box._quadratic_rounds`; tests try it on
  points next to knots and zeros, fields as fast as allowed for as long as allowed, and strong
  fields for long times). The rounds have no data-dependent control, so they suit a GPU and
  `torch.compile`. Eager on the CPU, where asking costs nothing, the first round is run only on
  the points that the coefficients of their cell can carry to the knot ahead, and each later
  round only on the points that crossed one in the round before; the result is that of running
  every round on every point, to the last bit but for the vectorised and scalar code of a
  transcendental function;
- `compiled=True` works as with the affine field: the four stages of a sub-step are compiled,
  each kind of input with a copy of its own, and the gathers stay outside them. On the Apple GPU
  the fused backward pass of a round needs more than the 31 buffers that Metal allows a kernel,
  so there inductor is told not to give a fused kernel more than 20. The first call compiles
  for tens of seconds per kind of input (40 to 100 seconds on a loaded CPU, with the backward
  pass); the map and its gradients agree with the eager ones to rounding;
- cost: one indicative run (28 December 2026, Apple Silicon, PyTorch 2.15, float32,
  `n_steps=4`, the default number of threads, parameters 0.3 times a standard normal; the
  machine was shared with other jobs, which were quiet at the time; milliseconds, forward /
  forward and gradient):

  | | affine | quadratic, before (eager, rounds on every point) | quadratic, now |
  |---|---|---|---|
  | CPU, 16 x 16 cells, 100,000 points | 94 / 202 | 241 / 543 | 147 / 325 |
  | CPU, 8 x 8 x 8, 30,000 | 30 / 62 | 93 / 189 | 73 / 149 |
  | CPU compiled, 16 x 16, 100,000 | 24 / 57 | (not available) | 48 / 118 |
  | CPU compiled, 8 x 8 x 8, 30,000 | 15 / 36 | (not available) | 30 / 83 |
  | Apple GPU, 16 x 16, 100,000 | 22 / 55 | 52 / 136 | 46 / 123 |
  | Apple GPU, 8 x 8 x 8, 30,000 | 20 / 46 | 51 / 133 | 44 / 119 |
  | Apple GPU compiled, 16 x 16, 100,000 | 8.5 / 18 | (not available) | 8.7 / 24 |
  | Apple GPU compiled, 8 x 8 x 8, 30,000 | 9.9 / 24 | (not available) | 10.2 / 27 |

  So the quadratic field costs 1.6 (2D) and 2.4 (3D) times the affine one eager on the CPU,
  where it cost 2.6 to 3.1 times, 2.0 to 2.3 times compiled on the CPU, and about as much
  compiled on the Apple GPU, forward. Eager on the CPU the gain comes from following only the
  points that can cross a knot, from series written by Horner's rule instead of with powers,
  and from a sum over the coefficient lines whose backward pass does not fill a tensor per
  line; on the Apple GPU, from one round less per sub-step. Not timed on an NVIDIA GPU, and
  there is no kernel of its own;
- the numerics are more delicate than CPA's. The closed form avoids every `inf`, cancellation
  and gradient trap found in the prototype (series near D = 0, a form without cancellation next
  to unstable zeros, logarithms only where `exp` underflows, knot values shared exactly between
  neighbouring cells). Two limits remain. A point whose path passes a near-double zero that
  rounding puts at D >= 0 is stopped there; the true time to pass it is at least π/√|D|, which
  is very long. A point contracted by e^-40 onto a stable zero cannot be brought back by the
  inverse in float64, by any method;
- only C1: along this route the next degree, cubic, has no closed-form flow.

### A field that changes in time, on several scales

```python
from diffwarp.split import SplitFlow

flow = SplitFlow(n_cells=(8, 8), levels=3, n_blocks=4, n_steps=2, field="quadratic")
theta = 0.1 * torch.randn(2, flow.n_params)     # grids of 2 x 2, 4 x 4 and 8 x 8 cells, 4 fields in time
pixels = flow.grid((32, 32))
warped, log_det_warped = flow.forward_with_log_determinant(pixels, theta)
unwarped = flow.inverse(warped, theta)          # the blocks backwards: exact, as in BoxWarp
energy = flow.kinetic_energy(theta)             # [2]: sum over the blocks of ||v_b||^2 / n_blocks
```

`SplitFlow` runs the sub-steps of `BoxWarp` (it calls `box_flow` and changes nothing in it), with
two additions:

- time: with `n_blocks=B > 1` the velocity is piecewise constant in time. On the unit time
  interval block b holds on [b/B, (b + 1)/B) and runs its own `n_steps` symmetric steps. Every
  sub-step is still the exact flow of a one-component field, so the inverse (the blocks in
  reverse order, each with its time negated) and the log-determinant (the sum over all
  sub-steps) are exact for the computed map. With `n_blocks=1` it is a stationary field, and
  with one level it is `BoxWarp` exactly: the same parameters, the same numbers;
- scales: the component k of every block is a sum of fields on nested grids (`levels`: an
  integer for grids halving from `n_cells`, or a list of grids that divide it, coarse to fine),
  each parametrised as `BoxWarp` parametrises its own grid (steps along the axis k by default).
  A continuous piecewise-linear function on a grid is one on every grid that refines it, and a
  clamped quadratic B-spline is one on every refining grid (knot insertion), so the sum is a
  field on the finest grid: a fixed linear map, `diffwarp.split.prolongation`, applied axis by
  axis, takes the parameters of all levels to the coefficients of the finest grid, where the flow
  runs. The levels describe the same set of fields in other coordinates (they are redundant);
  whether those coordinates help gradient descent has not been measured.

What `t` means differs between the two modes:

- stationary: `t` is the time for which the field flows; `t=-1` and `-theta` are the inverse;
- time-varying: every block flows for `t / n_blocks`, in order, so `t` scales the duration of
  every block (equivalently, every velocity). It is not the map at an intermediate time of the
  path. Neither `t=-1` nor `-theta` is the inverse, since the inverse also runs the blocks in
  reverse order: use `inverse`.

`squared_norms(theta)` is, per block, the integral of |v|² over the box with velocities in units
of its side (the mean of |v|² over the domain), computed exactly from the coefficients and the
Gram matrices of the axes. `kinetic_energy(theta)` is their mean, the energy of the path on the
unit interval; the map of `forward(t=s)` is the path of s v, with s² times that energy.
`velocity(points, theta)` gives the field of every block, `fields(theta)` its coefficients on the
finest grid. Nothing has been fitted with `SplitFlow`; it has no compiled path, and it is imported
from `diffwarp.split` (not yet from `diffwarp`).

### Faster, compiled

```python
box = BoxWarp(n_cells=(8, 8), n_steps=2, compiled=True)
```

A sub-step is a few hundred tensor operations, each a pass over all the points, and that is
where its time goes. `compiled=True` runs the stages of a sub-step through `torch.compile`,
which fuses them into a few loops. The map is the same to rounding and so are its gradients
(gradients of gradients are not available). The first calls compile, 5 to 30 seconds for each
kind of input (device, precision, number of dimensions, with or without gradients), so it is for
images and volumes used many times: with a few thousand points it is no faster on the CPU.

```bash
python benchmarks/bench_box.py mps large compile
python benchmarks/fit_box.py
python benchmarks/metal_box.py
```

compare it with the usual way of integrating a velocity field on the pixels of an image, scaling
and squaring (7 squarings), whose inverse is scaling and squaring of the opposite field. One run
(2026-12-08, Apple Silicon, 6 CPU threads, PyTorch 2.15, float32, `n_steps=2`; forward / forward
and gradient in milliseconds, for the map at every pixel):

| pixels, cells | BoxWarp | BoxWarp, compiled | scaling and squaring |
|---|---|---|---|
| CPU: 256 x 256, 8 x 8 | 64 / 125 | 9.7 / 23.6 | 5.0 / 14.7 |
| 512 x 512, 16 x 16 | 102 / 200 | 22.6 / 56.5 | 13.7 / 40.8 |
| 64 x 64 x 64, 8 x 8 x 8 | 164 / 333 | 45.5 / 113 | 42.6 / 132 |
| 128 x 128 x 128, 16 x 16 x 16 | 573 / 1907 | 332 / 849 | 324 / 1104 |
| Apple GPU: 256 x 256, 8 x 8 | 7.1 / 13.5 | 3.7 / 7.0 | 0.5 / 0.9 |
| 512 x 512, 16 x 16 | 10.6 / 23.3 | 5.4 / 12.4 | 0.6 / 1.7 |
| 64 x 64 x 64, 8 x 8 x 8 | 18.4 / 39.0 | 15.6 / 29.8 | 1.0 / 2.4 |
| 128 x 128 x 128, 16 x 16 x 16 | 172 / 349 | 124 / 265 | 9.0 / 24.4 |

That run shared the CPU with other jobs: on the idle machine scaling and squaring took 10.9 /
33.8 ms for 512 x 512, a fifth less, so the rows are to be compared with each other. After the
map and its inverse a
pixel of the 256 x 256 image is back within 0.0001 pixels with `BoxWarp`, which is the rounding
of float32 (1e-13 in float64), and within 0.02, 0.14 and 1.2 pixels with scaling and squaring
when the largest velocity is 0.05, 0.15 and 0.4 sides of the box per unit of time.

`fit_box.py` recovers a known deformation of a 128 x 128 image from the image and its deformed
copy, by Adam from the identity. The deformation is the flow of a few sines, which no method
represents. Mean of three images; "map" is the mean distance in pixels between the recovered map
and the true one, which is 1.7 and 4.3 pixels before fitting:

| largest displacement | | BoxWarp, 8 x 8 cells | BoxWarp, 16 x 16 | the same field, scaling and squaring, 8 x 8 / 16 x 16 | a velocity per pixel, scaling and squaring, best penalty / no penalty |
|---|---|---|---|---|---|
| 4 pixels | map | 0.17 (step basis), 0.16 (nodal) | 0.18, 0.12 | 0.15 / 0.12 | 0.31 / 1.48 |
| | round trip, pixels | 0.00002 | 0.00002 | 0.04 / 0.04 | 0.04 / 4.8 |
| 10 pixels | map | 0.44, 0.36 | 0.49, 0.52 | 0.36 / 0.58 | 0.83 / 3.29 |
| | round trip, pixels | 0.00002 | 0.00002 | 0.09 / 0.16 | 0.5 / 11 |
| | ms per iteration, CPU | 18 (14 to 19 compiled) | 18 (15 to 19 compiled) | 5.7 | 3.6 to 3.8 |

What it says: the map is recovered as well as with scaling and squaring of the same field, and
both do better than a velocity per pixel with a penalty on its differences, so the accuracy
comes from the field with few parameters and not from how it is integrated. What `BoxWarp` adds
is the inverse, exact instead of to a tenth of a pixel, and a determinant that is known and
positive (the velocity per pixel folds 3 to 6 % of the pixels without a penalty). The two bases
do about as well as each other.

It pays for them in time. As plain tensor operations it is 2 to 13 times slower than scaling
and squaring on the CPU and 14 to 19 times on the Apple GPU. Compiled, it is between twice as
slow (256 x 256) and on a par (volumes) on the CPU, and 7 to 16 times slower on the Apple GPU.
On the small images of the fit compiling gains little: the time there is not in the points.

The map itself is not what is slow. `benchmarks/metal_box.py` is a prototype of a sub-step in
two dimensions as one kernel written by hand for the Apple GPU, in which every point walks
through its cells in a loop of its own. It has no backward pass, so nothing can be trained with
it, and it is not part of the library. Forward, at every pixel and in milliseconds:

| pixels | the kernel by hand | BoxWarp | BoxWarp, compiled | scaling and squaring |
|---|---|---|---|---|
| 256 x 256 | 0.24 | 7.0 | 3.9 | 0.39 |
| 512 x 512 | 0.34 | 11.1 | 5.3 | 0.60 |
| 2048 x 2048 | 3.0 | 174 | 48 | 11.1 |

It agrees with the library to 0.0004 pixels on that field and to 0.005 on a field seven times
stronger, where its round trip is up to 0.04 pixels (it uses `log(1 + u)` and `exp(z) - 1`
where the library uses `log1p` and `expm1`). With a kernel of its own, and the gradients
written by hand that it would need, the map would be faster than scaling and squaring.

The backward kernel was not written (the author declined it on 9 December 2026). How it would
go, derived and neither implemented nor checked: the adjoint of a sub-step needs only the
number of cells that each point crossed and the vertex velocities again, and the sum into the
field can be left to PyTorch, from a window of vertex gradients per point.

What was tried to make `BoxWarp` faster and did not work, so that nobody tries it again:

- Compiling the whole flow as one graph. On the Apple GPU it fails, because Metal allows 31
  buffers per kernel; on the CPU it compiles again whenever the number of rounds changes.
- `flat[idx]` and a gather inside a compiled stage. Their backward pass is slow, which is why
  `torch.gather` stays outside the compiled stages and the sum into the field is dealt into 16
  lanes on the CPU.
- One compiled function for every kind of input. It reaches PyTorch's limit of 8 recompilations
  across devices, precisions and dimensions, which is why there is a copy of the stages per
  kind of input.
- Compacting the points that are still moving. It is 3 times slower on the Apple GPU.

Not tried: an NVIDIA GPU (`torch.compile` there, or a kernel), real images, fitting in 3D.

What it does not say: one kind of image and of deformation, three images, one image size, plain
Adam with a learning rate per method chosen on a fourth image, no multiresolution and no
comparison with a registration library. It is not a registration benchmark.

### The flow itself, on triangles

```python
from diffwarp import TriangleWarp

mesh = TriangleWarp(n_cells=(8, 8))             # 8 x 8 squares, four triangles each; 254 parameters
speeds = 0.03 * torch.randn(4, mesh.n_params)   # one field per row: the velocities at the vertices
pixels = mesh.grid((64, 48))                    # [64 * 48, 2]

carried = mesh(pixels, speeds)                  # [4, 3072, 2]: where each point is after one unit of time
returned = mesh.inverse(carried, speeds)        # the flow run backwards: the points again
carried, log_area = mesh.forward_with_log_determinant(pixels, speeds)
halfway = mesh(pixels, speeds, t=0.5)           # half the time; half again from there is `carried`
```

`TriangleWarp` is not a splitting: it is the flow of its field, in two dimensions. Every cell of
the grid is cut into four triangles around its centre. The field has a velocity at every vertex
(the corners and the centres), is affine inside each triangle and continuous across the edges,
and has no component across the sides of the square, so that no point leaves. The parameters
are those velocities.

Inside a triangle the flow has a closed form, the exponential of a 2 x 2 matrix. The time at
which the trajectory leaves the triangle does not, but it is the root of a function of one
variable that is known in closed form, and so are the times at which that function turns: between
two of them it is monotone and the root is found to rounding, by a few Halley steps inside a
bracket. A point is followed from triangle to triangle until its time is used up. From that:

- it is the flow, to rounding, and not an approximation with a number of steps: two stretches
  of time are their sum, and the inverse is the flow backwards;
- the log of the Jacobian determinant is the divergence added along the trajectory, the trace
  of each triangle times the time spent in it: exact, and the map cannot fold;
- the gradients with respect to the velocities, the points and the time are exact, and the
  search for the roots is not differentiated. The field is continuous across an edge, so where
  a point ends does not depend, to first order, on when it crossed; the determinant does, and
  the derivative of the crossing time is given by the implicit function theorem;
- a point costs what the triangles it crosses cost, so the map is slower for a stronger field
  and for a finer mesh;
- the first derivatives of the map are continuous where the trajectory crosses the edges. They
  are not defined at a point that stays on an edge or at a vertex (an edge that the field runs
  along, a vertex where the field is zero): each triangle around it gives its own.

It is for the plane only. In three dimensions the times at which the function turns have no
closed form.

```bash
python benchmarks/bench_triangle.py mps
```

compares it with two ways of integrating the same field in steps. "Fixed steps" is the scheme
of libcpab and FG-CPAB, written here on the tables of `TriangleWarp`: the time is cut in equal
steps and in each one a point moves with the flow of the triangle it starts the step in, as if
it did not leave it. Scaling and squaring samples the field at the pixels. `BoxWarp` is another
map, there for its cost. One run (2026-12-09, the same machine, shared with other jobs; 512 x
512 pixels, 16 x 16 cells, float32; "error" is the distance to the flow in float64, mean /
largest, and times are forward / forward and gradient in milliseconds):

| | error, pixels | round trip, pixels | CPU | Apple GPU |
|---|---|---|---|---|
| **largest velocity 0.1**: a pixel moves 14 pixels on average, 53 at most, through 2.6 triangles | | | | |
| `TriangleWarp` | 0.00002 / 0.0002 | 0.0003 | 129 / 145 | 76 / 87 |
| fixed steps, 10 | 0.010 / 0.37 | 0.42 | 16 / 37 | 4.4 / 8.1 |
| fixed steps, 50 | 0.0006 / 0.015 | 0.019 | 86 / 185 | 19 / 35 |
| fixed steps, 200 | 0.0014 / 0.008 | 0.009 | 349 / 823 | 73 / 136 |
| scaling and squaring, 7 squarings | 0.027 / 0.25 | 0.48 | 9.9 / 38 | 0.5 / 1.2 |
| `BoxWarp`, 2 steps | | | 43 / 82 | 9.0 / 19 |
| **largest velocity 0.3**: 39 pixels on average, 129 at most, through 5.7 triangles | | | | |
| `TriangleWarp` | 0.00003 / 0.0007 | 0.002 | 273 / 348 | 193 / 221 |
| fixed steps, 10 | 0.18 / 12 | 26 | 17 / 35 | 4.4 / 8.0 |
| fixed steps, 50 | 0.007 / 0.46 | 1.05 | 88 / 176 | 19 / 36 |
| fixed steps, 200 | 0.0013 / 0.040 | 0.062 | 398 / 842 | 73 / 136 |
| scaling and squaring, 7 squarings | 0.20 / 2.2 | 5.9 | 9.7 / 38 | 0.6 / 1.2 |
| `BoxWarp`, 2 steps | | | 66 / 142 | 11 / 27 |

In float64, where the rounding is out of the way (256 x 256 pixels), a round trip of
`TriangleWarp` ends within 3e-13 and 1e-12 pixels of where it started and two stretches of time
agree with the whole within 5e-13. Fixed steps are off by at most 0.17, 0.007, 0.0005 and
0.00002 pixels with 10, 50, 200 and 1000 steps at velocity 0.1, and by 6.2, 0.25, 0.011 and
0.0006 at velocity 0.3. With 32 x 32 cells and velocity 0.1 a point crosses 4.0 triangles and
`TriangleWarp` takes 182 / 193 ms on the CPU and 130 / 148 on the Apple GPU.

What it says: the flow with no steps is within reach. On the CPU it costs what 75 to 150 fixed
steps cost forward and what 40 to 100 cost with the gradient: the search for the roots is not
differentiated, so the gradient adds less than a third to its time, and it doubles that of the
steps. It is right to the rounding where 50 steps are off by 0.015 to 0.5 pixels, and in
float32 more steps stop helping: 200 are worse on average than 50 for the weak field, since
each one rounds. Its inverse is as exact as the map, and the steps do not undo themselves: with
50 of them a pixel comes back between two hundredths of a pixel and a pixel away.

It is the slowest map here. On the CPU it takes 3 to 4 times what `BoxWarp` takes, which also
has an exact inverse and determinant (of another map, which is not the flow), and 13 to 28
times what scaling and squaring takes, 4 to 9 with the gradient. On the Apple GPU it gains
less than a factor of two, and 50 fixed steps are 4 to 10 times faster there: the points are
followed in rounds that each ask how many are left, the triangles are read by index, and the
number of rounds is that of the point that crosses most. Its time grows with the triangles
crossed, as the finer mesh and the stronger field show.

What it does not say: nothing has been fitted with it, so whether the exactness changes a
result is not known, and with `BoxWarp` it did not (see above). The fields are of one kind,
smooth and drawn at random. The fixed steps are this library's tensors and not the code of
libcpab or FG-CPAB (FG-CPAB runs on CUDA only), so their times are not those. The run shared
the machine: an earlier one under a heavier load gave 176 / 195 ms for `TriangleWarp` and 166 /
233 for 50 fixed steps in the first block, so the ratios between rows are good to a factor of
one and a half, not better.

`TriangleWarp` also has a compiled kernel (`TriangleWarp(n_cells, gradient="kernel")`, C++ on
the CPU and CUDA on an NVIDIA GPU, built in its own module so using `CPAWarp` or `SimplexWarp`
does not compile it). Each point is followed from triangle to triangle in compiled code and the
backward pass replays the trajectory with O(1)-stack checkpointing, keeping nothing per crossing.
On the CPU of this Mac (512 x 512 pixels, 8 x 8 cells, strength 0.3, `benchmarks/results/triangle_kernel_cpu.txt`):
in float32 it takes 55.7 ms forward and 119.9 ms forward and backward, against 1,387.8 and
2,043.5 ms as tensor operations (24.9 and 17.0 times faster); in float64, 66.8 and 146.2 ms
against 1,892.5 and 2,748.3 ms (28.3 and 18.8 times faster), agreeing with autograd to 6e-15 in
float64 and 2e-6 in float32 (Apple M5 Max, CPU only). On a Tesla T4 (15 December 2026) an earlier
version of this kernel (the swarm's first round, before the `nd-kernels` changes) compiled and ran
in 3.1 to 4.3 ms forward against 343 to 429 ms as tensor operations, agreeing with the CPU to 3e-7
in float32; `triangle.cu` is unchanged since, but `triangle.h`, which it shares with the CPU, has
changed, and this version has not been compiled or run on a GPU.

In `gradient="autograd"`, float32 trajectories that run into strongly contracting sinks keep their
precision by stepping from the fixed point of the triangle, and very long steps use closed forms
on the points that need them; with plain Taylor series there instead, as `main` does, a strong
float32 field gives NaN (`tests/test_triangle_pair.py`). That has a cost where those paths trigger. Against `main`
(`benchmarks/triangle_autograd_vs_ref.py`, CPU, Apple M5 Max, minimum over 3 alternating rounds,
`benchmarks/results/triangle_autograd_vs_main.txt`), forward / backward:

| field N(0, 1) times | cells | batch x points | dtype | this branch / `main` |
|---|---|---|---|---|
| 0.3 | 8 x 8 | 4 x 5,000 | float32 | 1.01 / 0.96 |
| 0.3 | 8 x 8 | 4 x 5,000 | float64 | 1.05 / 1.01 |
| 1.0 | 8 x 8 | 4 x 5,000 | float32 | 1.15 / 1.17 |
| 0.3 | 16 x 16 | 8 x 2,000 | float32 | 1.16 / 1.13 |

Turning both paths off removes the difference (1.00 to 1.03 forward, 0.95 to 0.97 backward in the
same harness); each of them is needed by a float32 strong-field test, so they stay on.

### The same field in fixed steps, compiled

```python
from diffwarp import SimplexWarp

stepped = SimplexWarp(n_cells=(8, 8), n_steps=50)   # the mesh, the field and the 254 parameters of `TriangleWarp`
near = stepped(pixels, speeds)                      # [4, 3072, 2]: `carried`, up to the error of 50 steps
undone = stepped.inverse(near, speeds)              # the same steps backwards: close to `pixels`, not equal

solid = SimplexWarp(n_cells=(4, 4, 4), gradient="kernel")   # a cube: 4 x 4 x 4 boxes of five tetrahedra; 225 parameters
```

`SimplexWarp` is the scheme of libcpab and FG-CPAB. The field is affine on each triangle or
tetrahedron of a mesh and continuous, the time is cut into `n_steps` equal steps, and in each
one a point moves with the map of the piece it starts the step in, as if it did not leave it:
the exact flow of that piece (`step="exp"`, what those libraries do) or its expansion to second
order, which is a midpoint step (`step="midpoint"`). In the plane the mesh, the field and the
parameters are those of `TriangleWarp`. In three dimensions every box of the grid is cut into
five tetrahedra, one in the middle and one on each of four corners, alternating from a box to
the next so that the faces agree. Both are the meshes of libcpab and FG-CPAB, piece by piece
(the benchmark below checks it against the tessellation of FG-CPAB). The parameters are the
velocities at the vertices, without the component across the border.

What that gives, against the maps above:

- an approximation to the flow, of order two: exact while a point stays in its piece, and off
  by the square of the step where it changes piece, so the error falls by four when the steps
  double (`tests/test_simplex.py` measures it against `TriangleWarp` in the plane and against
  an ODE solver in space);
- no exact inverse: the same steps backwards undo the map up to that error;
- a log of the Jacobian determinant via `forward_with_log_determinant` and
  `inverse_with_log_determinant`, in both `gradient="autograd"` and `gradient="kernel"`. Summing
  the piecewise-constant divergence over the steps alone converges to the flow's log-determinant
  but its gradient does not (it stays off by 6 to 39 % because it misses where steps cross faces).
  With the default `crossing_term=True`, each step segment is walked through the faces it crosses
  using differentiable barycentric crossing fractions; gradient error falls below 1 % in 2 to 8
  steps in 2D and 4 to 32 steps in 3D (`benchmarks/results/simplex_crossing_steps.txt`). `BoxWarp`
  and `TriangleWarp` still give an exact determinant of their map without steps;
- a map that is not continuous: two pieces that share a side move its points to places that
  differ by something of the order of the square of the step, so the end of a trajectory jumps
  when one of its steps starts on the other side;
- gradients that are those of the steps taken: the derivative of the map that is computed,
  on each side of those jumps, and not an approximation to that of the flow;
- steps that have to be short for the field. A step can leave a point outside the domain,
  where it moves with the map of the piece next to it (libcpab and FG-CPAB also move it with
  a piece of the border), and the field of a piece keeps growing with the distance. What counts
  is the length of a step times the largest change of the velocity per unit of length in a
  piece. Under 0.2 no point ended outside in the trials; near 1 a few in ten thousand did, by
  a thousandth of the side at most; from 2 on some ended farther than the side of the domain:
  with velocities of deviation 1 at the vertices of 30 x 30 rectangles and 50 steps, 7% of the
  points end outside, some of them 1e32 away. More steps or a weaker field bring it down, and
  `TriangleWarp` and `BoxWarp` have no such limit;
- a cost that is `n_steps` steps for every point, whatever the field, and that hardly grows
  with the mesh (see the measurement below).

`gradient="autograd"`, the default, takes the steps with tensor operations, on any device, and
keeps all of them for the backward pass. `gradient="kernel"` takes them in compiled functions,
one point at a time: C++ on the CPU, with the points shared among the threads of PyTorch, and
CUDA on an NVIDIA GPU, with one thread per point. They are built with those of `CPAWarp` the
first time either is used (see "The same gradients, compiled"). What a step adds to a point is
the same affine function for all the points of a piece, so its coefficients are computed first
for every piece, with tensor operations whose gradients are those of autograd, and the kernels
only take steps. For `step="exp"` they are an exponential of a small matrix per piece, minus
the identity. It is computed with a series and not with `torch.linalg.matrix_exp`: taking the
identity from the result of that function loses the digits of a short step in float32, and its
backward pass costs more the larger the incoming gradient (on the CPU, with 16 maps of 20 x 20
rectangles and 125,000 points, it had not ended after half an hour). The backward kernel keeps nothing of the forward pass: each point takes its
steps again, keeping one position every few of them, goes back through them, and adds to the
sums of each piece it was in. Nothing of the size of the points is kept but the result. What
grows with the mesh is the table of those coefficients, one row per piece and per map, and what
autograd keeps to differentiate it (the measurement below has how much). The map on the CPU is
that of the tensor operations bit for bit, and the gradients agree with theirs to rounding
(`tests/test_simplex.py`).

It follows the design of FG-CPAB (a kernel for the map and one for the backward pass, which
adds a few numbers per point to sums per piece), with these differences:

- the forward pass of FG-CPAB takes the exact step of each piece and its backward kernel
  integrates again with midpoint steps (`cpab/pytorch/transformer.py` and `cpab/core` of its
  repository), so its gradient is that of another map than the one it computes. Here the two
  passes take the same steps, of either kind. How far the two gradients are is not measured:
  see below;
- the parameters are the velocities at the vertices, and FG-CPAB's are coefficients in a basis
  of the fields that vanish on the border, with columns of norm one;
- there are gradients in the points and in the time, float64 as well as float32, and a kernel
  for the CPU;
- not here: the correction of FG-CPAB for the steps that change piece (`adaptive_substeps`),
  its priors over the fields, and more than 256 steps in the kernels.

Measured as FG-CPAB measures itself in two and three dimensions (the figure of its README: 16
maps of 125,000 points, float32, 50 steps, more and more cells along each axis), on the CPU of
this Mac (2026-12-13, Apple Silicon, 6 threads, PyTorch 2.15, on mains;
`benchmarks/fgcpab_protocol_nd.py`, and `benchmarks/results/fgcpab_protocol_nd_cpu.txt` has
every size). The velocities at the vertices are normal with deviation 0.1, with which a point
moves about a twentieth of the side. Each entry is for 2 / 10 / 30 cells along each axis in the
plane (16 / 400 / 3,600 triangles) and for 2 / 10 / 20 in space (40 / 5,000 / 40,000
tetrahedra):

| | forward, ms | `backward()`, ms | memory, MiB |
|---|---|---|---|
| triangles, tensor operations | 566 / 571 / 577 | 907 / 767 / 666 | 3,978 / 3,978 / 4,002 |
| triangles, `gradient="kernel"` | 197 / 195 / 197 | 364 / 373 / 397 | 48 / 50 / 86 |
| the same, `step="midpoint"` | 195 / 196 / 197 | 366 / 372 / 389 | 48 / 48 / 59 |
| triangles, tensor operations on the Apple GPU | 264 / 267 / 271 | 357 / 329 / 335 | not measured |
| tetrahedra, tensor operations | 1,416 / 1,430 / 1,528 | 1,906 / 1,670 / 1,786 | 6,710 / 6,778 / 7,188 |
| tetrahedra, `gradient="kernel"` | 287 / 296 / 357 | 626 / 645 / 743 | 72 / 138 / 644 |
| the same, `step="midpoint"` | 288 / 303 / 355 | 631 / 685 / 753 | 72 / 103 / 296 |
| tetrahedra, tensor operations on the Apple GPU | 725 / 717 / 673 | 899 / 858 / 833 | not measured |

The result alone takes 15 MiB in the plane and 23 in space. The rows of the Apple GPU are in
`fgcpab_protocol_nd_mps.txt`; PyTorch keeps no peak of its memory there, and there is no kernel
for it. What the table says:

- the kernel is 2.9 to 3.2 times faster forward than the tensor operations and 1.7 to 2.5
  times faster backward on triangles, and 4.3 to 4.9 and 2.4 to 3.0 times on tetrahedra;
- its time hardly depends on the mesh: in the plane the forward pass is the same from 16 to
  3,600 triangles and the backward pass grows by a tenth; in space they grow by a quarter and
  a fifth from 40 to 40,000 tetrahedra. The kind of step does not change it, and neither does
  `validate=False` (a row of the results file);
- its memory is three times the result with few pieces: 83 times less than that of the tensor
  operations on triangles and 93 times less on tetrahedra. It grows with the pieces: the
  table of the steps and what autograd keeps of it take, per piece and per map, 0.7 kB on
  triangles and 0.9 kB on tetrahedra with exact steps, and 0.2 and 0.4 kB with midpoint
  steps. With 3,600 triangles it is 86 MiB, 47 times less than the tensor operations; with
  40,000 tetrahedra, 644 MiB, 11 times less, and 296 MiB with midpoint steps;
- on the Apple GPU the tensor operations are about twice as fast as on the CPU. The kernel on
  the CPU is still faster forward, 1.3 to 1.4 times in the plane and 1.9 to 2.5 in space;
  backward the Apple GPU is up to 1.2 times faster in the plane and the kernel 1.1 to 1.4
  times faster in space;
- libcpab was measured on the same CPU up to where it could be: its C++ extension did not
  compile in this run, so it took its path of plain PyTorch, and the singular value
  decomposition of its basis did not converge with 5 x 5 rectangles. With 2 and 10 cells in
  the plane it takes 1.5 s forward, 0.56 s backward and 4.1 to 5.4 GiB; with 2 and 5 in space,
  2.4 s, 2.1 s and 8.6 GiB. That is not its fastest path, so these say little about it.

Not measured in that first run: FG-CPAB, which runs on CUDA only. Two later updates change the
CPU and GPU picture:

- **ARM64 NEON kernel and low-memory `exp` table on the CPU** (15 December 2026, Apple M5 Max,
  6 threads, 16 maps x 125,000 points, float32, 50 steps, `benchmarks/results/simplex_cpu_neon.txt`).
  Vectorising the float32 step loop 4-wide in NEON (without FMA, staying bit-for-bit identical to
  the tensor operations forward) and replacing the 4 x 4 padded series with a chunked
  block-triangular custom autograd function brings `gradient="kernel"` to **39.4 / 39.1 / 42.3 ms**
  forward and **157.2 / 156.0 / 163.8 ms** backward on triangles (2 / 10 / 30 cells, 4.6–4.8 times
  faster forward and 2.4 times faster backward than the scalar kernel above) and **63.1 / 73.8 /
  134.7 ms** forward and **235.6 / 257.2 / 396.4 ms** backward on tetrahedra (2 / 10 / 20 cells,
  2.9–4.3 times faster forward and 1.9–2.5 times faster backward), while cutting 20 x 20 x 20 peak
  process RSS from 907 to 538 MiB. Regular-grid points run within a few per cent of uniform ones
  (35.9 / 38.9 / 43.1 ms forward in 2D; 58.6 / 73.4 / 127.0 ms in 3D).
- **First Tesla T4 measurement against FG-CPAB** (15 December 2026, before the chunked
  block-triangular `exp` table; 16 maps x 125,000 points, float32, 50 steps, one session): FG-CPAB
  was faster forward at every size (2.2–9.1 ms vs 5.3–14.2 ms in 2D; 9.7–30.5 ms vs 11.3–82.9 ms
  in 3D) and used 3 to 5 times less memory (16–20 / 23–114 MiB vs 49–67 / 70–570 MiB). Backward,
  diffwarp won on coarse meshes (8.8–23.6 vs 11.8–24.9 ms up to 10 cells in 2D; 27.3–54.7 vs
  31.7–58.3 ms up to 5 cells in 3D) and tied or won across all 2D sizes with `step="midpoint"`
  (9.0–32.5 vs 11.8–32.7 ms), while losing on fine 3D meshes (up to 354.8 vs 82.0 ms at 20 cells).
  On FG-CPAB's own fields the maps agreed to 2e-6 in the median and the gradients differed by
  1e-4 to 4e-4 (1e-5 to 1e-4 with midpoint steps). A fresh T4 run with the chunked `exp` table,
  the compiled log-determinant kernel, and central finite-difference gradient accuracy
  (`benchmarks/t4_suite.py`, `benchmarks/gradient_accuracy_nd.py`, where diffwarp's float64
  gradients match central differences to 1e-10–1e-9 across 2D 2..30 and 3D 2..20) ran on a T4 on
  24–25 December 2026 (`consolidation` at 3dc8d57, step 04 of `benchmarks/t4_suite.py` passed).
- **Tesla T4 after the second performance pass** (26 December 2026, run of the `perf2` branch,
  merged; Colab T4, CUDA 13.0, torch 2.14.1; FG-CPAB at `542b20c` built with its own defaults;
  16 maps x 125,000 points, float32, 50 steps for `SimplexWarp`; median of three interleaved
  rounds of 30 passes; `benchmarks/perf_report.md`). Milliseconds, and peak MiB for one forward
  and backward pass:

  | dims, cells per axis | forward diffwarp / FG-CPAB | backward diffwarp / FG-CPAB | memory diffwarp / FG-CPAB |
  |---|---|---|---|
  | 1D 2 | 0.72 / 0.40 | 1.02 / 4.68 | 9 / 8 |
  | 1D 10 | 0.85 / 0.44 | 2.31 / 3.60 | 8 / 8 |
  | 1D 50 | 1.02 / 0.43 | 1.61 / 3.90 | 8 / 8 |
  | 2D 2 | 3.45 / 1.99 | 8.43 / 10.77 | 15 / 16 |
  | 2D 10 | 7.92 / 7.38 | 20.49 / 24.75 | 17 / 16 |
  | 2D 30 | 9.66 / 9.17 | 27.62 / 32.34 | 28 / 20 |
  | 3D 2 | 9.83 / 9.36 | 27.28 / 31.46 | 23 / 23 |
  | 3D 10 | 22.08 / 22.40 | 66.87 / 73.00 | 57 / 34 |
  | 3D 20 | 24.41 / 30.79 | 79.13 / 81.50 | 86 / 115 |

  diffwarp's backward pass (exact gradients) is faster than FG-CPAB's (approximate ones, 50
  midpoint steps) at every size, by 3% at 3D/20 and up to 4.6 times at 1D/2. FG-CPAB is still
  faster forward in 1D (about 0.4 ms against 0.7 to 1.0 ms) and at 2D/2 (2.0 against 3.5 ms);
  from 2D/10 up the forward passes are within 3-7% of each other, and diffwarp's is faster at
  3D/20 (24.4 against 30.8 ms). FG-CPAB uses less memory at 2D/30 (20 against 28 MiB) and 3D/10
  (34 against 57 MiB); diffwarp uses less at 3D/20 (86 against 115 MiB). The earlier run of
  25 December 2026 (`perf` branch, raw files in `benchmarks/results/perf_t4/`) is in
  `benchmarks/perf_report.md`.

## Install

```bash
pip install .
```

from a clone of the repository (it is not on PyPI yet). It is pure Python and needs only PyTorch.
The one option that compiles something, `gradient="kernel"` of `CPAWarp` and of `SimplexWarp`,
also needs a C++ compiler and `ninja` (`pip install ".[kernel]"` brings `ninja`), and `nvcc` to
run on an NVIDIA GPU.

## Tests

```bash
python -m pytest
DIFFWARP_NO_NEON=1 python -m pytest   # the portable C++ path instead of NEON on ARM64
```

On 24 December 2026 (Apple M5 Max, PyTorch 2.15, Python 3.14, `difw` importable) both gave
3,286 passed and 89 skipped: 51 need a CUDA device, 3 an NVIDIA GPU or a kernel for the Apple
GPU, and 35 are skipped on every machine (fields or settings outside what the test checks).

The tests compare the closed-form flow with an independent ODE solver (SciPy) and, when `difw` is
importable, with `difw` given the same basis; the other families are checked against their
definitions and against autograd. They need `pytest`, `numpy` and `scipy`; those of
`gradient="kernel"` compile it the first time (a minute) and are skipped where there is no
compiler or no `ninja`.

## Comparing the families

```bash
python benchmarks/compare_families.py
```

measures, with the same number of parameters in every family: the cost; how well `inverse` undoes
`forward` on warps of the same strength; how close each family gets to warps that belong to none
of them; and how often a warp is recovered from a signal and its warped copy by plain gradient
descent. `benchmarks/results/` holds the output of one run.

That run (2026-12-08, Apple Silicon, 6 CPU threads, PyTorch 2.15), with 16 parameters unless said:

| | CPA flow, closed form | piecewise linear | rational-quadratic spline | CPA flow, RK4 50 steps | CPA flow, Euler 50 steps |
|---|---|---|---|---|---|
| forward / forward+backward, ms (32 x 1000 points, float32) | 1.12 / 2.35 | 0.32 / 0.53 | 0.52 / 1.08 | 39.1 / 75.1 | 9.3 / 16.5 |
| inverse error, float64 (warps that stretch up to e^3) | 5e-15 | 4e-15 | 1e-14 | 4e-6 | 2e-2 |
| fit error with 7 / 16 / 31 parameters ("smooth, medium" targets) | 9.4e-3 / 2.0e-3 / 5.4e-4 | 1.6e-2 / 4.1e-3 / 9.5e-4 | 2.0e-2 / 1.4e-3 / 2.2e-4 | | |
| warps recovered by Adam: mild / medium / strong / kinked targets | 100 / 75 / 19 / 44 % | 94 / 62 / 12 / 12 % | 94 / 75 / 31 / 31 % | | |

What it says: the closed form is about 30 times cheaper than 50 steps of Runge-Kutta 4 on the same
fields, and inverts to rounding instead of to the truncation error. Among the exact families, the
piecewise-linear map is the cheapest and the least accurate per parameter; the closed-form flow is
the most accurate with few parameters; the spline is the most accurate with many and costs half as
much as the flow. By gradient descent from the identity, the flow and the spline are recovered
about as often (with 16 targets per set, one target is 6 %) and the piecewise-linear map less.
With the vertex velocities as parameters the flow is recovered in 56 / 19 / 6 / 6 % of the cases:
see the next section.

What it does not say: the recovery test uses one synthetic signal, 16 targets per set, Adam, no
regularisation and no network predicting the parameters; and the fits are what L-BFGS finds from
the identity, not a global optimum.

## Which parameters to optimise

```bash
python benchmarks/recovery_study.py
```

asks why the flow is recovered less often, by optimising the same maps in other coordinates
(32 targets per set, output in `benchmarks/results/`):

| parameters | each one acts | recovered, mild / medium targets |
|---|---|---|
| flow, vertex velocities (`nodal_basis`) | locally | 56 / 16 % |
| flow, steps (`step_basis`, the default) | on everything to one side of a vertex | 100 / 81 % |
| piecewise linear, values at the knots | locally | 62 / 12 % |
| piecewise linear, logits of the heights (`PiecewiseLinearWarp`) | on everything to one side of a knot | 97 / 72 % |
| spline, logits (`RationalQuadraticWarp`) | on everything to one side of a knot | 97 / 78 % |

It is the coordinates and not the family: with parameters that act locally, both the flow and
the piecewise-linear map get trapped (in 98 % of their failures the fit has fixed points that the
target does not have: a stretch of the interval moved the wrong way and squeezed); with parameters
that move everything to one side, the first step already points along the true displacement
(cosine 0.8 against 0.4 to 0.5) and the flow is recovered as often as the spline. Fitting the slow
components of the signal first helps all of them (flow with steps 100 / 97 %, spline 100 / 97 %).

This is why `step_basis` is the default of `CPAWarp`. The vertex velocities are still available:

```python
from diffwarp import CPAWarp, nodal_basis

warp = CPAWarp(n_cells=17, basis=nodal_basis(17))   # the same warps as CPAWarp(17), other parameters
```

The saved output (`benchmarks/results/recovery_study.txt`) has two more sets of parameters for
the flow, both of sines, which act everywhere: plain sines are recovered in 44 % of the mild
targets and 6 % of the medium ones, and sines divided by their frequency in 84 % and 50 %. That
is between the vertex velocities (56 % and 16 %) and the steps (100 % and 81 %). Two things
come from the working notes of 8 December 2026 and have no saved output: the ordering of the
table held on a second seed, and in the first comparison of families (16 targets) a sine basis
took the flow from 56 % to 75 % on the mild targets, with the spline at 94 %.

The study has the same limits as the recovery test above; in particular, it says nothing about
parameters that a network predicts.

When a network predicts them, the advantage is not there. Aligning 20 data sets of the UCR
archive for nearest-centroid classification (5 seeds, the configuration chosen on a validation
split; the experiment is outside this repository), the vertex velocities against the steps
changed the mean test accuracy by +0.006 with the within-class variance and its prior (better
in 11 data sets, worse in 8; p = 0.40) and by -0.012 with the inverse consistency (better in 8,
worse in 12; p = 0.04, not corrected for the six comparisons made). Why a network does not
need the steps has not been looked into.

In the same experiment the flow integrated numerically (`NumericCPAWarp`, 8 steps of
Runge-Kutta 4) aligned as well as the closed form: -0.003 in mean accuracy (p = 0.48), at 1.38
times the training time. What the closed form gave there is time, an exact inverse and no
step count to choose, not accuracy.

`benchmarks/bench_cpa.py` compares the closed-form flow with `difw`.

## Memory and compilation

```bash
python benchmarks/measure_resources.py cpu compile
```

Peak memory of one evaluation on the CPU (float32, 16 maps x 125,000 points, whose result alone
takes 7.6 MiB), each figure measured in a process of its own:

| | inference | forward and backward |
|---|---|---|
| CPA flow, from 2 to 200 cells | 231 MiB | 434 MiB |
| CPA flow, periodic | 246 MiB | 441 MiB |
| two CPA flows composed | 238 MiB | 803 MiB |
| CPA flow, `gradient="closed_form"` (below) | 39 MiB | 51 to 56 MiB |
| the same, `block_size=1024` | 8.5 MiB | 8.5 MiB |
| CPA flow, `gradient="kernel"` (below) | 7.6 MiB | 8.1 MiB |
| the same, periodic | 39 MiB | 39 MiB |
| piecewise linear | 106 MiB | 114 MiB |
| rational-quadratic spline | 173 MiB | 288 MiB |

The memory of the flow does not depend on the number of cells, but it is large for each point:
about 57 times the result when training, because every step of the closed form keeps a tensor
of the size of the result for the backward pass of autograd.

The two rows of `gradient="kernel"` are of a later run of the script, of 13 December 2026
(`benchmarks/results/measure_resources_low_power.txt`), made with the laptop on battery in low
power mode. Its memory figures for the other rows are those of this table to about 2 MiB (to 5
in one: the 56 MiB of `gradient="closed_form"` are 51 there); its times are a third higher, so
the times below are those of the earlier run.

`torch.compile` on the CPU takes 5 to 14 seconds on the first call (two runs of the measurement
differed that much), and again once when the sizes of the inputs change; after that the flow is
4 times faster forward and 2 to 3 times faster forward and backward (32 x 1000 points: 1.24 to
0.32 ms and 2.55 to 1.32 ms).

### Less memory when training

```python
warp = CPAWarp(16, gradient="closed_form")      # block_size=... sets the points computed at a time
```

With `gradient="closed_form"` the gradients of the flow are not those of autograd: they come
from formulas written by hand (the change of the end of a trajectory when the velocity of a
vertex changes is an integral along the trajectory, with a closed form in every cell), which
keep nothing from the forward pass. The points are then computed in blocks, and the memory is
that of the inputs, the outputs and one block. The maps are the same to the last bit, and the
gradients agree with those of autograd to rounding (`tests/test_closed_form_gradient.py`).

What it costs: time (see the table below: on the CPU the blocks are too small for several
threads to help, and the backward pass finds again where every point went), and generality:
first derivatives only (a gradient of a gradient is refused), no gradient for `vertices`, and of
the transforms of `torch.func` only `grad`.

### The same gradients, compiled

```python
warp = CPAWarp(16, gradient="kernel")
```

`gradient="kernel"` computes the map and the gradients of `gradient="closed_form"` with
compiled functions: one does what is done once for every cell of a map (the crossing times and
their running sum), and one follows each point from its start to its end. They are C++ on the
CPU, where the points are shared among as many threads as PyTorch is set to use, and CUDA on an
NVIDIA GPU, with one thread per point. Nothing of the size of the points is built but the
outputs, so the memory is that of the result and there are no blocks to choose. A periodic flow
is the exception: the points are brought to the circle before the kernel, and their turns are
put back after it, with tensor operations, which take 5 times the result.

This is how FG-CPAB is built (a kernel for the map, and one for the backward pass that adds a
few numbers per point to sums per cell), with one difference: the backward kernel of FG-CPAB
integrates again with midpoint steps (50 in its measurement), and this one evaluates the closed
form of the gradient. FG-CPAB is in float32; these kernels are in float32 and float64.

It is the only compiled part of the library, and it is compiled when it is first used:
`torch.utils.cpp_extension` builds the sources in `src/diffwarp/_kernels` (about a minute, once:
what it builds stays in the folder where PyTorch keeps its extensions) with the C++ compiler of
the machine and `ninja`, and with `nvcc` for the GPU. Where they are missing the call says so;
`gradient="closed_form"` gives the same without them.

The map and the gradients agree with those of the other two ways to rounding, not to the last
bit: the exponential of the C library is not that of PyTorch (`tests/test_kernel.py`). The
limits are those of `gradient="closed_form"`, and three more: there is no kernel for the Apple
GPU, the gradients do not run under any transform of `torch.func`, and on an NVIDIA GPU the
sums over the points are added in no fixed order, so that two runs agree to rounding.

## The measurement of FG-CPAB, on the CPU

```bash
python benchmarks/fgcpab_protocol.py cpu --compile --difw ../difw --libcpab ../third_party/libcpab
```

The 1D measurement of the FG-CPAB paper (arXiv 2610.34766, appendix A: 16 maps of 125,000
points, float32, forward latency, latency of `backward()` alone and peak memory, against the
number of cells), repeated on the CPU of an Apple laptop with six threads. FG-CPAB itself runs
only on NVIDIA GPUs and is not in this table: it is in that of "On an NVIDIA GPU", below.

Each entry is for 2 / 10 / 50 cells (`benchmarks/results/fgcpab_protocol_cpu.txt` has all seven):

| | forward, ms | `backward()`, ms | memory, MiB |
|---|---|---|---|
| diffwarp, gradients of autograd | 21 / 21 / 23 | 23 / 23 / 23 | 437 / 434 / 434 |
| diffwarp, `gradient="closed_form"` | 45 / 43 / 44 | 92 / 90 / 97 | 49 / 54 / 49 |
| the same, all the points in one block | 20 / 23 / 22 | 46 / 50 / 47 | 393 / 392 / 393 |
| diffwarp, `gradient="kernel"` | 3.8 / 5.6 / 5.7 | 11 / 12 / 13 | 7.8 / 7.9 / 7.9 |
| diffwarp with `torch.compile` | 6.5 / 6.6 / 8.0 | 14 / 14 / 14 | not measured |
| difw, its C++ extension | 21 / 37 / 51 | 26 / 47 / 116 | 107 / 290 / 1206 |
| libcpab, its C++ extension | 1195 / 1271 / 1393 | 3264 / 29810 / 176685 | 7.7 / 76 / 382 |

The result alone takes 7.6 MiB. What the table says:

- the time and the memory of diffwarp do not depend on the number of cells; those of difw grow
  with it (its gradient keeps one value per point and per parameter);
- with the gradients of autograd diffwarp is as fast as the C++ extension of difw with 2 cells;
  with 50 it is 2 times faster forward and 5 times faster backward. It takes more memory than
  difw below about 17 cells, and less above;
- `gradient="closed_form"` divides the memory by 9 and multiplies the time of the backward pass
  by 4. Smaller blocks go further both ways: with `block_size=1024`, about 9 MiB (little more
  than the result) and twice that time again. With all the points in one block it is the time
  that is recovered (2 times that of autograd) and the memory that is not;
- `gradient="kernel"` has the memory of the result, 55 times less than autograd, and the
  shortest times of the table: 3.8 to 5.6 times faster than the tensor operations forward and
  1.7 to 2.2 times backward; against `torch.compile`, 1.2 to 1.7 times faster forward and up to
  1.3 times backward; against difw, 5.5 to 9.0 times faster forward and 2.3 to 8.7 times
  backward. Its row is of 13 December 2026 and the others are older, all with the laptop on
  mains. Measured together in one session, with the laptop on battery in low power mode, where
  everything is slower (`benchmarks/results/fgcpab_protocol_cpu_low_power.txt`), the ratios
  were smaller: 2.8 to 4.6 forward and 1.4 to 1.8 backward against the tensor operations, 1.3
  to 1.5 forward against `torch.compile` and the same time backward. Leaving out the checks of
  the inputs (`validate=False`, a row of its own in the results) saves a tenth of the forward
  time at most;
- `torch.compile` is 3 times faster forward than without it and 1.6 times faster backward;
- libcpab is 55 to 60 times slower forward than diffwarp. The time of its gradient grows with
  the number of cells: 140 times that of diffwarp with 2 cells, 7,800 times with 50 (three
  minutes for one `backward()`). Its figures are of 3 runs each, and those of 20 and 50 cells
  were taken while the machine did other light work: a quiet run of 20 cells was 5 % lower.

diffwarp agrees with difw to 3e-7 on the maps of this measurement (`diffwarp, fields of difw`
in the results).

On Apple Silicon (ARM64 NEON, without `-ffast-math`; certified to <= 1–3 ULP across all float32
inputs in `benchmarks/results/neon_ulp_cert.txt`), the 1D CPU kernel has since been vectorised
and separates two point regimes (`16 x 125,000`, `nc=50`, float32, 6 threads, 10-pair alternating
subprocesses in `benchmarks/results/cpa_cpu_sorted_vs_unsorted.txt`):

| 1D CPU kernel (`16 x 125,000`, 50 cells, float32) | forward, ms | `backward()`, ms | against scalar kernel |
|---|---|---|---|
| shared sorted grid (`warp.grid(...)`) | 0.37 | 1.57 | 18.7x forward, 9.5x backward (1.41x of 0.26 ms NEON floor) |
| unsorted random points (`torch.rand(...)`) | 2.98 | 7.87 | 4.4x forward, 2.9x backward (2.16x of 1.38 ms unsorted floor) |

Setting `DIFFWARP_NO_NEON=1` at build time selects the portable scalar C++ path. These figures
are for the CPU of an Apple M5 Max only. The 1D CUDA kernel, which shares `point.h` with the
CPU, has since run on a Tesla T4 (see "On an NVIDIA GPU"); its forward pass now runs in one
kernel with the tables in shared memory (the `perf3` pass, merged).

## On an NVIDIA GPU

The last run on a GPU is of `perf3` (f8d2534, merged into `main` with no change to the library),
on 27 December 2026: Colab Tesla T4, CUDA 13.0, GCC 13, torch 2.14.1, Linux x86-64. The whole
suite passed there, 3,378 tests with 73 skipped (no Apple GPU, no `difw`, no `clang++`, and the
skips that hold everywhere), among them the CUDA paths of the 1D kernel, of `SimplexWarp` with
its log-determinant (`test_simplex_kernel_log_det_cuda_matches_cpu`) and of `triangle.cu`
(`benchmarks/t4_results_perf3_f8d2534.md`). Its timings are in the summary near the top. What
follows describes the first runs on a T4, of earlier versions.

`colab/diffwarp_cuda.ipynb` runs the tests, the memory measurement and the comparison with the
other libraries on the GPU of a Google Colab session. It takes the repository as one file,

```bash
git archive --format=zip -o diffwarp_bundle.zip HEAD
```

which it asks for, and gives back `diffwarp_colab_results.zip` with everything it printed and
measured. Its code cells can also be run one by one from a terminal with the Colab CLI of
Google: `colab new --gpu T4`, `colab upload` for the file, `colab exec` for each cell (all but
the upload and the download, which need the browser) and `colab download` for the results.

It was last run on 13 December 2026, with `gradient="kernel"` in the library, on a Tesla T4
(15 GiB) with PyTorch 2.14.1, CUDA 13.0, GCC 13.3 and Python 3.13 on Linux, with one CPU thread.
The kernels are compiled there with `nvcc` in about a minute. All the tests pass: 2,624, the 19
that run on the GPU among them (55 are skipped: those of the Apple GPU, one that compares with
`difw`, which was not installed, and those that are skipped everywhere).

The measurement of FG-CPAB, as on the CPU, with all the rows measured in that one session: each
entry is for 2 / 10 / 50 cells (`benchmarks/results/fgcpab_protocol_cuda.txt` has all seven):

| | forward, ms | `backward()`, ms | memory, MiB |
|---|---|---|---|
| diffwarp, gradients of autograd | 13.9 / 13.9 / 14.5 | 35.6 / 26.7 / 19.6 | 397 / 397 / 397 |
| diffwarp, `gradient="closed_form"` | 25.2 / 25.3 / 25.7 | 53.8 / 49.5 / 46.9 | 42 / 42 / 42 |
| the same, all the points in one block | 14.0 / 14.0 / 14.5 | 48.3 / 41.6 / 35.4 | 327 / 327 / 327 |
| diffwarp, `gradient="kernel"` | 0.97 / 0.99 / 1.07 | 1.2 / 2.3 / 2.1 | 8.5 / 8.4 / 8.5 |
| the same, `validate=False` | 0.67 / 0.69 / 0.78 | 1.1 / 1.7 / 1.8 | 8.5 / 8.4 / 8.5 |
| diffwarp with `torch.compile` | 1.8 / 1.7 / 1.9 | 10.6 / 8.9 / 7.4 | not measured |
| difw, its CUDA extension | 0.86 / 0.78 / 0.72 | 4.5 / 7.4 / 364 | 54 / 176 / 786 |
| libcpab, its CUDA extension | 2.5 / 2.2 / 2.1 | 15 / 131 / 711 | 7.6 / 69 / 374 |
| FG-CPAB | 0.41 / 0.48 / 0.41 | 3.7 / 4.3 / 3.8 | 7.6 / 7.6 / 7.6 |
| FG-CPAB, defaults of its script | 0.40 / 0.48 / 0.84 | 3.7 / 4.6 / 5.9 | 7.6 / 7.6 / 7.6 |

The result alone takes 7.6 MiB. What the table says:

- FG-CPAB has the fastest forward pass, 0.4 ms, and its memory is that of the result. As plain
  tensor operations diffwarp is 29 to 36 times slower forward and 4 to 10 times slower
  backward;
- `gradient="kernel"` brings the forward pass of diffwarp to 1.9 to 2.9 times that of FG-CPAB,
  and to 1.4 to 2.0 times with `validate=False`, which leaves out the checks of the inputs (0.1
  to 0.4 ms here: to see that they are finite it has to wait for the GPU);
- its backward pass is the fastest of the table: 1.1 to 2.3 ms, the same with any number of
  cells (the two rows run the same backward pass, so what separates them is the spread between
  runs), against 3.5 to 5.1 ms for FG-CPAB, 1.8 to 3.6 times more. The two do not do the same
  work: FG-CPAB integrates again with 50 midpoint steps, as in its paper, and the kernel
  evaluates the closed form. FG-CPAB with fewer steps was not measured. Forward and backward
  together take 2.0 to 3.3 ms, against 3.9 to 5.6 ms for FG-CPAB;
- its memory is 8.3 to 8.6 MiB, against 7.6: the result, and up to 1 MiB of partial sums in
  the backward pass, which keep the threads of the GPU from all adding to the same numbers;
- against the tensor operations of diffwarp the kernel is 11 to 17 times faster forward and 9
  to 29 times faster backward, with 47 times less memory. Against the CUDA extension of difw
  it is as fast forward without the check of the inputs, up to 1.6 times slower with it, and 3
  to 170 times faster backward;
- `torch.compile` brings diffwarp to 3.5 to 4.7 times the forward time of FG-CPAB and to 1.7
  to 2.9 times its backward time. The kernel is 1.5 to 2 times faster than it forward and 3.6
  to 8.9 times faster backward;
- here too the forward time and the memory of diffwarp do not depend on the number of cells
  (with the gradients of autograd its backward pass gets faster with more of them), and the
  gradients of difw and of libcpab grow with it: with 50 cells their `backward()` takes 19 and
  36 times that of the tensor operations of diffwarp, and 170 and 340 times that of the
  kernel;
- `gradient="closed_form"` divides the memory by 9, as on the CPU, and multiplies the time of
  the backward pass by 1.5 to 2.4 and that of the forward pass by 1.8.

diffwarp agrees with difw to 9e-7 on the maps of this measurement. difw is that of its commit
`b59a449`. At the commit that the FG-CPAB paper used (`f970dd3`) it could not be measured on
this machine (`fgcpab_protocol_cuda_difw_f970dd3.txt`): its C++ and CUDA extensions do not
compile with GCC 13 and CUDA 13, and its path of plain PyTorch fails in the backward pass with
more than one map.

Peak memory on the same GPU, for the same 16 maps of 125,000 points
(`benchmarks/results/measure_resources_cuda.txt`):

| | inference | forward and backward |
|---|---|---|
| CPA flow, from 2 to 200 cells | 219 MiB | 397 MiB |
| CPA flow, periodic | 235 MiB | 413 MiB |
| two CPA flows composed | 226 MiB | 745 MiB |
| CPA flow, `gradient="closed_form"` | 37 MiB | 43 MiB |
| the same, `block_size=1024` | 9.9 MiB | 9.9 MiB |
| CPA flow, `gradient="kernel"`, 16 and 50 cells | 8.1 MiB | 8.7 and 9.0 MiB |
| the same, periodic | 39 MiB | 39 MiB |
| piecewise linear | 89 MiB | 106 MiB |
| rational-quadratic spline | 150 MiB | 281 MiB |

`SimplexWarp` was on the same kind of machine later that day, in another session, and for its
tests only. Its CUDA kernel compiled with those of `CPAWarp` in two minutes, and it passed the
ten tests of `tests/test_simplex.py` that run on an NVIDIA GPU: the kernel takes on the GPU
the steps that the C++ one takes on the CPU, bit for bit, given the same table of steps. With
the table computed on each device, a few points in float32 end elsewhere by the jump of a
side: rounding puts them in the piece next to theirs. The session was lost before the whole
suite and `benchmarks/fgcpab_protocol_nd.py` ran, and Colab gave no GPU after that. So there
are no times of `SimplexWarp` on an NVIDIA GPU and no comparison with FG-CPAB in two and three
dimensions, and what changed in the library after that session has run on the Mac only: the
exponential of the steps (tensor operations, the same on every device) and tests.

## Status

Tested with PyTorch 2.15 and Python 3.14 on macOS (CPU and Apple GPU), also installed from its
wheel in a clean environment, and with PyTorch 2.14 and Python 3.13 on Linux, on its CPU and on
an NVIDIA GPU (see "On an NVIDIA GPU"). Not yet run with older versions of PyTorch;
`.github/workflows/tests.yml` is there for that.

Known limits:

- `TriangleWarp` is for two dimensions. As plain tensor operations it is slow, and in float32
  it is up to 1.17 times slower than in `main` on fields that contract strongly (see "The flow
  itself, on triangles"). Its compiled `gradient="kernel"` path is 17–28x faster on the CPU of
  an Apple laptop; its CUDA code matches the CPU kernel on a Tesla T4 and was timed there once
  (3.2 ms forward, 6.0 ms forward and backward, 8 x 8 cells, 4 x 5,000 points, float32). It has not been used to fit real images.
- `BoxWarp` is slower than scaling and squaring unless compiled, and on a GPU also compiled
  (see "Two and three dimensions"); it has been measured on synthetic images only, and
  `compiled=True` only on this machine.
- `SimplexWarp` is an approximation with a step: no exact inverse, a map that jumps across the
  sides of the pieces, and points that leave the domain when the steps are long for the field
  (see "The same field in fixed steps, compiled"). Its `forward_with_log_determinant` now runs
  with a differentiable crossing term in both `gradient="autograd"` and `gradient="kernel"` (2D
  and 3D); the CUDA log-determinant kernel (`steps.cu`) matches the CPU kernel on a Tesla T4
  but has not been timed there. Against FG-CPAB on a T4 (map only, `perf2` and `perf3` runs) it is
  slower forward in 1D and at 2D/2, within a few per cent from 2D/10 up, faster backward at every
  size, and uses more memory at 2D/30 and 3D/10. Nothing has been fitted on real data with it yet.
- Memory per point is high when training with the gradients of autograd (see above).
  `gradient="closed_form"` lowers it and is slower, on the CPU and on an NVIDIA GPU.
  `gradient="kernel"` lowers it to that of the result and is faster, but has to be compiled
  and has been run on two machines only: an Apple laptop (clang) and a Linux machine with a
  Tesla T4 (GCC 13, CUDA 13). It has not been compiled on Windows.
- In float32 on ARM64 (NEON), the 1D kernel handles runs of points four at a time and the
  last one to three points of a run with scalar formulas that are not the vector ones (some
  less accurate). Identical inputs can therefore give slightly different float32 outputs
  depending on their position in the run. `DIFFWARP_NO_NEON=1` or float64 avoids it.
- A periodic flow has no derivative with respect to the field where the field touches zero
  without crossing it: that is where it starts to turn the circle.
- Where the derivative of the map is beyond what the precision holds (an expansion of more than
  e^80 in float32, at a still point of a very strong field), the gradients are capped, and the
  cap of `gradient="closed_form"` is not the one of autograd.
- Under a contraction stronger than the precision resolves, the closed-form flow can step down by
  one rounding error between neighbouring points that it brings together.
- `NumericCPAWarp` is there to be compared with: it is slower, its inverse is approximate, and with
  steps that are too long for the field it is not increasing and can leave the interval. Its
  log-derivative converges with the number of steps but the gradient of that log-derivative
  does not (off by tens of per cent with 10 steps and with 100: a test in
  `tests/test_families.py` keeps it as a fact). A density cannot be trained through it, and
  with the closed form it can.
