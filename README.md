# monowarp

Differentiable increasing maps of an interval ("warps") in PyTorch. Working name; early skeleton.

Four families share one interface:

| class | the map | parameters | inverse | smoothness |
|---|---|---|---|---|
| `CPAWarp` | flow of a continuous piecewise-affine velocity field, integrated in closed form | `n_cells - 1` (velocities at the interior vertices), or any linear basis of fields | exact: the flow run backwards | C1 |
| `PiecewiseLinearWarp` | increasing piecewise-linear map, knots equally spaced | `n_segments` | exact | C0 (kinks) |
| `RationalQuadraticWarp` | rational-quadratic spline, the map of neural spline flows | `3 n_bins + 1` | exact | C1 |
| `NumericCPAWarp` | the fields of `CPAWarp`, integrated with fixed steps of Runge-Kutta 4 or Euler | as `CPAWarp` | approximate | a baseline |

Everything is written with plain tensor operations, so

- nothing is compiled, at install time or at import time;
- gradients with respect to the points and the parameters come from autograd;
- it runs wherever PyTorch runs, in `float32` or `float64`.

```python
import torch
from monowarp import CPAWarp, RationalQuadraticWarp

warp = CPAWarp(n_cells=16)                      # 15 parameters: the velocities at the interior vertices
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

Parameters are an input, one row per batch element, so they can come from a network.

Only `CPAWarp` has a time: `warp(x, theta, t=0.5)` is the map that, applied twice, gives
`warp(x, theta)`, and `t=-1` is the inverse.

## Tests

```bash
python -m pytest
```

The tests compare the closed-form flow with an independent ODE solver (SciPy) and, when `difw` is
importable, with `difw` given the same basis; the other families are checked against their
definitions and against autograd. They need `pytest`, `numpy` and `scipy`.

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
| forward / forward+backward, ms (32 x 1000 points, float32) | 1.31 / 2.34 | 0.37 / 0.56 | 0.57 / 1.14 | 40.4 / 73.5 | 10.2 / 18.6 |
| inverse error, float64 (warps that stretch up to e^3) | 4e-15 | 4e-15 | 1e-14 | 7e-7 | 1e-2 |
| fit error with 7 / 16 / 31 parameters ("smooth, medium" targets) | 9.4e-3 / 2.0e-3 / 5.4e-4 | 1.6e-2 / 4.1e-3 / 9.5e-4 | 2.0e-2 / 1.4e-3 / 2.2e-4 | | |
| warps recovered by Adam: mild / medium / strong / kinked targets | 56 / 19 / 6 / 6 % | 94 / 62 / 12 / 12 % | 94 / 75 / 31 / 31 % | | |

What it says: the closed form is about 30 times cheaper than 50 steps of Runge-Kutta 4 on the same
fields, and inverts to rounding instead of to the truncation error. Among the exact families, the
piecewise-linear map is the cheapest and the least accurate per parameter; the closed-form flow is
the most accurate with few parameters; the spline is the most accurate with many, costs half as
much as the flow, and is recovered more often by gradient descent from the identity. That last
difference comes from the default basis of the flow and not from the flow: see the next section.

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
| flow, vertex velocities (`nodal_basis`, the default) | locally | 56 / 16 % |
| flow, steps (`step_basis`) | on everything to one side of a vertex | 100 / 81 % |
| piecewise linear, values at the knots | locally | 62 / 12 % |
| piecewise linear, logits of the heights (`PiecewiseLinearWarp`) | on everything to one side of a knot | 97 / 72 % |
| spline, logits (`RationalQuadraticWarp`) | on everything to one side of a knot | 97 / 78 % |

It is the coordinates and not the family: with parameters that act locally, both the flow and
the piecewise-linear map get trapped (in 98 % of their failures the fit has fixed points that the
target does not have: a stretch of the interval moved the wrong way and squeezed); with parameters
that move everything to one side, the first step already points along the true displacement
(cosine 0.8 against 0.4 to 0.5) and the flow is recovered as often as the spline. Fitting the slow
components of the signal first helps all of them (flow with steps 100 / 97 %, spline 100 / 97 %).

So, to find the parameters by gradient descent:

```python
from monowarp import CPAWarp, step_basis

warp = CPAWarp(n_cells=17, basis=step_basis(17))   # the same warps as CPAWarp(17)
```

The study has the same limits as the recovery test above; in particular, it says nothing about
parameters that a network predicts.

`benchmarks/bench_cpa.py` compares the closed-form flow with `difw`.

## Status

Tested with PyTorch 2.15 on macOS (CPU and Apple GPU). Not yet run on an NVIDIA GPU.

Known limits:

- `CPAWarp` has cells of equal width only.
- Under a contraction stronger than the precision resolves, the closed-form flow can step down by
  one rounding error between neighbouring points that it brings together.
- `NumericCPAWarp` is there to be compared with: it is slower, its inverse is approximate, and with
  steps that are too long for the field it is not increasing and can leave the interval.
