---
title: Quickstart
description: Make a warp, apply it to points and to a signal, undo it and take gradients through it, in a dozen lines.
---

A warp, here, is an increasing map of the interval from 0 to 1: it moves the points of the interval without changing their order. If the idea is new to you, read [What is a warp?](../../learn/what-is-a-warp/) first.

## A family of warps

```python
import torch
from diffwarp import CPAWarp

warp = CPAWarp(n_cells=16)
print(warp.n_params)                            # 15
```

`CPAWarp(n_cells=16)` is not one warp but a family of them. Fifteen numbers, the parameters, choose one. When they are all zero the warp is the identity: no point moves.

## Move some points

```python
theta = 0.05 * torch.randn(8, warp.n_params)    # 8 warps: one row of parameters each
x = warp.grid(100)                              # 100 points, equally spaced from 0 to 1

y = warp(x, theta)                              # shape [8, 100]
```

`y[i, j]` is where warp `i` takes the point `x[j]`. Every row is increasing, and the two ends stay where they are: 0 goes to 0 and 1 goes to 1.

## Undo it

```python
x_back = warp.inverse(y, theta)                 # x again, to rounding
```

The inverse is not an approximation and costs what the map costs. With these parameters, in `float32`, the points come back within a millionth of where they started.

## Warp a signal

```python
signals = torch.randn(8, 3, 100)                # [batch, channels, length]
aligned = warp.warp_signal(signals, theta)      # [8, 3, 100]
```

Each signal is read at the warped positions: sample `j` of the output is the signal at `y[i, j]`, interpolated linearly between its two nearest samples.

## Take gradients

Everything above is differentiable, in the points and in the parameters:

```python
theta = torch.zeros(8, warp.n_params, requires_grad=True)    # start from the identity
target = torch.randn(8, 3, 100)

loss = (warp.warp_signal(signals, theta) - target).pow(2).mean()
loss.backward()                                 # theta.grad has shape [8, 15]
```

The parameters are an input, one row per warp, so they can also be what a network predicts.

## Half a warp, and how much it stretches

`CPAWarp` is a flow: its points move along a velocity field for a time, which is 1 unless you say otherwise.

```python
half = warp(x, theta, t=0.5)                    # half the time
whole = warp(half, theta, t=0.5)                # half again from there: the same as warp(x, theta)
back = warp(y, theta, t=-1.0)                   # a negative time runs backwards: the inverse

y, log_dydx = warp.forward_with_log_derivative(x, theta)
```

`log_dydx` is the logarithm of the derivative of the map at each point: positive where the warp stretches the interval and negative where it squeezes it.

## Another family

The library has more families of warps behind the same calls:

```python
from diffwarp import RationalQuadraticWarp

spline = RationalQuadraticWarp(n_bins=5)        # 16 parameters
y = spline(x, torch.zeros(8, spline.n_params))  # zeros are the identity in every family
```

:::caution[Keep the parameters small at first]
The size of the parameters is the strength of the warp. With `0.05 * torch.randn(...)`, as above, a point moves at most a quarter of the interval. Ten times that makes warps that squeeze parts of the interval by a factor of up to e<sup>25</sup>, which `float32` cannot resolve: over 20 random draws, the output stopped being increasing in all of them and the inverse was off by up to half the interval. In `float64` the same warps came back to about a millionth.
:::

## Next

- [Shapes and batches](../shapes-and-batches/): one warp per channel, and how the shapes line up.
- [Four families of warps](../../learn/four-families/): what the other families are and when to use them.
- [Joint alignment losses](../joint-alignment/): what to minimise to align a set of signals.
