---
title: "Shapes and batches"
description: "One row of parameters is one map: how points, parameters and signals line up, and one map per channel."
---

One row of parameters is one map. A call works on a whole batch of maps at once, and this page is about how the shapes of points, parameters and signals line up.

## Points shared by the batch, or a set for each map

```python
import torch
from diffwarp import CPAWarp

warp = CPAWarp(n_cells=16)
theta = 0.05 * torch.randn(8, warp.n_params)     # [8, 15]: 8 maps

x = warp.grid(100)                               # [100]: the same points for the 8 maps
y = warp(x, theta)                               # [8, 100]

x_each = torch.rand(8, 100).sort(dim=1).values   # [8, 100]: a set of points for each map
y = warp(x_each, theta)                          # [8, 100]
```

`y[i, j]` is where map `i` takes its point `j`. The points do not have to be sorted or equally spaced: each one is moved on its own.

## One map per channel

The parameters can have more leading dimensions, and the points follow them or are shared:

```python
theta = 0.05 * torch.randn(8, 3, warp.n_params)  # [batch, channels, parameters]
y = warp(x, theta)                               # [8, 3, 100]

signals = torch.randn(8, 3, 100)                 # [batch, channels, length]
aligned = warp.warp_signal(signals, theta)       # each channel read through its own map
```

With parameters `[8, 15]` and the same signals, `warp_signal` reads the three channels of a signal through one map.

`identity_params` makes the zeros of the right shape: `warp.identity_params(8)` is `[8, 15]` and `warp.identity_params((8, 3))` is `[8, 3, 15]`.

## Parameters from a network

The parameters are an input, so they can be the output of a network. Nothing in the warp is trained: what is learned is the network.

```python
net = torch.nn.Sequential(
    torch.nn.Linear(100, 32),
    torch.nn.Tanh(),
    torch.nn.Linear(32, warp.n_params),
)
torch.nn.init.zeros_(net[-1].weight)             # zeros out: the network starts at the identity
torch.nn.init.zeros_(net[-1].bias)

series = torch.randn(8, 100)
theta = net(series)                              # [8, 15]: one map for each series
aligned = warp.warp_signal(series, theta)
aligned.pow(2).mean().backward()                 # the gradients reach the weights of the network
```

Starting the last layer at zero is a good habit: zero parameters are the identity in every family, so training starts from signals that are not warped.

## Precision and device

A warp works in `float32` or `float64`, on the device of its inputs. The points and the parameters must agree in both:

```python
x64 = warp.grid(100, dtype=torch.float64)
y = warp(x64, theta.detach().double())           # float64 in, float64 out
```

Mixing them is an error and not a silent conversion. So is an input that is not finite: the checks run on every call. `CPAWarp(16, validate=False)` leaves them out, for when the inputs are known to be good.

With the default parameters a `CPAWarp` holds no tensors, so there is nothing to move to a device. When a `basis` is given it is stored in the module, which then moves like any other:

```python
from diffwarp import nodal_basis

warp = CPAWarp(16, basis=nodal_basis(16))
device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
warp = warp.to(device)
y = warp(x.to(device), torch.zeros(8, warp.n_params, device=device))
```

:::tip[When to use float64]
`float32` is enough for warps of ordinary strength. Strong warps squeeze parts of the interval so much that `float32` cannot tell neighbouring points apart: see the caution at the end of the [Quickstart](../quickstart/).
:::

## Next

- [Composing warps](../composition/)
- [Series of different lengths](../variable-length/)
