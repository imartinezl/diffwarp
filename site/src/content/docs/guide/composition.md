---
title: "Composing warps"
description: "ComposedWarp chains warps of any family: the log-derivatives add up and the inverse undoes them in reverse order."
---

`ComposedWarp` chains warps into one: the points go through the first, then through the second, and so on. The result is a warp like any other, with the same calls.

## Two families in a row

```python
import torch
from diffwarp import ComposedWarp, CPAWarp, RationalQuadraticWarp

both = ComposedWarp([CPAWarp(16), RationalQuadraticWarp(5)])   # the flow first, then the spline
print(both.n_params)                                           # 31: 15 of the flow and 16 of the spline

x = both.grid(100)
params = 0.05 * torch.randn(8, both.n_params)                  # those of each warp, side by side
y, log_dydx = both.forward_with_log_derivative(x, params)      # the log-derivatives add up
x_back = both.inverse(y, params)                               # undone in reverse order
```

The parameters of the chain are those of its warps, one after another in the same order. `split` gives them back:

```python
for_the_flow, for_the_spline = both.split(params)              # [8, 15] and [8, 16]
```

## Several flows

Composing flows is the case with the most to it:

```python
deep = ComposedWarp([CPAWarp(16), CPAWarp(16), CPAWarp(16)])   # 45 parameters
```

The points follow the first field for a time of 1, then the second, then the third. That is the flow of a field that **changes** three times along the way. It reaches maps that the flow of a single field does not, and each stretch is still in closed form, so the inverse is still exact.

## What a chain does not have

A chain has no time. `t` belongs to the flow of one field: half of a chain of two different fields is not a chain of two halves. To have part of a composed warp, give the time to its flows one by one.

## Next

- [Four families of warps](../../learn/four-families/) says what each family is.
- [Memory and compilation](../memory-and-compilation/): a chain of flows keeps the memory of each of them for the backward pass.
