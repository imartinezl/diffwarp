---
title: "Signals that repeat"
description: "With periodic=True the domain is a circle: points that leave through one end come back through the other."
---

Some signals have no beginning and no end: one turn of a shaft, one cycle of a gait, an angle. For them the domain is not an interval but a **circle**, and `periodic=True` makes it one.

## A warp of the circle

```python
import torch
from diffwarp import CPAWarp

warp = CPAWarp(n_cells=16, periodic=True)       # 16 parameters
theta = 0.05 * torch.randn(8, warp.n_params)

x = warp.grid(100)                              # 100 points, without the end: it is the first point again
y = warp(x, theta)

signals = torch.randn(8, 3, 100)                # one period of each signal
aligned = warp.warp_signal(signals, theta)      # read modulo the length of the period
```

Three things change with respect to the interval:

- The field has **one velocity for the two ends**, since they are the same point. The ends are no longer still.
- A point that leaves through one end comes back through the other.
- There are `n_cells` parameters, one more than on the interval.

## The first parameter turns the circle

The first parameter is a constant field: the same velocity everywhere. Its flow turns the whole circle, which for a signal is a **shift**.

```python
shift = torch.zeros(1, warp.n_params)
shift[0, 0] = 0.25                              # a quarter of a turn
warp(x, shift) - x                              # 0.25 at every point
```

The other parameters are steps of the field, as on the interval.

## What the map returns

The result is **not brought back** into the domain. `y - x` is the distance that a point has travelled, whole turns included: with a first parameter of 2.5, every point has gone round two and a half times and `y - x` is 2.5.

That keeps the map continuous and increasing, which a result folded back into the interval would not be. `warp_signal` takes care of reading the signal modulo its period, and `y % 1` gives the position on the circle when you need it.

## Limits

A periodic flow has no derivative with respect to the field at the fields that touch zero without crossing it: that is where the field starts to carry the points all the way round.

## Next

- [Joint alignment losses](../joint-alignment/)
- [`CPAWarp`](../../api/warps/) in the reference.
