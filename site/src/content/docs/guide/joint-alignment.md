---
title: "Joint alignment losses"
description: "What diffwarp.losses offers to align the series of a class, and what each loss needs beside it."
---

Joint alignment finds one map for each series of a class so that, once warped, the series agree. [Aligning signals](../../learn/aligning-signals/) explains the idea with figures. This page is the practical side: what `diffwarp.losses` has, and what each loss needs beside it.

The losses are plain functions of tensors and a warp. They keep no state.

## The losses

```python
import torch
from diffwarp import CPAWarp, losses

warp = CPAWarp(8)
series = torch.randn(12, 150)                                # [n, length], sampled on warp.grid(150)
labels = torch.randint(0, 3, (12,))                          # the class of each series
theta = torch.zeros(12, warp.n_params, requires_grad=True)   # or what a network predicts from the series

together = warp.warp_signal(series, theta)
loss = losses.within_class_variance(together, labels, 3) + losses.smoothness_prior(warp, theta, sigma=0.1, length=0.1)
loss = losses.inverse_consistency(warp, series, theta, labels, 3)
loss = losses.elastic_variance(warp, series, theta, labels, 3)
```

| | What it is | To be set |
|---|---|---|
| `within_class_variance` | The squared distance of the aligned series to the mean of their class | Nothing, but it needs `smoothness_prior` or `centred` beside it |
| `smoothness_prior` | How unlikely the velocity fields are under a Gaussian process: large for fields that are fast or that change quickly | `sigma`, `length`, and its weight in the sum |
| `centred` | The parameters minus their mean in the class: the map that a class shares is taken out | Nothing |
| `inverse_consistency` | The mean of each class, read back through the inverse of each map, against each series as it was | Nothing |
| `elastic_variance` | The variance of the square-root velocities of the aligned series, which a map shared by the class does not change | Nothing |

`sigma` is how large the velocities are expected to be, as a fraction of the domain per unit of time, and `length` is the distance over which they are expected to change, as a fraction of the domain. The prior is written on the field and not on the parameters, so it means the same whatever the basis.

## Two helpers

```python
apart = losses.centred(theta, labels, 3)        # [12, 7]: the fields of each class add up to zero
moved = losses.displacement(warp, theta)        # [12]: how far each map moves the points, on average
```

`centred` is used in place of the parameters: `warp.warp_signal(series, losses.centred(theta, labels, 3))`. `displacement` is for looking at what a model does: the mean distance that each map moves a point, as a fraction of the domain.

## Why the variance needs company

The variance can be lowered without aligning anything. The tests of the library measure it on four series that are already aligned and differ only in the height of one bump. One map, the same for the four, reads the bump e<sup>s</sup> times faster and so makes it narrower:

| Strength *s* of the shared map | 1 | 2 |
|---|---|---|
| `within_class_variance` | 37 % | 14 % |
| the same, with `centred` parameters | 100 % | 100 % |
| `elastic_variance` | 99.8 % | 99.9 % |
| `inverse_consistency` | 100 % | 100 % |

Each figure is the loss as a share of its value with no map (400 samples). The first and third rows are what the tests check; the other two were computed for this page on the same series. The variance falls by e<sup>−s</sup> though nothing has been aligned. `centred` takes the shared map out exactly, since it is the same for the whole class. The other two losses do not reward it.

## Where they stop working

The elastic variance is unchanged by a shared map in the continuum. On samples, it changes by as much as the samples fail to resolve the series and the maps: up to 8 % with 128 samples and 0.1 % with 2,000, for maps that move the points 6 % of the domain. The plain variance changes by 10 % at either resolution.

Past that, there is a limit that no number of samples removes. A shared map strong enough to cross the bump between two consecutive samples (*s* = 8 above) leaves no sample on it, and then **both variances go to zero**, the elastic one included.

Gradient descent can end there. Descending either variance from the identity with no prior, with 400 samples and 300 steps of Adam, 8 starts that differed by 10<sup>−12</sup> ended at such a map in 4 cases for the plain variance and in 6 for the elastic one. Where the descent ends is then decided by rounding. This is what the prior and the centred parameters are for.

:::caution[What this does not say]
These are properties of the losses, measured on synthetic series. How the losses compare on real data is not measured in the library.
:::

## Next

- [Series of different lengths](../variable-length/): bring the series to one length first.
- [Losses](../../api/losses/) in the reference.
