---
title: "Losses"
description: "What joint alignment minimises: variances, a prior, centring and inverse consistency."
---

<!-- Written by scripts/build_api.py from the docstrings of the library: change those, not this page -->

What is minimised to align the series of a class, and what goes with it. [Joint alignment losses](../../guide/joint-alignment/) is the guide to them.

## The module `diffwarp.losses`

Losses and regularisers for joint alignment: the series of a class are warped so that they agree.

Plain functions of tensors and a warp. None holds state and none knows where the parameters come from: they can be optimised directly or predicted by a network.

The series are `[n, length]` (or `[n, channels, length]`), sampled on `warp.grid(length)`, and each is aligned by its own map: aligned\_i(x) = series\_i(w\_i(x)), which is what `warp.warp_signal(series, params)` returns. `labels` are integers `[n]` below `n_classes`.

Three things to minimise:

- `within_class_variance`: how far the aligned series of a class are from their mean (DTAN, and the thesis this library comes from). Squeezing the parts of the series that differ lowers it, down to zero for a constant, so it is used with `smoothness_prior` or with `centred`.
- `inverse_consistency`: the mean of the aligned series, taken back through the inverse of each map, against the series themselves (ICAE). A series that has been squeezed cannot be recovered from the mean, so squeezing does not pay.
- `elastic_variance`: the variance of the square-root velocities of the aligned series, in which the same map applied to two series leaves their distance as it was. Neither a squeeze of all the series nor one of the parts that differ lowers it, as long as the samples resolve the map: one that crosses the parts that differ between two samples empties every loss here.

`centred` and `smoothness_prior` act on the parameters, and `displacement` says how far the maps move the points.

## `centred`

```python
diffwarp.losses.centred(params, labels, n_classes)
```

The parameters minus their mean over the maps of the same class, `[n, n_params]`.

In `CPAWarp` the field is linear in the parameters, so the fields of every class then add up to zero: what is taken out is the part of the warps that the whole class shares. That part aligns nothing (it moves all the series of the class together), and it is the one that lowers `within_class_variance` by squeezing the stretch where the class varies most.

A class with one map gets zeros: the identity. In the other families the parameters are centred all the same, which says nothing as simple about the maps.

## `class_means`

```python
diffwarp.losses.class_means(values, labels, n_classes)
```

The mean of the rows of every class, `[n_classes, ...]`; zeros for a class with no rows.

## `displacement`

```python
diffwarp.losses.displacement(warp, params, n_points=100)
```

How far each map takes the points from where they were: the mean of |w(x) - x| over `n_points` of the grid, as a fraction of the length of the domain. One value per map.

## `elastic_variance`

```python
diffwarp.losses.elastic_variance(
    warp,
    series,
    params,
    labels,
    n_classes,
)
```

The within-class variance of the square-root velocities of the aligned series.

If q is the square-root velocity of a series f, that of f(w(x)) is q(w(x)) sqrt(w'(x)): the series is read at the warped positions and weighted by the root of how much the map stretches there. With that weight the integral of a squared difference does not change when the same map is applied to both series (it is the change of variable of the integral), so the distance between two aligned series depends on the map that takes one to the other and not on a map that both share. This is the Fisher-Rao distance of elastic shape analysis (Srivastava et al., 2011), and its variance is the loss here. It has no parameter of its own.

The stretch at a sample is taken between the warped positions of its two neighbours: the mean of the derivative of the map between them, which is what a sum over the samples needs. The derivative at the sample itself is not used. Where the map is steep between two samples it can be thousands of times that mean, and the loss with it (measured: see tests/test\_losses.py).

It holds for maps of the domain onto itself (in `CPAWarp`, `zero_boundary` or `periodic`), and as far as the samples resolve the series and the maps: the shared map of the test changes the loss by 6 % with 128 samples and by 0.05 % with 2,000, and the root of a difference of noisy samples is noise.

Where the samples do not resolve the map the invariance is lost altogether: a map that crosses the part in which the series differ between two consecutive samples leaves no sample on it, and this loss goes to zero like the plain variance (measured: see tests/test\_losses.py). Descending it from the identity with no prior can end at such a map (README, "Joint alignment").

## `inverse_consistency`

```python
diffwarp.losses.inverse_consistency(
    warp,
    series,
    params,
    labels,
    n_classes,
    aligned=None,
)
```

The loss of ICAE (Shapira Weber and Freifeld, ICML 2023): the mean of the aligned series of each class, read through the inverse of the map of every series, against that series.

- **`aligned`**: `warp.warp_signal(series, params)`, if it has been computed already.

## `smoothness_prior`

```python
diffwarp.losses.smoothness_prior(warp, theta, sigma, length)
```

How unlikely the fields are under a Gaussian process: for a `CPAWarp`, the mean over the maps of V K^-1 V / n\_vertices, where V are the velocities at the vertices divided by the length of the domain and `K[i, j]` = sigma^2 exp(-(x\_i - x\_j)^2 / (2 length^2)) is the covariance between vertices, with x from 0 to 1 along the domain.

- **`sigma`**: how large the velocities are expected to be, as a fraction of the domain per unit of time. length: over what distance they are expected to change, as a fraction of the domain.

It is the smoothness prior of DTAN written on the field and not on the parameters, so it means the same in every basis. A tenth of a millionth of sigma^2 is added to the diagonal of K, which a long `length` would otherwise leave singular, and K is factorised in float64 whatever the precision of `theta`.

## `square_root_velocity`

```python
diffwarp.losses.square_root_velocity(series, length=1.0, periodic=False)
```

q = sign(f') sqrt|f'| of series sampled on a uniform grid that covers `length`.

The derivative is the central difference of the samples, and at the two ends the difference with the only neighbour; with `periodic` the series is one period without its last end, and the differences go round. Not to be differentiated in `series`: the root has no derivative where the series is flat.

## `within_class_variance`

```python
diffwarp.losses.within_class_variance(aligned, labels, n_classes)
```

The mean squared distance of the aligned series to the mean of their class.
