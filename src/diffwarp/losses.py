"""Losses and regularisers for joint alignment: the series of a class are warped so that they agree.

Plain functions of tensors and a warp. None holds state and none knows where the parameters come
from: they can be optimised directly or predicted by a network.

The series are [n, length] (or [n, channels, length]), sampled on `warp.grid(length)`, and each
is aligned by its own map: aligned_i(x) = series_i(w_i(x)), which is what
`warp.warp_signal(series, params)` returns. `labels` are integers [n] below `n_classes`.

Three things to minimise:

- `within_class_variance`: how far the aligned series of a class are from their mean (DTAN, and
  the thesis this library comes from). Squeezing the parts of the series that differ lowers it,
  down to zero for a constant, so it is used with `smoothness_prior` or with `centred`.
- `inverse_consistency`: the mean of the aligned series, taken back through the inverse of each
  map, against the series themselves (ICAE). A series that has been squeezed cannot be recovered
  from the mean, so squeezing does not pay.
- `elastic_variance`: the variance of the square-root velocities of the aligned series, in which
  the same map applied to two series leaves their distance as it was. Neither a squeeze of all
  the series nor one of the parts that differ lowers it, as long as the samples resolve the
  map: one that crosses the parts that differ between two samples empties every loss here.

`centred` and `smoothness_prior` act on the parameters, and `displacement` says how far the maps
move the points.
"""
import torch

from . import functional as F

__all__ = [
    "centred",
    "class_means",
    "displacement",
    "elastic_variance",
    "inverse_consistency",
    "smoothness_prior",
    "square_root_velocity",
    "within_class_variance",
]


def class_means(values, labels, n_classes):
    """The mean of the rows of every class, [n_classes, ...]; zeros for a class with no rows."""
    sums = torch.zeros(n_classes, *values.shape[1:], dtype=values.dtype, device=values.device).index_add_(0, labels, values)
    counts = torch.bincount(labels, minlength=n_classes).clamp(min=1)
    return sums / counts.reshape(-1, *[1] * (values.dim() - 1))


def within_class_variance(aligned, labels, n_classes):
    """The mean squared distance of the aligned series to the mean of their class."""
    return (aligned - class_means(aligned, labels, n_classes)[labels]).square().mean()


def centred(params, labels, n_classes):
    """The parameters minus their mean over the maps of the same class, [n, n_params].

    In `CPAWarp` the field is linear in the parameters, so the fields of every class then add up
    to zero: what is taken out is the part of the warps that the whole class shares. That part
    aligns nothing (it moves all the series of the class together), and it is the one that lowers
    `within_class_variance` by squeezing the stretch where the class varies most.

    A class with one map gets zeros: the identity. In the other families the parameters are
    centred all the same, which says nothing as simple about the maps.
    """
    return params - class_means(params, labels, n_classes)[labels]


def smoothness_prior(warp, theta, sigma, length):
    """How unlikely the fields are under a Gaussian process: for a `CPAWarp`, the mean over the
    maps of V K^-1 V / n_vertices, where V are the velocities at the vertices divided by the
    length of the domain and K[i, j] = sigma^2 exp(-(x_i - x_j)^2 / (2 length^2)) is the
    covariance between vertices, with x from 0 to 1 along the domain.

    sigma: how large the velocities are expected to be, as a fraction of the domain per unit of
        time. length: over what distance they are expected to change, as a fraction of the domain.

    It is the smoothness prior of DTAN written on the field and not on the parameters, so it
    means the same in every basis. A tenth of a millionth of sigma^2 is added to the diagonal
    of K, which a long `length` would otherwise leave singular, and K is factorised in float64
    whatever the precision of `theta`.
    """
    if getattr(warp, "periodic", False):
        raise ValueError("smoothness_prior is not defined for a periodic warp")
    V = warp.vertex_velocities(theta) / (warp.domain[1] - warp.domain[0])
    x = warp.vertex_coordinates(torch.float64)
    if x is None:
        x = torch.linspace(0, 1, V.shape[-1], dtype=torch.float64)
    else:
        x = (x - warp.domain[0]) / (warp.domain[1] - warp.domain[0])
    identity = torch.eye(len(x), dtype=torch.float64)
    K = sigma**2 * (torch.exp(-0.5 * ((x[:, None] - x[None, :]) / length) ** 2) + 1e-6 * identity)
    # V K^-1 V = |L^-1 V|^2 with K = L L^T: a sum of squares, which float32 holds much better
    # than the products of V with the large entries of K^-1, of both signs
    whitening = torch.linalg.solve_triangular(torch.linalg.cholesky(K), identity, upper=False)
    return (V @ whitening.T.to(dtype=V.dtype, device=V.device)).square().sum(-1).mean() / V.shape[-1]


def inverse_consistency(warp, series, params, labels, n_classes, aligned=None):
    """The loss of ICAE (Shapira Weber and Freifeld, ICML 2023): the mean of the aligned series
    of each class, read through the inverse of the map of every series, against that series.

    aligned: `warp.warp_signal(series, params)`, if it has been computed already.
    """
    if aligned is None:
        aligned = warp.warp_signal(series, params)
    means = class_means(aligned, labels, n_classes)[labels]
    grid = warp.grid(series.shape[-1], dtype=series.dtype, device=series.device)
    back = F.resample(means, warp.inverse(grid, params), *warp.domain, periodic=warp.periodic)
    return (back - series).square().mean()


def inverse_consistency_triplet(warp, series, params, labels, margin=1.0, aligned=None, generator=None, per_point=False):
    """ICAE with the triplet term of the DTAN journal paper (Shapira Weber, Freifeld et al.,
    arXiv 2502.06591, section 4.3), written after `ICAETriplet` of github.com/BGU-CS-VIL/RF-DTAN.

    For every class k present in the batch, with x a series of k and w its map:
        mean over the series of k of |x - mean_k o w^-1|^2 / length                  (ICAE of k)
      + mean over the series of k of max(0, |x - mean_k o w^-1| - |x - mean_j o w^-1| + margin)
    where mean_k is the mean of the aligned series of k, j another class of the batch drawn at
    random (one per class and call, with `generator`), and |.| the Euclidean norm along time.
    The terms of the classes are added, not averaged, as in RF-DTAN. With one class in the batch
    there is no triplet term.

    In RF-DTAN the negative class is meant to be random, but `n_classes[n_classes != i]` indexes
    a Python list with True: it is always class 0 when classes 0 and 1 are in the batch, and
    class 0 gets no triplet. Here it is random, as the paper says.

    series: [n, length] or [n, channels, length]; params: one map per series, or a list of them
        [p_1, ..., p_r] for the composition w_1 o ... o w_r of R-DTAN's recurrences (`aligned`
        must then be given); its inverse w_r^-1 o ... o w_1^-1 is applied as RF-DTAN's
        `transform_data_inverse` does.
    per_point: the norms of the triplet are divided by sqrt(length), so that the margin is on the
        root mean square difference and means the same whatever the length of the series.
    """
    maps = list(params) if isinstance(params, (list, tuple)) else [params]
    if aligned is None:
        if len(maps) > 1:
            raise ValueError("with several maps, give `aligned`")
        aligned = warp.warp_signal(series, maps[0])
    present = labels.unique()
    n_classes = int(present.max()) + 1
    means = class_means(aligned, labels, n_classes)
    negative = torch.empty(n_classes, dtype=torch.long)
    for i, k in enumerate(present.tolist()):
        others = torch.cat([present[:i], present[i + 1 :]])
        negative[k] = others[torch.randint(len(others), (1,), generator=generator)] if len(others) else k
    negative = negative.to(labels.device)
    grid = warp.grid(series.shape[-1], dtype=series.dtype, device=series.device)
    back = grid
    for p in maps:
        back = warp.inverse(back, p)
    positive = F.resample(means[labels], back, *warp.domain, periodic=warp.periodic)
    scale = series.shape[-1] ** 0.5 if per_point else 1.0
    distance = lambda a, b: (a - b + 1e-6).norm(dim=-1) / scale  # as torch.nn.TripletMarginLoss
    loss = series.new_zeros(())
    if len(present) > 1:
        other = F.resample(means[negative[labels]], back, *warp.domain, periodic=warp.periodic)
        hinge = (distance(series, positive) - distance(series, other) + margin).clamp(min=0)
    for k in present:
        mine = labels == k
        loss = loss + (positive[mine] - series[mine]).square().mean()
        if len(present) > 1:
            loss = loss + hinge[mine].mean()
    return loss


def square_root_velocity(series, length=1.0, periodic=False):
    """q = sign(f') sqrt|f'| of series sampled on a uniform grid that covers `length`.

    The derivative is the central difference of the samples, and at the two ends the difference
    with the only neighbour; with `periodic` the series is one period without its last end, and
    the differences go round. Not to be differentiated in `series`: the root has no derivative
    where the series is flat.
    """
    n = series.shape[-1]
    if periodic:
        return _signed_root((series.roll(-1, -1) - series.roll(1, -1)) * (n / (2 * length)))
    step = length / (n - 1)
    inside = (series[..., 2:] - series[..., :-2]) / (2 * step)
    first = (series[..., 1:2] - series[..., :1]) / step
    last = (series[..., -1:] - series[..., -2:-1]) / step
    return _signed_root(torch.cat([first, inside, last], -1))


def _signed_root(values):
    return values.sign() * values.abs().sqrt()


def elastic_variance(warp, series, params, labels, n_classes):
    """The within-class variance of the square-root velocities of the aligned series.

    If q is the square-root velocity of a series f, that of f(w(x)) is q(w(x)) sqrt(w'(x)): the
    series is read at the warped positions and weighted by the root of how much the map stretches
    there. With that weight the integral of a squared difference does not change when the same
    map is applied to both series (it is the change of variable of the integral), so the distance
    between two aligned series depends on the map that takes one to the other and not on a map
    that both share. This is the Fisher-Rao distance of elastic shape analysis (Srivastava et
    al., 2011), and its variance is the loss here. It has no parameter of its own.

    The stretch at a sample is taken between the warped positions of its two neighbours: the
    mean of the derivative of the map between them, which is what a sum over the samples needs.
    The derivative at the sample itself is not used. Where the map is steep between two samples
    it can be thousands of times that mean, and the loss with it (measured: see
    tests/test_losses.py).

    It holds for maps of the domain onto itself (in `CPAWarp`, `zero_boundary` or `periodic`),
    and as far as the samples resolve the series and the maps: the shared map of the test changes
    the loss by 6 % with 128 samples and by 0.05 % with 2,000, and the root of a difference of
    noisy samples is noise.

    Where the samples do not resolve the map the invariance is lost altogether: a map that crosses
    the part in which the series differ between two consecutive samples leaves no sample on it,
    and this loss goes to zero like the plain variance (measured: see tests/test_losses.py).
    Descending it from the identity with no prior can end at such a map (README, "Joint
    alignment").
    """
    grid = warp.grid(series.shape[-1], dtype=series.dtype, device=series.device)
    positions = warp(grid, params)
    stretch = _stretch(positions, grid, warp.domain[1] - warp.domain[0], warp.periodic)
    weight = stretch.clamp(min=torch.finfo(stretch.dtype).eps ** 2).sqrt()  # not zero: the root has no derivative there
    if series.dim() == 3 and weight.dim() == 2:
        weight = weight.unsqueeze(1)
    q = square_root_velocity(series, warp.domain[1] - warp.domain[0], warp.periodic)
    moved = F.resample(q, positions, *warp.domain, periodic=warp.periodic) * weight
    return (moved - class_means(moved, labels, n_classes)[labels]).square().mean()


def _stretch(positions, grid, length, periodic):
    """The mean derivative of the map around every sample: the distance between the warped
    positions of its neighbours over the distance between the neighbours."""
    if periodic:
        after = torch.cat([positions[..., 1:], positions[..., :1] + length], -1)
        before = torch.cat([positions[..., -1:] - length, positions[..., :-1]], -1)
        return (after - before) * (positions.shape[-1] / (2 * length))
    step = grid[1] - grid[0]
    inside = (positions[..., 2:] - positions[..., :-2]) / (2 * step)
    first = (positions[..., 1:2] - positions[..., :1]) / step
    last = (positions[..., -1:] - positions[..., -2:-1]) / step
    return torch.cat([first, inside, last], -1)


@torch.no_grad()
def displacement(warp, params, n_points=100):
    """How far each map takes the points from where they were: the mean of |w(x) - x| over
    `n_points` of the grid, as a fraction of the length of the domain. One value per map."""
    grid = warp.grid(n_points, dtype=params.dtype, device=params.device)
    return (warp(grid, params) - grid).abs().mean(-1) / (warp.domain[1] - warp.domain[0])
