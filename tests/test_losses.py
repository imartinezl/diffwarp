"""The losses and regularisers of joint alignment: what each one is, and what each one is for."""
import math

import numpy as np
import pytest
import torch

from cases import t64
from diffwarp import CPAWarp, NumericCPAWarp, RationalQuadraticWarp, losses, nodal_basis
from diffwarp.functional import resample

LABELS = torch.tensor([0, 0, 0, 1, 1, 1])


def waves(n, n_series=6):
    """Smooth series [n_series, n] on [0, 1], all different."""
    x = torch.linspace(0, 1, n, dtype=torch.float64)
    return torch.stack([torch.sin(2 * math.pi * (k + 1) * x + k) + 0.5 * torch.cos(2 * math.pi * 3 * x * (k + 1)) for k in range(n_series)])


def shared(warp, strength, seed, n_maps=6):
    """One row of random parameters, repeated: the same map for every series."""
    return strength * t64(np.random.default_rng(seed).normal(size=(1, warp.n_params))).expand(n_maps, -1)


def seen_through_warps(warp, n, strength=0.1, n_series=5, seed=1):
    """(series, parameters): one shape read through the inverse of a different map each, so
    that the map of each series takes it back to the shape."""
    x = warp.grid(n, dtype=torch.float64)
    shape = torch.sin(2 * math.pi * 2 * x) + 0.3 * torch.sin(2 * math.pi * 5 * x + 1)
    theta = strength * t64(np.random.default_rng(seed).normal(size=(n_series, warp.n_params)))
    return resample(shape.expand(n_series, -1), warp.inverse(x, theta)), theta


def exact_derivative_variance(warp, series, params, labels, n_classes):
    """`elastic_variance` as it reads on paper: weighted by the derivative of the map at each sample."""
    grid = warp.grid(series.shape[-1], dtype=series.dtype)
    positions, log_derivative = warp.forward_with_log_derivative(grid, params)
    moved = resample(losses.square_root_velocity(series), positions) * torch.exp(0.5 * log_derivative)
    return (moved - losses.class_means(moved, labels, n_classes)[labels]).square().mean()


# class_means, within_class_variance, centred


def test_class_means_are_the_means_and_an_empty_class_gets_zeros():
    values = t64(np.random.default_rng(0).normal(size=(6, 2, 5)))
    labels = torch.tensor([2, 0, 2, 2, 0, 3])
    means = losses.class_means(values, labels, 5)
    assert means.shape == (5, 2, 5)
    np.testing.assert_allclose(means[0].numpy(), values[[1, 4]].mean(0).numpy(), rtol=0, atol=1e-15)
    np.testing.assert_allclose(means[2].numpy(), values[[0, 2, 3]].mean(0).numpy(), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(means[3].numpy(), values[5].numpy())
    assert not means[[1, 4]].any()


def test_the_variance_is_the_mean_squared_distance_to_the_class_mean():
    series = waves(40)
    expected = torch.cat([series[:3] - series[:3].mean(0), series[3:] - series[3:].mean(0)]).square().mean()
    np.testing.assert_allclose(float(losses.within_class_variance(series, LABELS, 2)), float(expected), rtol=1e-14)
    same = series[[0, 0, 0, 4, 4, 4]]
    assert float(losses.within_class_variance(same, LABELS, 2)) < 1e-30  # (a + a + a) / 3 is a to rounding


@pytest.mark.parametrize("basis", ["steps", "vertex velocities"])
def test_centred_fields_of_a_class_add_up_to_zero(basis):
    warp = CPAWarp(8, basis=None if basis == "steps" else nodal_basis(8))
    theta = t64(np.random.default_rng(3).normal(size=(6, warp.n_params)))
    centred = losses.centred(theta, LABELS, 2)
    fields = warp.vertex_velocities(centred)
    np.testing.assert_allclose(fields[:3].sum(0).numpy(), 0, atol=1e-14)
    np.testing.assert_allclose(fields[3:].sum(0).numpy(), 0, atol=1e-14)
    # what is taken out is the same for the whole class: the differences inside it are kept
    np.testing.assert_allclose((centred[0] - centred[2]).numpy(), (theta[0] - theta[2]).numpy(), atol=1e-14)


def test_centred_takes_out_a_shared_map_and_leaves_a_lone_map_at_the_identity():
    warp = CPAWarp(8)
    assert not losses.centred(shared(warp, 1.0, 4), LABELS, 2).any()
    theta = t64(np.random.default_rng(5).normal(size=(3, warp.n_params)))
    centred = losses.centred(theta, torch.tensor([0, 1, 0]), 2)
    assert not centred[1].any() and centred[0].any()


# smoothness_prior


def direct_prior(V, x, sigma, length):
    K = sigma**2 * (np.exp(-0.5 * ((x[:, None] - x[None, :]) / length) ** 2) + 1e-6 * np.eye(len(x)))
    return np.mean([v @ np.linalg.solve(K, v) for v in V]) / len(x)


@pytest.mark.parametrize("n_cells, length", [(8, 0.1), (16, 0.1), (8, 0.5), (32, 0.5)])
def test_the_prior_is_the_quadratic_form_of_the_covariance(n_cells, length):
    warp = CPAWarp(n_cells)
    theta = t64(np.random.default_rng(6).normal(size=(7, warp.n_params)))
    expected = direct_prior(warp.vertex_velocities(theta).numpy(), np.linspace(0, 1, n_cells + 1), 0.1, length)
    np.testing.assert_allclose(float(losses.smoothness_prior(warp, theta, 0.1, length)), expected, rtol=1e-9)
    # float32 keeps it, also where the covariance is close to singular. Solving with the
    # covariance in float32 is off by 3 to 9 % with length 0.5.
    np.testing.assert_allclose(float(losses.smoothness_prior(warp, theta.float(), 0.1, length)), expected, rtol=2e-6)


def test_the_prior_is_zero_at_the_identity_and_larger_for_a_rougher_field():
    warp = CPAWarp(16, basis=nodal_basis(16))
    assert float(losses.smoothness_prior(warp, warp.identity_params(3), 0.1, 0.2)) == 0.0
    x = torch.linspace(0, 1, 17, dtype=torch.float64)[1:-1]
    smooth, rough = torch.sin(math.pi * x)[None], torch.sin(7 * math.pi * x)[None]
    np.testing.assert_allclose(float(smooth.square().sum()), float(rough.square().sum()), rtol=1e-12)  # the same size
    assert float(losses.smoothness_prior(warp, rough, 0.1, 0.2)) > 100 * float(losses.smoothness_prior(warp, smooth, 0.1, 0.2))


def test_the_prior_does_not_depend_on_the_basis_or_on_the_units_of_the_domain():
    steps, nodal = CPAWarp(8), CPAWarp(8, basis=nodal_basis(8))
    theta = t64(np.random.default_rng(7).normal(size=(4, steps.n_params)))
    fields = steps.vertex_velocities(theta)
    value = float(losses.smoothness_prior(steps, theta, 0.3, 0.2))
    np.testing.assert_allclose(float(losses.smoothness_prior(nodal, fields[:, 1:-1], 0.3, 0.2)), value, rtol=1e-12)
    wide = CPAWarp(8, basis=nodal_basis(8), domain=(2.0, 6.0))  # the same warps, in other units
    np.testing.assert_allclose(float(losses.smoothness_prior(wide, 4 * fields[:, 1:-1], 0.3, 0.2)), value, rtol=1e-12)


def test_the_prior_follows_the_vertices_of_cells_of_different_widths():
    vertices = (0.0, 0.03, 0.2, 0.25, 0.6, 0.61, 0.9, 1.0)
    warp = CPAWarp(vertices=vertices, basis=nodal_basis(7))
    theta = t64(np.random.default_rng(8).normal(size=(5, warp.n_params)))
    expected = direct_prior(warp.vertex_velocities(theta).numpy(), np.array(vertices), 0.2, 0.3)
    np.testing.assert_allclose(float(losses.smoothness_prior(warp, theta, 0.2, 0.3)), expected, rtol=1e-9)


def test_the_prior_has_a_gradient_and_refuses_a_periodic_warp():
    warp = CPAWarp(6)
    theta = t64(np.random.default_rng(9).normal(size=(3, warp.n_params))).requires_grad_()
    assert torch.autograd.gradcheck(lambda t: losses.smoothness_prior(warp, t, 0.5, 0.3), (theta,), eps=1e-6, atol=1e-6, rtol=1e-6)
    circle = CPAWarp(6, periodic=True)
    with pytest.raises(ValueError, match="periodic"):
        losses.smoothness_prior(circle, circle.identity_params(2), 0.5, 0.3)


# inverse_consistency


def test_inverse_consistency_is_the_variance_at_the_identity():
    warp, series = CPAWarp(8), waves(60)
    zero = warp.identity_params(6, dtype=torch.float64)
    np.testing.assert_allclose(float(losses.inverse_consistency(warp, series, zero, LABELS, 2)), float(losses.within_class_variance(series, LABELS, 2)), rtol=1e-12)


def test_inverse_consistency_vanishes_at_the_maps_that_align_the_series():
    warp = CPAWarp(8)
    series, theta = seen_through_warps(warp, 1000)
    labels = torch.zeros(5, dtype=torch.long)
    at_identity = float(losses.inverse_consistency(warp, series, torch.zeros_like(theta), labels, 1))
    assert at_identity > 0.1
    assert float(losses.inverse_consistency(warp, series, theta, labels, 1)) < 1e-6 * at_identity
    aligned = warp.warp_signal(series, theta)
    assert float(losses.inverse_consistency(warp, series, theta, labels, 1, aligned=aligned)) == float(losses.inverse_consistency(warp, series, theta, labels, 1))


def test_a_squeeze_shared_by_the_class_does_not_lower_inverse_consistency():
    warp, series = CPAWarp(8), waves(400)
    theta = shared(warp, 0.6, 10)
    assert float(losses.within_class_variance(warp.warp_signal(series, theta), LABELS, 2)) < 0.8 * float(losses.within_class_variance(series, LABELS, 2))
    assert float(losses.inverse_consistency(warp, series, theta, LABELS, 2)) > 0.95 * float(losses.within_class_variance(series, LABELS, 2))


def test_inverse_consistency_triplet_at_the_identity_by_hand():
    warp, series = CPAWarp(8), waves(60)
    zero = warp.identity_params(6, dtype=torch.float64)
    m0, m1 = series[:3].mean(0), series[3:].mean(0)
    expected = 0.0
    for mine, own, other in ((series[:3], m0, m1), (series[3:], m1, m0)):
        expected += float((mine - own).square().mean())
        expected += float(((mine - own + 1e-6).norm(dim=-1) - (mine - other + 1e-6).norm(dim=-1) + 1.0).clamp(min=0).mean())
    np.testing.assert_allclose(float(losses.inverse_consistency_triplet(warp, series, zero, LABELS)), expected, rtol=1e-12)


def test_inverse_consistency_triplet_against_torch_triplet_loss_through_the_inverse_maps():
    warp = CPAWarp(8)
    series = waves(60)[:, None, :]  # [n, channels, length], as RF-DTAN
    theta = 0.3 * t64(np.random.default_rng(4).normal(size=(6, warp.n_params)))  # a map per series
    aligned = warp.warp_signal(series, theta)
    m0, m1 = aligned[:3].mean(0), aligned[3:].mean(0)
    triplet, mse = torch.nn.TripletMarginLoss(margin=1.0, p=2), torch.nn.MSELoss()
    expected = 0.0
    for rows, own, other in ((slice(0, 3), m0, m1), (slice(3, 6), m1, m0)):  # two classes: the negative is the other one
        positions = warp.inverse(warp.grid(60, dtype=torch.float64), theta[rows])
        back = lambda m: torch.stack([resample(m[0].expand(3, -1), positions, *warp.domain)], dim=1)
        expected += float(mse(series[rows], back(own)) + triplet(series[rows], back(own), back(other)))
    np.testing.assert_allclose(float(losses.inverse_consistency_triplet(warp, series, theta, LABELS)), expected, rtol=1e-10)


def test_inverse_consistency_triplet_with_one_class_is_inverse_consistency():
    warp = CPAWarp(8)
    series, theta = seen_through_warps(warp, 200)
    labels = torch.zeros(5, dtype=torch.long)
    np.testing.assert_allclose(float(losses.inverse_consistency_triplet(warp, series, theta, labels)), float(losses.inverse_consistency(warp, series, theta, labels, 1)), rtol=1e-12)


def test_inverse_consistency_triplet_draws_the_negative_among_the_other_classes():
    warp, series = CPAWarp(8), waves(60, n_series=9)
    labels = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    zero = warp.identity_params(9, dtype=torch.float64)
    values = {float(losses.inverse_consistency_triplet(warp, series, zero, labels, margin=100.0, generator=torch.Generator().manual_seed(s))) for s in range(40)}
    assert 1 < len(values) <= 8  # 2 choices for each of the 3 classes
    theta = shared(warp, 0.3, 4, n_maps=9).requires_grad_()
    losses.inverse_consistency_triplet(warp, series, theta, labels).backward()
    assert torch.isfinite(theta.grad).all() and theta.grad.abs().sum() > 0


def test_inverse_consistency_triplet_with_several_maps_inverts_their_composition():
    warp, series = CPAWarp(8), waves(60)
    first, second = shared(warp, 0.3, 4), shared(warp, 0.2, 5)
    grid = warp.grid(60, dtype=torch.float64)
    aligned = resample(series, warp(warp(grid, second), first), *warp.domain)  # series(w_1(w_2(x)))
    zero = warp.identity_params(6, dtype=torch.float64)
    single = losses.inverse_consistency_triplet(warp, series, first, LABELS, per_point=True)
    np.testing.assert_allclose(float(losses.inverse_consistency_triplet(warp, series, [first, zero], LABELS, aligned=warp.warp_signal(series, first), per_point=True)), float(single), rtol=1e-10)
    back = warp.inverse(warp.inverse(grid, first), second)  # (w_1 o w_2)^-1 = w_2^-1 o w_1^-1
    np.testing.assert_allclose(warp(warp(back, second), first).numpy(), grid.expand(6, -1).numpy(), atol=1e-8)
    m0, m1 = aligned[:3].mean(0), aligned[3:].mean(0)
    rms = lambda a, b: (a - b + 1e-6).norm(dim=-1) / 60**0.5
    expected = 0.0
    for rows, own, other in ((slice(0, 3), m0, m1), (slice(3, 6), m1, m0)):
        pos, neg = resample(own.expand(3, -1), back[rows], *warp.domain), resample(other.expand(3, -1), back[rows], *warp.domain)
        expected += float((pos - series[rows]).square().mean() + (rms(series[rows], pos) - rms(series[rows], neg) + 1.0).clamp(min=0).mean())
    np.testing.assert_allclose(float(losses.inverse_consistency_triplet(warp, series, [first, second], LABELS, aligned=aligned, per_point=True)), expected, rtol=1e-10)
    with pytest.raises(ValueError):
        losses.inverse_consistency_triplet(warp, series, [first, second], LABELS)


# square_root_velocity


def test_the_square_root_velocity_of_a_parabola():
    x = torch.linspace(0, 2, 41, dtype=torch.float64)
    q = losses.square_root_velocity((x**2)[None], length=2.0)[0]
    np.testing.assert_allclose(q[1:-1].numpy(), (2 * x[1:-1]).sqrt().numpy(), rtol=1e-12)  # central differences are exact here
    np.testing.assert_allclose(losses.square_root_velocity((-(x**2))[None], length=2.0)[0, 1:-1].numpy(), -q[1:-1].numpy(), rtol=1e-12)
    assert losses.square_root_velocity(torch.ones(2, 3, 9, dtype=torch.float64)).shape == (2, 3, 9)
    assert not losses.square_root_velocity(torch.ones(2, 3, 9, dtype=torch.float64)).any()


def test_the_square_root_velocity_of_a_period():
    n = 400
    x = torch.arange(n, dtype=torch.float64) / n
    q = losses.square_root_velocity(torch.sin(2 * math.pi * x)[None], periodic=True)[0]
    derivative = 2 * math.pi * torch.cos(2 * math.pi * x)
    np.testing.assert_allclose((q * q.abs()).numpy(), derivative.numpy(), atol=1e-3)  # also at the two ends, which are neighbours


# elastic_variance


def test_the_elastic_variance_at_the_identity_is_the_variance_of_the_square_root_velocities():
    warp, series = CPAWarp(8), waves(80)
    zero = warp.identity_params(6, dtype=torch.float64)
    expected = losses.within_class_variance(losses.square_root_velocity(series), LABELS, 2)
    np.testing.assert_allclose(float(losses.elastic_variance(warp, series, zero, LABELS, 2)), float(expected), rtol=1e-12)


@pytest.mark.parametrize("n, tolerance", [(128, 0.1), (2000, 2e-3)])
def test_a_map_shared_by_all_the_series_leaves_the_elastic_variance_as_it_was(n, tolerance):
    warp, series = CPAWarp(8), waves(n)
    zero = warp.identity_params(6, dtype=torch.float64)
    before = float(losses.elastic_variance(warp, series, zero, LABELS, 2))
    plain_before = float(losses.within_class_variance(series, LABELS, 2))
    changes, plain_changes = [], []
    for seed in range(20):
        theta = shared(warp, 0.1, seed)
        changes.append(abs(float(losses.elastic_variance(warp, series, theta, LABELS, 2)) / before - 1))
        plain_changes.append(abs(float(losses.within_class_variance(warp.warp_signal(series, theta), LABELS, 2)) / plain_before - 1))
    assert max(changes) < tolerance
    assert np.median(plain_changes) > 0.05  # the plain variance does change, however fine the grid


def test_the_elastic_variance_vanishes_at_the_maps_that_align_the_series():
    warp = CPAWarp(8)
    series, theta = seen_through_warps(warp, 1000)
    labels = torch.zeros(5, dtype=torch.long)
    at_identity = float(losses.elastic_variance(warp, series, torch.zeros_like(theta), labels, 1))
    assert float(losses.elastic_variance(warp, series, theta, labels, 1)) < 1e-4 * at_identity


def test_the_elastic_variance_stays_bounded_where_the_derivative_at_the_samples_does_not():
    """Maps too steep for 128 samples: with the mean stretch between samples the loss stays of
    the order of what it was; with the derivative at each sample it is thousands of times that."""
    warp, series = CPAWarp(8), waves(128)
    before = float(losses.elastic_variance(warp, series, warp.identity_params(6, dtype=torch.float64), LABELS, 2))
    ratios, exact = [], []
    for seed in range(20):
        theta = shared(warp, 1.5, seed)
        ratios.append(float(losses.elastic_variance(warp, series, theta, LABELS, 2)) / before)
        exact.append(float(exact_derivative_variance(warp, series, theta, LABELS, 2)) / before)
    assert max(ratios) < 2.5
    assert max(exact) > 1e3


def bumps_and_squeeze(n):
    """Four series [4, n] that differ in the height of one bump at 0.5, and the map that the four
    share, as a function of its strength s: the flow of the field s (y - 0.5) around the bump,
    which reads the bump exp(s) times faster and so leaves it on exp(-s) of the samples."""
    warp = CPAWarp(8, basis=nodal_basis(8))
    x = warp.grid(n, dtype=torch.float64)
    bump = torch.exp(-0.5 * ((x - 0.5) / 0.05) ** 2)
    series = torch.stack([torch.sin(2 * math.pi * x) + height * bump for height in (-1.0, -0.3, 0.4, 1.0)])

    def squeeze(s):
        theta = torch.zeros(1, warp.n_params, dtype=torch.float64)
        theta[0, 2], theta[0, 4] = -0.125 * s, 0.125 * s  # the vertices at 0.375 and 0.625
        return theta.expand(4, -1)

    return warp, series, torch.zeros(4, dtype=torch.long), squeeze


@pytest.mark.parametrize("s", [1.0, 2.0])
def test_a_squeeze_shared_by_the_class_lowers_the_plain_variance_and_not_the_elastic_one(s):
    """The plain variance falls by exp(-s), with nothing aligned. The elastic one does not move:
    it weights what is left of the bump by how much the map stretches there. The maps are given,
    not found by descent: where 300 steps of an optimiser end depends on the last digit of the
    flow (the test that this one replaces passed or failed with a change of 1e-12 in the start)."""
    warp, series, labels, squeeze = bumps_and_squeeze(400)
    plain = float(losses.within_class_variance(warp.warp_signal(series, squeeze(s)), labels, 1))
    assert plain == pytest.approx(math.exp(-s) * float(losses.within_class_variance(series, labels, 1)), rel=1e-2)
    elastic = float(losses.elastic_variance(warp, series, squeeze(s), labels, 1))
    assert elastic == pytest.approx(float(losses.elastic_variance(warp, series, squeeze(0.0), labels, 1)), rel=1e-2)


@pytest.mark.parametrize("n", [400, 2000])
def test_a_map_that_steps_over_what_differs_between_two_samples_empties_both_variances(n):
    """The limit of the test above. With s = 8 the map crosses the whole bump between two
    consecutive samples: no sample reads it, and a loss computed on samples has nothing left to
    see, the elastic one included. Its invariance is that of the integral, and holds as far as
    the samples resolve the map. Descending either variance from the identity can end here."""
    warp, series, labels, squeeze = bumps_and_squeeze(n)
    positions = warp(warp.grid(n, dtype=torch.float64), squeeze(8.0))[0]
    assert not ((positions > 0.4) & (positions < 0.6)).any()
    assert float(losses.within_class_variance(warp.warp_signal(series, squeeze(8.0)), labels, 1)) < 1e-6 * float(losses.within_class_variance(series, labels, 1))
    assert float(losses.elastic_variance(warp, series, squeeze(8.0), labels, 1)) < 1e-6 * float(losses.elastic_variance(warp, series, squeeze(0.0), labels, 1))


def test_the_elastic_variance_has_a_gradient():
    warp, series = CPAWarp(5), waves(30)
    theta = 0.3 * t64(np.random.default_rng(12).normal(size=(6, warp.n_params)))
    theta.requires_grad_()
    assert torch.autograd.gradcheck(lambda t: losses.elastic_variance(warp, series, t, LABELS, 2), (theta,), eps=1e-7, atol=1e-6, rtol=1e-5)


def test_the_elastic_variance_of_channels_is_the_mean_over_them():
    warp = CPAWarp(6)
    series = waves(50, 12).reshape(6, 2, 50)
    theta = 0.2 * t64(np.random.default_rng(13).normal(size=(6, warp.n_params)))
    both = float(losses.elastic_variance(warp, series, theta, LABELS, 2))
    each = [float(losses.elastic_variance(warp, series[:, channel], theta, LABELS, 2)) for channel in range(2)]
    np.testing.assert_allclose(both, np.mean(each), rtol=1e-12)


@pytest.mark.parametrize("family", ["numeric", "spline", "periodic"])
def test_the_elastic_variance_runs_with_the_other_families(family):
    n = 600
    if family == "periodic":
        warp = CPAWarp(6, periodic=True)
        x = warp.grid(n, dtype=torch.float64)
        series = torch.stack([torch.sin(2 * math.pi * (k + 1) * x + k) for k in range(6)])
        theta = torch.zeros(6, warp.n_params, dtype=torch.float64)
        theta[:, 0] = 0.3  # the first parameter turns the circle: every series by the same angle
    else:
        warp = NumericCPAWarp(8, n_steps=40) if family == "numeric" else RationalQuadraticWarp(5, free_ends=False)
        series, theta = waves(n), shared(warp, 0.1, 14)
    before = float(losses.elastic_variance(warp, series, warp.identity_params(6, dtype=torch.float64), LABELS, 2))
    np.testing.assert_allclose(float(losses.elastic_variance(warp, series, theta, LABELS, 2)), before, rtol=0.02)


# displacement


def test_displacement_is_the_mean_distance_moved_as_a_fraction_of_the_domain():
    warp = CPAWarp(8, domain=(2.0, 6.0))
    theta = t64(np.random.default_rng(15).normal(size=(3, warp.n_params)))
    grid = warp.grid(100, dtype=torch.float64)
    expected = (warp(grid, theta) - grid).abs().mean(-1) / 4.0
    moved = losses.displacement(warp, theta)
    assert moved.shape == (3,) and not moved.requires_grad
    np.testing.assert_allclose(moved.numpy(), expected.numpy(), rtol=1e-14)
    assert (moved > 0).all() and (moved < 1).all()
    assert not losses.displacement(warp, warp.identity_params(2, dtype=torch.float64)).any()
