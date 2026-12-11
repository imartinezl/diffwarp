"""One map per channel (parameters with more leading dimensions), compositions of warps, and
series of different lengths."""
import numpy as np
import pytest
import torch

from cases import GRID, t64
from diffwarp import ComposedWarp, CPAWarp, PiecewiseLinearWarp, RationalQuadraticWarp, Warp, nodal_basis
from diffwarp import functional as F
from families import INVERSE_TOLERANCE, random_params


def points(shape, seed=21):
    return t64(np.sort(np.random.default_rng(seed).uniform(0.01, 0.99, size=shape), axis=-1))


# ---------------------------------------------------------------- one map per channel


def test_parameters_per_channel_are_each_map_on_its_own(family):
    name, warp, _ = family
    params = random_params(warp, (2, 3))
    x = points((2, 3, 17))
    y, log_derivative = warp.forward_with_log_derivative(x, params)
    back, log_back = warp.inverse_with_log_derivative(x, params)
    shared = warp(t64(GRID), params)  # one grid for the six maps
    per_batch = warp(x[:, :1], params)  # one grid per batch element, shared by its channels
    assert y.shape == log_derivative.shape == back.shape == log_back.shape == per_batch.shape == (2, 3, 17)
    assert shared.shape == (2, 3, len(GRID))
    close = dict(rtol=0, atol=1e-13)  # not equal: a product of matrices rounds differently with the batch size
    for b in range(2):
        one, log_one = warp.forward_with_log_derivative(x[b], params[b])
        np.testing.assert_allclose(y[b].numpy(), one.numpy(), **close)
        np.testing.assert_allclose(log_derivative[b].numpy(), log_one.numpy(), **close)
        one, log_one = warp.inverse_with_log_derivative(x[b], params[b])
        np.testing.assert_allclose(back[b].numpy(), one.numpy(), **close)
        np.testing.assert_allclose(log_back[b].numpy(), log_one.numpy(), **close)
        np.testing.assert_allclose(shared[b].numpy(), warp(t64(GRID), params[b]).numpy(), **close)
        np.testing.assert_allclose(per_batch[b].numpy(), warp(x[b, 0], params[b]).numpy(), **close)
    np.testing.assert_allclose(warp.inverse(y, params).numpy(), x.numpy(), rtol=0, atol=INVERSE_TOLERANCE.get(name, 1e-10))


def test_more_leading_dimensions(family):
    name, warp, _ = family
    params = random_params(warp, (2, 1, 3))
    x = points((2, 1, 3, 9))
    y = warp(x, params)
    assert y.shape == (2, 1, 3, 9)
    np.testing.assert_array_equal(y[:, 0].numpy(), warp(x[:, 0], params[:, 0]).numpy())
    identity = warp.identity_params((2, 1, 3), torch.float64)
    assert identity.shape == (2, 1, 3, warp.n_params)
    np.testing.assert_allclose(warp(x, identity).numpy(), x.numpy(), rtol=0, atol=1e-14)


def test_gradients_reach_every_channel(family):
    name, warp, _ = family
    params = random_params(warp, (2, 3)).requires_grad_()
    warp(points((2, 1, 9)), params)[1, 2].sum().backward()
    touched = params.grad.abs().sum(-1) > 0
    assert touched[1, 2] and int(touched.sum()) == 1  # only the map that was used


@pytest.mark.parametrize(
    "shape",
    [(3, 17), (2, 17), (3, 2, 17), (2, 2, 17), (1, 2, 3, 17)],
)
def test_points_that_do_not_fit_the_parameters_are_refused(family, shape):
    name, warp, _ = family
    with pytest.raises(ValueError, match="x must be"):
        warp(points(shape), random_params(warp, (2, 3)))


def test_parameters_need_a_batch_dimension(family):
    name, warp, _ = family
    with pytest.raises(ValueError, match="must be \\[n_batch"):
        warp(t64(GRID), random_params(warp)[0])


def test_times_per_channel():
    warp = CPAWarp(6)
    theta = random_params(warp, (2, 3))
    x = points((2, 3, 11))
    times = t64([[0.5, -1.0, 2.0], [0.0, 1.5, -0.3]])
    y = warp(x, theta, t=times)
    for b in range(2):
        for c in range(3):
            alone = warp(x[b, c][None], theta[b, c][None], t=float(times[b, c]))[0]
            np.testing.assert_allclose(y[b, c].numpy(), alone.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_array_equal(warp(x, theta, t=times[..., None]).numpy(), y.numpy())  # [2, 3, 1]
    per_batch = warp(x, theta, t=times[:, :1])  # one time per batch element
    np.testing.assert_allclose(per_batch[:, 1].numpy(), warp(x[:, 1], theta[:, 1], t=times[:, 0]).numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(warp.inverse(y, theta, t=times).numpy(), x.numpy(), rtol=0, atol=1e-10)
    for bad in (torch.ones(3, 2, dtype=torch.float64), torch.ones(2, 3, 2, dtype=torch.float64), torch.ones(6, dtype=torch.float64)):
        with pytest.raises(ValueError, match="one value per map"):
            warp(x, theta, t=bad)


def test_times_per_batch_element_as_a_column():
    warp = CPAWarp(6)
    theta = random_params(warp)
    times = t64([0.5, -1.0, 2.0])
    np.testing.assert_array_equal(warp(t64(GRID), theta, t=times[:, None]).numpy(), warp(t64(GRID), theta, t=times).numpy())


def test_warp_signal_with_one_map_per_channel(family):
    name, warp, _ = family
    params = random_params(warp, (2, 3))
    signal = torch.sin(5 * warp.grid(80, torch.float64)) * t64([1.0, 2.0, 3.0])[:, None] * torch.ones(2, 1, 1, dtype=torch.float64)
    warped = warp.warp_signal(signal, params, n_points=40)
    assert warped.shape == (2, 3, 40)
    # To rounding, not to the bit: on Linux the kernels that PyTorch picks for a batch of 6 maps
    # and for one of 2 differ in the last digit of the spline (seen at 4e-15 relative).
    for c in range(3):
        np.testing.assert_allclose(warped[:, c].numpy(), warp.warp_signal(signal[:, c], params[:, c], n_points=40).numpy(), rtol=1e-13, atol=1e-15)


# ---------------------------------------------------------------- composition


def test_composition_applies_the_warps_in_order():
    first, second = RationalQuadraticWarp(3), CPAWarp(5)
    both = ComposedWarp([first, second])
    assert both.n_params == first.n_params + second.n_params and both.domain == (0.0, 1.0)
    params = random_params(both)
    p1, p2 = both.split(params)
    assert p1.shape == (3, first.n_params) and p2.shape == (3, second.n_params)
    x = t64(GRID)
    middle, log1 = first.forward_with_log_derivative(x, p1)
    y, log2 = second.forward_with_log_derivative(middle, p2)
    out, log_derivative = both.forward_with_log_derivative(x, params)
    np.testing.assert_array_equal(out.numpy(), y.numpy())
    np.testing.assert_array_equal(both(x, params).numpy(), y.numpy())
    np.testing.assert_allclose(log_derivative.numpy(), (log1 + log2).numpy(), rtol=0, atol=1e-15)
    # The other order is another map
    other = ComposedWarp([second, first])(x, torch.cat([p2, p1], 1))
    assert (other - y).abs().max() > 1e-3


def test_composition_inverse_undoes_the_warps_in_reverse_order():
    first, second = RationalQuadraticWarp(3), CPAWarp(5)
    both = ComposedWarp([first, second])
    params = random_params(both)
    p1, p2 = both.split(params)
    y = t64(GRID)
    x, log_derivative = both.inverse_with_log_derivative(y, params)
    middle, log2 = second.inverse_with_log_derivative(y, p2)
    expected, log1 = first.inverse_with_log_derivative(middle, p1)
    np.testing.assert_array_equal(x.numpy(), expected.numpy())
    np.testing.assert_array_equal(both.inverse(y, params).numpy(), expected.numpy())
    np.testing.assert_allclose(log_derivative.numpy(), (log1 + log2).numpy(), rtol=0, atol=1e-15)


def test_two_copies_of_a_flow_are_the_flow_for_twice_the_time():
    flow = CPAWarp(7)
    theta = random_params(flow)
    twice = ComposedWarp([flow, flow])
    x = t64(GRID)
    y, log_derivative = twice.forward_with_log_derivative(x, torch.cat([theta, theta], 1))
    expected, log_expected = flow.forward_with_log_derivative(x, theta, t=2.0)
    np.testing.assert_allclose(y.numpy(), expected.numpy(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(log_derivative.numpy(), log_expected.numpy(), rtol=0, atol=1e-12)


def test_composing_flows_reaches_maps_that_one_flow_does_not():
    # The flow of one field is a map with a square root (the flow for half the time), and the
    # maps with a square root cannot fix a point and reverse the order around another. Two flows
    # do not commute, so their composition is not the flow of the sum of the fields
    flow = CPAWarp(4, basis=nodal_basis(4, dtype=torch.float64))
    a, b = t64([[2.0, 0.0, -2.0]]), t64([[0.0, 3.0, 0.0]])
    x = t64(GRID)
    one_way = ComposedWarp([flow, flow])(x, torch.cat([a, b], 1))
    other_way = ComposedWarp([flow, flow])(x, torch.cat([b, a], 1))
    assert (one_way - other_way).abs().max() > 1e-2
    assert (one_way - flow(x, a + b)).abs().max() > 1e-3


def test_a_composition_can_be_composed():
    inner = ComposedWarp([PiecewiseLinearWarp(4), CPAWarp(5)])
    outer = ComposedWarp([inner, RationalQuadraticWarp(3)])
    flat = ComposedWarp([PiecewiseLinearWarp(4), CPAWarp(5), RationalQuadraticWarp(3)])
    params = random_params(flat, (2, 2))
    x = points((2, 2, 9))
    np.testing.assert_array_equal(outer(x, params).numpy(), flat(x, params).numpy())
    assert sum(isinstance(module, Warp) for module in outer.modules()) == 5  # registered as submodules


def test_composition_arguments():
    with pytest.raises(ValueError, match="at least one warp"):
        ComposedWarp([])
    with pytest.raises(ValueError, match="share their domain"):
        ComposedWarp([CPAWarp(4), CPAWarp(4, domain=(0.0, 2.0))])
    warp = ComposedWarp([CPAWarp(4, domain=(-1.0, 2.0)), PiecewiseLinearWarp(3, domain=(-1.0, 2.0))])
    assert warp.domain == (-1.0, 2.0) and warp.grid(5).tolist() == [-1.0, -0.25, 0.5, 1.25, 2.0]
    one = ComposedWarp([CPAWarp(4)])
    theta = random_params(one)
    np.testing.assert_array_equal(one(t64(GRID), theta).numpy(), CPAWarp(4)(t64(GRID), theta).numpy())


def test_a_given_basis_travels_with_a_composition():
    warp = ComposedWarp([CPAWarp(4, basis=nodal_basis(4)), PiecewiseLinearWarp(3)])
    assert [name for name, _ in warp.named_buffers()] == ["warps.0.basis"]
    assert warp.double().warps[0].basis.dtype == torch.float64


# ---------------------------------------------------------------- series of different lengths


def series_of_lengths(lengths, channels=None, seed=31):
    rng = np.random.default_rng(seed)
    return [t64(rng.normal(size=(n,) if channels is None else (channels, n))) for n in lengths]


@pytest.mark.parametrize("channels", [None, 2])
def test_pad_series(channels):
    series = series_of_lengths([7, 12, 5], channels)
    padded, lengths = F.pad_series(series)
    assert padded.shape == ((3, 12) if channels is None else (3, 2, 12)) and padded.dtype == torch.float64
    assert lengths.tolist() == [7, 12, 5]
    for row, s in zip(padded, series):
        np.testing.assert_array_equal(row[..., : s.shape[-1]].numpy(), s.numpy())
        assert (row[..., s.shape[-1] :] == 0).all()


@pytest.mark.parametrize("channels", [None, 2])
def test_resample_with_lengths_is_each_series_on_its_own(channels):
    series = series_of_lengths([7, 12, 5], channels)
    padded, lengths = F.pad_series(series)
    positions = t64(np.random.default_rng(32).uniform(-0.1, 1.1, size=(3, 30)))
    positions[:, 0], positions[:, -1] = 0.0, 1.0
    out = F.resample(padded, positions, lengths=lengths)
    for b, s in enumerate(series):
        np.testing.assert_allclose(out[b].numpy(), F.resample(s[None], positions[b : b + 1])[0].numpy(), rtol=0, atol=1e-15)
    # The padding is never read, whatever it holds
    dirty = padded.clone()
    for b, s in enumerate(series):
        dirty[b, ..., s.shape[-1] :] = float("nan")
    np.testing.assert_array_equal(F.resample(dirty, positions, lengths=lengths).numpy(), out.numpy())
    # Lengths given as a list, and equal lengths, are the plain case
    np.testing.assert_array_equal(F.resample(padded, positions, lengths=[7, 12, 5]).numpy(), out.numpy())
    np.testing.assert_array_equal(F.resample(padded, positions, lengths=[12, 12, 12]).numpy(), F.resample(padded, positions).numpy())


def test_resample_with_lengths_and_positions_per_channel():
    series = series_of_lengths([9, 6], channels=3)
    padded, lengths = F.pad_series(series)
    positions = t64(np.random.default_rng(33).uniform(0, 1, size=(2, 3, 20)))
    out = F.resample(padded, positions, lengths=lengths)
    assert out.shape == (2, 3, 20)
    for b, s in enumerate(series):
        for c in range(3):
            np.testing.assert_allclose(out[b, c].numpy(), F.resample(s[c][None], positions[b, c][None])[0].numpy(), rtol=0, atol=1e-15)


def test_positions_per_channel():
    signal = t64(np.random.default_rng(34).normal(size=(2, 3, 15)))
    positions = t64(np.random.default_rng(35).uniform(0, 1, size=(2, 3, 8)))
    out = F.resample(signal, positions)
    assert out.shape == (2, 3, 8)
    for c in range(3):
        np.testing.assert_array_equal(out[:, c].numpy(), F.resample(signal[:, c], positions[:, c]).numpy())


def test_warp_signal_with_lengths(family):
    name, warp, params = family
    lengths = [60, 100, 80]
    series = [torch.sin(7 * warp.grid(n, torch.float64)) for n in lengths]
    padded, lengths = F.pad_series(series)
    warped = warp.warp_signal(padded, params, n_points=50, lengths=lengths)
    assert warped.shape == (3, 50)
    for b, s in enumerate(series):
        np.testing.assert_allclose(warped[b].numpy(), warp.warp_signal(s[None], params[b : b + 1], n_points=50)[0].numpy(), rtol=0, atol=1e-14)
    # With the identity and as many points as the series has, the series comes back
    same = warp.warp_signal(padded[1:2], warp.identity_params(1, torch.float64), lengths=lengths[1:2])
    np.testing.assert_allclose(same.numpy(), padded[1:2].numpy(), rtol=0, atol=1e-12)


def test_gradcheck_with_lengths():
    padded, lengths = F.pad_series(series_of_lengths([6, 9], channels=2))
    padded.requires_grad_()
    positions = t64(np.random.default_rng(36).uniform(0.03, 0.97, size=(2, 5))).requires_grad_()
    assert torch.autograd.gradcheck(lambda s, p: F.resample(s, p, lengths=lengths), (padded, positions), eps=1e-7, atol=1e-6, rtol=1e-5)
    F.resample(padded, positions, lengths=lengths).sum().backward()
    assert (padded.grad[0, :, 6:] == 0).all()  # the padding does not take part


# ---------------------------------------------------------------- periodic signals


def test_periodic_resampling_wraps_around():
    n = 8
    signal = t64(np.random.default_rng(37).normal(size=(2, n)))
    nodes = torch.arange(n, dtype=torch.float64) / n  # the samples are at k / n, without the end
    np.testing.assert_allclose(F.resample(signal, nodes.repeat(2, 1), periodic=True).numpy(), signal.numpy(), rtol=0, atol=1e-14)
    # Between the last sample and the first one of the next period, a quarter of a step before it
    last = F.resample(signal, t64([[1 - 0.25 / n], [1 - 0.25 / n]]), periodic=True)
    np.testing.assert_allclose(last[:, 0].numpy(), (0.25 * signal[:, -1] + 0.75 * signal[:, 0]).numpy(), rtol=0, atol=1e-13)
    # Positions are taken modulo the interval
    positions = t64(np.random.default_rng(38).uniform(0, 1, size=(2, 12)))
    inside = F.resample(signal, positions, periodic=True)
    for turns in (-2.0, 1.0, 3.0):
        np.testing.assert_allclose(F.resample(signal, positions + turns, periodic=True).numpy(), inside.numpy(), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(F.resample(signal, t64([[1.0], [0.0]]), periodic=True)[:, 0].numpy(), signal[:, 0].numpy())


def test_periodic_resampling_on_another_interval_with_lengths():
    series = series_of_lengths([5, 9])
    padded, lengths = F.pad_series(series)
    positions = t64(np.random.default_rng(39).uniform(-4, 6, size=(2, 16)))
    out = F.resample(padded, positions, xmin=-1.0, xmax=3.0, lengths=lengths, periodic=True)
    for b, s in enumerate(series):
        np.testing.assert_allclose(out[b].numpy(), F.resample(s[None], positions[b : b + 1], -1.0, 3.0, periodic=True)[0].numpy(), rtol=0, atol=1e-13)
        # Against NumPy: the series with its first sample repeated after the last one
        phase = ((positions[b].numpy() + 1.0) / 4.0) % 1.0 * len(s)
        expected = np.interp(phase, np.arange(len(s) + 1), np.append(s.numpy(), s.numpy()[0]))
        np.testing.assert_allclose(out[b].numpy(), expected, rtol=0, atol=1e-13)


def test_gradcheck_periodic():
    signal = t64(np.random.default_rng(40).normal(size=(2, 2, 7))).requires_grad_()
    positions = t64(np.random.default_rng(41).uniform(-1.5, 2.5, size=(2, 6))).requires_grad_()
    assert torch.autograd.gradcheck(lambda s, p: F.resample(s, p, periodic=True), (signal, positions), eps=1e-7, atol=1e-6, rtol=1e-5)
