"""Linear interpolation of sampled signals at arbitrary positions."""
import numpy as np
import torch

from cases import t64
from diffwarp.functional import resample


def test_a_linear_signal_is_reproduced_exactly():
    grid = torch.linspace(0, 1, 11, dtype=torch.float64)
    signal = (3 * grid - 1)[None]
    positions = t64([[0.0, 0.03, 0.5, 0.77, 1.0]])
    np.testing.assert_allclose(resample(signal, positions).numpy(), (3 * positions - 1).numpy(), rtol=0, atol=1e-14)


def test_the_samples_themselves_are_returned_at_the_nodes():
    signal = t64(np.random.default_rng(1).normal(size=(2, 9)))
    nodes = torch.linspace(-1, 3, 9, dtype=torch.float64).repeat(2, 1)
    np.testing.assert_allclose(resample(signal, nodes, xmin=-1.0, xmax=3.0).numpy(), signal.numpy(), rtol=0, atol=1e-14)


def test_outside_the_interval_the_end_values_are_used():
    signal = t64([[1.0, 2.0, 5.0]])
    np.testing.assert_array_equal(resample(signal, t64([[-0.3, 1.7]])).numpy(), [[1.0, 5.0]])


def test_channels_share_the_positions():
    signal = t64(np.random.default_rng(2).normal(size=(2, 3, 20)))
    positions = t64(np.random.default_rng(3).uniform(0, 1, size=(2, 7)))
    out = resample(signal, positions)
    assert out.shape == (2, 3, 7)
    for channel in range(3):
        np.testing.assert_array_equal(out[:, channel].numpy(), resample(signal[:, channel], positions).numpy())


def test_gradcheck_in_signal_and_positions():
    signal = t64(np.random.default_rng(4).normal(size=(2, 2, 12))).requires_grad_()
    positions = t64(np.random.default_rng(5).uniform(0.02, 0.98, size=(2, 6))).requires_grad_()
    assert torch.autograd.gradcheck(resample, (signal, positions), eps=1e-7, atol=1e-6, rtol=1e-5)
