"""Ronda 2 H7: SimplexWarp(gradient='kernel') must raise clearly on log_determinant instead of silently falling back to autograd."""
import pytest
import torch

from diffwarp import SimplexWarp
from diffwarp.simplex import simplex_flow


def test_h7_simplex_kernel_refuses_log_determinant_loudly():
    w = SimplexWarp((2, 2), n_steps=4, gradient="kernel")
    pts = w.grid((4, 4), dtype=torch.float32)
    theta = torch.zeros(1, w.n_params, dtype=torch.float32, requires_grad=True)

    with pytest.raises(ValueError, match="autograd"):
        w.forward_with_log_determinant(pts, theta)

    with pytest.raises(ValueError, match="autograd"):
        w.inverse_with_log_determinant(pts, theta)

    vel = w.velocities(theta)
    with pytest.raises(ValueError, match="autograd"):
        simplex_flow(pts[None], vel, (2, 2), n_steps=4, gradient="kernel", log_determinant=True)
