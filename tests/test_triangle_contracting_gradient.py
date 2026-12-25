"""TriangleWarp(gradient="autograd") in strongly contracting fields (m * t <= -14 in float64),
where a step goes through the fixed-point branch of `_pair` that divides by det(A). That
determinant must carry the gradient; a detached one dropped terms (directional derivative
-0.629 against -0.694 by finite differences on one such case)."""
import pytest
import torch

from diffwarp import TriangleWarp


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_gradient_in_a_strongly_contracting_field(seed):
    g = torch.Generator().manual_seed(seed)
    warp = TriangleWarp((4, 4))
    points = 0.05 + 0.9 * torch.rand(1, 8, 2, generator=g, dtype=torch.float64)
    theta = (3.0 * torch.randn(1, warp.n_params, generator=g, dtype=torch.float64)).requires_grad_(True)

    def f(th):
        y, log_det = warp.forward_with_log_determinant(points, th, 2.0)
        return y, log_det

    torch.autograd.gradcheck(f, (theta,), eps=1e-6, atol=1e-5, rtol=1e-4)
