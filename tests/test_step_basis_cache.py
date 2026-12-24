"""The cached step basis must not be an inference tensor: a basis first built under
torch.inference_mode() was cached and later broke training ("Inference tensors cannot be
saved for backward")."""
import torch

from diffwarp import CPAWarp
from diffwarp import warps


def test_basis_cached_under_inference_mode_still_trains():
    warps._STEP_BASIS_CACHE.clear()
    warp = CPAWarp(7)
    x = torch.linspace(0, 1, 11)
    with torch.inference_mode():
        warp(x, warp.identity_params(2))
    theta = (0.3 * torch.randn(2, warp.n_params)).requires_grad_(True)
    warp(x, theta).sum().backward()
    assert theta.grad is not None and torch.isfinite(theta.grad).all()
