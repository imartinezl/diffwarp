"""A NaN in a row of points must not make the kernel treat the row as sorted: the float32 NEON
check once did, and then the finite points of that row came out wrong. The finite points must
match the same points without the NaN, and the NaN must stay NaN."""
import pytest
import torch

import diffwarp.functional as F
from families import kernel_missing


@pytest.mark.skipif(kernel_missing(), reason="compiled kernel not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("n_points", [10, 40])  # below and above the 16-wide vector loop
@pytest.mark.parametrize("where", [1, 0, -1])
def test_nan_in_a_row_of_points(dtype, n_points, where):
    g = torch.Generator().manual_seed(n_points)
    x = torch.sort(torch.rand(n_points, generator=g, dtype=torch.float64))[0].to(dtype)
    x[0] = 0.9  # the review's case: a first point out of order
    x[where] = float("nan")
    theta = torch.randn(1, 9, generator=g, dtype=torch.float64).to(dtype)
    finite = ~torch.isnan(x)
    y = F.cpa_flow(x, theta, 1.0, gradient="kernel")
    alone = F.cpa_flow(x[finite], theta, 1.0, gradient="kernel")
    assert torch.isnan(y[..., ~finite]).all()
    torch.testing.assert_close(y[..., finite], alone, rtol=0, atol=1e-6 if dtype == torch.float32 else 1e-12)
