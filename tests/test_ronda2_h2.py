"""Ronda 2 H2: TriangleWarp(gradient='autograd') must not evaluate closed-form regions on small-reach points."""
import torch

from diffwarp import TriangleWarp
from diffwarp.triangle import _pair


def test_h2_pair_small_reach_avoids_transcendentals_and_extra_regions():
    """When rho * t <= 0.5 for all points, _pair must only run the Taylor series (no exp/cos/sin/expm1)."""
    n = 1024
    m = torch.full((n,), 0.05, dtype=torch.float32, requires_grad=True)
    delta = torch.full((n,), 0.01, dtype=torch.float32, requires_grad=True)
    t = torch.full((n,), 0.2, dtype=torch.float32, requires_grad=True)

    called = []
    orig_exp, orig_expm1, orig_cos, orig_sin = torch.exp, torch.expm1, torch.cos, torch.sin
    try:
        torch.exp = lambda *a, **kw: (called.append("exp"), orig_exp(*a, **kw))[1]
        torch.expm1 = lambda *a, **kw: (called.append("expm1"), orig_expm1(*a, **kw))[1]
        torch.cos = lambda *a, **kw: (called.append("cos"), orig_cos(*a, **kw))[1]
        torch.sin = lambda *a, **kw: (called.append("sin"), orig_sin(*a, **kw))[1]
        ec, es, ic, is_ = _pair(m, delta, t, 0, 7)
        (ec + es + ic + is_).sum().backward()
    finally:
        torch.exp, torch.expm1, torch.cos, torch.sin = orig_exp, orig_expm1, orig_cos, orig_sin

    assert called == [], f"_pair needlessly called transcendentals on small-reach input: {called}"


def test_h2_strong_contraction_float32_accuracy_preserved():
    """Optimizing _pair for autograd speed must keep the float32 strong-contraction fix intact."""
    warp = TriangleWarp((2, 2))
    pts = warp.grid((16, 16), dtype=torch.float32)
    # 1) Strong random field at t=10 must stay completely finite (no 0*inf NaNs at corners!)
    torch.manual_seed(0)
    theta32 = (3.0 * torch.randn(1, warp.n_params, dtype=torch.float32)).requires_grad_(True)
    y32, ld32 = warp.forward_with_log_determinant(pts, theta32, t=10.0)
    assert torch.isfinite(y32).all() and torch.isfinite(ld32).all()

    # 2) Strong contracting sink at the centre (m * t = -20): float32 matches float64 to machine precision
    verts = warp.vertices(dtype=torch.float64)
    # Pull every vertex toward (0.5, 0.5) respecting zero normal velocity on boundary
    vel = -(verts - 0.5) * 2.0
    vel[(verts[:, 0] == 0) | (verts[:, 0] == 1), 0] = 0.0
    vel[(verts[:, 1] == 0) | (verts[:, 1] == 1), 1] = 0.0
    from diffwarp.triangle import triangle_flow
    y_f32, ld_f32 = triangle_flow(pts[None], vel[None].float(), (2, 2), t=10.0)
    y_f64, ld_f64 = triangle_flow(pts[None].double(), vel[None], (2, 2), t=10.0)
    assert float((y_f32.double() - y_f64).abs().max()) < 1e-5
    assert float((ld_f32.double() - ld_f64).abs().max()) < 5e-4
