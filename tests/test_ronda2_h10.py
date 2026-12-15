"""Ronda 2 H10: Grazing crossing (zero normal velocity, positive normal curvature, different divergence across edge).

Mathematical decision (documented in codigo/enjambre/ronda2.md):
At a tangential/grazing crossing where slope = dg/dt <= eps, the implicit-function-theorem
derivative d(tau)/d(theta) = -dg/dtheta / (dg/dt) does not exist. Replacing slope by 1.0
(as triangle.py previously did) fabricates an arbitrary, dimensionally inconsistent term
whose value depends on the units of time. Setting moment = 0 when slope <= eps (matching
triangle.h:773) avoids this artifact and makes autograd and kernel agree to machine precision.
"""
import pytest
import torch

from diffwarp import TriangleWarp


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-11), (torch.float32, 1e-5)])
def test_h10_grazing_crossing_autograd_and_kernel_agree(dtype, atol):
    """Point (0.5, 0.75) on interior edge x0 = 0.5 (owned by rectangle (1,1), triangle 3):
    v0(0.5, 0.5) = +0.5, v0(0.5, 1.0) = -0.5 => v0(0.5, 0.75) = 0 (exact zero normal velocity, alpha = 0).
    v1(0.5, 0.5) = +0.5, v1(0.5, 1.0) =  0.0 => v1(0.5, 0.75) = +0.25, dv0/dx1 = -2 => a01*v1 = -0.5 < 0,
    so the trajectory curves strictly left across x0 = 0.5 at tau = 0 with slope = 0 (grazing crossing),
    entering a triangle with different divergence. Both autograd and kernel must agree on d(log_det)."""
    w_a = TriangleWarp((2, 2), gradient="autograd")
    w_k = TriangleWarp((2, 2), gradient="kernel")

    verts = w_a.vertices(dtype=dtype)
    vel = torch.zeros_like(verts)
    for idx, (vx, vy) in enumerate(verts.tolist()):
        if abs(vx - 0.5) < 1e-9 and abs(vy - 0.5) < 1e-9:
            vel[idx, 0], vel[idx, 1] = 0.5, 0.5
        elif abs(vx - 0.5) < 1e-9 and abs(vy - 1.0) < 1e-9:
            vel[idx, 0], vel[idx, 1] = -0.5, 0.0
        elif abs(vx - 0.25) < 1e-9 and abs(vy - 0.75) < 1e-9:
            vel[idx, 0], vel[idx, 1] = -0.8, 0.2   # left triangle divergence != right triangle divergence
        elif abs(vx - 0.75) < 1e-9 and abs(vy - 0.75) < 1e-9:
            vel[idx, 0], vel[idx, 1] = 0.7, -0.3

    n0, n1 = 2, 2
    corners = vel[: (n0 + 1) * (n1 + 1)].reshape(n0 + 1, n1 + 1, 2)
    centres = vel[(n0 + 1) * (n1 + 1) :].reshape(-1)
    theta0 = torch.cat([corners[1:-1, :, 0].reshape(-1), corners[:, 1:-1, 1].reshape(-1), centres])[None]

    pts0 = torch.tensor([[[0.5, 0.75]]], dtype=dtype)

    pa = pts0.clone().requires_grad_(True)
    tha = theta0.clone().requires_grad_(True)
    pk = pts0.clone().requires_grad_(True)
    thk = theta0.clone().requires_grad_(True)

    ya, lda = w_a.forward_with_log_determinant(pa, tha, t=0.3)
    yk, ldk = w_k.forward_with_log_determinant(pk, thk, t=0.3)

    torch.testing.assert_close(yk, ya, atol=atol, rtol=atol)
    torch.testing.assert_close(ldk, lda, atol=atol, rtol=atol)

    gpa, gtha = torch.autograd.grad(lda.sum(), (pa, tha))
    gpk, gthk = torch.autograd.grad(ldk.sum(), (pk, thk))

    torch.testing.assert_close(gpk, gpa, atol=atol, rtol=atol)
    torch.testing.assert_close(gthk, gtha, atol=atol, rtol=atol)
