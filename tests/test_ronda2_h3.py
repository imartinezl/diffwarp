"""Ronda 2 H3: separate triangle compiled extension, DIFFWARP_NO_NEON portable path, and failure isolation."""
import inspect
import os
import subprocess
import sys

import pytest
import torch

from diffwarp import CPAWarp, TriangleWarp, _kernels


def test_h3_triangle_is_separate_extension_module():
    """triangle.cpp / triangle.cu must live in a dedicated module so any CUDA failure cannot break CPAWarp/SimplexWarp."""
    assert hasattr(_kernels, "triangle_module"), "_kernels.triangle_module missing (triangle is still bundled in main module)"
    build_src = inspect.getsource(_kernels._build)
    assert "triangle.cu" not in build_src and "triangle.cpp" not in build_src, (
        "triangle sources must not be compiled inside the main 1D/Simplex extension"
    )
    m_main = _kernels.module(torch.device("cpu"))
    m_tri = _kernels.triangle_module(torch.device("cpu"))
    assert m_main is not m_tri
    assert not hasattr(m_main, "triangle_flow"), "main extension must not export triangle_flow"
    assert hasattr(m_tri, "triangle_flow") and hasattr(m_tri, "triangle_back")


def test_h3_triangle_build_failure_does_not_affect_cpa_kernel(monkeypatch):
    """If the triangle module fails to compile, CPAWarp(gradient='kernel') must still work cleanly."""
    # Warm up main module
    w1 = CPAWarp(16, gradient="kernel")
    x = w1.grid(256, dtype=torch.float32)
    th = torch.randn(2, w1.n_params, dtype=torch.float32)
    y_before = w1(x, th)

    # Simulate triangle build failure
    monkeypatch.setitem(_kernels._triangle_modules, False, RuntimeError("simulated nvcc failure in triangle.cu"))
    with pytest.raises(RuntimeError, match="triangle"):
        _kernels.triangle_module(torch.device("cpu"))

    # CPAWarp kernel remains completely unaffected
    y_after = w1(x, th)
    torch.testing.assert_close(y_after, y_before)


def test_h3_diffwarp_no_neon_forces_portable_scalar_path():
    """Setting DIFFWARP_NO_NEON=1 compiles and runs the portable non-NEON CPU path matching autograd."""
    src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/src"
    env = os.environ.copy()
    env["DIFFWARP_NO_NEON"] = "1"
    snippet = f"""
import sys, torch
sys.path.insert(0, {src_dir!r})
from diffwarp import CPAWarp, _kernels
mod = _kernels.module(torch.device("cpu"))
assert hasattr(mod, "use_neon"), "extension must expose use_neon flag"
assert mod.use_neon is False, f"expected portable non-NEON path, got use_neon={{mod.use_neon}}"
for dt, scale, atol_g, rtol_g in [(torch.float64, 0.8, 1e-10, 1e-10), (torch.float32, 0.3, 5e-3, 5e-3)]:
    torch.manual_seed(7)
    w_k = CPAWarp(16, gradient="kernel")
    w_a = CPAWarp(16, gradient="autograd")
    x = w_k.grid(4096, dtype=dt)
    th_k = (scale * torch.randn(4, w_k.n_params, dtype=dt)).requires_grad_(True)
    th_a = th_k.detach().clone().requires_grad_(True)
    yk, lk = w_k.forward_with_log_derivative(x, th_k)
    ya, la = w_a.forward_with_log_derivative(x, th_a)
    (yk.sum() + lk.sum()).backward()
    (ya.sum() + la.sum()).backward()
    tol_y = 1e-12 if dt == torch.float64 else 1e-5
    torch.testing.assert_close(yk, ya, atol=tol_y, rtol=tol_y)
    torch.testing.assert_close(lk, la, atol=tol_y, rtol=tol_y)
    torch.testing.assert_close(th_k.grad, th_a.grad, atol=atol_g, rtol=rtol_g)
print("PORTABLE_SCALAR_OK")
"""
    res = subprocess.run([sys.executable, "-c", snippet], env=env, capture_output=True, text=True, timeout=180)
    assert res.returncode == 0, f"DIFFWARP_NO_NEON=1 failed:\n{res.stdout}\n{res.stderr}"
    assert "PORTABLE_SCALAR_OK" in res.stdout
