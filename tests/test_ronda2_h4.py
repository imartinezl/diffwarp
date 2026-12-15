"""Ronda 2 H4: Undefined-Behavior Sanitizer (UBSan) tests for validate=False with NaN/Inf inputs."""
import os
import pathlib
import subprocess
import sys

import pytest
import torch

_SRC_DIR = str(pathlib.Path(__file__).resolve().parent.parent / "src")
_KERNELS_DIR = pathlib.Path(_SRC_DIR) / "diffwarp" / "_kernels"


def _run_ubsan_snippet(code: str, extra_env=None, timeout: int = 180):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=timeout)


def _ubsan_loader_prefix(ext_name: str, sources_list: list[str], extra_cflags: list[str]) -> str:
    src_paths = [str(_KERNELS_DIR / s) for s in sources_list]
    cflags = ["-O1", "-g", "-ffp-contract=off", "-fsanitize=undefined", "-fno-sanitize-recover=all"] + extra_cflags
    ldflags = ["-fsanitize=undefined"]
    return f"""
import sys, torch
sys.path.insert(0, {_SRC_DIR!r})
from torch.utils.cpp_extension import load
from diffwarp import _kernels
_kernels._find_ninja()
mod = load(
    name={ext_name!r},
    sources={src_paths!r},
    extra_cflags={cflags!r},
    extra_ldflags={ldflags!r},
    with_cuda=False,
)
"""


@pytest.mark.parametrize("no_neon", [False, True], ids=["neon", "scalar"])
def test_h4_ubsan_cpa_nan_inf_validate_false(no_neon):
    """Under UBSan (-fsanitize=undefined -fno-sanitize-recover=all), NaN/Inf with validate=False must not trigger UB."""
    suffix = "scalar" if no_neon else "neon"
    extra = ["-DDIFFWARP_NO_NEON"] if no_neon else []
    code = _ubsan_loader_prefix(f"diffwarp_ubsan_1d_{suffix}", ["kernels.cpp", "steps.cpp"], extra) + """
from diffwarp import CPAWarp, _kernels
_kernels._modules[(False, """ + repr(no_neon) + """)] = mod
for dt in (torch.float32, torch.float64):
    for nc in (4, 16):
        w = CPAWarp(nc, gradient="kernel", validate=False)
        # Non-monotone (unsorted) and monotone inputs containing NaN, +inf, -inf
        x_bad = torch.tensor([[0.2, float("nan"), float("inf"), float("-inf"), 0.5, 0.9, float("nan"), 0.1]], dtype=dt)
        th = torch.randn(2, w.n_params, dtype=dt, requires_grad=True)
        y, ld = w.forward_with_log_derivative(x_bad, th)
        assert torch.isnan(y[:, 1]).all() and torch.isnan(y[:, 6]).all()
        assert torch.isfinite(y[:, 0]).all() and torch.isfinite(y[:, 4]).all()
        (y.sum() + ld.sum()).backward()
        # Also uniform sorted grid with NaN at start/end
        x_mono = w.grid(32, dtype=dt).clone()
        x_mono[0] = float("nan")
        x_mono[-1] = float("inf")
        y2 = w(x_mono, th.detach())
        assert torch.isnan(y2[:, 0]).all()
print("UBSAN_1D_OK")
"""
    env = {"DIFFWARP_NO_NEON": "1"} if no_neon else {"DIFFWARP_NO_NEON": "0"}
    res = _run_ubsan_snippet(code, extra_env=env)
    assert res.returncode == 0, f"UBSan 1D ({suffix}) failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "UBSAN_1D_OK" in res.stdout


def test_h4_ubsan_triangle_and_simplex_nan_inf_validate_false():
    """Under UBSan, SimplexWarp and TriangleWarp compiled kernels with validate=False and NaN/Inf must not trigger UB."""
    code = _ubsan_loader_prefix("diffwarp_ubsan_tri", ["triangle.cpp"], []) + """
from diffwarp import TriangleWarp, _kernels
_kernels._triangle_modules[False] = mod
for dt in (torch.float32, torch.float64):
    w = TriangleWarp((4, 4), gradient="kernel", validate=False)
    pts = torch.tensor([[[0.3, 0.4], [float("nan"), 0.5], [0.5, float("nan")], [float("inf"), float("-inf")]]], dtype=dt)
    th = (0.05 * torch.randn(1, w.n_params, dtype=dt)).requires_grad_(True)
    y, ld = w.forward_with_log_determinant(pts, th)
    assert torch.isfinite(y[0, 0]).all()
    assert torch.isnan(y[0, 1]).any()
print("UBSAN_TRI_OK")
"""
    res = _run_ubsan_snippet(code)
    assert res.returncode == 0, f"UBSan Triangle failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "UBSAN_TRI_OK" in res.stdout
