"""Reproduce and diagnose the T4 failure of branch swarm/f1-gpu (commit 5ce45f3) on CPU.

Failing T4 test:
  tests/test_kernel.py::test_cuda_fused_and_fallback_boundaries[float32-nc50]
  seed 63, 4 x 2,051 points, nc=50, float32, index (1, 1136)
  T4 reported: abs diff 0.00039958953857421875, rel diff 3.908863e-05 (limit 2e-5).

This script compiles point.h from commit 5ce45f3 on CPU with m_fma unfused (CPU path)
vs fused via ::fmaf (the __CUDA_ARCH__ path), reproduces the exact 0.00039958953857421875
mismatch bit-for-bit on log_derivative, compares both against float64, and verifies that
removing m_fma from velocity evaluation at point.h:327 reduces the mismatch to 0.0.
"""
import pathlib
import struct
import subprocess
import sys
import tempfile

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from diffwarp import functional as F  # noqa: E402

DRIVER_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include "point.h"

int main() {
    int n_batch, nc, n_points;
    if (std::fread(&n_batch, sizeof(int), 1, stdin) != 1) return 1;
    if (std::fread(&nc, sizeof(int), 1, stdin) != 1) return 1;
    if (std::fread(&n_points, sizeof(int), 1, stdin) != 1) return 1;
    std::vector<float> V(n_batch * (nc + 1)), x(n_points);
    if (std::fread(V.data(), sizeof(float), V.size(), stdin) != V.size()) return 1;
    if (std::fread(x.data(), sizeof(float), x.size(), stdin) != x.size()) return 1;
    std::vector<float> slope(nc), Q(nc + 1), W(nc + 1);
    std::vector<int32_t> sl(nc + 1), sr(nc + 1);
    const float width = 1.0f / static_cast<float>(nc);
    std::vector<float> out_y(n_batch * n_points), out_ld(n_batch * n_points);
    for (int b = 0; b < n_batch; ++b) {
        const float* Vb = V.data() + b * (nc + 1);
        diffwarp::fill_tables<float>(Vb, nullptr, true, width, 1.0f, nc, slope.data(), Q.data(), W.data(), sl.data(), sr.data());
        diffwarp::Field<float> f{
            Vb, slope.data(), Q.data(), W.data(), sl.data(), sr.data(), nullptr,
            nc, true, 0.0f, 1.0f, width, static_cast<float>(nc), 1.0f, false};
        for (int i = 0; i < n_points; ++i) {
            float ld = 0.0f;
            out_y[b * n_points + i] = diffwarp::flow_t<float, true, true, false>(x[i], f, &ld);
            out_ld[b * n_points + i] = ld;
        }
    }
    std::fwrite(out_y.data(), sizeof(float), out_y.size(), stdout);
    std::fwrite(out_ld.data(), sizeof(float), out_ld.size(), stdout);
    return 0;
}
"""


def run_variant(point_h: str, cuda_fma: bool, payload: bytes, n_batch: int, n_points: int):
    hdr = point_h.replace("#ifdef __CUDA_ARCH__", "#if 1") if cuda_fma else point_h
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td)
        (p / "point.h").write_text(hdr)
        (p / "driver.cpp").write_text(DRIVER_CPP)
        subprocess.check_call(
            ["c++", "-std=c++17", "-O2", "-ffp-contract=off", f"-I{td}", str(p / "driver.cpp"), "-o", str(p / "run")]
        )
        out = subprocess.check_output([str(p / "run")], input=payload)
    n = n_batch * n_points
    y = torch.frombuffer(bytearray(out[: 4 * n]), dtype=torch.float32).reshape(n_batch, n_points)
    ld = torch.frombuffer(bytearray(out[4 * n :]), dtype=torch.float32).reshape(n_batch, n_points)
    return y, ld


def main():
    point_h = subprocess.check_output(["git", "-C", str(REPO_ROOT), "show", "5ce45f3:src/diffwarp/_kernels/point.h"], text=True)
    old_line = "const T v = from_left <= -from_right ? m_fma(a, from_left, f.V[c]) : m_fma(a, from_right, f.V[c + 1]);"
    new_line = "const T v = from_left <= -from_right ? f.V[c] + a * from_left : f.V[c + 1] + a * from_right;"
    assert old_line in point_h
    point_h_fixed = point_h.replace(old_line, new_line, 1)

    torch.manual_seed(63)
    n_batch, nc, n_points = 4, 50, 2051
    V = 0.25 * torch.randn(n_batch, nc + 1, dtype=torch.float32)
    x = torch.linspace(0.0, 1.0, n_points, dtype=torch.float32)
    payload = struct.pack("iii", n_batch, nc, n_points) + V.numpy().tobytes() + x.numpy().tobytes()

    y64, ld64 = F.cpa_flow(x.double(), V.double(), 1.0, log_derivative=True, gradient="autograd")
    y_cpu, ld_cpu = run_variant(point_h, False, payload, n_batch, n_points)
    y_gpu, ld_gpu = run_variant(point_h, True, payload, n_batch, n_points)
    y_fc, ld_fc = run_variant(point_h_fixed, False, payload, n_batch, n_points)
    y_fg, ld_fg = run_variant(point_h_fixed, True, payload, n_batch, n_points)

    b, i = 1, 1136
    diff_ld = abs(float(ld_cpu[b, i]) - float(ld_gpu[b, i]))
    rel_ld = diff_ld / abs(float(ld_cpu[b, i]))
    n_fail_orig = int(((ld_cpu - ld_gpu).abs() > 2e-5 + 2e-5 * ld_cpu.abs()).sum())
    n_fail_fix = int(((ld_fc - ld_fg).abs() > 2e-5 + 2e-5 * ld_fc.abs()).sum())

    print("=== G2 Diagnosis: swarm/f1-gpu (5ce45f3) T4 failure ===")
    print(f"Failing element: index=({b}, {i}), x={float(x[i]):.10f}, cell=27, V[1,27]={float(V[1,27]):.10f}, V[1,28]={float(V[1,28]):.10f}")
    print(f"Map y:     CPU={float(y_cpu[b,i]):.10f}, CUDA-sim={float(y_gpu[b,i]):.10f}, |diff|={abs(float(y_cpu[b,i]-y_gpu[b,i])):.3e}")
    print(f"Log-deriv: CPU={float(ld_cpu[b,i]):.10f}, CUDA-sim={float(ld_gpu[b,i]):.10f}, float64={float(ld64[b,i]):.10f}")
    print(f"  |CPU - CUDA-sim| = {diff_ld:.20f} (rel={rel_ld:.6e})")
    print(f"  |CPU - float64|  = {abs(float(ld_cpu[b,i]) - float(ld64[b,i])):.6e}")
    print(f"  |CUDA - float64| = {abs(float(ld_gpu[b,i]) - float(ld64[b,i])):.6e}")
    print(f"Mismatches (>2e-5) before fix: {n_fail_orig} / {n_batch * n_points}")
    print(f"After unfused v fix (point.h:327): |CPU - CUDA-sim| ld at ({b},{i}) = {abs(float(ld_fc[b,i]-ld_fg[b,i])):.3e}, max ld = {float((ld_fc-ld_fg).abs().max()):.3e}, mismatches = {n_fail_fix} / {n_batch * n_points}")
    assert abs(diff_ld - 0.00039958953857421875) == 0.0
    assert n_fail_orig == 1 and n_fail_fix == 0


if __name__ == "__main__":
    main()
