"""End-to-end validation and benchmark suite for Tesla T4 (G3).

Runs all 7 steps in order, writing each step's output to its own file under `--out-dir`
(with the user's home directory stripped) and continuing even if an earlier step fails:

  1. Build log of every compiled module with warnings on (-Wall -Wextra):
     CPU without NEON (DIFFWARP_NO_NEON=1) and CUDA (skipped under --dry-run).
  2. Full test suite (including tests/test_fork_safety.py).
  3. benchmarks/fgcpab_protocol_nd.py cuda with FG-CPAB (2D & 3D, all 4 axes, incl. FG-CPAB fields).
  4. Axis 4 gradient accuracy for diffwarp and FG-CPAB (benchmarks/gradient_accuracy_nd.py).
  5. benchmarks/fgcpab_protocol.py cuda for 1D against FG-CPAB (and optional --main-repo).
  6. TriangleWarp(gradient='kernel') on CUDA vs CPU (timings + max abs diff; CPU vs autograd in --dry-run).
  7. Two-core measurement of H5 (1D CPAWarp sorted & unsorted at torch.set_num_threads(2)).

Usage:
    # Local non-CUDA verification (Mac / CPU):
    python benchmarks/t4_suite.py --dry-run

    # Full Tesla T4 run (see benchmarks/T4.md for exact Colab commands):
    python benchmarks/t4_suite.py --fgcpab ../third_party/FG-CPAB --out-dir benchmarks/results/t4_run
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import time

import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def strip_home(text: str) -> str:
    return text.replace(str(pathlib.Path.home()), "~")


def run_step(name: str, out_file: pathlib.Path, cmd: list[str], env: dict[str, str] | None = None, cwd: pathlib.Path = REPO_ROOT) -> int:
    print(f"\n=== [{name}] ===", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    elapsed = time.perf_counter() - t0
    body = strip_home(proc.stdout)
    header = f"# Step: {name}\n# Exit code: {proc.returncode}\n# Elapsed: {elapsed:.2f}s\n\n"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(header + body)
    tail = "\n".join(body.strip().splitlines()[-12:])
    print(tail, flush=True)
    print(f"--- [{name}] exit={proc.returncode} ({elapsed:.1f}s) -> {out_file.relative_to(REPO_ROOT) if out_file.is_relative_to(REPO_ROOT) else out_file} ---", flush=True)
    return proc.returncode


def step1_build_log(out_file: pathlib.Path, dry_run: bool, env: dict[str, str]) -> int:
    script = r"""
import os, pathlib, shutil, sys, tempfile
import torch
from torch.utils.cpp_extension import load

root = pathlib.Path(sys.argv[1])
dry_run = sys.argv[2] == "1"
kdir = root / "src" / "diffwarp" / "_kernels"

with tempfile.TemporaryDirectory() as td:
    # 1a. CPU builds with DIFFWARP_NO_NEON=1 and warnings enabled
    cpu_cflags = ["-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-DDIFFWARP_NO_NEON=1"]
    print("--- Building diffwarp_kernels (CPU, DIFFWARP_NO_NEON=1, -Wall -Wextra) ---", flush=True)
    load(
        name="t4check_core_cpu",
        sources=[str(kdir / "kernels.cpp"), str(kdir / "steps.cpp")],
        extra_include_paths=[str(kdir)],
        extra_cflags=cpu_cflags,
        build_directory=str(pathlib.Path(td) / "core_cpu"),
        verbose=True,
    )
    print("--- Building diffwarp_triangle_kernels (CPU, DIFFWARP_NO_NEON=1, -Wall -Wextra) ---", flush=True)
    load(
        name="t4check_tri_cpu",
        sources=[str(kdir / "triangle.cpp")],
        extra_include_paths=[str(kdir)],
        extra_cflags=cpu_cflags,
        build_directory=str(pathlib.Path(td) / "tri_cpu"),
        verbose=True,
    )
    if not dry_run and torch.cuda.is_available():
        cuda_cflags = ["-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-DDIFFWARP_WITH_CUDA"]
        nvcc_flags = ["-O3", "--use_fast_math=false", "-DDIFFWARP_WITH_CUDA"]
        print("--- Building diffwarp_kernels (CUDA) ---", flush=True)
        load(
            name="t4check_core_cuda",
            sources=[str(kdir / "kernels.cpp"), str(kdir / "steps.cpp"), str(kdir / "kernels.cu"), str(kdir / "steps.cu")],
            extra_include_paths=[str(kdir)],
            extra_cflags=cuda_cflags,
            extra_cuda_cflags=nvcc_flags,
            build_directory=str(pathlib.Path(td) / "core_cuda"),
            verbose=True,
        )
        print("--- Building diffwarp_triangle_kernels (CUDA) ---", flush=True)
        load(
            name="t4check_tri_cuda",
            sources=[str(kdir / "triangle.cpp"), str(kdir / "triangle.cu")],
            extra_include_paths=[str(kdir)],
            extra_cflags=cuda_cflags,
            extra_cuda_cflags=nvcc_flags,
            build_directory=str(pathlib.Path(td) / "tri_cuda"),
            verbose=True,
        )
    else:
        print("--- CUDA build skipped (dry-run or no CUDA device) ---", flush=True)
print("BUILD_LOG_OK", flush=True)
"""
    return run_step("01_build_log", out_file, [sys.executable, "-c", script, str(REPO_ROOT), "1" if dry_run else "0"], env=env)


def step2_pytest(out_file: pathlib.Path, dry_run: bool, env: dict[str, str]) -> int:
    if dry_run:
        # Execute representative fast tests including fork safety, G4 kernel log-det, G5 triangle pair, and G1 simplex
        targets = [
            "tests/test_fork_safety.py",
            "tests/test_simplex_kernel_log_det.py",
            "tests/test_triangle_pair.py",
            "tests/test_readme.py",
        ]
        return run_step("02_pytest_dry_run", out_file, [sys.executable, "-m", "pytest", *targets, "-q", "-p", "no:cacheprovider"], env=env)
    return run_step("02_pytest_full", out_file, [sys.executable, "-m", "pytest", "tests/", "-q", "-p", "no:cacheprovider"], env=env)


def step3_protocol_nd(out_file: pathlib.Path, dry_run: bool, fgcpab: str | None, env: dict[str, str]) -> int:
    script = REPO_ROOT / "benchmarks" / "fgcpab_protocol_nd.py"
    if dry_run:
        cmd = [
            sys.executable, str(script), "cpu",
            "--dims", "2,3", "--cells2", "2,10", "--cells3", "2",
            "--points", "4000", "--batch", "4", "--budget", "2.0",
            "--only", "diffwarp, compiled kernel;diffwarp, compiled kernel, midpoint steps",
            "--tag", "_dryrun",
        ]
    else:
        cmd = [sys.executable, str(script), "cuda", "--tag", "_t4"]
        if fgcpab:
            cmd += ["--fgcpab", fgcpab]
    return run_step("03_fgcpab_protocol_nd", out_file, cmd, env=env)


def step4_grad_accuracy(out_file: pathlib.Path, dry_run: bool, fgcpab: str | None, env: dict[str, str]) -> int:
    script = REPO_ROOT / "benchmarks" / "gradient_accuracy_nd.py"
    if dry_run:
        cmd = [
            sys.executable, str(script), "cpu",
            "--dims", "2,3", "--cells2", "2,10", "--cells3", "2",
            "--points", "512", "--batch", "2", "--dirs", "4",
            "--out", str(out_file),
        ]
    else:
        cmd = [
            sys.executable, str(script), "cuda",
            "--dims", "2,3", "--cells2", "2,10,30", "--cells3", "2,10,20",
            "--points", "4096", "--batch", "4", "--dirs", "8",
            "--out", str(out_file),
        ]
        if fgcpab:
            cmd += ["--fgcpab", fgcpab]
    return run_step("04_gradient_accuracy_nd", out_file, cmd, env=env)


def step5_protocol_1d(out_file: pathlib.Path, dry_run: bool, fgcpab: str | None, env: dict[str, str]) -> int:
    script = REPO_ROOT / "benchmarks" / "fgcpab_protocol.py"
    if dry_run:
        cmd = [
            sys.executable, str(script), "cpu",
            "--cells", "2,10", "--points", "4000", "--batch", "4", "--budget", "2.0",
            "--only", "diffwarp, compiled kernel",
            "--tag", "_dryrun",
        ]
    else:
        cmd = [sys.executable, str(script), "cuda", "--tag", "_t4"]
        if fgcpab:
            cmd += ["--fgcpab", fgcpab]
    return run_step("05_fgcpab_protocol_1d", out_file, cmd, env=env)


def step6_triangle_kernel(out_file: pathlib.Path, dry_run: bool, env: dict[str, str]) -> int:
    script = r"""
import sys, time, torch, numpy as np
sys.path.insert(0, sys.argv[1])
dry_run = sys.argv[2] == "1"
from diffwarp import TriangleWarp

def time_call(fn, sync, reps=10):
    fn()
    sync()
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync(); ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts))

torch.manual_seed(0)
n_cells = (8, 8)
w_k = TriangleWarp(n_cells, gradient="kernel")
w_a = TriangleWarp(n_cells, gradient="autograd")
pts = torch.rand(4, 5000, 2, dtype=torch.float32)
th = 0.25 * torch.randn(4, w_k.n_params, dtype=torch.float32)

# CPU parity + timing
yk_cpu, ldk_cpu = w_k.forward_with_log_determinant(pts, th)
ya_cpu, lda_cpu = w_a.forward_with_log_determinant(pts, th)
print(f"CPU kernel vs autograd (f32, 4x5000, 8x8): max|y|={float((yk_cpu-ya_cpu).abs().max()):.3e} max|ld|={float((ldk_cpu-lda_cpu).abs().max()):.3e}")

p_c = pts.clone().requires_grad_(True); th_c = th.clone().requires_grad_(True)
t_k_fwd = time_call(lambda: w_k.forward_with_log_determinant(pts, th), lambda: None, reps=6)
def bwd_cpu():
    th_c.grad = None; p_c.grad = None
    y, ld = w_k.forward_with_log_determinant(p_c, th_c); (y.sum() + ld.sum()).backward()
t_k_tot = time_call(bwd_cpu, lambda: None, reps=6)
t_a_fwd = time_call(lambda: w_a.forward_with_log_determinant(pts, th), lambda: None, reps=4)
print(f"CPU TriangleWarp(kernel): fwd={t_k_fwd:.2f} ms, fwd+bwd={t_k_tot:.2f} ms | autograd fwd={t_a_fwd:.2f} ms")

if not dry_run and torch.cuda.is_available():
    sync = torch.cuda.synchronize
    pts_g, th_g = pts.cuda(), th.cuda()
    yk_g, ldk_g = w_k.forward_with_log_determinant(pts_g, th_g)
    sync()
    dy = float((yk_g.cpu() - yk_cpu).abs().max())
    dld = float((ldk_g.cpu() - ldk_cpu).abs().max())
    t_g_fwd = time_call(lambda: w_k.forward_with_log_determinant(pts_g, th_g), sync, reps=20)
    pg = pts_g.clone().requires_grad_(True); thg = th_g.clone().requires_grad_(True)
    def bwd_gpu():
        thg.grad = None; pg.grad = None
        y, ld = w_k.forward_with_log_determinant(pg, thg); (y.sum() + ld.sum()).backward()
    t_g_tot = time_call(bwd_gpu, sync, reps=20)
    print(f"CUDA TriangleWarp(kernel) f32: fwd={t_g_fwd:.2f} ms, fwd+bwd={t_g_tot:.2f} ms | max|y_cuda-y_cpu|={dy:.3e}, max|ld_cuda-ld_cpu|={dld:.3e}")
    # Also float64 parity on CUDA
    yk64_c, ldk64_c = w_k.forward_with_log_determinant(pts.double(), th.double())
    yk64_g, ldk64_g = w_k.forward_with_log_determinant(pts.double().cuda(), th.double().cuda())
    sync()
    print(f"CUDA TriangleWarp(kernel) f64: max|y_cuda-y_cpu|={float((yk64_g.cpu()-yk64_c).abs().max()):.3e}, max|ld_cuda-ld_cpu|={float((ldk64_g.cpu()-ldk64_c).abs().max()):.3e}")
else:
    print("CUDA TriangleWarp check skipped (dry-run or no CUDA device)")
"""
    return run_step("06_triangle_kernel_cuda", out_file, [sys.executable, "-c", script, str(REPO_ROOT / "src"), "1" if dry_run else "0"], env=env)


def step7_h5_two_core(out_file: pathlib.Path, dry_run: bool, env: dict[str, str]) -> int:
    script = r"""
import sys, time, torch, numpy as np
sys.path.insert(0, sys.argv[1])
dry_run = sys.argv[2] == "1"
from diffwarp import CPAWarp

torch.set_num_threads(2)
print(f"H5 two-core measurement | threads={torch.get_num_threads()}, torch={torch.__version__}")
n_points = 32000 if dry_run else 125000
batch = 8 if dry_run else 16
reps = 5 if dry_run else 15

for nc in (10, 50):
    w = CPAWarp(nc, gradient="kernel")
    torch.manual_seed(0)
    th = torch.randn(batch, w.n_params, dtype=torch.float32).requires_grad_(True)
    x_sorted = w.grid(n_points, dtype=torch.float32)
    x_unsorted = torch.rand(batch, n_points, dtype=torch.float32)
    for label, x in (("sorted_shared", x_sorted), ("unsorted_batch", x_unsorted)):
        y = w(x, th); th.grad = None; y.sum().backward()
        fwds, bwds = [], []
        for _ in range(reps):
            t0 = time.perf_counter(); y = w(x, th); t1 = time.perf_counter()
            th.grad = None
            t2 = time.perf_counter(); y.sum().backward(); t3 = time.perf_counter()
            fwds.append((t1 - t0) * 1e3); bwds.append((t3 - t2) * 1e3)
        print(f"  nc={nc:2d} {label:15s} ({batch}x{n_points}, 2 threads): fwd={np.median(fwds):6.2f} ms  bwd={np.median(bwds):6.2f} ms")
"""
    return run_step("07_h5_two_core", out_file, [sys.executable, "-c", script, str(REPO_ROOT / "src"), "1" if dry_run else "0"], env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="Run all non-CUDA steps locally to validate the suite")
    parser.add_argument("--fgcpab", default=None, help="Path to FG-CPAB checkout (pinned at commit 542b20c)")
    parser.add_argument("--out-dir", default="benchmarks/results/t4_suite", help="Output directory relative to repo root")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    venv_bin = str(pathlib.Path(sys.executable).parent)
    env["PATH"] = venv_bin + os.pathsep + env.get("PATH", "")
    env["PYTHONPATH"] = str(REPO_ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    codes = {}
    codes["01_build_log"] = step1_build_log(out_dir / "01_build_log.txt", args.dry_run, env)
    codes["02_pytest"] = step2_pytest(out_dir / "02_pytest.txt", args.dry_run, env)
    codes["03_fgcpab_protocol_nd"] = step3_protocol_nd(out_dir / "03_fgcpab_protocol_nd.txt", args.dry_run, args.fgcpab, env)
    codes["04_gradient_accuracy_nd"] = step4_grad_accuracy(out_dir / "04_gradient_accuracy_nd.txt", args.dry_run, args.fgcpab, env)
    codes["05_fgcpab_protocol_1d"] = step5_protocol_1d(out_dir / "05_fgcpab_protocol_1d.txt", args.dry_run, args.fgcpab, env)
    codes["06_triangle_kernel_cuda"] = step6_triangle_kernel(out_dir / "06_triangle_kernel_cuda.txt", args.dry_run, env)
    codes["07_h5_two_core"] = step7_h5_two_core(out_dir / "07_h5_two_core.txt", args.dry_run, env)

    summary_lines = ["=== T4 Suite Summary ==="]
    for k, v in codes.items():
        summary_lines.append(f"  {k:28s}: {'PASS' if v == 0 else f'FAIL (exit {v})'}")
    summary = "\n".join(summary_lines) + "\n"
    (out_dir / "00_summary.txt").write_text(summary)
    print("\n" + summary, flush=True)
    sys.exit(0 if all(v == 0 for v in codes.values()) else 1)


if __name__ == "__main__":
    main()
