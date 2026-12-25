#!/usr/bin/env python3
"""F2-Verify mutation testing harness for `diffwarp` (`functional.py` and `_kernels/point.h`).

Applies >= 25 targeted high-value mutations on isolated temporary copies of `src/diffwarp`
(the worktree files are NEVER modified), runs a fast verification test subset against each
mutant, and writes a detailed report to `measurements/f2_mutation.txt`.

Usage:
    python benchmarks/mutate_verification.py
"""
from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass

WORKTREE = pathlib.Path(__file__).resolve().parents[1]
PYTHON = sys.executable
BASE_EXT_DIR = WORKTREE / ".cache" / "ext_mutation"
REPORT_PATH = WORKTREE / "benchmarks" / "results" / "verification_mutation.txt"


@dataclass(frozen=True)
class Mutant:
    mid: str
    relpath: str  # relative to src/diffwarp
    old: str
    new: str
    description: str
    tests: tuple[str, ...]
    needs_recompile: bool = False


PY_TESTS = (
    "tests/test_verification.py",
    "tests/test_closed_form_gradient.py",
)

KERNEL_TESTS = (
    "tests/test_verification.py",
    "tests/test_kernel.py",
)


MUTANTS: list[Mutant] = [
    # ---- functional.py (22 mutants) ----
    Mutant(
        "fn_01_guarded_threshold_flip",
        "functional.py",
        "    small = z.abs() < threshold",
        "    small = z.abs() > threshold",
        "Flip series branch guard (< to >) in _guarded",
        PY_TESTS,
    ),
    Mutant(
        "fn_02_phi1_sign_flip",
        "functional.py",
        "    return _guarded(z, lambda s: torch.expm1(s) / s, *_series(z.dtype, 0))",
        "    return _guarded(z, lambda s: -torch.expm1(s) / s, *_series(z.dtype, 0))",
        "Flip sign of closed-form branch in _phi1",
        PY_TESTS,
    ),
    Mutant(
        "fn_03_lam_series_sign_flip",
        "functional.py",
        "        (0.01, tuple((-1.0) ** n / (n + 1) for n in range(9))),",
        "        (0.01, tuple(1.0 / (n + 1) for n in range(9))),",
        "Drop alternating sign in float64 _lam Taylor series",
        PY_TESTS,
    ),
    Mutant(
        "fn_04_psi_sign_flip",
        "functional.py",
        "    return _guarded(z, lambda s: (s * torch.exp(s) - torch.expm1(s)) / (s * s), *_series(z.dtype, 2))",
        "    return _guarded(z, lambda s: (s * torch.exp(s) + torch.expm1(s)) / (s * s), *_series(z.dtype, 2))",
        "Flip subtraction to addition in _psi closed form",
        PY_TESTS,
    ),
    Mutant(
        "fn_05_alpha_sign_flip",
        "functional.py",
        "    return _guarded(u, lambda s: (s - torch.log1p(s)) / (s * s), *_series(u.dtype, 3))",
        "    return _guarded(u, lambda s: (s + torch.log1p(s)) / (s * s), *_series(u.dtype, 3))",
        "Flip subtraction to addition in _alpha closed form",
        PY_TESTS,
    ),
    Mutant(
        "fn_06_beta_sign_flip",
        "functional.py",
        "    return _guarded(u, lambda s: (torch.log1p(s) - s / (1 + s)) / (s * s), *_series(u.dtype, 4))",
        "    return _guarded(u, lambda s: (torch.log1p(s) + s / (1 + s)) / (s * s), *_series(u.dtype, 4))",
        "Flip subtraction to addition in _beta closed form",
        PY_TESTS,
    ),
    Mutant(
        "fn_07_f32_lam_threshold_too_large",
        "functional.py",
        "        (0.05, tuple((-1.0) ** n / (n + 1) for n in range(8))),",
        "        (0.9, tuple((-1.0) ** n / (n + 1) for n in range(8))),",
        "Inflate float32 _lam series threshold 0.05 -> 0.9",
        PY_TESTS,
    ),
    Mutant(
        "fn_08_f64_phi1_threshold_too_large",
        "functional.py",
        "        (0.01, tuple(1.0 / math.factorial(n + 1) for n in range(8))),",
        "        (0.5, tuple(1.0 / math.factorial(n + 1) for n in range(8))),",
        "Inflate float64 _phi1 series threshold 0.01 -> 0.5",
        PY_TESTS,
    ),
    Mutant(
        "fn_09_cells_of_searchsorted_right_false",
        "functional.py",
        "        return (torch.searchsorted(self.verts.detach().contiguous(), x.detach().contiguous(), right=True) - 1).clamp(0, self.nc - 1)",
        "        return (torch.searchsorted(self.verts.detach().contiguous(), x.detach().contiguous(), right=False) - 1).clamp(0, self.nc - 1)",
        "Flip right=True to right=False in _Cells.of searchsorted",
        PY_TESTS,
    ),
    Mutant(
        "fn_10_route_m_searchsorted_off_by_one",
        "functional.py",
        "    m = torch.searchsorted(Q.detach(), clock.detach(), right=True) - 1",
        "    m = torch.searchsorted(Q.detach(), clock.detach(), right=True)",
        "Remove -1 offset from _route clock searchsorted",
        PY_TESTS,
    ),
    Mutant(
        "fn_11_stop_right_off_by_one",
        "functional.py",
        "    stop_right = torch.searchsorted(blocked_before, blocked_before + 0.5) - 1",
        "    stop_right = torch.searchsorted(blocked_before, blocked_before + 0.5) - 2",
        "Off-by-one (-1 -> -2) in stop_right computation",
        PY_TESTS,
    ),
    Mutant(
        "fn_12_stop_left_off_by_one",
        "functional.py",
        "    stop_left = torch.searchsorted(blocked_before, blocked_before - 0.5) - 1",
        "    stop_left = torch.searchsorted(blocked_before, blocked_before - 0.5)",
        "Remove -1 offset from stop_left computation",
        PY_TESTS,
    ),
    Mutant(
        "fn_13_ref_left_wrong_vertex_choice",
        "functional.py",
        "    ref_left = v_left.abs() <= v_right.abs()",
        "    ref_left = v_left.abs() >= v_right.abs()",
        "Pick faster instead of slower vertex in _cell_tables ref_left",
        PY_TESTS,
    ),
    Mutant(
        "fn_14_add_whole_cells_ref_left_swapped",
        "functional.py",
        "    dV[:, :-1] += torch.where(k.ref_left, to_ref, to_other)\n    dV[:, 1:] += torch.where(k.ref_left, to_other, to_ref)",
        "    dV[:, :-1] += torch.where(k.ref_left, to_other, to_ref)\n    dV[:, 1:] += torch.where(k.ref_left, to_ref, to_other)",
        "Swap ref_left branches in _add_whole_cells",
        PY_TESTS,
    ),
    Mutant(
        "fn_15_missing_held_clamp_forward",
        "functional.py",
        "    if contained:\n        y = torch.where((V[:, :1] >= 0) & (x >= cells.lo) & (y < cells.lo), cells.lo, y)\n        y = torch.where((V[:, -1:] <= 0) & (x <= cells.hi) & (y > cells.hi), cells.hi, y)\n    if not log_derivative:",
        "    if False:\n        y = torch.where((V[:, :1] >= 0) & (x >= cells.lo) & (y < cells.lo), cells.lo, y)\n        y = torch.where((V[:, -1:] <= 0) & (x <= cells.hi) & (y > cells.hi), cells.hi, y)\n    if not log_derivative:",
        "Disable endpoint containment guard in _flow",
        PY_TESTS,
    ),
    Mutant(
        "fn_16_missing_held_mask_backward",
        "functional.py",
        "        gy = gy.masked_fill(held, 0.0)",
        "        gy = gy",
        "Remove held-endpoint gradient masking in _flow_gradients",
        PY_TESTS,
    ),
    Mutant(
        "fn_17_missing_gl_weight_term",
        "functional.py",
        "    weight = gy * v_end if gl is None else gy * v_end + gl * r.a0",
        "    weight = gy * v_end",
        "Drop + gl * r.a0 contribution to weight in _flow_gradients",
        PY_TESTS,
    ),
    Mutant(
        "fn_18_missing_gl_own_cell",
        "functional.py",
        "        to_left = to_left - torch.where(leaves, there * from_right, stays)\n        to_right = to_right - torch.where(leaves, there * from_left, -stays)",
        "        pass",
        "Drop log-derivative own-cell dV terms in _flow_gradients",
        PY_TESTS,
    ),
    Mutant(
        "fn_19_missing_gl_last_cell",
        "functional.py",
        "        to_left = to_left + torch.where(right, entry, zero) - stays\n        to_right = to_right + torch.where(right, zero, entry) + stays",
        "        pass",
        "Drop log-derivative last-cell dV terms in _flow_gradients",
        PY_TESTS,
    ),
    Mutant(
        "fn_20_missing_gl_dx_term",
        "functional.py",
        "            out = out + torch.where(leaves, gl * (r.a0 - r.a) / v_start, zero)",
        "            out = out",
        "Drop log-derivative dx term in _flow_gradients",
        PY_TESTS,
    ),
    Mutant(
        "fn_21_since_entry_clamp_regression",
        "functional.py",
        "    raw_since = torch.where(right, clock - Q_entry, Q_entry - clock)\n    since_entry = torch.where(raw_since < 0, torch.zeros_like(raw_since), raw_since)",
        "    since_entry = torch.where(right, clock - Q_entry, Q_entry - clock).clamp(min=0)",
        "Revert since_entry to .clamp(min=0) (zeroes grad on exact vertex hit)",
        PY_TESTS,
    ),
    Mutant(
        "fn_22_missing_max_exponent_clamp",
        "functional.py",
        "    y = x0 + v0 * t0 * _phi1((a0 * t0).clamp(max=_MAX_EXPONENT[V.dtype]))",
        "    y = x0 + v0 * t0 * _phi1(a0 * t0)",
        "Remove _MAX_EXPONENT clamp in _flow (causes Inf/NaN on huge expansion)",
        PY_TESTS,
    ),
    # ---- _kernels/point.h (8 mutants) ----
    Mutant(
        "kh_01_phi1_threshold_flip",
        "_kernels/point.h",
        "    if (m_abs(z) < (single ? T(0.1) : T(0.01))) {\n        const T c[8] = {T(1.0), T(1.0 / 2),",
        "    if (m_abs(z) > (single ? T(0.1) : T(0.01))) {\n        const T c[8] = {T(1.0), T(1.0 / 2),",
        "Flip series branch guard (< to >) in point.h phi1",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_02_lam_series_sign_flip",
        "_kernels/point.h",
        "        const T c[9] = {T(1.0), T(-1.0 / 2), T(1.0 / 3),",
        "        const T c[9] = {T(1.0), T(1.0 / 2), T(1.0 / 3),",
        "Flip linear-term sign in point.h lam Taylor series",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_03_phi1_and_psi_sign_flip",
        "_kernels/point.h",
        "    *psi_ = (z * (exp_z == nullptr ? m_exp(z) : *exp_z) - less_one) / (z * z);",
        "    *psi_ = (z * (exp_z == nullptr ? m_exp(z) : *exp_z) + less_one) / (z * z);",
        "Flip subtraction to addition in point.h phi1_and_psi closed form",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_04_whole_cell_ref_left_swapped",
        "_kernels/point.h",
        "    *to_left = k.ref_left ? to_ref : to_other;\n    *to_right = k.ref_left ? to_other : to_ref;",
        "    *to_left = k.ref_left ? to_other : to_ref;\n    *to_right = k.ref_left ? to_ref : to_other;",
        "Swap ref_left branches in point.h whole_cell",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_05_count_not_above_strict_lt",
        "_kernels/point.h",
        "        if (sorted[mid] <= value) lo = mid + 1; else hi = mid;",
        "        if (sorted[mid] < value) lo = mid + 1; else hi = mid;",
        "Flip <= to < in point.h count_not_above (right=True -> right=False)",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_06_stop_right_off_by_one",
        "_kernels/point.h",
        "    for (int c = nc - 1; c >= 0; --c) stop_right[c] = stop_right[c] != 0 ? stop_right[c + 1] : c;",
        "    for (int c = nc - 1; c >= 0; --c) stop_right[c] = stop_right[c] != 0 ? stop_right[c + 1] : c + 1;",
        "Off-by-one (c -> c + 1) in point.h fill_tables stop_right",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_07_missing_held_mask_shares",
        "_kernels/point.h",
        "        if (held_low(x, y, f) || held_high(x, y, f)) gy = T(0);",
        "        if (false) gy = T(0);",
        "Disable held-endpoint gradient masking in point.h shares",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_08_missing_gl_dx_shares",
        "_kernels/point.h",
        "    if (has_gl && leaves) s.dx = s.dx + gl * (r.a0 - r.a) / v_start;",
        "    if (false) s.dx = s.dx + gl * (r.a0 - r.a) / v_start;",
        "Drop log-derivative dx term in point.h shares",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
    Mutant(
        "kh_09_cell_ref_left_wrong_vertex",
        "_kernels/point.h",
        "    k.ref_left = m_abs(v_left) <= m_abs(v_right);",
        "    k.ref_left = m_abs(v_left) >= m_abs(v_right);",
        "Pick faster instead of slower vertex in point.h cell() ref_left",
        KERNEL_TESTS,
        needs_recompile=True,
    ),
]


def run_pytest(tmp_src: pathlib.Path, ext_dir: pathlib.Path, test_files: tuple[str, ...], extra_k: str | None = None) -> tuple[int, str]:
    env = os.environ.copy()
    env["TORCH_EXTENSIONS_DIR"] = str(ext_dir)
    env["PYTHONPATH"] = str(tmp_src)
    cmd = [
        PYTHON,
        "-m",
        "pytest",
        "-x",
        "-q",
        "-p",
        "no:cacheprovider",
        "-o",
        f"pythonpath={tmp_src}",
        *test_files,
    ]
    if extra_k:
        cmd.extend(["-k", extra_k])
    proc = subprocess.run(cmd, cwd=WORKTREE, env=env, capture_output=True, text=True, timeout=180)
    combined = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode, combined


def verify_import_isolation(tmp_src: pathlib.Path) -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(tmp_src)
    proc = subprocess.run(
        [PYTHON, "-c", "import diffwarp, pathlib; print(pathlib.Path(diffwarp.__file__).resolve())"],
        cwd=WORKTREE,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    imported = pathlib.Path(proc.stdout.strip())
    assert str(imported).startswith(str(tmp_src.resolve())), f"Expected import from {tmp_src}, got {imported}"


def extract_failure_summary(output: str) -> str:
    for line in output.splitlines():
        if line.startswith("FAILED "):
            return line
    for line in reversed(output.splitlines()):
        if line.strip():
            return line.strip()[:160]
    return "(no output)"


def main() -> int:
    assert len(MUTANTS) >= 25, f"Need >= 25 mutants, have {len(MUTANTS)}"
    # Pre-validate that every mutant matches uniquely before running anything
    for m in MUTANTS:
        src_text = (WORKTREE / "src" / "diffwarp" / m.relpath).read_text()
        cnt = src_text.count(m.old)
        if cnt != 1:
            raise RuntimeError(f"Mutant {m.mid}: expected 1 match in {m.relpath}, found {cnt}")
    t_start = time.time()
    results: list[tuple[Mutant, str, float, str]] = []

    with tempfile.TemporaryDirectory(prefix="diffwarp_mut_f2_") as tmp_root_str:
        tmp_root = pathlib.Path(tmp_root_str)
        tmp_src = tmp_root / "src"
        shutil.copytree(WORKTREE / "src", tmp_src)
        verify_import_isolation(tmp_src)

        # Shared incremental build directory for point.h mutants (never touches BASE_EXT_DIR)
        tmp_ext = tmp_root / "ext"
        tmp_ext.mkdir(parents=True, exist_ok=True)

        # Baseline sanity check on unmutated copy
        rc, out = run_pytest(tmp_src, BASE_EXT_DIR, ("tests/test_verification.py",))
        if rc != 0:
            print("ERROR: Baseline test_verification.py failed on unmutated copy!\n", out)
            return 2

        for idx, m in enumerate(MUTANTS, 1):
            target = tmp_src / "diffwarp" / m.relpath
            original = target.read_text()
            count = original.count(m.old)
            if count != 1:
                raise RuntimeError(f"Mutant {m.mid}: expected 1 match in {m.relpath}, found {count}")

            mutated = original.replace(m.old, m.new, 1)
            t0 = time.time()
            try:
                target.write_text(mutated)
                if m.needs_recompile:
                    # Force ninja to rebuild kernels.o (and relink .so) without recompiling steps.o
                    ext_sub = tmp_ext / "diffwarp_kernels_cpu"
                    for artifact in ("kernels.o", "diffwarp_kernels_cpu.so"):
                        p = ext_sub / artifact
                        if p.exists():
                            p.unlink()
                    os.utime(target, None)
                    rc, out = run_pytest(tmp_src, tmp_ext, ("tests/test_verification.py",), extra_k="kernel")
                    if rc == 0:
                        rc, out = run_pytest(tmp_src, tmp_ext, ("tests/test_kernel.py",))
                else:
                    rc, out = run_pytest(tmp_src, BASE_EXT_DIR, m.tests)
            finally:
                target.write_text(original)

            dt = time.time() - t0
            status = "KILLED" if rc != 0 else "SURVIVED"
            detail = extract_failure_summary(out) if rc != 0 else "all selected tests passed"
            results.append((m, status, dt, detail))
            print(f"[{idx:02d}/{len(MUTANTS)}] {status:<8} {m.mid:<42} ({dt:5.1f}s)  {detail}", flush=True)

    killed = sum(1 for _, s, _, _ in results if s == "KILLED")
    survived = sum(1 for _, s, _, _ in results if s == "SURVIVED")
    total_time = time.time() - t_start

    n_py = sum(1 for m in MUTANTS if m.relpath == "functional.py")
    n_kh = sum(1 for m in MUTANTS if m.relpath == "_kernels/point.h")
    lines = [
        "F2-Verify Mutation Testing Report (diffwarp)",
        "==========================================",
        f"Targets : src/diffwarp/functional.py ({n_py} mutants), src/diffwarp/_kernels/point.h ({n_kh} mutants)",
        f"Total   : {len(results)} mutants | KILLED: {killed} | SURVIVED: {survived} | Kill rate: {100.0 * killed / len(results):.1f}%",
        f"Elapsed : {total_time:.1f}s",
        "Note    : In an initial run, mutating the closed-form `else` branch of `point.h:psi()`",
        "          was found to be an equivalent (unreachable dead-code) mutant because `shares()`",
        "          only calls `psi()` via `phi1_and_psi()` when `|z| < threshold`; `kh_03` targets",
        "          the live closed-form branch in `phi1_and_psi()` instead.",
        "",
        f"{'ID':<42} {'TARGET':<18} {'STATUS':<9} {'TIME':>6}  DETAIL",
        "-" * 130,
    ]
    for m, status, dt, detail in results:
        lines.append(f"{m.mid:<42} {m.relpath:<18} {status:<9} {dt:5.1f}s  {detail}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n")
    print(f"\nWrote report to {REPORT_PATH} ({killed}/{len(results)} killed, {survived} survived).")
    return 0 if survived == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
