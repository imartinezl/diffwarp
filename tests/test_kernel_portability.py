"""MSVC cpu_pause portability (no GNU __asm__ under _MSC_VER) and strict __aarch64__ NEON guards."""
import pathlib
import shutil
import subprocess

import pytest

_KDIR = pathlib.Path(__file__).resolve().parent.parent / "src" / "diffwarp" / "_kernels"


def test_no_arm32_neon_guard_in_aarch64_sources():
    """32-bit ARM (__ARM_NEON without __aarch64__) lacks vaddvq_f32/vdivq_f32/vrndnq_f32/float64x2_t; guard must be __aarch64__ only."""
    for name in ("threads.h", "neon_math.h", "cpu_kernels.h", "kernels.cpp"):
        src = (_KDIR / name).read_text()
        assert "__ARM_NEON" not in src, f"{name} still checks __ARM_NEON (would break 32-bit ARM builds)"


@pytest.mark.skipif(shutil.which("clang++") is None, reason="needs clang++ to preprocess the sources")
def test_msvc_x64_does_not_use_gnu_inline_asm():
    """Under MSVC x64 (_MSC_VER + _M_X64), cpu_pause() must use _mm_pause() / YieldProcessor(), never GNU __asm__."""
    src = (_KDIR / "threads.h").read_text()
    assert "_MSC_VER" in src, "threads.h missing _MSC_VER branch for cpu_pause()"
    assert "_mm_pause" in src or "YieldProcessor" in src, "threads.h missing MSVC pause intrinsic"
    # Verify via clang preprocessor that under -D_MSC_VER=1930 -D_M_X64=1, cpu_pause() expands without __asm__
    snippet = """
#include <thread>
#define ATEN_ATEN_H
#define ATEN_PARALLEL_H
"""
    # Extract cpu_pause block and preprocess with MSVC x64 macros
    res = subprocess.run(
        ["clang++", "-x", "c++", "-E", "-P", "-U__aarch64__", "-U__x86_64__", "-U__ARM_NEON",
         "-D_MSC_VER=1930", "-D_M_X64=1", "-D_WIN32=1", "-"],
        input="""
#if defined(_MSC_VER)
#define HAS_MSVC_BRANCH 1
#endif
""" + "\n".join(line for line in src.splitlines() if not line.strip().startswith("#include")),
        capture_output=True, text=True, check=True,
    )
    assert "__asm__" not in res.stdout, f"GNU __asm__ leaked into MSVC x64 expansion:\n{res.stdout[:500]}"
    assert "_mm_pause" in res.stdout or "YieldProcessor" in res.stdout
