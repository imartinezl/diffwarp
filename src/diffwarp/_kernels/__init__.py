"""The compiled kernels of `cpa_flow(gradient="kernel")`, `simplex_flow(gradient="kernel")` and
`triangle_flow(gradient="kernel")`: C++ for the CPU, CUDA for NVIDIA GPUs.

The 1D CPA and Simplex kernels live in one module (`module()`), and the 2D Triangle kernels
live in a separate module (`triangle_module()`), so a build failure in `triangle.cu` cannot
affect `CPAWarp` or `SimplexWarp`.

Set `DIFFWARP_NO_NEON=1` in the environment to force the portable scalar C++ path even on
ARM64 hosts (useful for testing the x86 / non-NEON code path).
"""
import os
import pathlib
import shutil
import sys

import torch

_HERE = pathlib.Path(__file__).resolve().parent
_modules = {}  # (with_cuda, no_neon) -> module, or the exception of the build that failed
_triangle_modules = {}  # with_cuda -> module, or the exception of the build that failed


def _no_neon():
    return os.environ.get("DIFFWARP_NO_NEON", "").strip() not in ("", "0", "false", "False")


def _find_ninja():
    """`pip install ninja` leaves it beside the interpreter, which is not on the PATH when the
    environment is used without activating it."""
    beside = os.path.dirname(sys.executable)
    if shutil.which("ninja") is None and shutil.which("ninja", path=beside) is not None:
        os.environ["PATH"] = beside + os.pathsep + os.environ.get("PATH", "")


def _build(with_cuda, no_neon=False):
    from torch.utils.cpp_extension import load

    _find_ninja()
    sources = [str(_HERE / name) for name in ["kernels.cpp", "steps.cpp"] + (["kernels.cu", "steps.cu"] if with_cuda else [])]
    cflags = ["-O3", "-ffp-contract=off"]
    if with_cuda:
        cflags.append("-DDIFFWARP_WITH_CUDA")
    if no_neon:
        cflags.append("-DDIFFWARP_NO_NEON")
    suffix = "_scalar" if no_neon else ""
    return load(
        name=("diffwarp_kernels_cuda" if with_cuda else "diffwarp_kernels_cpu") + suffix,
        sources=sources,
        extra_cflags=cflags,
        extra_cuda_cflags=["-O3", "--fmad=false"],
        with_cuda=with_cuda,
    )


def _build_triangle(with_cuda):
    from torch.utils.cpp_extension import load

    _find_ninja()
    sources = [str(_HERE / name) for name in ["triangle.cpp"] + (["triangle.cu"] if with_cuda else [])]
    cflags = ["-O3", "-ffp-contract=off"] + (["-DDIFFWARP_WITH_CUDA"] if with_cuda else [])
    return load(
        name="diffwarp_triangle_cuda" if with_cuda else "diffwarp_triangle_cpu",
        sources=sources,
        extra_cflags=cflags,
        extra_cuda_cflags=["-O3", "--fmad=false"],
        with_cuda=with_cuda,
    )


def loaded_module(device):
    """Returns the already-loaded 1D/Simplex module for `device`, or None if not built yet.
    Never triggers compilation."""
    if device.type not in ("cpu", "cuda"):
        return None
    with_cuda = device.type == "cuda"
    no_neon = _no_neon()
    if not with_cuda:
        cuda_mod = _modules.get((True, no_neon))
        if cuda_mod is not None and not isinstance(cuda_mod, Exception):
            return cuda_mod
    built = _modules.get((with_cuda, no_neon))
    if built is None or isinstance(built, Exception):
        return None
    return built


def module(device, instead="closed_form"):
    """The compiled module that serves 1D CPA and Simplex kernels on `device`, built if not yet."""
    if device.type not in ("cpu", "cuda"):
        raise RuntimeError("gradient='kernel' runs on the CPU and on NVIDIA GPUs, not on %r: use gradient=%r there" % (device.type, instead))
    with_cuda = device.type == "cuda"
    no_neon = _no_neon()
    if not with_cuda and not isinstance(_modules.get((True, no_neon)), (Exception, type(None))):
        return _modules[(True, no_neon)]  # the module with CUDA holds the C++ kernel too
    key = (with_cuda, no_neon)
    if key not in _modules:
        try:
            _modules[key] = _build(with_cuda, no_neon=no_neon)
        except Exception as error:  # no compiler, no ninja, no nvcc, or a compilation error
            _modules[key] = error
    built = _modules[key]
    if isinstance(built, Exception):
        raise RuntimeError(
            "the %s kernel of diffwarp could not be compiled (it needs a C++ compiler and ninja%s); "
            "gradient=%r computes the same without compiling anything" % ("CUDA" if with_cuda else "C++", ", and nvcc" if with_cuda else "", instead)
        ) from built
    return built


def triangle_module(device, instead="autograd"):
    """The separate compiled module that serves `TriangleWarp(gradient='kernel')` on `device`."""
    if device.type not in ("cpu", "cuda"):
        raise RuntimeError("gradient='kernel' runs on the CPU and on NVIDIA GPUs, not on %r: use gradient=%r there" % (device.type, instead))
    with_cuda = device.type == "cuda"
    if not with_cuda and not isinstance(_triangle_modules.get(True), (Exception, type(None))):
        return _triangle_modules[True]
    if with_cuda not in _triangle_modules:
        try:
            _triangle_modules[with_cuda] = _build_triangle(with_cuda)
        except Exception as error:
            _triangle_modules[with_cuda] = error
    built = _triangle_modules[with_cuda]
    if isinstance(built, Exception):
        raise RuntimeError(
            "the %s triangle kernel of diffwarp could not be compiled (it needs a C++ compiler and ninja%s); "
            "gradient=%r computes the same without compiling anything" % ("CUDA" if with_cuda else "C++", ", and nvcc" if with_cuda else "", instead)
        ) from built
    return built
