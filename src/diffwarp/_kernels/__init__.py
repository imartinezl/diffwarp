"""The compiled kernels of `cpa_flow(gradient="kernel")` and of `simplex_flow(gradient="kernel")`:
C++ for the CPU, CUDA for NVIDIA GPUs, in one module.

They are compiled the first time they are used, with `torch.utils.cpp_extension.load`, and kept
in the folder where PyTorch keeps the extensions it compiles (`torch_extensions` in the cache
folder of the user, or what TORCH_EXTENSIONS_DIR says), so the first call takes from seconds
to a minute or two and needs a C++ compiler and `ninja`; the CUDA kernels also need `nvcc`.
Later calls find them compiled, and compile again only if a source has changed. Nothing else
in `diffwarp` needs a compiler.

The compiler is told not to fuse a product and a sum into one operation, so that every point
goes through the operations of `functional._flow` and `functional._flow_gradients`, or of the
loop of `simplex.simplex_flow`, one by one.
"""
import os
import pathlib
import shutil
import sys

import torch

_HERE = pathlib.Path(__file__).resolve().parent
_modules = {}  # with_cuda -> module, or the exception of the build that failed


def _find_ninja():
    """`pip install ninja` leaves it beside the interpreter, which is not on the PATH when the
    environment is used without activating it."""
    beside = os.path.dirname(sys.executable)
    if shutil.which("ninja") is None and shutil.which("ninja", path=beside) is not None:
        os.environ["PATH"] = beside + os.pathsep + os.environ.get("PATH", "")


def _build(with_cuda):
    from torch.utils.cpp_extension import load

    _find_ninja()
    sources = [str(_HERE / name) for name in ["kernels.cpp", "steps.cpp", "triangle.cpp"] + (["kernels.cu", "steps.cu", "triangle.cu"] if with_cuda else [])]
    return load(
        name="diffwarp_kernels_cuda" if with_cuda else "diffwarp_kernels_cpu",
        sources=sources,
        extra_cflags=["-O3", "-ffp-contract=off"] + (["-DDIFFWARP_WITH_CUDA"] if with_cuda else []),
        extra_cuda_cflags=["-O3", "--fmad=false"],
        with_cuda=with_cuda,
    )


def module(device, instead="closed_form"):
    """The compiled module that serves `device` (a torch.device), built if it is not yet.
    `instead` is the gradient to use where there is none, for the message of the error."""
    if device.type not in ("cpu", "cuda"):
        raise RuntimeError("gradient='kernel' runs on the CPU and on NVIDIA GPUs, not on %r: use gradient=%r there" % (device.type, instead))
    with_cuda = device.type == "cuda"
    if not with_cuda and not isinstance(_modules.get(True), (Exception, type(None))):
        return _modules[True]  # the module with CUDA holds the C++ kernel too
    if with_cuda not in _modules:
        try:
            _modules[with_cuda] = _build(with_cuda)
        except Exception as error:  # no compiler, no ninja, no nvcc, or a compilation error
            _modules[with_cuda] = error
    built = _modules[with_cuda]
    if isinstance(built, Exception):
        raise RuntimeError(
            "the %s kernel of diffwarp could not be compiled (it needs a C++ compiler and ninja%s); "
            "gradient=%r computes the same without compiling anything" % ("CUDA" if with_cuda else "C++", ", and nvcc" if with_cuda else "", instead)
        ) from built
    return built
