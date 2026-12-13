import pytest
import torch

from cases import CASES
from families import FAMILIES, kernel_missing, random_params


@pytest.fixture(params=list(CASES))
def case(request):
    """(name, vertex velocities as a NumPy vector) for every field in cases.CASES."""
    return request.param, CASES[request.param]


@pytest.fixture(params=list(FAMILIES))
def family(request):
    """(name, warp, parameters [3, n_params]) for every family in families.FAMILIES. Those of
    the compiled kernel are skipped where it cannot be compiled, and on the GPU of Apple."""
    if "kernel" in request.param:
        if kernel_missing():
            pytest.skip("the C++ kernel cannot be compiled here: %s" % kernel_missing())
        if "gpu" in request.fixturenames and request.getfixturevalue("gpu") == "mps":
            pytest.skip("gradient='kernel' has no kernel for mps")
    warp = FAMILIES[request.param]()
    return request.param, warp, random_params(warp)


def _available(device):
    return torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()


@pytest.fixture(params=["mps", "cuda"])
def gpu(request):
    """The name of each GPU there is: "mps" (Apple) and "cuda" (NVIDIA)."""
    if not _available(request.param):
        pytest.skip("no %s device" % request.param)
    return request.param
