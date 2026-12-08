import pytest

from cases import CASES
from families import FAMILIES, random_params


@pytest.fixture(params=list(CASES))
def case(request):
    """(name, vertex velocities as a NumPy vector) for every field in cases.CASES."""
    return request.param, CASES[request.param]


@pytest.fixture(params=list(FAMILIES))
def family(request):
    """(name, warp, parameters [3, n_params]) for every family in families.FAMILIES."""
    warp = FAMILIES[request.param]()
    return request.param, warp, random_params(warp)
