import pytest

from cases import CASES


@pytest.fixture(params=list(CASES))
def case(request):
    """(name, vertex velocities as a NumPy vector) for every field in cases.CASES."""
    return request.param, CASES[request.param]
