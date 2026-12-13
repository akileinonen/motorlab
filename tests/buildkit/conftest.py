import copy

import pytest

from build_helpers import CASES


@pytest.fixture(params=sorted(CASES))
def design(request):
    return copy.deepcopy(CASES[request.param])
