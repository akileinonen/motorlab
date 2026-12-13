import pytest

from core_helpers import make_machine


@pytest.fixture
def inner():
    return make_machine("inner")


@pytest.fixture
def outer():
    return make_machine("outer", poles=14)
