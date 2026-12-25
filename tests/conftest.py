import pytest


@pytest.fixture(scope="module")
def w1():
    from scripts.W1 import simulation
    return simulation
