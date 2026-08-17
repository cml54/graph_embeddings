"""Shared pytest fixtures — see DESIGN.md § Test datasets."""
import pytest

from tests.fixtures.synthetic import make_synthetic_graph


@pytest.fixture
def synthetic_graph():
    return make_synthetic_graph(seed=0)
