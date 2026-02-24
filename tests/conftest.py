"""Shared pytest fixtures and configuration for pyfetto tests."""

import pytest

from fixtures import DummyClusterMap, make_cpufreq_timeline


def pytest_addoption(parser):
    """Add custom command line options."""
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (requires trace_processor_shell and trace files)",
    )


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "integration: requires trace_processor_shell and trace files",
    )


def pytest_collection_modifyitems(config, items):
    """Skip integration tests unless --run-integration is passed."""
    if config.getoption("--run-integration"):
        return
    skip_integration = pytest.mark.skip(reason="need --run-integration to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


@pytest.fixture
def cluster_maps():
    """Provides standard cluster map configurations."""
    return DummyClusterMap()


@pytest.fixture
def sample_cluster_map():
    """Standard 8-core cluster map (4 little, 3 mid, 1 big)."""
    return {"little": [0, 1, 2, 3], "mid": [4, 5, 6], "big": [7]}


@pytest.fixture
def sample_two_cluster_map():
    """Simple two-cluster map for basic tests."""
    return {"c1": [0], "c2": [1]}


@pytest.fixture
def sample_cpufreq_timeline():
    """Sample cpufreq timeline with frequency changes on CPU 0."""
    return make_cpufreq_timeline(
        [
            (100, 0, 1000),
            (200, 0, 2000),
            (300, 0, 1000),
        ]
    )
