"""Root conftest: plugin test discovery, shared CLI options, and fixtures."""

from pathlib import Path

import pytest

from tests.fixtures import DummyClusterMap, make_cpufreq_timeline

PLUGINS_DIR = Path(__file__).parent / "plugins"


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (requires trace_processor_shell and trace files)",
    )
    parser.addoption(
        "--no-plugins",
        action="store_true",
        default=False,
        help="Skip plugin tests",
    )
    parser.addoption(
        "--backend",
        choices=["cli", "api"],
        default="cli",
        help="Query backend for integration tests: cli (subprocess) or api (Python TraceProcessor)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "integration: requires trace_processor_shell and trace files",
    )
    if config.getoption("--no-plugins", default=False) or not PLUGINS_DIR.is_dir():
        return
    plugin_test_dirs = [
        str(d) for d in sorted(PLUGINS_DIR.glob("*/tests")) if d.is_dir()
    ]
    if plugin_test_dirs:
        config.args.extend(plugin_test_dirs)


def pytest_collection_modifyitems(config, items):
    """Skip integration tests unless --run-integration is passed."""
    if config.getoption("--run-integration"):
        return
    skip_integration = pytest.mark.skip(reason="need --run-integration to run")
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(skip_integration)


@pytest.fixture(scope="session", autouse=True)
def _backend_override(request):
    """When --backend api, patch run_query_string to inject a TraceProcessor."""
    backend = request.config.getoption("--backend")
    if backend != "api":
        yield
        return

    import pyfetto.perfetto_parser.query_runner as qr

    original = qr.run_query_string

    def _api_run_query_string(trace_filename, query_string, trace_processor=None):
        if trace_processor is None:
            trace_processor = qr.get_trace_processor(trace_filename)
        return original(trace_filename, query_string, trace_processor=trace_processor)

    qr.run_query_string = _api_run_query_string
    yield
    qr.run_query_string = original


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
