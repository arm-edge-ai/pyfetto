"""Root conftest: optional test discovery, shared CLI options, and fixtures."""

from pathlib import Path

import pytest
from dotenv import load_dotenv

from tests.fixtures import DummyClusterMap, make_cpufreq_khz_timeline

load_dotenv()

PLUGINS_DIR = Path(__file__).parent / "plugins"
CI_TESTS_DIR = Path(__file__).parent / ".ci" / "tests"


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (requires trace_processor_shell and trace files)",
    )
    parser.addoption(
        "--run-visual",
        action="store_true",
        default=False,
        help="Run visual graph rendering tests (produces PNG artifacts)",
    )
    parser.addoption(
        "--graph-output-dir",
        default="tests/graph_output",
        help="Directory for visual graph test PNG output (default: tests/graph_output)",
    )
    parser.addoption(
        "--run-diff",
        action="store_true",
        default=False,
        help="Run visual regression diff tests (compares branch graphs against main baseline)",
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
    config.addinivalue_line(
        "markers",
        "visual: graph rendering tests that produce PNG artifacts",
    )
    config.addinivalue_line(
        "markers",
        "diff: visual regression diff tests (compare branch vs main)",
    )
    # --run-diff implies --run-visual (need to generate branch PNGs first)
    if config.getoption("--run-diff", default=False):
        config.option.run_visual = True
    requested_paths = {Path(arg.split("::", 1)[0]).resolve() for arg in config.args}
    root = Path(__file__).parent.resolve()
    full_suite_requested = bool(requested_paths & {root, root / "tests"})
    if (
        full_suite_requested
        and CI_TESTS_DIR.is_dir()
        and CI_TESTS_DIR.resolve() not in requested_paths
    ):
        config.args.append(str(CI_TESTS_DIR))

    if config.getoption("--no-plugins", default=False) or not PLUGINS_DIR.is_dir():
        return
    plugin_test_dirs = [
        str(d) for d in sorted(PLUGINS_DIR.glob("*/tests")) if d.is_dir()
    ]
    if plugin_test_dirs:
        config.args.extend(plugin_test_dirs)


def pytest_collection_modifyitems(config, items):
    """Skip integration/visual/visual_diff tests unless their opt-in flags are passed."""
    run_integration = config.getoption("--run-integration")
    run_visual = config.getoption("--run-visual")
    run_diff = config.getoption("--run-diff")
    skip_integration = pytest.mark.skip(reason="need --run-integration to run")
    skip_visual = pytest.mark.skip(reason="need --run-visual to run")
    skip_diff = pytest.mark.skip(reason="need --run-diff to run")
    for item in items:
        if not run_integration and "integration" in item.keywords:
            item.add_marker(skip_integration)
        if not run_visual and "visual" in item.keywords:
            item.add_marker(skip_visual)
        if not run_diff and "diff" in item.keywords:
            item.add_marker(skip_diff)


@pytest.fixture(scope="session", autouse=True)
def _backend_override(request):
    """When --backend api, patch run_query to inject a TraceProcessor."""
    backend = request.config.getoption("--backend")
    if backend != "api":
        yield
        return

    import pyfetto.perfetto_parser.query_runner as qr

    original = qr.run_query

    def _api_run_query(trace_filename, query_string, trace_processor=None):
        if trace_processor is None:
            trace_processor = qr.get_trace_processor(trace_filename)
        return original(trace_filename, query_string, trace_processor=trace_processor)

    qr.run_query = _api_run_query
    yield
    qr.run_query = original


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
def sample_cpufreq_khz_timeline():
    """Sample cpufreq_khz timeline with frequency changes on CPU 0."""
    return make_cpufreq_khz_timeline(
        [
            (100, 0, 1000),
            (200, 0, 2000),
            (300, 0, 1000),
        ]
    )
