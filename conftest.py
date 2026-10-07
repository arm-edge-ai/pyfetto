"""Root conftest: optional test discovery, shared CLI options, and fixtures."""

from collections.abc import Iterator
import os
from pathlib import Path

import pandas as pd
import pytest
from dotenv import load_dotenv

from tests.fixtures import DummyClusterMap, make_cpufreq_khz_timeline

PLUGINS_DIR = Path(__file__).parent / "plugins"
CI_TESTS_DIR = Path(__file__).parent / ".ci" / "tests"


def _plugins_dir() -> Path:
    """Use the same external package root as runtime discovery."""
    return Path(os.environ.get("PYFETTO_PLUGINS_PATH") or PLUGINS_DIR)


def pytest_addoption(parser):
    parser.addoption(
        "--run-integration",
        action="store_true",
        default=False,
        help="Run integration tests (requires trace_processor_shell and trace files)",
    )
    parser.addoption(
        "--run-benchmark",
        action="store_true",
        default=False,
        help="Run optional backend timings (also requires --run-integration)",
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
        "--core-only",
        action="store_true",
        default=False,
        help="Run core tests without optional test overlays, installed plugins or dotenv",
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
    parser.addoption(
        "--distribution-dir",
        default=None,
        help="Validate pre-built release archives from this directory",
    )


def pytest_configure(config):
    core_only = config.getoption("--core-only", default=False)
    if core_only:
        if any(_is_extension_path(Path(arg.split("::", 1)[0])) for arg in config.args):
            raise pytest.UsageError(
                "--core-only cannot select optional extension paths"
            )
        _configure_core_only(config)
    else:
        load_dotenv()
    config.addinivalue_line("markers", "requires_plugins: requires installed plugins")
    config.addinivalue_line(
        "markers",
        "integration: requires trace_processor_shell and trace files",
    )
    config.addinivalue_line(
        "markers", "benchmark: optional informational backend timing comparisons"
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
        not core_only
        and full_suite_requested
        and CI_TESTS_DIR.is_dir()
        and CI_TESTS_DIR.resolve() not in requested_paths
    ):
        config.args.append(str(CI_TESTS_DIR))

    if (
        core_only
        or not full_suite_requested
        or config.getoption("--no-plugins", default=False)
        or not _plugins_dir().is_dir()
    ):
        return
    plugin_test_dirs = [
        str(d) for d in sorted(_plugins_dir().glob("*/tests")) if d.is_dir()
    ]
    if plugin_test_dirs:
        config.args.extend(plugin_test_dirs)


def _is_extension_path(path: Path) -> bool:
    return any(
        path.absolute().is_relative_to(root.absolute())
        or path.resolve().is_relative_to(root.resolve())
        for root in (PLUGINS_DIR, _plugins_dir(), CI_TESTS_DIR.parent)
    )


def _configure_core_only(config: pytest.Config) -> None:
    """Isolate default plugin discovery before CLI modules are collected.

    Explicit synthetic plugin directories still exercise the real loader. This
    is test selection, not a sandbox for arbitrary test code or pytest plugins.
    """
    from pyfetto import plugin_loader

    patch = pytest.MonkeyPatch()
    config.add_cleanup(patch.undo)
    patch.setenv("PYTHON_DOTENV_DISABLED", "1")
    patch.delenv("PYFETTO_PLUGINS_PATH", raising=False)
    original_discover = plugin_loader.discover_plugins

    def discover(plugins_dir: Path | None = None) -> list[plugin_loader.LoadedPlugin]:
        if plugins_dir is None or _is_extension_path(plugins_dir):
            return []
        return original_discover(plugins_dir=plugins_dir)

    patch.setattr(plugin_loader, "discover_plugins", discover)


def pytest_ignore_collect(collection_path: Path, config: pytest.Config) -> bool | None:
    if config.getoption("--core-only", default=False) and _is_extension_path(
        collection_path
    ):
        return True
    return None


def pytest_collection_modifyitems(config, items):
    """Skip opt-in test groups unless their corresponding flags are passed."""
    run_integration = config.getoption("--run-integration")
    run_benchmark = config.getoption("--run-benchmark")
    run_visual = config.getoption("--run-visual")
    run_diff = config.getoption("--run-diff")
    skip_integration = pytest.mark.skip(reason="need --run-integration to run")
    skip_benchmark = pytest.mark.skip(reason="need --run-benchmark to run")
    skip_visual = pytest.mark.skip(reason="need --run-visual to run")
    skip_diff = pytest.mark.skip(reason="need --run-diff to run")
    skip_plugins = (
        config.getoption("--core-only", default=False)
        or config.getoption("--no-plugins", default=False)
        or not _plugins_dir().is_dir()
    )
    for item in items:
        if skip_plugins and item.get_closest_marker("requires_plugins") is not None:
            item.add_marker(
                pytest.mark.skip(reason="installed plugin tests not selected")
            )
        if not run_integration and item.get_closest_marker("integration") is not None:
            item.add_marker(skip_integration)
        if not run_benchmark and item.get_closest_marker("benchmark") is not None:
            item.add_marker(skip_benchmark)
        if not run_visual and item.get_closest_marker("visual") is not None:
            item.add_marker(skip_visual)
        if not run_diff and item.get_closest_marker("diff") is not None:
            item.add_marker(skip_diff)


@pytest.fixture(scope="session", autouse=True)
def _backend_override(request: pytest.FixtureRequest) -> Iterator[None]:
    """Route default query dispatch through the selected test backend."""
    backend = request.config.getoption("--backend")
    if backend != "api":
        yield
        return

    import pyfetto.perfetto_parser.query_runner as qr

    original = qr.run_query_using_cli_subprocess

    def _api_default_query(trace_filename: str, query_string: str) -> pd.DataFrame:
        return qr.run_query_using_tp_python_api(
            trace_filename,
            query_string,
            trace_processor=qr.get_trace_processor(trace_filename),
        )

    # Imported run_query aliases retain their function object but resolve this
    # shared fallback dynamically. Explicit processors bypass it unchanged.
    qr.run_query_using_cli_subprocess = _api_default_query
    try:
        yield
    finally:
        qr.run_query_using_cli_subprocess = original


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
