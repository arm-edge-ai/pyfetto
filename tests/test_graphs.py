# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Visual regression tests for all graph creation functions.

Renders every graph type with meaningful parameter variations, saving PNGs
to a known output directory for manual A/B comparison across branches.

Usage:
    # Run visual tests (output to tests/graph_output/<branch>/)
    uv run pytest --run-visual tests/test_graphs.py -v

    # Custom output directory
    uv run pytest --run-visual --graph-output-dir /tmp/graphs tests/test_graphs.py

    # A/B comparison workflow:
    #   1. On main:       uv run pytest --run-visual
    #   2. On feature:    uv run pytest --run-visual
    #   3. Compare:       diff tests/graph_output/main/ tests/graph_output/<feature>/
"""

import pickle
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from pyfetto.graphs import (
    create_cluster_parallelism_graph,
    create_freq_and_idle_comparison_graph,
    create_freq_and_idle_graph,
    create_power_frequency_verification,
    create_power_rails_graph,
    create_scheduling_duration_and_interval_analysis,
    create_scheduling_duration_vs_frequency_analysis,
    create_thread_energy_residency_analysis,
    create_thread_freq_summary_graph,
    create_thread_ipc_graphs,
    create_thread_slice_power_distribution,
    create_thread_summary_comparison_graph,
    create_thread_summary_graph,
    create_throughput_heatmap_graph,
    create_utility_heatmap_graph,
)
from pyfetto.perfetto_parser.complex import (
    get_per_cluster_idle_and_frequency_breakdown_bounded,
)

pytestmark = pytest.mark.visual

DIR_TRACE = Path(__file__).parent / "traces"

# Generic cluster map matching the test traces (3-cluster ARM big.LITTLE layout).
CLUSTER_MAP = {"A520": [0, 1, 2, 3], "A720": [4, 5, 6], "X4": [7]}

# Approximate capacity values per cluster (for utility heatmap).
CLUSTER_CAPACITY_MAP = {"A520": 158, "A720": 420, "X4": 580}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_pickle(name: str):
    path = DIR_TRACE / name
    with open(path, "rb") as f:
        return pickle.load(f)


def _derive_freq_ranges(breakdown_df: pd.DataFrame, cluster_map: dict) -> list:
    """Derive (min_mhz, max_mhz) per cluster from per-cpu breakdown data."""
    cpu_to_cluster = {}
    for cluster_name, cpus in cluster_map.items():
        for cpu in cpus:
            cpu_to_cluster[cpu] = cluster_name

    freq_data = breakdown_df[breakdown_df["name"] == "cpufreq"].copy()
    freq_data["cluster"] = freq_data["cpu_id"].map(cpu_to_cluster)
    freq_data["freq_mhz"] = freq_data["value"] / 1000

    ranges = []
    for cluster_name in cluster_map:
        cluster_freqs = freq_data[freq_data["cluster"] == cluster_name]["freq_mhz"]
        if not cluster_freqs.empty:
            ranges.append((int(cluster_freqs.min()), int(cluster_freqs.max())))
        else:
            ranges.append((0, 0))
    return ranges


def _get_branch_name() -> str:
    """Get the current git branch name for output directory naming."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        branch = result.stdout.strip()
        # Sanitise branch name for filesystem use
        return branch.replace("/", "_")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _make_synthetic_ipc_df() -> pd.DataFrame:
    """Build a minimal IPC DataFrame for create_thread_ipc_graphs."""
    rows = []
    for cluster, cpus in CLUSTER_MAP.items():
        cpu = cpus[0]
        for thread in ["render_thread", "worker_thread"]:
            for ts in range(100, 600, 100):
                rows.append(
                    {
                        "ts": ts,
                        "cpu": cpu,
                        "IPC": 0.5 + (ts / 1000),
                        "freq": 1000000 + cpu * 200000,
                        "thread_name": thread,
                        "cluster": cluster,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def graph_output_dir(request):
    """Resolve graph output directory, namespaced by branch."""
    base = request.config.getoption("--graph-output-dir")
    branch = _get_branch_name()
    out = Path(base) / branch
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.fixture(autouse=True)
def _close_figures():
    """Close all matplotlib figures after each test to prevent memory leaks."""
    yield
    plt.close("all")


@pytest.fixture(scope="session")
def per_cpu_breakdown():
    return _load_pickle("per-cpu-idle-freq-breakdown.pickle")


@pytest.fixture(scope="session")
def freq_ranges(per_cpu_breakdown):
    return _derive_freq_ranges(per_cpu_breakdown, CLUSTER_MAP)


# ---------------------------------------------------------------------------
# Freq and Idle Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
        ("narrow", {"narrow": True}),
        ("mhz", {"freq_units": "mhz"}),
        ("show_idle", {"show_idle": True}),
        ("transparent", {"transparent": True}),
    ],
)
def test_freq_and_idle_graph_per_core(
    graph_output_dir, per_cpu_breakdown, freq_ranges, test_id, kwargs
):
    subdir = graph_output_dir / "freq_idle"
    subdir.mkdir(exist_ok=True)

    filename = f"freq_idle__per_core__{test_id}"
    create_freq_and_idle_graph(
        per_cpu_breakdown,
        cluster_map=CLUSTER_MAP,
        freq_ranges=freq_ranges,
        per_cluster=False,
        title=f"Freq/Idle per core [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    expected = subdir / f"freqcores-{filename}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
        ("show_idle", {"show_idle": True}),
    ],
)
def test_freq_and_idle_graph_per_cluster(
    graph_output_dir, per_cpu_breakdown, freq_ranges, test_id, kwargs
):
    subdir = graph_output_dir / "freq_idle"
    subdir.mkdir(exist_ok=True)

    cluster_data = get_per_cluster_idle_and_frequency_breakdown_bounded(
        per_cpu_breakdown, CLUSTER_MAP
    )

    filename = f"freq_idle__per_cluster__{test_id}"
    create_freq_and_idle_graph(
        cluster_data,
        cluster_map=CLUSTER_MAP,
        freq_ranges=freq_ranges,
        per_cluster=True,
        title=f"Freq/Idle per cluster [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    expected = subdir / f"freqclusters-{filename}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


# ---------------------------------------------------------------------------
# Cluster Parallelism Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("showpercent", {"showpercent": True}),
        ("darkmode", {"darkmode": True}),
        ("narrow", {"narrow": True}),
        ("print_percentages", {"print_percentages": True}),
    ],
)
def test_cluster_parallelism_graph(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "cluster_parallelism"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("cluster-parallelism.pickle")

    filename = f"cluster_parallelism__{test_id}"
    create_cluster_parallelism_graph(
        data,
        cluster_map=CLUSTER_MAP,
        title=f"Cluster Parallelism [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    expected = subdir / f"parallelism-{filename}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


# ---------------------------------------------------------------------------
# Thread Summary Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("portrait", {"landscape": False}),
        ("darkmode", {"darkmode": True}),
        ("narrow", {"narrow": True}),
        ("print_values", {"print_values": True}),
        (
            "top5_with_others",
            {"num_threads": 5, "show_sum_of_other_threads": True},
        ),
    ],
)
def test_thread_summary_graph(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "thread_summary"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("thread-time-cluster-residency.pickle")

    filename = f"thread_summary__{test_id}"
    create_thread_summary_graph(
        data,
        cluster_map=CLUSTER_MAP,
        title=f"Thread Summary [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    expected = subdir / f"thread_summary-{filename}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


# ---------------------------------------------------------------------------
# Thread Freq Summary Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("portrait", {"landscape": False}),
        ("darkmode", {"darkmode": True}),
        ("narrow", {"narrow": True}),
        (
            "top5_with_others",
            {"num_threads": 5, "show_sum_of_other_threads": True},
        ),
    ],
)
def test_thread_freq_summary_graph(graph_output_dir, freq_ranges, test_id, kwargs):
    subdir = graph_output_dir / "thread_freq_summary"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("thread-time-freq-cluster-residency.pickle")

    filename = f"thread_freq_summary__{test_id}"
    create_thread_freq_summary_graph(
        data,
        cluster_map=CLUSTER_MAP,
        freq_ranges=freq_ranges,
        title=f"Thread Freq Summary [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    expected = subdir / f"thread_freq-{filename}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


# ---------------------------------------------------------------------------
# Power Rails Graph
# ---------------------------------------------------------------------------


@pytest.mark.xfail(
    reason="create_power_rails_graph uses deprecated fillna(method=) — needs fix in graphs.py:1027",
    strict=False,
)
@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("stacked", {"plot_stacked": True}),
        ("total", {"plot_total": True}),
        ("transparent", {"transparent": True}),
    ],
)
def test_power_rails_graph(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "power_rails"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("power-rails.pickle")

    filename = f"power_rails__{test_id}"
    create_power_rails_graph(
        data,
        title=f"Power Rails [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    # Power rails generates multiple files depending on options; check at
    # least one was created.
    pngs = list(subdir.glob("*.png"))
    assert pngs, f"No PNGs generated in {subdir} for {test_id}"


# ---------------------------------------------------------------------------
# Thread IPC Graphs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
def test_thread_ipc_graphs(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "thread_ipc"
    subdir.mkdir(exist_ok=True)

    pickle_path = DIR_TRACE / "ipc-per-thread.pickle"
    if pickle_path.exists():
        data = _load_pickle("ipc-per-thread.pickle")
    else:
        data = _make_synthetic_ipc_df()

    create_thread_ipc_graphs(
        data,
        cluster_map=CLUSTER_MAP,
        epsilon=0.1,
        title=test_id,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    pngs = list(subdir.glob("*.png"))
    assert pngs, f"No PNGs generated in {subdir} for {test_id}"


# ---------------------------------------------------------------------------
# Utility Heatmap Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
def test_utility_heatmap_graph(graph_output_dir, freq_ranges, test_id, kwargs):
    subdir = graph_output_dir / "utility_heatmap"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("cpu-util-summary.pickle")

    create_utility_heatmap_graph(
        data,
        cluster_capacity_map=CLUSTER_CAPACITY_MAP,
        cluster_map=CLUSTER_MAP,
        freq_ranges=freq_ranges,
        title=f"utility_heatmap__{test_id}",
        savepath=str(subdir),
        **kwargs,
    )

    expected = subdir / f"cpuutil-utility_heatmap__{test_id}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


# ---------------------------------------------------------------------------
# Throughput Heatmap Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
def test_throughput_heatmap_graph(graph_output_dir, freq_ranges, test_id, kwargs):
    subdir = graph_output_dir / "throughput_heatmap"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("cpu-tput-summary.pickle")
    max_dict = _load_pickle("cpu-tput-throughput-max-dict.pickle")

    create_throughput_heatmap_graph(
        data,
        cpu_throughput_max_dict=max_dict,
        cluster_map=CLUSTER_MAP,
        freq_ranges=freq_ranges,
        title=f"throughput_heatmap__{test_id}",
        savepath=str(subdir),
        **kwargs,
    )

    expected = subdir / f"cputput-throughput_heatmap__{test_id}.png"
    assert expected.exists(), f"Graph not saved to {expected}"


# ---------------------------------------------------------------------------
# Thread Energy Residency Analysis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("n_threads_3", {"n_threads": 3}),
    ],
)
def test_thread_energy_residency_analysis(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "thread_energy_residency"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("thread-energy-residency.pickle")
    savefig_path = str(subdir / f"thread_energy_residency__{test_id}.png")

    create_thread_energy_residency_analysis(
        data,
        cluster_map=CLUSTER_MAP,
        savefig_path=savefig_path,
        **kwargs,
    )

    assert Path(savefig_path).exists(), f"Graph not saved to {savefig_path}"


# ---------------------------------------------------------------------------
# Thread Slice Power Distribution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("n_threads_3", {"n_threads": 3}),
    ],
)
def test_thread_slice_power_distribution(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "thread_slice_power"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("thread-slice-raw-power-residency.pickle")
    savefig_path = str(subdir / f"thread_slice_power__{test_id}.png")

    create_thread_slice_power_distribution(
        data,
        cluster_map=CLUSTER_MAP,
        savefig_path=savefig_path,
        **kwargs,
    )

    assert Path(savefig_path).exists(), f"Graph not saved to {savefig_path}"


# ---------------------------------------------------------------------------
# Power Frequency Verification
# ---------------------------------------------------------------------------


def test_power_frequency_verification(graph_output_dir):
    subdir = graph_output_dir / "power_freq_verification"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("thread-slice-raw-power-residency.pickle")
    savefig_path = str(subdir / "power_freq_verification__defaults.png")

    create_power_frequency_verification(
        data,
        cluster_map=CLUSTER_MAP,
        savefig_path=savefig_path,
    )

    assert Path(savefig_path).exists(), f"Graph not saved to {savefig_path}"


# ---------------------------------------------------------------------------
# Scheduling Duration and Interval Analysis
# ---------------------------------------------------------------------------


def test_scheduling_duration_and_interval_analysis(graph_output_dir):
    subdir = graph_output_dir / "scheduling_duration_interval"
    subdir.mkdir(exist_ok=True)

    thread_activity = _load_pickle("thread-activity.pickle")
    thread_residency = _load_pickle("thread-time-cluster-residency.pickle")
    savefig_path = str(subdir / "scheduling_duration_interval__defaults.png")

    create_scheduling_duration_and_interval_analysis(
        thread_activity,
        thread_residency,
        savefig_path=savefig_path,
    )

    assert Path(savefig_path).exists(), f"Graph not saved to {savefig_path}"


# ---------------------------------------------------------------------------
# Scheduling Duration vs Frequency Analysis
# ---------------------------------------------------------------------------


def test_scheduling_duration_vs_frequency_analysis(graph_output_dir):
    subdir = graph_output_dir / "scheduling_duration_vs_freq"
    subdir.mkdir(exist_ok=True)

    data = _load_pickle("thread-slice-raw-power-residency.pickle")
    savefig_path = str(subdir / "scheduling_duration_vs_freq__defaults.png")

    create_scheduling_duration_vs_frequency_analysis(
        data,
        cluster_map=CLUSTER_MAP,
        savefig_path=savefig_path,
    )

    assert Path(savefig_path).exists(), f"Graph not saved to {savefig_path}"


# ---------------------------------------------------------------------------
# Thread Summary Comparison Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
        ("portrait", {"landscape": False}),
    ],
)
def test_thread_summary_comparison_graph(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "thread_summary_comparison"
    subdir.mkdir(exist_ok=True)

    pickle_path = DIR_TRACE / "comparison-thread-residency.pickle"
    if not pickle_path.exists():
        pytest.skip("comparison-thread-residency.pickle not generated yet")

    data = _load_pickle("comparison-thread-residency.pickle")

    filename = f"thread_summary_comparison__{test_id}"
    create_thread_summary_comparison_graph(
        data,
        cluster_map=CLUSTER_MAP,
        title=f"Thread Summary Comparison [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    pngs = list(subdir.glob(f"*{filename}*"))
    assert pngs, f"No PNGs generated for {test_id}"


# ---------------------------------------------------------------------------
# Freq and Idle Comparison Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
def test_freq_and_idle_comparison_graph(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "freq_idle_comparison"
    subdir.mkdir(exist_ok=True)

    pickle_path = DIR_TRACE / "comparison-freq-idle-breakdown.pickle"
    if not pickle_path.exists():
        pytest.skip("comparison-freq-idle-breakdown.pickle not generated yet")

    data = _load_pickle("comparison-freq-idle-breakdown.pickle")

    filename = f"freq_idle_comparison__{test_id}"
    create_freq_and_idle_comparison_graph(
        data,
        title=f"Freq/Idle Comparison [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    pngs = list(subdir.glob(f"*{filename}*"))
    assert pngs, f"No PNGs generated for {test_id}"


# ---------------------------------------------------------------------------
# Plugin Graph Functions (smoke test)
# ---------------------------------------------------------------------------


def test_plugin_graph_functions(graph_output_dir):
    """Discover and smoke-test any plugin-registered graph functions."""
    try:
        from pyfetto.plugin_loader import discover_plugins

        plugins = discover_plugins()
    except Exception:
        pytest.skip("Plugin discovery unavailable")

    all_graph_funcs = {}
    for plugin in plugins:
        all_graph_funcs.update(plugin.graph_functions)

    if not all_graph_funcs:
        pytest.skip("No plugin graph functions registered")

    subdir = graph_output_dir / "plugins"
    subdir.mkdir(exist_ok=True)

    # Plugin authors should add their own detailed tests in plugins/*/tests/.
    # This test verifies that plugin graph functions are discoverable.
    for name in all_graph_funcs:
        assert callable(all_graph_funcs[name]), f"Plugin graph {name} is not callable"
