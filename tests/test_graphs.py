# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Visual regression tests for all graph creation functions.

Renders every graph type with meaningful parameter variations, saving PNGs
to tests/graph_output/<branch>/ for A/B comparison across branches.

See tests/README.md for usage and the A/B comparison workflow.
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
    create_thread_freq_summary_graph,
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
    freq_data = freq_data[freq_data["value"] > 0]  # exclude unknown freq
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
        ("unknown_freq", {"show_unknown_freq": True}),
        ("unknown_freq_idle", {"show_unknown_freq": True, "show_idle": True}),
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
# Freq and Idle Graph — Suspend (synthetic data)
# ---------------------------------------------------------------------------

# No test traces contain suspend events, so these use synthetic data.
# TODO: replace with real trace data once a suspend trace is available.

SUSPEND_CLUSTER_MAP = {
    "Cortex-A55": [0, 1, 2, 3],
    "Cortex-A78": [4, 5],
    "Cortex-X1": [6, 7],
}
SUSPEND_FREQ_RANGES = [(1200, 1800), (2000, 2400), (2500, 3000)]


def _make_suspend_data():
    """Build synthetic per-cpu freq+idle+suspend data."""
    freqs = {
        0: [1800000, 1200000],
        1: [1800000, 1200000],
        2: [1800000, 1200000],
        3: [1800000, 1200000],
        4: [2400000, 2000000],
        5: [2400000, 2000000],
        6: [3000000, 2500000],
        7: [3000000, 2500000],
    }
    rows = []
    for cpu in range(8):
        for freq in freqs[cpu]:
            rows.append({"name": "cpufreq", "value": freq, "dur_s": 5.0, "cpu_id": cpu})
        rows.append({"name": "cpuidle", "value": 1, "dur_s": 1.5, "cpu_id": cpu})
        rows.append({"name": "cpuidle", "value": 2, "dur_s": 0.8, "cpu_id": cpu})
        rows.append({"name": "suspend", "value": 0, "dur_s": 2.0, "cpu_id": cpu})
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("suspend_default", {"show_idle": True, "show_suspend": True}),
        (
            "suspend_darkmode",
            {"show_idle": True, "show_suspend": True, "darkmode": True},
        ),
        ("suspend_no_idle", {"show_idle": False, "show_suspend": True}),
    ],
)
def test_freq_and_idle_graph_suspend(graph_output_dir, test_id, kwargs):
    subdir = graph_output_dir / "freq_idle"
    subdir.mkdir(exist_ok=True)

    data = _make_suspend_data()
    filename = f"freq_idle__per_core__{test_id}"
    create_freq_and_idle_graph(
        data,
        cluster_map=SUSPEND_CLUSTER_MAP,
        freq_ranges=SUSPEND_FREQ_RANGES,
        per_cluster=False,
        title=f"Freq/Idle per core [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        **kwargs,
    )

    expected = subdir / f"freqcores-{filename}.png"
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
# Process Summary Graph (per_process=True)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("portrait", {"landscape": False}),
        ("darkmode", {"darkmode": True}),
        (
            "top5_with_others",
            {"num_threads": 5, "show_sum_of_other_threads": True},
        ),
    ],
)
def test_process_summary_graph(graph_output_dir, test_id, kwargs):
    from pyfetto.perfetto_parser.thread import aggregate_threads_by_process

    subdir = graph_output_dir / "process_summary"
    subdir.mkdir(exist_ok=True)

    thread_data = _load_pickle("thread-time-cluster-residency.pickle")
    process_data = aggregate_threads_by_process(thread_data, CLUSTER_MAP)

    filename = f"process_summary__{test_id}"
    create_thread_summary_graph(
        process_data,
        cluster_map=CLUSTER_MAP,
        title=f"Process Summary [{test_id}]",
        filename=filename,
        savepath=str(subdir),
        hide_plot=True,
        per_process=True,
        **kwargs,
    )

    expected = subdir / f"process_summary-{filename}.png"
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
        ("unknown_freq", {"show_unknown_freq": True}),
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
