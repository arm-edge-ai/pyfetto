# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Synthetic graph contracts and opt-in PNG gallery tests.

Synthetic contracts run as ordinary unit tests. The visual gallery renders
graph types with parameter variations for A/B comparison across branches.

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

from tests.graph_output import validated_graph_output

from pyfetto.graphs import (
    create_cluster_parallelism_graph,
    create_cpu_util_timeline_per_core_graph,
    create_cpu_util_timeline_per_thread_graph,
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

DIR_TRACE = Path(__file__).parent / "traces"

# Generic cluster map matching the test traces (3-cluster ARM big.LITTLE layout).
CLUSTER_MAP = {"A520": [0, 1, 2, 3], "A720": [4, 5, 6], "X4": [7]}

# Approximate capacity values per cluster (for utility heatmap).
CLUSTER_CAPACITY_MAP = {"A520": 158, "A720": 420, "X4": 580}


# Helpers


def _load_pickle(name: str):
    path = DIR_TRACE / name
    with open(path, "rb") as f:
        return pickle.load(f)


def _derive_freq_ranges_mhz(breakdown_df: pd.DataFrame, cluster_map: dict) -> list:
    """Derive (min_mhz, max_mhz) per cluster from per-cpu breakdown data."""
    cpu_to_cluster = {}
    for cluster_name, cpus in cluster_map.items():
        for cpu in cpus:
            cpu_to_cluster[cpu] = cluster_name

    freq_data = breakdown_df[breakdown_df["name"] == "cpufreq_khz"].copy()
    freq_data = freq_data[freq_data["value"] > 0]  # exclude unknown freq
    freq_data["cluster"] = freq_data["cpu_id"].map(cpu_to_cluster)
    ranges = []
    for cluster_name in cluster_map:
        cluster_freqs = freq_data[freq_data["cluster"] == cluster_name]["value"] / 1000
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


# Fixtures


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
def freq_ranges_mhz(per_cpu_breakdown):
    return _derive_freq_ranges_mhz(per_cpu_breakdown, CLUSTER_MAP)


# CPU Utilisation Graph


def _core_utilisation_timeline(utilisation_perc: float = 50.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "cpu": [0],
            "cluster": ["P-core"],
            "time_ms": [0.0],
            "cpu_utilisation_perc": [utilisation_perc],
        }
    )


def _thread_utilisation_timeline(utilisation_perc: float = 50.0) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "thread_label": ["worker"],
            "cluster": ["P-core"],
            "time_ms": [0.0],
            "cpu_utilisation_perc": [utilisation_perc],
        }
    )


@pytest.mark.parametrize(
    ("graph_function", "timeline", "missing_column", "message"),
    [
        (
            create_cpu_util_timeline_per_core_graph,
            _core_utilisation_timeline(),
            "cpu",
            "Per-core CPU utilisation data is missing columns: cpu",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            _thread_utilisation_timeline(),
            "thread_label",
            "Per-thread CPU utilisation data is missing columns: thread_label",
        ),
    ],
)
def test_cpu_utilisation_graphs_validate_columns(
    graph_function, timeline, missing_column, message
):
    with pytest.raises(ValueError, match=message):
        graph_function(timeline.drop(columns=missing_column), hide_plot=True)


@pytest.mark.parametrize(
    ("graph_function", "timeline_factory"),
    [
        (create_cpu_util_timeline_per_core_graph, _core_utilisation_timeline),
        (create_cpu_util_timeline_per_thread_graph, _thread_utilisation_timeline),
    ],
)
@pytest.mark.parametrize("utilisation_perc", [0.0, 50.0, 100.0])
def test_single_window_cpu_utilisation_is_visible(
    monkeypatch, graph_function, timeline_factory, utilisation_perc
):
    monkeypatch.setattr(plt, "show", lambda: None)

    graph_function(timeline_factory(utilisation_perc), hide_plot=False)

    line = plt.gcf().axes[0].lines[0]
    assert line.get_drawstyle() == "default"
    assert line.get_marker() == "o"
    assert line.get_ydata().tolist() == [utilisation_perc]
    lower, upper = line.axes.get_ylim()
    assert lower < utilisation_perc < upper


@pytest.mark.parametrize(
    ("graph_function", "timeline"),
    [
        (create_cpu_util_timeline_per_core_graph, _core_utilisation_timeline()),
        (create_cpu_util_timeline_per_thread_graph, _thread_utilisation_timeline()),
    ],
)
def test_cpu_utilisation_graphs_can_hide_markers(
    monkeypatch,
    graph_function,
    timeline,
):
    monkeypatch.setattr(plt, "show", lambda: None)

    graph_function(timeline, hide_plot=False, show_markers=False)

    line = plt.gcf().axes[0].lines[0]
    assert line.get_drawstyle() == "default"
    assert line.get_marker() == "None"


@pytest.mark.parametrize(
    ("graph_function", "identity_column", "time_ms", "value_ms", "expected"),
    [
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [0.0, 10_000.0],
            1_234.0,
            "1,234",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [0.0, 10_000.0],
            1_234.0,
            "1,234",
        ),
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [0.0, 0.5],
            0.1,
            "0.1",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [0.0, 0.5],
            0.1,
            "0.1",
        ),
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [0.0, 1.0],
            0.2,
            "0.2",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [0.0, 1.0],
            0.2,
            "0.2",
        ),
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [0.0, 1.66],
            0.25,
            "0.25",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [0.0, 1.66],
            0.25,
            "0.25",
        ),
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [0.0, 0.05],
            0.01,
            "0.01",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [0.0, 0.05],
            0.01,
            "0.01",
        ),
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [0.0, 0.005],
            0.001,
            "0.001",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [0.0, 0.005],
            0.001,
            "0.001",
        ),
        (
            create_cpu_util_timeline_per_core_graph,
            "cpu",
            [1_234.0, 1_234.5],
            1_234.1,
            "1,234.1",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            "thread_label",
            [1_234.0, 1_234.5],
            1_234.1,
            "1,234.1",
        ),
    ],
)
def test_cpu_utilisation_graphs_format_millisecond_ticks(
    monkeypatch, graph_function, identity_column, time_ms, value_ms, expected
):
    monkeypatch.setattr(plt, "show", lambda: None)
    timeline = pd.DataFrame(
        {
            identity_column: [0, 0]
            if identity_column == "cpu"
            else ["worker", "worker"],
            "time_ms": time_ms,
            "cpu_utilisation_perc": [25.0, 75.0],
        }
    )

    graph_function(timeline, hide_plot=False)

    axis = plt.gcf().axes[0]
    formatter = axis.xaxis.get_major_formatter()
    assert formatter(value_ms, 0) == expected
    tick_labels = [formatter(value, 0) for value in axis.get_xticks()]
    assert len(tick_labels) == len(set(tick_labels))
    numeric_tick_labels = [float(label.replace(",", "")) for label in tick_labels]
    assert numeric_tick_labels == pytest.approx(axis.get_xticks())


@pytest.mark.parametrize(
    ("graph_function", "timeline", "prefix"),
    [
        (
            create_cpu_util_timeline_per_core_graph,
            pd.DataFrame(
                {
                    "cpu": [0, 4],
                    "cluster": ["P-core", "E-core"],
                    "time_ms": [0.0, 0.0],
                    "cpu_utilisation_perc": [25.0, 75.0],
                }
            ),
            "cpuutil-cores",
        ),
        (
            create_cpu_util_timeline_per_thread_graph,
            pd.DataFrame(
                {
                    "thread_label": ["worker-p", "worker-e"],
                    "cluster": ["P-core", "E-core"],
                    "time_ms": [0.0, 0.0],
                    "cpu_utilisation_perc": [25.0, 75.0],
                }
            ),
            "cpuutil-threads",
        ),
    ],
)
def test_cpu_utilisation_graphs_split_clusters_and_save_filename(
    monkeypatch, tmp_path, graph_function, timeline, prefix
):
    monkeypatch.setattr(plt, "show", lambda: None)

    graph_function(
        timeline,
        title="Timeline",
        filename="custom-name",
        savepath=str(tmp_path),
        hide_plot=False,
    )

    assert [axis.get_title() for axis in plt.gcf().axes] == [
        "Timeline - P-core",
        "Timeline - E-core",
    ]
    assert (tmp_path / f"{prefix}-custom-name.png").exists()


def test_thread_cpu_utilisation_scales_to_cluster_capacity(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)

    create_cpu_util_timeline_per_thread_graph(
        _thread_utilisation_timeline(200.0),
        hide_plot=False,
    )

    lower, upper = plt.gcf().axes[0].get_ylim()
    assert lower < 0
    assert upper > 200


def test_thread_cpu_utilisation_limits_threads_by_total_busy_time(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    timeline = pd.DataFrame(
        {
            "thread_label": ["bursty", "steady", "busy", "bursty", "steady", "busy"],
            "time_ms": [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],
            "cpu_utilisation_perc": [90.0, 40.0, 30.0, 0.0, 40.0, 30.0],
            "busy_dur_ms": [9.0, 4.0, 6.0, 0.0, 4.0, 6.0],
        }
    )

    create_cpu_util_timeline_per_thread_graph(
        timeline,
        num_threads=2,
        hide_plot=False,
    )

    lines_by_thread = {
        line.get_label(): line.get_ydata().tolist() for line in plt.gcf().axes[0].lines
    }
    assert lines_by_thread == {
        "bursty": [90.0, 0.0],
        "busy": [30.0, 30.0],
    }


def test_thread_cpu_utilisation_limit_is_global_across_clusters(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    timeline = pd.DataFrame(
        {
            "thread_label": ["p-top", "p-low", "e-top", "e-low"],
            "cluster": ["P-core", "P-core", "E-core", "E-core"],
            "time_ms": [0.0, 0.0, 0.0, 0.0],
            "cpu_utilisation_perc": [80.0, 10.0, 70.0, 60.0],
            "busy_dur_ms": [8.0, 1.0, 7.0, 6.0],
        }
    )

    create_cpu_util_timeline_per_thread_graph(
        timeline,
        num_threads=2,
        hide_plot=False,
    )

    plotted_threads = {
        line.get_label() for axis in plt.gcf().axes for line in axis.lines
    }
    assert plotted_threads == {"p-top", "e-top"}


def test_thread_cpu_utilisation_requires_busy_time_only_when_truncated(monkeypatch):
    monkeypatch.setattr(plt, "show", lambda: None)
    timeline = pd.DataFrame(
        {
            "thread_label": ["worker-a", "worker-b"],
            "time_ms": [0.0, 0.0],
            "cpu_utilisation_perc": [50.0, 25.0],
        }
    )

    create_cpu_util_timeline_per_thread_graph(
        timeline,
        num_threads=2,
        hide_plot=False,
    )

    with pytest.raises(ValueError, match="requires busy_dur_ms"):
        create_cpu_util_timeline_per_thread_graph(
            timeline,
            num_threads=1,
            hide_plot=False,
        )


def test_thread_cpu_utilisation_rejects_non_positive_limit(caplog):
    figures_before = set(plt.get_fignums())

    create_cpu_util_timeline_per_thread_graph(
        _thread_utilisation_timeline(),
        num_threads=0,
        hide_plot=True,
    )

    assert set(plt.get_fignums()) == figures_before
    assert "num_threads must be greater than zero" in caplog.text


@pytest.mark.parametrize(
    ("graph_function", "timeline"),
    [
        (create_cpu_util_timeline_per_core_graph, _core_utilisation_timeline()),
        (create_cpu_util_timeline_per_thread_graph, _thread_utilisation_timeline()),
    ],
)
def test_cpu_utilisation_graphs_reserve_a_bounded_legend_column(
    monkeypatch, graph_function, timeline
):
    monkeypatch.setattr(plt, "show", lambda: None)

    graph_function(timeline, hide_plot=False)

    axis = plt.gcf().axes[0]
    legend = axis.get_legend()
    assert axis.get_position().width == pytest.approx(2 / 3)
    assert legend is not None
    assert legend.get_window_extent().x0 > axis.get_window_extent().x1


@pytest.mark.parametrize(
    ("graph_function", "timeline"),
    [
        (create_cpu_util_timeline_per_core_graph, _core_utilisation_timeline()),
        (create_cpu_util_timeline_per_thread_graph, _thread_utilisation_timeline()),
    ],
)
@pytest.mark.parametrize("plot_area_ratio", [0.5, 0.8])
def test_cpu_utilisation_graphs_accept_plot_area_ratio(
    monkeypatch, graph_function, timeline, plot_area_ratio
):
    monkeypatch.setattr(plt, "show", lambda: None)

    graph_function(
        timeline,
        hide_plot=False,
        plot_area_ratio=plot_area_ratio,
    )

    assert plt.gcf().axes[0].get_position().width == pytest.approx(plot_area_ratio)


@pytest.mark.parametrize(
    ("graph_function", "timeline"),
    [
        (create_cpu_util_timeline_per_core_graph, _core_utilisation_timeline()),
        (create_cpu_util_timeline_per_thread_graph, _thread_utilisation_timeline()),
    ],
)
@pytest.mark.parametrize("plot_area_ratio", [0.0, 1.0, -0.1, 1.1])
def test_cpu_utilisation_graphs_reject_invalid_plot_area_ratio(
    graph_function, timeline, plot_area_ratio
):
    with pytest.raises(ValueError, match="plot_area_ratio"):
        graph_function(timeline, plot_area_ratio=plot_area_ratio)


@pytest.mark.parametrize(
    ("graph_function", "timeline"),
    [
        (create_cpu_util_timeline_per_core_graph, _core_utilisation_timeline()),
        (create_cpu_util_timeline_per_thread_graph, _thread_utilisation_timeline()),
    ],
)
def test_hidden_cpu_utilisation_graphs_close_figures(graph_function, timeline):
    figures_before = set(plt.get_fignums())

    graph_function(timeline, hide_plot=True)

    assert set(plt.get_fignums()) == figures_before


# Freq and Idle Graph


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
@pytest.mark.visual
def test_freq_and_idle_graph_per_core(
    graph_output_dir, tmp_path, per_cpu_breakdown, freq_ranges_mhz, test_id, kwargs
):
    destination = graph_output_dir / "freq_idle"

    filename = f"freq_idle__per_core__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"freqcores-{filename}.png"],
    ) as subdir:
        create_freq_and_idle_graph(
            per_cpu_breakdown,
            cluster_map=CLUSTER_MAP,
            freq_ranges_mhz=freq_ranges_mhz,
            per_cluster=False,
            title=f"Freq/Idle per core [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
        ("show_idle", {"show_idle": True}),
    ],
)
@pytest.mark.visual
def test_freq_and_idle_graph_per_cluster(
    graph_output_dir, tmp_path, per_cpu_breakdown, freq_ranges_mhz, test_id, kwargs
):
    destination = graph_output_dir / "freq_idle"

    cluster_data = get_per_cluster_idle_and_frequency_breakdown_bounded(
        per_cpu_breakdown, CLUSTER_MAP
    )

    filename = f"freq_idle__per_cluster__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"freqclusters-{filename}.png"],
    ) as subdir:
        create_freq_and_idle_graph(
            cluster_data,
            cluster_map=CLUSTER_MAP,
            freq_ranges_mhz=freq_ranges_mhz,
            per_cluster=True,
            title=f"Freq/Idle per cluster [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Freq and Idle Graph -- Suspend (synthetic data)

# No test traces contain suspend events, so these use synthetic data.
# TODO: replace with real trace data once a suspend trace is available.

SUSPEND_CLUSTER_MAP = {
    "Cortex-A55": [0, 1, 2, 3],
    "Cortex-A78": [4, 5],
    "Cortex-X1": [6, 7],
}
SUSPEND_FREQ_RANGES_MHZ = [(1200, 1800), (2000, 2400), (2500, 3000)]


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
        for freq_khz in freqs[cpu]:
            rows.append(
                {
                    "name": "cpufreq_khz",
                    "value": freq_khz,
                    "dur_ns": 5.0 * 1e9,
                    "cpu_id": cpu,
                }
            )
        rows.append({"name": "cpuidle", "value": 1, "dur_ns": 1.5 * 1e9, "cpu_id": cpu})
        rows.append({"name": "cpuidle", "value": 2, "dur_ns": 0.8 * 1e9, "cpu_id": cpu})
        rows.append({"name": "suspend", "value": 0, "dur_ns": 2.0 * 1e9, "cpu_id": cpu})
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
@pytest.mark.visual
def test_freq_and_idle_graph_suspend(graph_output_dir, tmp_path, test_id, kwargs):
    destination = graph_output_dir / "freq_idle"

    data = _make_suspend_data()
    filename = f"freq_idle__per_core__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"freqcores-{filename}.png"],
    ) as subdir:
        create_freq_and_idle_graph(
            data,
            cluster_map=SUSPEND_CLUSTER_MAP,
            freq_ranges_mhz=SUSPEND_FREQ_RANGES_MHZ,
            per_cluster=False,
            title=f"Freq/Idle per core [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Cluster Parallelism Graph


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
@pytest.mark.visual
def test_cluster_parallelism_graph(graph_output_dir, tmp_path, test_id, kwargs):
    destination = graph_output_dir / "cluster_parallelism"

    data = _load_pickle("cluster-parallelism.pickle")

    filename = f"cluster_parallelism__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"parallelism-{filename}.png"],
    ) as subdir:
        create_cluster_parallelism_graph(
            data,
            cluster_map=CLUSTER_MAP,
            title=f"Cluster Parallelism [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Thread Summary Graph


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
@pytest.mark.visual
def test_thread_summary_graph(graph_output_dir, tmp_path, test_id, kwargs):
    destination = graph_output_dir / "thread_summary"

    data = _load_pickle("thread-time-cluster-residency.pickle")

    filename = f"thread_summary__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"thread_summary-{filename}.png"],
    ) as subdir:
        create_thread_summary_graph(
            data,
            cluster_map=CLUSTER_MAP,
            title=f"Thread Summary [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Process Summary Graph (per_process=True)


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
@pytest.mark.visual
def test_process_summary_graph(graph_output_dir, tmp_path, test_id, kwargs):
    from pyfetto.perfetto_parser.thread import aggregate_threads_by_process

    destination = graph_output_dir / "process_summary"

    thread_data = _load_pickle("thread-time-cluster-residency.pickle")
    process_data = aggregate_threads_by_process(thread_data, CLUSTER_MAP)

    filename = f"process_summary__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"process_summary-{filename}.png"],
    ) as subdir:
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


# Thread Freq Summary Graph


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
@pytest.mark.visual
def test_thread_freq_summary_graph(
    graph_output_dir, tmp_path, freq_ranges_mhz, test_id, kwargs
):
    destination = graph_output_dir / "thread_freq_summary"

    data = _load_pickle("thread-time-freq-cluster-residency.pickle")

    filename = f"thread_freq_summary__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"thread_freq-{filename}.png"],
    ) as subdir:
        create_thread_freq_summary_graph(
            data,
            cluster_map=CLUSTER_MAP,
            freq_ranges_mhz=freq_ranges_mhz,
            title=f"Thread Freq Summary [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Utility Heatmap Graph


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
@pytest.mark.visual
def test_utility_heatmap_graph(
    graph_output_dir, tmp_path, freq_ranges_mhz, test_id, kwargs
):
    destination = graph_output_dir / "utility_heatmap"

    data = _load_pickle("cpu-util-summary.pickle")

    filename = f"utility_heatmap__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"cpuutil-{filename}.png"],
    ) as subdir:
        create_utility_heatmap_graph(
            data,
            cluster_capacity_map=CLUSTER_CAPACITY_MAP,
            cluster_map=CLUSTER_MAP,
            freq_ranges_mhz=freq_ranges_mhz,
            title=f"CPU Utility Heatmap [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            **kwargs,
        )


# Throughput Heatmap Graph


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
@pytest.mark.visual
def test_throughput_heatmap_graph(
    graph_output_dir, tmp_path, freq_ranges_mhz, test_id, kwargs
):
    destination = graph_output_dir / "throughput_heatmap"

    data = _load_pickle("cpu-tput-summary.pickle")
    max_dict = _load_pickle("cpu-tput-throughput-max-dict.pickle")

    filename = f"throughput_heatmap__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"cputput-{filename}.png"],
    ) as subdir:
        create_throughput_heatmap_graph(
            data,
            cpu_throughput_max_dict=max_dict,
            cluster_map=CLUSTER_MAP,
            freq_ranges_mhz=freq_ranges_mhz,
            title=f"CPU Throughput Heatmap [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            **kwargs,
        )


# Thread Summary Comparison Graph


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
        ("portrait", {"landscape": False}),
    ],
)
@pytest.mark.visual
def test_thread_summary_comparison_graph(graph_output_dir, tmp_path, test_id, kwargs):
    destination = graph_output_dir / "thread_summary_comparison"

    pickle_path = DIR_TRACE / "comparison-thread-residency.pickle"
    if not pickle_path.exists():
        pytest.skip("comparison-thread-residency.pickle not generated yet")

    data = _load_pickle("comparison-thread-residency.pickle")

    filename = f"thread_summary_comparison__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"thread_comparison-{filename}.png"],
    ) as subdir:
        create_thread_summary_comparison_graph(
            data,
            cluster_map=CLUSTER_MAP,
            title=f"Thread Summary Comparison [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Freq and Idle Comparison Graph


@pytest.mark.parametrize(
    ("test_id", "kwargs"),
    [
        ("defaults", {}),
        ("darkmode", {"darkmode": True}),
    ],
)
@pytest.mark.visual
def test_freq_and_idle_comparison_graph(graph_output_dir, tmp_path, test_id, kwargs):
    destination = graph_output_dir / "freq_idle_comparison"

    pickle_path = DIR_TRACE / "comparison-freq-idle-breakdown.pickle"
    if not pickle_path.exists():
        pytest.skip("comparison-freq-idle-breakdown.pickle not generated yet")

    data = _load_pickle("comparison-freq-idle-breakdown.pickle")

    filename = f"freq_idle_comparison__{test_id}"
    with validated_graph_output(
        destination=destination,
        staging_dir=tmp_path / "rendered",
        expected_names=[f"freq_comparison-{filename}.png"],
    ) as subdir:
        create_freq_and_idle_comparison_graph(
            data,
            title=f"Freq/Idle Comparison [{test_id}]",
            filename=filename,
            savepath=str(subdir),
            hide_plot=True,
            **kwargs,
        )


# Plugin Graph Functions (smoke test)


@pytest.mark.visual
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
