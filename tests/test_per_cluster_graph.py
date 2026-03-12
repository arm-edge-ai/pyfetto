# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for create_freq_and_idle_graph with per_cluster=True."""

import matplotlib
import pandas as pd

matplotlib.use("Agg")

from pyfetto.graphs.graphs import create_freq_and_idle_graph
from pyfetto.perfetto_parser.complex import (
    get_per_cluster_idle_and_frequency_breakdown_bounded,
)

CLUSTER_MAP = {
    "Cortex-A55": [0, 1, 2, 3],
    "Cortex-A78": [4, 5],
    "Cortex-X1": [6, 7],
}

FREQ_RANGES = [(1200, 1800), (2000, 2400), (2500, 3000)]


def _make_per_cpu_data(cpu_ids):
    """Build synthetic per-cpu freq+idle data for the given CPU IDs."""
    freqs = {
        0: [1800000, 1200000],
        1: [1800000, 1200000],
        4: [2400000, 2000000],
        5: [2400000, 2000000],
        6: [3000000, 2500000],
        7: [3000000, 2500000],
    }
    rows = []
    for cpu in cpu_ids:
        for freq in freqs[cpu]:
            rows.append({"name": "cpufreq", "value": freq, "dur_s": 5.0, "cpu_id": cpu})
        rows.append({"name": "cpuidle", "value": 1, "dur_s": 1.0, "cpu_id": cpu})
    return pd.DataFrame(rows)


def test_per_cluster_all_clusters_present():
    """per_cluster=True works when all clusters have data."""
    per_cpu = _make_per_cpu_data([0, 1, 4, 5, 6, 7])
    breakdown = get_per_cluster_idle_and_frequency_breakdown_bounded(
        per_cpu, CLUSTER_MAP
    )
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges=FREQ_RANGES,
        per_cluster=True,
        hide_plot=True,
        savepath=None,
    )


def test_per_cluster_missing_cluster():
    """per_cluster=True works when some clusters have no trace data."""
    per_cpu = _make_per_cpu_data([0, 1, 4, 5])  # no Cortex-X1 data
    breakdown = get_per_cluster_idle_and_frequency_breakdown_bounded(
        per_cpu, CLUSTER_MAP
    )
    assert set(breakdown["cpu_id"].unique()) == {"0-3", "4-5"}

    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges=FREQ_RANGES[:2],
        per_cluster=True,
        hide_plot=True,
        savepath=None,
    )


def test_per_cluster_single_cluster():
    """per_cluster=True works with only one cluster present."""
    per_cpu = _make_per_cpu_data([0, 1])
    breakdown = get_per_cluster_idle_and_frequency_breakdown_bounded(
        per_cpu, CLUSTER_MAP
    )
    assert list(breakdown["cpu_id"].unique()) == ["0-3"]

    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges=FREQ_RANGES[:1],
        per_cluster=True,
        hide_plot=True,
        savepath=None,
    )


def test_per_cluster_with_idle():
    """per_cluster=True renders idle states without error."""
    per_cpu = _make_per_cpu_data([0, 1, 4, 5, 6, 7])
    breakdown = get_per_cluster_idle_and_frequency_breakdown_bounded(
        per_cpu, CLUSTER_MAP
    )
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges=FREQ_RANGES,
        per_cluster=True,
        show_idle=True,
        hide_plot=True,
        savepath=None,
    )
