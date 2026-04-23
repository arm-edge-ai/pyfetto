# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for suspend state visualisation in create_freq_and_idle_graph."""

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

matplotlib.use("Agg")

from pyfetto.graphs.graphs import create_freq_and_idle_graph

CLUSTER_MAP = {
    "Cortex-A55": [0, 1],
    "Cortex-A78": [2, 3],
}

FREQ_RANGES_MHZ = [(1200, 1800), (2000, 2400)]


def _make_per_cpu_data(cpu_ids, include_suspend=True, include_idle=True):
    """Build synthetic per-cpu freq+idle+suspend data."""
    freqs = {
        0: [1800000, 1200000],
        1: [1800000, 1200000],
        2: [2400000, 2000000],
        3: [2400000, 2000000],
    }
    rows = []
    for cpu in cpu_ids:
        for freq_khz in freqs[cpu]:
            rows.append(
                {
                    "name": "cpufreq_khz",
                    "value": freq_khz,
                    "dur_ns": 5.0 * 1e9,
                    "cpu_id": cpu,
                }
            )
        if include_idle:
            rows.append(
                {"name": "cpuidle", "value": 1, "dur_ns": 1.0 * 1e9, "cpu_id": cpu}
            )
        if include_suspend:
            rows.append(
                {"name": "suspend", "value": 0, "dur_ns": 2.0 * 1e9, "cpu_id": cpu}
            )
    return pd.DataFrame(rows)


def _make_breakdown(cpu_ids, include_suspend=True, include_idle=True):
    return _make_per_cpu_data(cpu_ids, include_suspend, include_idle)


def test_suspend_with_idle():
    """show_suspend=True with show_idle=True stacks suspend on top of idle."""
    breakdown = _make_breakdown([0, 1, 2, 3])
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges_mhz=FREQ_RANGES_MHZ,
        show_idle=True,
        show_suspend=True,
        hide_plot=True,
        savepath=None,
    )


def test_suspend_without_idle():
    """show_suspend=True with show_idle=False stacks suspend on top of freq."""
    breakdown = _make_breakdown([0, 1, 2, 3])
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges_mhz=FREQ_RANGES_MHZ,
        show_idle=False,
        show_suspend=True,
        hide_plot=True,
        savepath=None,
    )


def test_suspend_no_suspend_data():
    """show_suspend=True with no suspend rows in data renders without error."""
    breakdown = _make_breakdown([0, 1, 2, 3], include_suspend=False)
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges_mhz=FREQ_RANGES_MHZ,
        show_idle=True,
        show_suspend=True,
        hide_plot=True,
        savepath=None,
    )


def test_suspend_disabled_by_default():
    """show_suspend=False (default) ignores suspend data even if present."""
    breakdown = _make_breakdown([0, 1, 2, 3])
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges_mhz=FREQ_RANGES_MHZ,
        show_idle=True,
        hide_plot=True,
        savepath=None,
    )


def test_suspend_darkmode():
    """Suspend renders correctly in darkmode."""
    breakdown = _make_breakdown([0, 1, 2, 3])
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges_mhz=FREQ_RANGES_MHZ,
        show_idle=True,
        show_suspend=True,
        darkmode=True,
        hide_plot=True,
        savepath=None,
    )


def test_suspend_saves_png(tmp_path):
    """Graph with suspend enabled saves to disk."""
    breakdown = _make_breakdown([0, 1, 2, 3])
    create_freq_and_idle_graph(
        breakdown,
        CLUSTER_MAP,
        freq_ranges_mhz=FREQ_RANGES_MHZ,
        show_idle=True,
        show_suspend=True,
        hide_plot=True,
        savepath=str(tmp_path),
    )
    pngs = list(tmp_path.glob("*.png"))
    assert len(pngs) == 1, f"Expected 1 PNG, got {len(pngs)}: {pngs}"


def test_shallower_idle_states_are_lighter():
    """Shallower idle states should render lighter than deeper ones."""
    breakdown = pd.DataFrame(
        [
            {"name": "cpufreq_khz", "value": 1200000, "dur_ns": 5.0 * 1e9, "cpu_id": 0},
            {"name": "cpufreq_khz", "value": 1800000, "dur_ns": 5.0 * 1e9, "cpu_id": 0},
            {"name": "cpuidle", "value": 0, "dur_ns": 1.0 * 1e9, "cpu_id": 0},
            {"name": "cpuidle", "value": 4, "dur_ns": 1.0 * 1e9, "cpu_id": 0},
        ]
    )

    create_freq_and_idle_graph(
        breakdown,
        {"Cortex-A55": [0]},
        freq_ranges_mhz=[(1200, 1800)],
        show_idle=True,
        hide_plot=True,
        savepath=None,
    )

    main_ax = plt.gcf().axes[0]
    idle_patches = sorted(
        [
            patch
            for patch in main_ax.patches
            if patch.get_width() < 0.3 and patch.get_height() > 0
        ],
        key=lambda patch: patch.get_y(),
    )

    assert len(idle_patches) == 2
    shallow_brightness = sum(idle_patches[0].get_facecolor()[:3])
    deep_brightness = sum(idle_patches[1].get_facecolor()[:3])

    assert shallow_brightness > deep_brightness
