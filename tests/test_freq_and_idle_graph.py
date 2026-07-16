# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for CPU frequency and idle graph colour assignment."""

from contextlib import nullcontext
import math

import matplotlib
import pandas as pd
import pytest
import seaborn as sns

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pyfetto.graphs.graphs import create_freq_and_idle_graph

MIN_FREQ_KHZ = 1_200_000
MAX_FREQ_KHZ = 1_800_800
FREQ_RANGE_MHZ = (MIN_FREQ_KHZ / 1000, MAX_FREQ_KHZ / 1000)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.mark.parametrize(
    "freq_ranges_mhz",
    [
        pytest.param([FREQ_RANGE_MHZ], id="configured"),
        pytest.param(None, id="inferred"),
    ],
)
def test_fractional_max_frequency_uses_highest_palette_colour(freq_ranges_mhz):
    """Fractional maximum frequencies should use the red palette endpoint."""
    breakdown = pd.DataFrame(
        [
            {
                "name": "cpufreq_khz",
                "value": MIN_FREQ_KHZ,
                "dur_ns": 5.0 * 1e9,
                "cpu_id": 0,
            },
            {
                "name": "cpufreq_khz",
                "value": MAX_FREQ_KHZ,
                "dur_ns": 5.0 * 1e9,
                "cpu_id": 0,
            },
        ]
    )
    warning_context = (
        pytest.warns(UserWarning, match="Frequency ranges have not been provided")
        if freq_ranges_mhz is None
        else nullcontext()
    )

    with warning_context:
        create_freq_and_idle_graph(
            breakdown,
            cluster_map={"cluster": [0]},
            freq_ranges_mhz=freq_ranges_mhz,
            hide_plot=True,
            savepath=None,
        )

    frequency_containers = {
        container.get_label(): container for container in plt.gcf().axes[0].containers
    }
    max_freq_colour = frequency_containers[str(MAX_FREQ_KHZ)].patches[0].get_facecolor()
    freq_min_mhz = math.floor(FREQ_RANGE_MHZ[0])
    freq_max_mhz = math.ceil(FREQ_RANGE_MHZ[1])
    expected_max_colour = sns.color_palette(
        "coolwarm", freq_max_mhz - freq_min_mhz + 1
    )[-1]

    assert max_freq_colour[:3] == pytest.approx(expected_max_colour)
