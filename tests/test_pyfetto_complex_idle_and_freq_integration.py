# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for idle/freq residency and related functions.

Uses the smallest available trace (pixel9-youtube-cpu-tput, 5MB) which has
sched_switch, cpufreq, and cpuidle events.
"""

import pickle
from pathlib import Path

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_present_cpus,
    get_raw_idle_and_freq_residency_info,
    get_per_cpu_idle_and_frequency_breakdown_bounded,
)
from pyfetto.perfetto_parser.idle_freq import _rename_cpufreq_to_cpufreq_khz

pytestmark = pytest.mark.integration
DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE = DIR_TRACE / "pixel9-youtube-cpu-tput.pftrace"
PATH_DATA_PRESENT_CPUS = DIR_TRACE / "present-cpus.pickle"
PATH_DATA_RAW_IDLE_FREQ = DIR_TRACE / "raw-idle-freq-info.pickle"
PATH_DATA_PER_CPU_BREAKDOWN = DIR_TRACE / "per-cpu-idle-freq-breakdown.pickle"


def test_get_present_cpus():
    with open(str(PATH_DATA_PRESENT_CPUS), "rb") as f:
        expected = pickle.load(f)

    result = get_present_cpus(trace_filename=str(PATH_TRACE))

    assert result == expected


def test_get_raw_idle_and_freq_residency_info():
    with open(str(PATH_DATA_RAW_IDLE_FREQ), "rb") as f:
        expected = pickle.load(f)

    result = get_raw_idle_and_freq_residency_info(str(PATH_TRACE))

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_get_per_cpu_idle_and_frequency_breakdown_bounded():
    with open(str(PATH_DATA_PER_CPU_BREAKDOWN), "rb") as f:
        expected = _rename_cpufreq_to_cpufreq_khz(pickle.load(f))

    result = get_per_cpu_idle_and_frequency_breakdown_bounded(str(PATH_TRACE))

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
