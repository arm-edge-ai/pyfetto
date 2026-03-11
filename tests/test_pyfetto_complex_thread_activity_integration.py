# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for thread activity and residency functions.

Uses the smallest available trace (pixel9-youtube-cpu-tput, 5MB) which has
sched_switch and cpufreq events for all 8 CPUs.
"""

import pickle
from pathlib import Path

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_thread_activity_bounded,
    get_thread_time_and_cluster_residency_bounded,
    get_thread_time_and_freq_cluster_residency_bounded,
)

pytestmark = pytest.mark.integration
DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE = DIR_TRACE / "pixel9-youtube-cpu-tput.pftrace"
PATH_DATA_THREAD_ACTIVITY = DIR_TRACE / "thread-activity.pickle"
PATH_DATA_THREAD_CLUSTER_RES = DIR_TRACE / "thread-time-cluster-residency.pickle"
PATH_DATA_THREAD_FREQ_RES = DIR_TRACE / "thread-time-freq-cluster-residency.pickle"
PIXEL9_CLUSTER_MAP = {"A520": [0, 1, 2, 3], "A720": [4, 5, 6], "X4": [7]}


def test_get_thread_activity_bounded():
    with open(str(PATH_DATA_THREAD_ACTIVITY), "rb") as f:
        expected = pickle.load(f)

    result = get_thread_activity_bounded(str(PATH_TRACE))

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_get_thread_time_and_cluster_residency_bounded():
    with open(str(PATH_DATA_THREAD_CLUSTER_RES), "rb") as f:
        expected = pickle.load(f)

    result = get_thread_time_and_cluster_residency_bounded(
        str(PATH_TRACE), PIXEL9_CLUSTER_MAP
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_get_thread_time_and_freq_cluster_residency_bounded():
    with open(str(PATH_DATA_THREAD_FREQ_RES), "rb") as f:
        expected = pickle.load(f)

    result = get_thread_time_and_freq_cluster_residency_bounded(
        str(PATH_TRACE), PIXEL9_CLUSTER_MAP
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
