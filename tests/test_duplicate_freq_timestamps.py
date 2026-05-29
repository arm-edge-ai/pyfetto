# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unit test for duplicate frequency timestamps on a single CPU.

Reproduces the AssertionError from JIRA: "Overlapping frequency events for
one single CPU found" by constructing synthetic DataFrames with duplicate
(ts, cpu) rows in the frequency data.
"""

import pandas as pd

from pyfetto.perfetto_parser.thread import (
    calculate_thread_time_and_freq_cluster_residency_bounded,
)


def _make_thread_df():
    """Minimal thread activity: one thread slice on CPU 0, 100-200 ns."""
    return pd.DataFrame(
        {
            "ts_ns": [100],
            "ts_end_ns": [200],
            "cpu": [0],
            "process_name": ["app"],
            "thread_name": ["main"],
            "tid": [1],
            "pid": [1],
            "utid": [1],
        }
    )


def _make_freq_khz_df_with_duplicates():
    """Frequency data for CPU 0 with a duplicate timestamp at ts=50."""
    return pd.DataFrame(
        {
            "ts_ns": [50, 50, 150],
            "cpu": [0, 0, 0],
            "freq_khz": [1200000, 1800000, 1800000],
        }
    )


def test_duplicate_freq_timestamps_does_not_crash():
    """calculate_thread_time_and_freq_cluster_residency_bounded should handle
    duplicate frequency timestamps gracefully instead of raising AssertionError."""
    raw_thread = _make_thread_df()
    raw_freq_khz = _make_freq_khz_df_with_duplicates()
    cluster_map = {"little": [0]}

    result = calculate_thread_time_and_freq_cluster_residency_bounded(
        raw_thread=raw_thread,
        raw_freq_khz=raw_freq_khz,
        cluster_map=cluster_map,
        present_cpus=[0],
        ts_start_ns=0,
        ts_end_ns=300,
    )

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
