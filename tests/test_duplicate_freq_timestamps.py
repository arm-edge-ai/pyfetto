# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unit test for duplicate frequency timestamps on a single CPU.

Reproduces the AssertionError from JIRA: "Overlapping frequency events for
one single CPU found" by constructing synthetic DataFrames with duplicate
(ts, cpu) rows in the frequency data.
"""

import pandas as pd
import pytest

from pyfetto.perfetto_parser.thread import (
    calculate_thread_time_and_freq_cluster_residency_bounded,
)


def _make_thread_df():
    """Minimal thread activity: one thread slice on CPU 0, 100-200 ns."""
    return pd.DataFrame(
        {
            "ts": [100],
            "ts_end": [200],
            "cpu": [0],
            "process_name": ["app"],
            "thread_name": ["main"],
            "pid": [1],
            "tgid": [1],
        }
    )


def _make_freq_df_with_duplicates():
    """Frequency data for CPU 0 with a duplicate timestamp at ts=50."""
    return pd.DataFrame(
        {
            "ts": [50, 50, 150],
            "cpu": [0, 0, 0],
            "value": [1200000, 1800000, 1800000],
        }
    )


@pytest.mark.xfail(
    reason="UXPERF-3729: duplicate freq timestamps not yet handled", strict=True
)
def test_duplicate_freq_timestamps_does_not_crash():
    """calculate_thread_time_and_freq_cluster_residency_bounded should handle
    duplicate frequency timestamps gracefully instead of raising AssertionError."""
    raw_thread = _make_thread_df()
    raw_freq = _make_freq_df_with_duplicates()
    cluster_map = {"little": [0]}

    result = calculate_thread_time_and_freq_cluster_residency_bounded(
        raw_thread=raw_thread,
        raw_freq=raw_freq,
        cluster_map=cluster_map,
        present_cpus=[0],
        ts_start=0,
        ts_end=300,
    )

    assert isinstance(result, pd.DataFrame)
    assert not result.empty
