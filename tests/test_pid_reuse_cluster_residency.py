# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Regression test for TID reuse data collision (UXPERF-4160).

Two threads share the same tid=1000 but have different utids. One runs
exclusively on a little core (CPU 0), the other on a big core (CPU 4).
Without the utid fix, their cluster breakdowns get merged incorrectly.
"""

import pandas as pd

from pyfetto.perfetto_parser.thread import _compute_thread_cluster_residency


def test_pid_reuse_cluster_residency():
    """Threads with same tid but different utids must have independent cluster stats."""
    sched = pd.DataFrame(
        {
            "process_name": ["app", "service"],
            "thread_name": ["main", "worker"],
            "tid": [1000, 1000],
            "pid": [100, 200],
            "utid": [10, 20],
            "cpu": [0, 4],
            "ts_ns": [0, 0],
            "ts_end_ns": [100_000_000, 200_000_000],
            "dur_ns": [100_000_000, 200_000_000],
        }
    )
    cluster_map = {"little": [0, 1, 2, 3], "big": [4, 5, 6, 7]}

    result = _compute_thread_cluster_residency(
        sched,
        cluster_map,
        ts_start_ns=0,
        ts_end_ns=200_000_000,
        perc_threshold=0.0,
    )

    app_row = result[result["thread_name"] == "main"].iloc[0]
    service_row = result[result["thread_name"] == "worker"].iloc[0]

    assert app_row["little"] == 100.0, (
        f"app:main should be 100% little, got {app_row['little']}"
    )
    assert app_row["big"] == 0.0, f"app:main should be 0% big, got {app_row['big']}"
    assert service_row["little"] == 0.0, (
        f"service:worker should be 0% little, got {service_row['little']}"
    )
    assert service_row["big"] == 100.0, (
        f"service:worker should be 100% big, got {service_row['big']}"
    )
