# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for IPC helper functions (cluster mapping, thread selection, PMU merging)."""

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_cluster,
    _get_top_threads,
    _get_top_thread_utids,
    _merge_pmus_and_thread_samples,
)


CLUSTER_MAP = {"LITTLE": [0, 1, 2, 3], "MID": [4, 5], "BIG": [6, 7]}


class TestGetCluster:
    def test_returns_correct_cluster(self):
        assert get_cluster(CLUSTER_MAP, 0) == "LITTLE"
        assert get_cluster(CLUSTER_MAP, 3) == "LITTLE"
        assert get_cluster(CLUSTER_MAP, 4) == "MID"
        assert get_cluster(CLUSTER_MAP, 7) == "BIG"

    def test_raises_for_unknown_cpu(self):
        with pytest.raises(ValueError, match="not found in cluster_map"):
            get_cluster(CLUSTER_MAP, 99)


class TestGetTopThreads:
    def test_returns_top_n_by_duration(self):
        df = pd.DataFrame(
            {
                "thread_name": ["A", "B", "C", "D"],
                "process_name": ["p1", "p2", "p3", "p4"],
                "duration": [100, 400, 200, 300],
            }
        )
        result = _get_top_threads(df, 2)
        assert list(result.columns) == ["thread_name", "process_name"]
        assert len(result) == 2
        assert set(result["thread_name"]) == {"B", "D"}

    def test_num_exceeds_rows(self):
        df = pd.DataFrame(
            {
                "thread_name": ["A", "B"],
                "process_name": ["p1", "p2"],
                "duration": [10, 20],
            }
        )
        result = _get_top_threads(df, 5)
        assert len(result) == 2


class TestGetTopThreadUtids:
    def test_returns_utids_for_matching_threads(self):
        top_threads = pd.DataFrame(
            {
                "thread_name": ["A", "B"],
                "process_name": ["p1", "p2"],
            }
        )
        thread_durations = pd.DataFrame(
            {
                "thread_name": ["A", "B", "C"],
                "process_name": ["p1", "p2", "p3"],
                "duration": [100, 200, 300],
                "utid": [10, 20, 30],
            }
        )
        result = _get_top_thread_utids(top_threads, thread_durations)
        assert set(result.values) == {10, 20}

    def test_limits_to_5(self):
        top_threads = pd.DataFrame(
            {
                "thread_name": [f"t{i}" for i in range(8)],
                "process_name": [f"p{i}" for i in range(8)],
            }
        )
        thread_durations = pd.DataFrame(
            {
                "thread_name": [f"t{i}" for i in range(8)],
                "process_name": [f"p{i}" for i in range(8)],
                "duration": list(range(8)),
                "utid": list(range(100, 108)),
            }
        )
        result = _get_top_thread_utids(top_threads, thread_durations)
        assert len(result) == 5


class TestMergePmusAndThreadSamples:
    def test_merges_and_pivots_correctly(self):
        pmu_samples = pd.DataFrame(
            {
                "ts_ns": [100, 100, 200, 200],
                "cpu": [0, 0, 0, 0],
                "counter_name": [
                    "INST_RETIRED",
                    "CPU_CYCLES",
                    "INST_RETIRED",
                    "CPU_CYCLES",
                ],
                "counter_value": [1000, 500, 2000, 1000],
            }
        )
        thread_samples = pd.DataFrame(
            {
                "ts_ns": [90, 190],
                "cpu": [0, 0],
                "utid": [1, 1],
                "thread_name": ["main", "main"],
            }
        )
        result = _merge_pmus_and_thread_samples(pmu_samples, thread_samples)
        assert "INST_RETIRED" in result.columns
        assert "CPU_CYCLES" in result.columns
        assert "utid" in result.columns
        assert len(result) > 0

    def test_drops_sched_switch_column(self):
        pmu_samples = pd.DataFrame(
            {
                "ts_ns": [100, 100, 100],
                "cpu": [0, 0, 0],
                "counter_name": ["INST_RETIRED", "CPU_CYCLES", "sched/sched_switch"],
                "counter_value": [1000, 500, 1],
            }
        )
        thread_samples = pd.DataFrame(
            {
                "ts_ns": [90],
                "cpu": [0],
                "utid": [1],
                "thread_name": ["main"],
            }
        )
        result = _merge_pmus_and_thread_samples(pmu_samples, thread_samples)
        assert "sched/sched_switch" not in result.columns

    def test_empty_after_dropna(self):
        pmu_samples = pd.DataFrame(
            {
                "ts_ns": [100, 100],
                "cpu": [0, 0],
                "counter_name": ["INST_RETIRED", "CPU_CYCLES"],
                "counter_value": [1000, 500],
            }
        )
        # Thread sample on different cpu -- merge_asof by="cpu" won't match
        thread_samples = pd.DataFrame(
            {
                "ts_ns": [90],
                "cpu": [5],
                "utid": [1],
                "thread_name": ["main"],
            }
        )
        result = _merge_pmus_and_thread_samples(pmu_samples, thread_samples)
        assert len(result) == 0
