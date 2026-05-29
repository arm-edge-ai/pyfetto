# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be

# found in the LICENSE file.

"""Unit tests for aggregate_threads_by_process."""

import pandas as pd
import pytest

from pyfetto.perfetto_parser.thread import aggregate_threads_by_process

CLUSTER_MAP = {"little": [0, 1, 2, 3], "mid": [4, 5, 6], "big": [7]}


def _make_thread_df(rows):
    """Build a thread-level DataFrame matching get_thread_time_and_cluster_residency_bounded output.

    Each row is a dict with at minimum: process_name, thread_name, runtime_ns,
    and one entry per cluster in CLUSTER_MAP (percentage).
    """
    defaults = {
        "tid": 0,
        "pid": 0,
        "utid": "0",
        "perc_of_bounds": 0,
        "perc_of_cputime": 0,
    }
    records = [{**defaults, **r} for r in rows]
    return pd.DataFrame(records)


class TestAggregateThreadsByProcess:
    def test_single_thread_per_process_unchanged(self):
        """When each process has one thread, output mirrors input (sans thread_name)."""
        df = _make_thread_df(
            [
                {
                    "process_name": "app",
                    "thread_name": "main",
                    "tid": 1,
                    "pid": 10,
                    "runtime_ns": 100.0,
                    "little": 60.0,
                    "mid": 30.0,
                    "big": 10.0,
                },
                {
                    "process_name": "daemon",
                    "thread_name": "worker",
                    "tid": 2,
                    "pid": 20,
                    "runtime_ns": 50.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP)

        assert len(result) == 2
        # Sorted by runtime_ns descending
        assert result.iloc[0]["process_name"] == "app"
        assert result.iloc[1]["process_name"] == "daemon"
        # Cluster percentages should be preserved
        assert result.iloc[0]["little"] == pytest.approx(60.0)
        assert result.iloc[0]["mid"] == pytest.approx(30.0)
        assert result.iloc[0]["big"] == pytest.approx(10.0)
        # thread_name should be cleared
        assert (result["thread_name"] == "").all()

    def test_multiple_threads_aggregated(self):
        """Two threads in the same process should be summed with weighted cluster percentages."""
        df = _make_thread_df(
            [
                {
                    "process_name": "app",
                    "thread_name": "main",
                    "tid": 1,
                    "pid": 10,
                    "runtime_ns": 100.0,
                    "little": 60.0,
                    "mid": 40.0,
                    "big": 0.0,
                },
                {
                    "process_name": "app",
                    "thread_name": "render",
                    "tid": 2,
                    "pid": 10,
                    "runtime_ns": 100.0,
                    "little": 40.0,
                    "mid": 60.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP)

        assert len(result) == 1
        row = result.iloc[0]
        assert row["process_name"] == "app"
        assert row["runtime_ns"] == pytest.approx(200.0)
        # Weighted average: (60*100 + 40*100) / 200 = 50%
        assert row["little"] == pytest.approx(50.0)
        assert row["mid"] == pytest.approx(50.0)
        assert row["big"] == pytest.approx(0.0)

    def test_kworker_grouping(self):
        """kernel_grouping='kworkers' groups kworker variants by name prefix."""
        df = _make_thread_df(
            [
                {
                    "process_name": "kworker/0:1",
                    "thread_name": "kworker/0:1",
                    "tid": 100,
                    "pid": 100,
                    "runtime_ns": 30.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "kworker/2:0",
                    "thread_name": "kworker/2:0",
                    "tid": 101,
                    "pid": 101,
                    "runtime_ns": 20.0,
                    "little": 0.0,
                    "mid": 100.0,
                    "big": 0.0,
                },
                {
                    "process_name": "app",
                    "thread_name": "main",
                    "tid": 1,
                    "pid": 10,
                    "runtime_ns": 50.0,
                    "little": 50.0,
                    "mid": 50.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(
            df, CLUSTER_MAP, kernel_grouping="kworkers"
        )

        assert set(result["process_name"]) == {"kworker", "app"}
        kw = result[result["process_name"] == "kworker"].iloc[0]
        assert kw["runtime_ns"] == pytest.approx(50.0)
        # 30ms little + 20ms mid = 50ms total; little = 30/50*100 = 60%
        assert kw["little"] == pytest.approx(60.0)
        assert kw["mid"] == pytest.approx(40.0)

    def test_kworker_grouping_disabled(self):
        """kernel_grouping='none' leaves all processes separate."""
        df = _make_thread_df(
            [
                {
                    "process_name": "kworker/0:1",
                    "thread_name": "kworker/0:1",
                    "tid": 100,
                    "pid": 100,
                    "runtime_ns": 30.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "kworker/2:0",
                    "thread_name": "kworker/2:0",
                    "tid": 101,
                    "pid": 101,
                    "runtime_ns": 20.0,
                    "little": 0.0,
                    "mid": 100.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP, kernel_grouping="none")

        assert len(result) == 2

    def test_kworker_thread_name_triggers_grouping(self):
        """A non-kworker process with a kworker thread_name should still be grouped."""
        df = _make_thread_df(
            [
                {
                    "process_name": "some_proc",
                    "thread_name": "kworker/3:2",
                    "tid": 200,
                    "pid": 200,
                    "runtime_ns": 10.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "kworker/0:1",
                    "thread_name": "kworker/0:1",
                    "tid": 100,
                    "pid": 100,
                    "runtime_ns": 10.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(
            df, CLUSTER_MAP, kernel_grouping="kworkers"
        )

        assert len(result) == 1
        assert result.iloc[0]["process_name"] == "kworker"

    def test_kernel_grouping_all_groups_by_pid(self):
        """kernel_grouping='all' with kernel_pids groups all kernel threads."""
        df = _make_thread_df(
            [
                {
                    "process_name": "kworker/0:1",
                    "thread_name": "kworker/0:1",
                    "tid": 100,
                    "pid": 100,
                    "runtime_ns": 30.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "ksoftirqd/0",
                    "thread_name": "ksoftirqd/0",
                    "tid": 200,
                    "pid": 200,
                    "runtime_ns": 20.0,
                    "little": 0.0,
                    "mid": 100.0,
                    "big": 0.0,
                },
                {
                    "process_name": "migration/0",
                    "thread_name": "migration/0",
                    "tid": 300,
                    "pid": 300,
                    "runtime_ns": 10.0,
                    "little": 0.0,
                    "mid": 0.0,
                    "big": 100.0,
                },
                {
                    "process_name": "app",
                    "thread_name": "main",
                    "tid": 1,
                    "pid": 10,
                    "runtime_ns": 50.0,
                    "little": 50.0,
                    "mid": 50.0,
                    "big": 0.0,
                },
            ]
        )
        kernel_pids = {100, 200, 300}
        result = aggregate_threads_by_process(
            df, CLUSTER_MAP, kernel_grouping="all", kernel_pids=kernel_pids
        )

        assert set(result["process_name"]) == {"kernel", "app"}
        kern = result[result["process_name"] == "kernel"].iloc[0]
        assert kern["runtime_ns"] == pytest.approx(60.0)
        # 30ms little + 20ms mid + 10ms big = 60ms
        # little: 30/60*100 = 50%, mid: 20/60*100 = 33.33%, big: 10/60*100 = 16.67%
        assert kern["little"] == pytest.approx(50.0)
        assert kern["mid"] == pytest.approx(100 / 3)
        assert kern["big"] == pytest.approx(50 / 3)

    def test_kernel_grouping_all_without_pids_is_noop(self):
        """kernel_grouping='all' without kernel_pids does no grouping."""
        df = _make_thread_df(
            [
                {
                    "process_name": "kworker/0:1",
                    "thread_name": "kworker/0:1",
                    "tid": 100,
                    "pid": 100,
                    "runtime_ns": 30.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "app",
                    "thread_name": "main",
                    "tid": 1,
                    "pid": 10,
                    "runtime_ns": 50.0,
                    "little": 50.0,
                    "mid": 50.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP)

        assert set(result["process_name"]) == {"kworker/0:1", "app"}

    def test_empty_dataframe(self):
        """Empty input should return empty output."""
        df = pd.DataFrame(
            columns=[
                "process_name",
                "thread_name",
                "tid",
                "pid",
                "utid",
                "runtime_ns",
                "perc_of_bounds",
                "perc_of_cputime",
                "little",
                "mid",
                "big",
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP)
        assert result.empty

    def test_sorted_by_runtime_descending(self):
        """Output should be sorted by runtime_ns in descending order."""
        df = _make_thread_df(
            [
                {
                    "process_name": "low",
                    "thread_name": "t",
                    "runtime_ns": 10.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "high",
                    "thread_name": "t",
                    "runtime_ns": 100.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "medium",
                    "thread_name": "t",
                    "runtime_ns": 50.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP)

        assert list(result["process_name"]) == ["high", "medium", "low"]

    def test_perc_of_bounds_and_cputime_summed(self):
        """perc_of_bounds and perc_of_cputime should be summed across threads."""
        df = _make_thread_df(
            [
                {
                    "process_name": "app",
                    "thread_name": "t1",
                    "runtime_ns": 100.0,
                    "perc_of_bounds": 10.0,
                    "perc_of_cputime": 25.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
                {
                    "process_name": "app",
                    "thread_name": "t2",
                    "runtime_ns": 100.0,
                    "perc_of_bounds": 10.0,
                    "perc_of_cputime": 25.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, CLUSTER_MAP)

        assert result.iloc[0]["perc_of_bounds"] == pytest.approx(20.0)
        assert result.iloc[0]["perc_of_cputime"] == pytest.approx(50.0)

    def test_does_not_mutate_input(self):
        """The original DataFrame should not be modified."""
        df = _make_thread_df(
            [
                {
                    "process_name": "kworker/0:1",
                    "thread_name": "kworker/0:1",
                    "pid": 100,
                    "runtime_ns": 10.0,
                    "little": 100.0,
                    "mid": 0.0,
                    "big": 0.0,
                },
            ]
        )
        original = df.copy()
        aggregate_threads_by_process(
            df, CLUSTER_MAP, kernel_grouping="all", kernel_pids={100}
        )
        pd.testing.assert_frame_equal(df, original)

    def test_two_cluster_map(self):
        """Works with a different cluster layout."""
        cluster_map = {"c1": [0], "c2": [1]}
        df = _make_thread_df(
            [
                {
                    "process_name": "app",
                    "thread_name": "t1",
                    "runtime_ns": 80.0,
                    "c1": 75.0,
                    "c2": 25.0,
                },
                {
                    "process_name": "app",
                    "thread_name": "t2",
                    "runtime_ns": 20.0,
                    "c1": 0.0,
                    "c2": 100.0,
                },
            ]
        )
        result = aggregate_threads_by_process(df, cluster_map)

        assert len(result) == 1
        row = result.iloc[0]
        assert row["runtime_ns"] == pytest.approx(100.0)
        # Weighted: (75*80 + 0*20) / 100 = 60%
        assert row["c1"] == pytest.approx(60.0)
        # (25*80 + 100*20) / 100 = 40%
        assert row["c2"] == pytest.approx(40.0)
