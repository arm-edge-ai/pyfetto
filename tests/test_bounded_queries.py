# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for SQL-level timestamp-bounded queries.

Verifies that bounded queries return the correct subset of data, include the
last event per CPU before ts_start for state initialisation, and produce
results consistent with the unbounded path when given full-trace bounds.
"""

import pytest

import pyfetto.perfetto_parser.query_bank as qb


# ---------------------------------------------------------------------------
# --- Unit tests for query_bank bounded SQL generation ---
# ---------------------------------------------------------------------------


class TestSchedThreadActivityBounded:
    def test_contains_overlap_condition(self):
        sql = qb.sched_thread_activity_bounded(100, 200)
        assert "ts_end > 100" in sql
        assert "ts < 200" in sql

    def test_contains_order_by(self):
        sql = qb.sched_thread_activity_bounded(100, 200)
        assert "ORDER BY ts_ns ASC" in sql


class TestCpuUtilizationTimelinePerCore:
    def test_drops_previous_intermediate_objects(self):
        sql = qb.cpu_utilization_timeline_per_core(100, 200, 10)
        assert sql.index("DROP TABLE IF EXISTS cpu_utilization_busy_spans") < sql.index(
            "CREATE VIRTUAL TABLE cpu_utilization_busy_spans"
        )
        assert sql.index("DROP VIEW IF EXISTS cpu_utilization_running_spans") < sql.index(
            "CREATE VIEW cpu_utilization_running_spans"
        )
        assert sql.index("DROP VIEW IF EXISTS cpu_utilization_buckets") < sql.index(
            "CREATE VIEW cpu_utilization_buckets"
        )

    def test_uses_ns_bounds_and_ms_window(self):
        sql = qb.cpu_utilization_timeline_per_core(
            ts_start_ns=100_000_000,
            ts_end_ns=300_000_000,
            window_ms=50,
        )
        assert "CAST(100000000 AS INT) AS ts_start" in sql
        assert "CAST(300000000 AS INT) AS ts_end" in sql
        assert "CAST(50 AS INT) * 1000000 AS bucket_ns" in sql

    def test_returns_per_core_utilization(self):
        sql = qb.cpu_utilization_timeline_per_core(100, 200, 10)
        assert "SPAN_JOIN" in sql
        assert "COALESCE(thread.is_idle, 0) = 0" in sql
        assert "SELECT b.cpu_id" in sql
        assert "b.bucket_start AS ts_ns" in sql
        assert "AS utilization_pct" in sql


class TestCpuUtilizationTimelinePerThread:
    def test_drops_previous_intermediate_objects(self):
        sql = qb.cpu_utilization_timeline_per_thread(100, 200, 10)
        assert sql.index(
            "DROP TABLE IF EXISTS cpu_utilization_thread_busy_spans"
        ) < sql.index("CREATE VIRTUAL TABLE cpu_utilization_thread_busy_spans")
        for view_name in (
            "cpu_utilization_thread_buckets",
            "cpu_utilization_active_threads",
            "cpu_utilization_thread_running_spans",
        ):
            assert sql.index(f"DROP VIEW IF EXISTS {view_name}") < sql.index(
                f"CREATE VIEW {view_name}"
            )

    def test_uses_ns_bounds_and_ms_window(self):
        sql = qb.cpu_utilization_timeline_per_thread(
            ts_start_ns=100_000_000,
            ts_end_ns=300_000_000,
            window_ms=50,
        )
        assert "CAST(100000000 AS INT) AS ts_start" in sql
        assert "CAST(300000000 AS INT) AS ts_end" in sql
        assert "CAST(50 AS INT) * 1000000 AS bucket_ns" in sql

    def test_constrains_running_spans_to_the_time_window(self):
        sql = qb.cpu_utilization_timeline_per_thread(100, 200, 10)
        assert "sched_slice.ts + sched_slice.dur > CAST(100 AS INT)" in sql
        assert "sched_slice.ts < CAST(200 AS INT)" in sql
        assert "CASE WHEN sched_slice.dur = -1 THEN CAST(200 AS INT)" in sql

    def test_returns_per_thread_utilization_timeline(self):
        sql = qb.cpu_utilization_timeline_per_thread(100, 200, 10)
        assert "SPAN_JOIN(cpu_utilization_thread_buckets PARTITIONED utid" in sql
        assert "SELECT b.utid" in sql
        assert "b.bucket_start AS ts_ns" in sql
        assert "AS utilization_pct" in sql


class TestCpuUtilizationTimelinePerThreadPerCore:
    def test_drops_previous_intermediate_objects(self):
        sql = qb.cpu_utilization_timeline_per_thread_per_core(100, 200, 10)
        for view_name in ("cpu_util_tpc_buckets", "cpu_util_tpc_running"):
            assert sql.index(f"DROP VIEW IF EXISTS {view_name}") < sql.index(
                f"CREATE VIEW {view_name}"
            )

    def test_uses_ns_bounds_and_ms_window(self):
        sql = qb.cpu_utilization_timeline_per_thread_per_core(
            ts_start_ns=100_000_000,
            ts_end_ns=300_000_000,
            window_ms=50,
        )
        assert "CAST(100000000 AS INT) AS ts_start" in sql
        assert "CAST(300000000 AS INT) AS ts_end" in sql
        assert "CAST(50 AS INT) * 1000000 AS bucket_ns" in sql

    def test_constrains_running_spans_to_the_time_window(self):
        sql = qb.cpu_utilization_timeline_per_thread_per_core(100, 200, 10)
        assert "sched_slice.ts + sched_slice.dur > CAST(100 AS INT)" in sql
        assert "sched_slice.ts < CAST(200 AS INT)" in sql
        assert "CASE WHEN sched_slice.dur = -1 THEN CAST(200 AS INT)" in sql

    def test_returns_per_thread_per_core_utilization_timeline(self):
        sql = qb.cpu_utilization_timeline_per_thread_per_core(100, 200, 10)
        assert "sched_slice.cpu AS cpu_id" in sql
        assert "b.bucket_start AS ts_ns" in sql
        assert "GROUP BY r.cpu_id, r.utid" in sql
        assert "MIN(r.ts + r.dur, b.bucket_start + b.bucket_dur_ns)" in sql
        assert "AS utilization_pct" in sql


class TestCpufreqCounterBounded:
    def test_contains_range_filter(self):
        sql = qb.cpufreq_counter_bounded(100, 200)
        assert "ts >= 100" in sql
        assert "ts <= 200" in sql

    def test_contains_last_before_start_subquery(self):
        sql = qb.cpufreq_counter_bounded(100, 200)
        assert "UNION ALL" in sql
        assert "ROW_NUMBER()" in sql
        assert "PARTITION BY" in sql
        assert "c.ts < 100" in sql

    def test_filters_cpufreq_only(self):
        sql = qb.cpufreq_counter_bounded(100, 200)
        assert "cpufreq" in sql
        assert "cpuidle" not in sql


class TestCpuidleCounterBounded:
    def test_contains_range_filter(self):
        sql = qb.cpuidle_counter_bounded(100, 200)
        assert "ts >= 100" in sql
        assert "ts <= 200" in sql

    def test_contains_last_before_start_subquery(self):
        sql = qb.cpuidle_counter_bounded(100, 200)
        assert "UNION ALL" in sql
        assert "ROW_NUMBER()" in sql

    def test_filters_cpuidle_only(self):
        sql = qb.cpuidle_counter_bounded(100, 200)
        assert "cpuidle" in sql
        assert "cpufreq" not in sql


class TestCpuidleCounterWithNameBounded:
    def test_includes_name_column(self):
        sql = qb.cpuidle_counter_with_name_bounded(100, 200)
        assert "t.name" in sql

    def test_contains_last_before_start_subquery(self):
        sql = qb.cpuidle_counter_with_name_bounded(100, 200)
        assert "UNION ALL" in sql
        assert "ROW_NUMBER()" in sql


class TestCpuidleAndCpufreqCounterBounded:
    def test_contains_both_event_types(self):
        sql = qb.cpuidle_and_cpufreq_counter_bounded(100, 200)
        assert "cpuidle" in sql
        assert "cpufreq" in sql

    def test_partitions_by_cpu_and_name(self):
        sql = qb.cpuidle_and_cpufreq_counter_bounded(100, 200)
        assert "PARTITION BY t.cpu, t.name" in sql

    def test_contains_range_filter(self):
        sql = qb.cpuidle_and_cpufreq_counter_bounded(100, 200)
        assert "ts >= 100" in sql
        assert "ts <= 200" in sql


# ---------------------------------------------------------------------------
# --- Integration tests (require --run-integration and a real trace) ---
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trace_and_bounds():
    """Load a test trace and compute bounds for a middle-third window."""
    from pyfetto.perfetto_parser.query_runner import run_query

    trace = "tests/traces/all-cpus-online.pftrace"
    bounds = run_query(trace, qb.trace_bounds)
    start = int(bounds.iloc[0]["start_ts_ns"])
    end = int(bounds.iloc[0]["end_ts_ns"])
    ts_start = start + (end - start) // 3
    ts_end = start + 2 * (end - start) // 3
    return trace, start, end, ts_start, ts_end


@pytest.mark.skipif("not config.getoption('--run-integration')")
class TestBoundedQueriesIntegration:
    """Integration tests that run bounded queries against a real trace."""

    def test_cpufreq_bounded_returns_fewer_rows(self, trace_and_bounds):
        from pyfetto.perfetto_parser.utils import fetch_cpufreq_khz_counter

        trace, start, end, ts_start, ts_end = trace_and_bounds
        unbounded = fetch_cpufreq_khz_counter(trace)
        bounded = fetch_cpufreq_khz_counter(
            trace, ts_start_ns=ts_start, ts_end_ns=ts_end
        )
        assert len(bounded) < len(unbounded)
        assert len(bounded) > 0

    def test_cpufreq_bounded_includes_pre_start_events(self, trace_and_bounds):
        from pyfetto.perfetto_parser.utils import fetch_cpufreq_khz_counter

        trace, start, end, ts_start, ts_end = trace_and_bounds
        bounded = fetch_cpufreq_khz_counter(
            trace, ts_start_ns=ts_start, ts_end_ns=ts_end
        )
        pre_start = bounded[bounded["ts_ns"] < ts_start]
        # Should have at most one event per CPU before ts_start
        assert len(pre_start) > 0
        assert len(pre_start) == len(pre_start["cpu"].unique())

    def test_cpuidle_bounded_returns_fewer_rows(self, trace_and_bounds):
        from pyfetto.perfetto_parser.utils import fetch_cpuidle_counter

        trace, start, end, ts_start, ts_end = trace_and_bounds
        unbounded = fetch_cpuidle_counter(trace)
        bounded = fetch_cpuidle_counter(trace, ts_start_ns=ts_start, ts_end_ns=ts_end)
        assert len(bounded) < len(unbounded)
        assert len(bounded) > 0

    def test_cpuidle_bounded_includes_pre_start_events(self, trace_and_bounds):
        from pyfetto.perfetto_parser.utils import fetch_cpuidle_counter

        trace, start, end, ts_start, ts_end = trace_and_bounds
        bounded = fetch_cpuidle_counter(trace, ts_start_ns=ts_start, ts_end_ns=ts_end)
        pre_start = bounded[bounded["ts_ns"] < ts_start]
        assert len(pre_start) > 0
        assert len(pre_start) == len(pre_start["cpu"].unique())

    def test_combined_bounded_returns_fewer_rows(self, trace_and_bounds):
        from pyfetto.perfetto_parser.utils import fetch_cpufreq_khz_and_cpuidle_counters

        trace, start, end, ts_start, ts_end = trace_and_bounds
        freq_ub, idle_ub = fetch_cpufreq_khz_and_cpuidle_counters(trace)
        freq_b, idle_b = fetch_cpufreq_khz_and_cpuidle_counters(
            trace, ts_start_ns=ts_start, ts_end_ns=ts_end
        )
        assert len(freq_b) < len(freq_ub)
        assert len(idle_b) < len(idle_ub)

    def test_sched_bounded_returns_fewer_rows(self, trace_and_bounds):
        from pyfetto.perfetto_parser.thread import _fetch_sched_thread_activity

        trace, start, end, ts_start, ts_end = trace_and_bounds
        unbounded = _fetch_sched_thread_activity(trace)
        bounded = _fetch_sched_thread_activity(
            trace, ts_start_ns=ts_start, ts_end_ns=ts_end
        )
        assert len(bounded) < len(unbounded)
        assert len(bounded) > 0

    def test_sched_bounded_captures_overlapping_slices(self, trace_and_bounds):
        from pyfetto.perfetto_parser.thread import _fetch_sched_thread_activity

        trace, start, end, ts_start, ts_end = trace_and_bounds
        bounded = _fetch_sched_thread_activity(
            trace, ts_start_ns=ts_start, ts_end_ns=ts_end
        )
        # Slices that started before ts_start but end after should be included
        overlapping = bounded[bounded["ts_ns"] < ts_start]
        if len(overlapping) > 0:
            assert (overlapping["ts_end_ns"] > ts_start).all()

    def test_full_trace_bounds_match_unbounded(self, trace_and_bounds):
        """Bounded query with full trace bounds should return same data as unbounded."""
        from pyfetto.perfetto_parser.utils import fetch_cpufreq_khz_counter

        trace, start, end, ts_start, ts_end = trace_and_bounds
        unbounded = fetch_cpufreq_khz_counter(trace)
        full_bounded = fetch_cpufreq_khz_counter(
            trace, ts_start_ns=start, ts_end_ns=end
        )
        # Full-trace bounds should return the same rows (plus possibly the
        # last-before-start subquery returning 0 rows since nothing is before start)
        assert len(full_bounded) == len(unbounded)

    def test_none_bounds_match_unbounded(self, trace_and_bounds):
        """Passing None bounds should use the unbounded query path."""
        from pyfetto.perfetto_parser.utils import fetch_cpufreq_khz_counter

        trace, start, end, ts_start, ts_end = trace_and_bounds
        unbounded = fetch_cpufreq_khz_counter(trace)
        none_bounded = fetch_cpufreq_khz_counter(
            trace, ts_start_ns=None, ts_end_ns=None
        )
        assert len(none_bounded) == len(unbounded)
