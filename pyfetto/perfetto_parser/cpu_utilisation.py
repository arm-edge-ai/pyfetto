# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""CPU-utilisation timeline analysis backed by Perfetto scheduling data."""

from collections.abc import Callable

import pandas as pd
from perfetto.trace_processor import TraceProcessor

import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.cli_registry import cli_function
from pyfetto.perfetto_parser.device_config import get_cluster_map
from pyfetto.perfetto_parser.query_runner import run_query
from pyfetto.perfetto_parser.utils import resolve_timestamps

_TimelineQuery = Callable[[int, int, int], str]
_DEFAULT_WINDOW_MS = 1000
_TIMELINE_RESULT_COLUMNS = frozenset({"ts_ns", "utilization_pct"})
_CPU_RESULT_COLUMNS = frozenset({"cpu_id"})
_THREAD_RESULT_COLUMNS = frozenset({"process_name", "thread_name", "tid", "utid"})


def _resolve_timeline_bounds(
    trace_filename: str,
    ts_start_ns: int | None,
    ts_end_ns: int | None,
    window_ms: int,
    trace_processor: TraceProcessor | None,
) -> tuple[int, int]:
    """Validate the window and resolve any omitted trace bounds."""
    if window_ms <= 0:
        raise ValueError("window_ms must be greater than zero")

    resolved_ts_start_ns, resolved_ts_end_ns = resolve_timestamps(
        trace_filename,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
        trace_processor=trace_processor,
    )
    resolved_ts_start_ns = int(resolved_ts_start_ns)
    resolved_ts_end_ns = int(resolved_ts_end_ns)
    if resolved_ts_start_ns >= resolved_ts_end_ns:
        raise ValueError("ts_start_ns must be earlier than ts_end_ns")

    return resolved_ts_start_ns, resolved_ts_end_ns


def _get_raw_timeline(
    trace_filename: str,
    query_factory: _TimelineQuery,
    ts_start_ns: int | None,
    ts_end_ns: int | None,
    window_ms: int,
    trace_processor: TraceProcessor | None,
) -> tuple[pd.DataFrame, int]:
    """Run a timeline SQL query after resolving its effective time bounds."""
    resolved_ts_start_ns, resolved_ts_end_ns = _resolve_timeline_bounds(
        trace_filename,
        ts_start_ns,
        ts_end_ns,
        window_ms,
        trace_processor,
    )
    query = query_factory(resolved_ts_start_ns, resolved_ts_end_ns, window_ms)
    raw_timeline = run_query(
        trace_filename,
        query,
        trace_processor=trace_processor,
    )
    return raw_timeline, resolved_ts_start_ns


def _resolve_cluster_map(
    trace_filename: str,
    cluster_map: dict[str, list[int]] | None,
    trace_processor: TraceProcessor | None,
) -> dict[str, list[int]]:
    """Return the supplied CPU map or obtain one from the trace's cpu table."""
    if cluster_map is not None:
        return cluster_map
    return get_cluster_map(
        trace=trace_filename,
        trace_processor=trace_processor,
    )


def _format_thread_label(df: pd.DataFrame) -> pd.Series:
    """Return a stable, collision-resistant label for each traced thread."""
    process_name = df["process_name"].fillna("<unknown process>").astype(str)
    thread_name = df["thread_name"].fillna("<unknown thread>").astype(str)
    tid = df["tid"].fillna(-1).astype("int64").astype(str)
    utid = df["utid"].fillna(-1).astype("int64").astype(str)
    return process_name + ":" + thread_name + " (tid=" + tid + ", utid=" + utid + ")"


def _prepare_timeline(
    raw_timeline: pd.DataFrame,
    ts_start_ns: int,
    include_cpu: bool,
    include_thread_label: bool,
    cluster_map: dict[str, list[int]] | None = None,
) -> pd.DataFrame:
    """Convert a SQL result into the schema consumed by timeline graphs."""

    required_columns = _TIMELINE_RESULT_COLUMNS
    if include_cpu:
        required_columns = required_columns | _CPU_RESULT_COLUMNS
    if include_thread_label:
        required_columns = required_columns | _THREAD_RESULT_COLUMNS
    missing_columns = required_columns - set(raw_timeline.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"CPU utilisation query result is missing columns: {missing}")

    timeline = raw_timeline.rename(
        columns={
            "cpu_id": "cpu",
            "utilization_pct": "cpu_utilisation_perc",
        }
    ).copy()
    timeline["time_ms"] = (timeline["ts_ns"] - ts_start_ns) / 1_000_000.0
    if include_thread_label:
        timeline["thread_label"] = _format_thread_label(timeline)
    if cluster_map is not None:
        cpu_to_cluster = {
            cpu: cluster for cluster, cpus in cluster_map.items() for cpu in cpus
        }
        cpu_values = timeline["cpu"].fillna(-1)
        timeline["cluster"] = cpu_values.map(lambda cpu: cpu_to_cluster.get(int(cpu)))
        unknown_cpus = timeline.loc[timeline["cluster"].isna(), "cpu"].unique()
        if len(unknown_cpus) > 0:
            unknown_cpu_list = ", ".join(str(cpu) for cpu in sorted(unknown_cpus))
            raise ValueError(
                "cluster_map does not contain CPU IDs: " + unknown_cpu_list
            )
    return timeline


@cli_function
def get_cpu_utilisation_timeline_per_core_bounded(
    trace_filename: str,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    window_ms: int = _DEFAULT_WINDOW_MS,
    cluster_map: dict[str, list[int]] | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Return fixed-window CPU utilisation for every core in a trace.

    :trace_filename: Path to a Perfetto trace containing ``sched_slice`` data.
    :ts_start_ns: Inclusive analysis start in nanoseconds. Defaults to trace start.
    :ts_end_ns: Exclusive analysis end in nanoseconds. Defaults to trace end.
    :window_ms: Width of each utilisation window in milliseconds.
    :cluster_map: CPU-to-cluster mapping. Defaults to one obtained from the
                  trace's ``cpu`` table, and adds a ``cluster`` column.
    :trace_processor: Optional TraceProcessor instance.

    The result preserves the SQL timestamps in ``ts_ns`` and adds ``time_ms``
    relative to the effective analysis start, so the graph axis begins at 0ms.
    Additional graph-facing columns are ``cpu`` and ``cpu_utilisation_perc``.
    """
    cluster_map = _resolve_cluster_map(
        trace_filename,
        cluster_map,
        trace_processor,
    )
    raw_timeline, resolved_ts_start_ns = _get_raw_timeline(
        trace_filename,
        qb.cpu_utilization_timeline_per_core,
        ts_start_ns,
        ts_end_ns,
        window_ms,
        trace_processor,
    )
    return _prepare_timeline(
        raw_timeline,
        resolved_ts_start_ns,
        include_cpu=True,
        include_thread_label=False,
        cluster_map=cluster_map,
    )


@cli_function
def get_cpu_utilisation_timeline_per_thread_bounded(
    trace_filename: str,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    window_ms: int = _DEFAULT_WINDOW_MS,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Return fixed-window CPU utilisation for every active thread in a trace.

    :trace_filename: Path to a Perfetto trace containing ``sched_slice`` data.
    :ts_start_ns: Inclusive analysis start in nanoseconds. Defaults to trace start.
    :ts_end_ns: Exclusive analysis end in nanoseconds. Defaults to trace end.
    :window_ms: Width of each utilisation window in milliseconds.
    :trace_processor: Optional TraceProcessor instance.

    The result includes the graph-facing ``thread_label``, ``time_ms``, and
    ``cpu_utilisation_perc`` columns. ``time_ms`` starts at 0ms for the
    effective analysis window, while ``ts_ns`` retains the original timestamp.
    """
    raw_timeline, resolved_ts_start_ns = _get_raw_timeline(
        trace_filename,
        qb.cpu_utilization_timeline_per_thread,
        ts_start_ns,
        ts_end_ns,
        window_ms,
        trace_processor,
    )
    return _prepare_timeline(
        raw_timeline,
        resolved_ts_start_ns,
        include_cpu=False,
        include_thread_label=True,
    )


@cli_function
def get_cpu_utilisation_timeline_per_thread_per_core_bounded(
    trace_filename: str,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    window_ms: int = _DEFAULT_WINDOW_MS,
    cluster_map: dict[str, list[int]] | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Return fixed-window CPU utilisation for every thread/core pair.

    :trace_filename: Path to a Perfetto trace containing ``sched_slice`` data.
    :ts_start_ns: Inclusive analysis start in nanoseconds. Defaults to trace start.
    :ts_end_ns: Exclusive analysis end in nanoseconds. Defaults to trace end.
    :window_ms: Width of each utilisation window in milliseconds.
    :cluster_map: CPU-to-cluster mapping. Defaults to one obtained from the
                  trace's ``cpu`` table, and adds a ``cluster`` column.
    :trace_processor: Optional TraceProcessor instance.

    The result adds ``cpu``, ``thread_label``, ``time_ms``, and
    ``cpu_utilisation_perc`` for a per-thread, per-core timeline graph.
    ``time_ms`` starts at 0ms for the effective analysis window.
    """
    cluster_map = _resolve_cluster_map(
        trace_filename,
        cluster_map,
        trace_processor,
    )
    raw_timeline, resolved_ts_start_ns = _get_raw_timeline(
        trace_filename,
        qb.cpu_utilization_timeline_per_thread_per_core,
        ts_start_ns,
        ts_end_ns,
        window_ms,
        trace_processor,
    )
    return _prepare_timeline(
        raw_timeline,
        resolved_ts_start_ns,
        include_cpu=True,
        include_thread_label=True,
        cluster_map=cluster_map,
    )
