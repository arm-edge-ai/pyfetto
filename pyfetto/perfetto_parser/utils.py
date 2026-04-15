# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

from collections import defaultdict
from collections.abc import Sequence
import logging

import pandas as pd

from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
from pyfetto.perfetto_parser.cli_registry import cli_function
import pyfetto.perfetto_parser.query_bank as qb

BACK_FROM_IDLE_VALUE = 4294967295


# Shared helpers


def update_cluster_map(
    cluster_map: dict[str, list[int]],
    present_cpus: Sequence[int] = (),
    present_clusters: Sequence[str] = (),
) -> dict[str, list[int]]:
    """Return a new cluster map dictionary based on present cpus/clusters.

    :cluster_map: A dict describing which cpus correspond to which cluster.
    :present_cpus: A list of the present cpus
    :present_clusters: A list of the present clusters
    """
    new_cluster_map = defaultdict(list)
    if present_clusters:
        for cluster in cluster_map:
            if cluster in present_clusters:
                new_cluster_map[cluster] = cluster_map[cluster]
    if present_cpus:
        for cluster in cluster_map:
            for core in cluster_map[cluster]:
                if core in present_cpus:
                    new_cluster_map[cluster].append(core)
    return new_cluster_map


# Write frequency samples
def get_cluster(cluster_map: dict[str, list[int]], cpu: int) -> str:
    """
    Get cluster name of |cpu| from |cluster_map|.
    """
    for cluster in cluster_map:
        if cpu in cluster_map[cluster]:
            return cluster
    raise ValueError("get_cluster: Given cpu not found in cluster_map")


@cli_function
def get_offline_cpus(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> list[int]:
    """Return list of CPU IDs that were offline during the trace (or time range).

    :trace_filename: The path to a perfetto trace.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start: Optional start timestamp (nanoseconds). If None, uses trace start.
    :ts_end: Optional end timestamp (nanoseconds). If None, uses trace end.

    Offline CPUs are detected by checking for CPUs that exist in the cpu table
    but have no scheduling events in sched_slice within the specified time range.
    """
    if ts_start is None and ts_end is None:
        df = run_query(trace_filename, qb.offline_cpus, trace_processor=trace_processor)
    else:
        # Fill in missing bounds from trace
        ts_start, ts_end = resolve_timestamps(
            trace_filename, ts_start, ts_end, trace_processor
        )

        df = run_query(
            trace_filename,
            qb.offline_cpus_bounded(ts_start=ts_start, ts_end=ts_end),
            trace_processor=trace_processor,
        )

    return list(df.cpu) if not df.empty else []


@cli_function
def get_present_cpus(
    trace_filename: str | None = None,
    raw_trace: pd.DataFrame | None = None,
    trace_processor: TraceProcessor | None = None,
) -> list[int]:
    """Find available cpus from perfetto trace or from raw trace.

    :trace_filename: str - The filename of the trace to be parsed.
    :raw_trace: pd.DataFrame - The pandas DataFrame returned by get_raw_idle_and_freq_residency_info.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    """
    if trace_filename is not None:
        tmp_df = run_query(
            trace_filename, qb.ftrace_cpus, trace_processor=trace_processor
        )
        if tmp_df.empty:
            logging.warning(
                "No ftrace events found in trace. The trace may not contain ftrace data."
            )
            return []
        if "cpu" not in tmp_df.columns:
            logging.error(
                "Unexpected query result: 'cpu' column missing. Trace file may be corrupted."
            )
            return []
        return list(set(tmp_df.cpu))
    if raw_trace is not None:
        if raw_trace.empty:
            logging.warning("raw_trace DataFrame is empty. No CPU data available.")
            return []
        if "cpu" not in raw_trace.columns:
            logging.error(
                "raw_trace DataFrame missing 'cpu' column. "
                "Ensure it was created by get_raw_idle_and_freq_residency_info()."
            )
            return []
        return list(set(raw_trace.cpu))
    logging.error("Please provide one of the parameters, trace_filename or raw_trace.")
    return []


# Extracted shared patterns


def resolve_timestamps(
    trace_filename: str,
    ts_start: int | None = None,
    ts_end: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> tuple[int, int]:
    """Return (ts_start, ts_end), querying the trace for any that are None."""
    if ts_start is not None and ts_end is not None:
        return ts_start, ts_end
    row = run_query(
        trace_filename, qb.trace_bounds, trace_processor=trace_processor
    ).iloc[0]
    if ts_start is None:
        ts_start = row.start_ts
    if ts_end is None:
        ts_end = row.end_ts
    return ts_start, ts_end


def resolve_marker_timestamps(
    trace_filename: str,
    marker_pattern: str,
    trace_processor: TraceProcessor | None = None,
) -> tuple[int | None, int | None]:
    """Query ftrace print events matching marker_pattern, return (first_ts, last_ts).

    :param marker_pattern: A SQL LIKE pattern (e.g. ``'ARM_%'``).
    :returns: ``(first_ts, last_ts)`` in nanoseconds, or ``(None, None)`` if no
        matching events are found.
    """
    df = run_query(
        trace_filename,
        qb.ftrace_marker_events(marker_pattern),
        trace_processor=trace_processor,
    )
    if df.empty:
        logging.warning(
            "No ftrace marker events found matching pattern %r", marker_pattern
        )
        return None, None
    return int(df["ts"].iloc[0]), int(df["ts"].iloc[-1])


def fetch_freq_khz_counter(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> pd.DataFrame:
    """Fetch CPU frequency counter events, optionally bounded to [ts_start, ts_end].

    When both ts_start and ts_end are provided, the SQL query filters at the
    database level and includes the last event per CPU before ts_start for
    state initialisation.  When either is None the full trace is returned.

    :trace_filename: Path to a perfetto trace.
    :trace_processor: Optional TraceProcessor instance.
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.
    """
    if ts_start is not None and ts_end is not None:
        query = qb.cpufreq_counter_bounded(ts_start, ts_end)
    else:
        query = qb.cpufreq_counter
    return run_query(trace_filename, query, trace_processor=trace_processor)


def fetch_cpufreq_counter(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> pd.DataFrame:
    """Backward-compatible wrapper for |fetch_freq_khz_counter|."""
    return fetch_freq_khz_counter(
        trace_filename,
        trace_processor=trace_processor,
        ts_start=ts_start,
        ts_end=ts_end,
    )


def fetch_cpuidle_counter(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> pd.DataFrame:
    """Fetch CPU idle counter events, optionally bounded to [ts_start, ts_end].

    When both ts_start and ts_end are provided, the SQL query filters at the
    database level and includes the last event per CPU before ts_start for
    state initialisation.  When either is None the full trace is returned.

    :trace_filename: Path to a perfetto trace.
    :trace_processor: Optional TraceProcessor instance.
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.
    """
    if ts_start is not None and ts_end is not None:
        query = qb.cpuidle_counter_bounded(ts_start, ts_end)
    else:
        query = qb.cpuidle_counter
    return run_query(trace_filename, query, trace_processor=trace_processor)


def fetch_freq_khz_and_cpuidle_counters(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fetch both cpufreq (returned as cpufreq_khz) and cpuidle counter events in a single query.

    Returns (cpufreq_khz_df, cpuidle_df) tuple with columns ts, cpu, value each.

    When both ts_start and ts_end are provided, the SQL query filters at the
    database level and includes the last event per CPU per counter type before
    ts_start for state initialisation.  When either is None the full trace is
    returned.

    :trace_filename: Path to a perfetto trace.
    :trace_processor: Optional TraceProcessor instance.
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.
    """
    if ts_start is not None and ts_end is not None:
        query = qb.cpuidle_and_cpufreq_counter_bounded(ts_start, ts_end)
    else:
        query = qb.cpuidle_and_cpufreq_counter
    combined = run_query(
        trace_filename,
        query,
        trace_processor=trace_processor,
    )
    cpufreq_khz_df = combined.loc[
        combined["name"] == "cpufreq_khz", ["ts", "cpu", "value"]
    ]
    cpuidle_df = combined.loc[combined["name"] == "cpuidle", ["ts", "cpu", "value"]]
    return cpufreq_khz_df.reset_index(drop=True), cpuidle_df.reset_index(drop=True)


def fetch_cpufreq_and_cpuidle_counters(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backward-compatible wrapper for |fetch_freq_khz_and_cpuidle_counters|."""
    return fetch_freq_khz_and_cpuidle_counters(
        trace_filename,
        trace_processor=trace_processor,
        ts_start=ts_start,
        ts_end=ts_end,
    )


def bound_dataframe(
    df: pd.DataFrame,
    ts_start: int | None = None,
    ts_end: int | None = None,
    ts_col: str = "ts",
    ts_end_col: str = "ts_end",
) -> pd.DataFrame:
    """Filter DataFrame rows to [ts_start, ts_end] and recalculate dur."""
    if df.empty:
        return df
    df = df.copy()
    if ts_start is not None:
        df = df.loc[df[ts_end_col] > ts_start]
        df.loc[df[ts_col] < ts_start, ts_col] = ts_start
    if ts_end is not None:
        df = df.loc[df[ts_col] < ts_end]
        df.loc[df[ts_end_col] > ts_end, ts_end_col] = ts_end
    df["dur"] = df[ts_end_col] - df[ts_col]
    return df.loc[df["dur"] >= 0].reset_index(drop=True)


def compare_traces(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    join_on: list[str],
    diff_cols: list[str],
    trace_a_name: str = "Trace_A_",
    trace_b_name: str = "Trace_B_",
    sort_col: str | None = None,
    sort_using_a: bool = True,
) -> pd.DataFrame:
    """Outer-merge two DataFrames and compute diffs on specified columns."""
    merged = pd.merge(
        df_a, df_b, how="outer", on=join_on, suffixes=[trace_a_name, trace_b_name]
    )
    for col in diff_cols:
        col_a = f"{col}{trace_a_name}"
        col_b = f"{col}{trace_b_name}"
        merged[[col_a, col_b]] = merged[[col_a, col_b]].fillna(0.0)
        merged[f"{col}_diff"] = merged[col_a] - merged[col_b]
    if sort_col:
        sort_trace = trace_a_name if sort_using_a else trace_b_name
        merged = merged.sort_values(
            by=f"{sort_col}{sort_trace}", ascending=False
        ).reset_index(drop=True)
    return merged
