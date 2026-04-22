# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging

import numpy as np
import pandas as pd

from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.idle_freq import UNKNOWN_FREQ_VALUE
from pyfetto.perfetto_parser.utility import append_df_with_overwrite_check
from pyfetto.perfetto_parser.utils import (
    get_cluster,
    fetch_cpufreq_khz_counter,
    resolve_timestamps,
    update_cluster_map,
)
from pyfetto.perfetto_parser.cli_registry import cli_function


# Ingest (calls query_runner)


def _fetch_sched_switch_error(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    """Check for mismatched sched_switch TIDs."""
    return run_query(
        trace_filename, qb.sched_switch_error, trace_processor=trace_processor
    )


def _fetch_sched_thread_activity(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """Fetch raw scheduling thread activity, optionally bounded to [ts_start_ns, ts_end_ns].

    When both bounds are provided the SQL query uses an overlap filter,
    returning only slices that intersect the window.  When either is None the
    full trace is returned.
    """
    if ts_start_ns is not None and ts_end_ns is not None:
        query = qb.sched_thread_activity_bounded(ts_start_ns, ts_end_ns)
    else:
        query = qb.sched_thread_activity
    return run_query(trace_filename, query, trace_processor=trace_processor)


def fetch_kernel_thread_pids(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> set[int]:
    """Return the set of PIDs that are kernel threads.

    Kernel threads are children of kthreadd (pid 2).  In Linux (and Android),
    kthreadd is always pid 2 by boot ordering and is the parent of every
    kernel thread.  Returns an empty set if kthreadd is not present in the
    trace (e.g. non-Linux traces).
    """
    df = run_query(
        trace_filename, qb.kernel_thread_pids, trace_processor=trace_processor
    )
    return set(df["pid"].tolist()) if not df.empty else set()


# Transform (pure DataFrame logic)


def _transform_thread_activity(
    sched: pd.DataFrame,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """Filter and adjust thread activity DataFrame by time bounds.

    :sched: Raw sched_thread_activity DataFrame.
    :ts_start_ns: Optional start timestamp in nanoseconds.
    :ts_end_ns: Optional end timestamp in nanoseconds.
    """
    # We do not care about the swapper thread to calculate any of this info -
    # remove it.
    sched = sched.loc[sched.tid != 0]

    # Now do the filtering based on |ts_start_ns| and |ts_end_ns|
    if ts_start_ns is not None:
        # Keep anything that _ends_ after |ts_start_ns|
        sched = sched.loc[sched.ts_end_ns > ts_start_ns]
        # Adjust the ts_ns of any slice that overlaps |ts_start_ns|
        sched.loc[sched.ts_ns < ts_start_ns, "ts_ns"] = ts_start_ns
    if ts_end_ns is not None:
        # Keep anything that _starts_ before |ts_end_ns|
        sched = sched.loc[sched.ts_ns < ts_end_ns]
        # Adjust the ts_end_ns of any slice that overlaps |ts_end_ns|
        sched.loc[sched.ts_end_ns > ts_end_ns, "ts_end_ns"] = ts_end_ns

    # Recalculate the duration now that we have adjusted ts_ns / ts_end_ns
    sched["dur_ns"] = sched.ts_end_ns - sched.ts_ns

    # Remove entries with no valid duration
    sched = sched.loc[sched.dur_ns >= 0]

    # Replace missing process names with PID
    null_mask = sched["process_name"].isna()
    if null_mask.any():
        pid_str = sched.loc[null_mask, "pid"].apply(
            lambda x: str(int(x)) if pd.notna(x) else "unknown"
        )
        sched.loc[null_mask, "process_name"] = "PID_" + pid_str

    return sched.reset_index(drop=True)


def _compute_thread_cluster_residency(
    sched: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    perc_threshold: float,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """Compute thread time and cluster residency from thread activity.

    :sched: Thread activity DataFrame (from get_thread_activity_bounded).
    :cluster_map: Dict describing which cpus correspond to which cluster.
    :ts_start_ns: Start timestamp (or None, will be inferred from sched).
    :ts_end_ns: End timestamp (or None, will be inferred from sched).
    :perc_threshold: Only include threads above this percentage of bounds.
    """
    if ts_start_ns is None:
        # ts_start_ns not set; take the first ts_ns seen in sched
        ts_start_ns = sched.ts_ns.min()
    if ts_end_ns is None:
        # ts_end_ns not set; take the last ts_end_ns seen in sched
        ts_end_ns = sched.ts_end_ns.max()

    # Aggregate all slices to show the descending sorted runtime (in ms) for every thread.
    thread_time = sched[["process_name", "thread_name", "tid", "pid", "utid", "dur_ns"]]
    thread_time = (
        thread_time.groupby(["process_name", "thread_name", "tid", "pid", "utid"])
        .sum()
        .reset_index()
    )
    thread_time["runtime_ms"] = thread_time.dur_ns / 1e6
    del thread_time["dur_ns"]

    # Calculate some extra statistics for each thread.
    duration_ms = (ts_end_ns - ts_start_ns) / 1e6
    thread_time["perc_of_bounds"] = (thread_time["runtime_ms"] / duration_ms) * 100.0
    thread_time["perc_of_cputime"] = (
        thread_time["runtime_ms"] / sum(thread_time["runtime_ms"])
    ) * 100.0

    cpu_breakdowns = sched[["utid", "cpu", "dur_ns"]].groupby(["utid", "cpu"]).sum()

    present_cpus = list(set(sched["cpu"]))
    cluster_map = update_cluster_map(cluster_map, present_cpus=present_cpus)

    # Map each CPU to its cluster, compute per-utid percentage, then pivot
    cpu_to_cluster = {}
    for cluster_name, cpus in cluster_map.items():
        for cpu in cpus:
            cpu_to_cluster[cpu] = cluster_name

    cpu_pct = cpu_breakdowns.groupby("utid").transform(lambda x: x / x.sum() * 100.0)
    cpu_pct = cpu_pct.reset_index()
    cpu_pct["cluster"] = cpu_pct["cpu"].map(cpu_to_cluster)
    cluster_pct = (
        cpu_pct.groupby(["utid", "cluster"])["dur_ns"].sum().unstack(fill_value=0)
    )

    thread_time = thread_time.merge(
        cluster_pct, left_on="utid", right_index=True, how="left"
    )
    for cluster_name in cluster_map:
        if cluster_name in thread_time.columns:
            thread_time[cluster_name] = thread_time[cluster_name].fillna(0)

    # We only care about things that are more than X% of the time.
    if perc_threshold > 0.0:
        thread_time = thread_time.loc[thread_time.perc_of_bounds >= perc_threshold]

    thread_time = thread_time.sort_values(by="runtime_ms", ascending=False)
    thread_time = thread_time.reset_index()
    del thread_time["index"]

    return thread_time


_NON_CLUSTER_COLS = frozenset(
    {
        "process_name",
        "thread_name",
        "tid",
        "pid",
        "utid",
        "runtime_ms",
        "perc_of_bounds",
        "perc_of_cputime",
    }
)


def aggregate_threads_by_process(
    df_threads: pd.DataFrame,
    cluster_map: dict,
    kernel_grouping: str = "all",
    kernel_pids: set[int] | None = None,
) -> pd.DataFrame:
    """Aggregate thread-level data into per-process summaries.

    Takes the output of |get_thread_time_and_cluster_residency_bounded| and
    groups all threads belonging to the same process together, summing runtimes
    and recalculating cluster residency percentages.

    :df_threads: Thread-level DataFrame from get_thread_time_and_cluster_residency_bounded.
    :cluster_map: Dict mapping cluster names to CPU lists — used to identify cluster columns.
    :kernel_grouping: How to group kernel threads before aggregation:
        - "all": group all kernel threads under a single "kernel" process.
          Requires *kernel_pids* — the set of PIDs whose parent is kthreadd
          (pid 2).  In Linux (and Android), kthreadd is always pid 2 by boot
          ordering and is the parent of every kernel thread.
          See ``query_bank.kernel_thread_pids`` for the Perfetto SQL query.
        - "kworkers": group only kworker variants (name-prefix match) under
          a single "kworker" process. Does not require kernel_pids.
        - "none": no kernel-thread grouping.
    :kernel_pids: Set of process PIDs that are kernel threads.  Required when
        kernel_grouping="all", ignored otherwise.
    :return: Process-level DataFrame with the same column schema as the input.
    """
    if df_threads.empty:
        return df_threads.copy()

    df = df_threads.copy()

    if kernel_grouping == "all":
        if kernel_pids:
            kernel_mask = df["pid"].isin(kernel_pids)
            df.loc[kernel_mask, "process_name"] = "kernel"
    elif kernel_grouping == "kworkers":
        kworker_mask = df["process_name"].str.startswith("kworker") | df[
            "thread_name"
        ].str.startswith("kworker")
        df.loc[kworker_mask, "process_name"] = "kworker"

    cluster_cols = [c for c in df.columns if c not in _NON_CLUSTER_COLS]

    # Convert cluster percentages to absolute ms so they can be summed
    for col in cluster_cols:
        df[col] = df[col] * df["runtime_ms"] / 100

    agg_dict = {
        "runtime_ms": "sum",
        "perc_of_bounds": "sum",
        "perc_of_cputime": "sum",
        "pid": "first",
        "tid": "first",
    }
    if "utid" in df.columns:
        agg_dict["utid"] = "first"
    for col in cluster_cols:
        agg_dict[col] = "sum"

    df_process = df.groupby("process_name", as_index=False).agg(agg_dict)

    # Convert cluster ms back to percentages
    for col in cluster_cols:
        mask = df_process["runtime_ms"] > 0
        df_process.loc[mask, col] = (
            df_process.loc[mask, col] / df_process.loc[mask, "runtime_ms"] * 100
        )
        df_process[col] = df_process[col].fillna(0)

    df_process["thread_name"] = ""

    return df_process.sort_values(by="runtime_ms", ascending=False).reset_index(
        drop=True
    )


def calculate_thread_time_and_freq_cluster_residency_bounded(
    raw_thread: pd.DataFrame,
    raw_freq_khz: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    present_cpus: list[int],
    ts_start_ns: int,
    ts_end_ns: int,
    perc_threshold: float = 1.0,
) -> pd.DataFrame:
    """
    Do not use directly! Internal function to get the CPU time spent in each
    thread, at each operating point, on each cluster.

    :raw_thread: Obtain from |get_thread_activity_bounded|.
    :raw_freq_khz: Obtain with query in |get_thread_time_and_freq_cluster_residency_bounded|.
    :cluster_map: Dict describing which CPUs correspond to which cluster.
    :present_cpus: List describing which CPUs are present.
    :ts_start_ns: Start timestamp in nanoseconds.
    :ts_end_ns: End timestamp in nanoseconds.
    :perc_threshold: (Default: 1.0) Only include threads whose percentage of the
                     bounds period is greater than this, i.e. if your ts_start_ns
                     to ts_end_ns cover exactly 1000ms, only threads that had CPU
                     time greater than 10ms will be returned.

    This function returns a pandas.DataFrame. For each thread, it reports:
      process_name: string,
      thread_name: string,
      tid: int64, the thread identifier,
      pid: int64, the process this thread belongs to,
      cluster: string, the cluster this thread ran on,
      freq_khz: float64, the frequency this thread ran on in kHz,
      dur_ms: float64, the time spent in this state in milliseconds.
    """

    # Pre-extract columns as numpy arrays (avoids repeated DataFrame filtering)
    rt_cpu = raw_thread["cpu"].to_numpy()
    rt_ts = raw_thread["ts_ns"].to_numpy(dtype=np.int64)
    rt_ts_end = raw_thread["ts_end_ns"].to_numpy(dtype=np.int64)
    rt_utid = raw_thread["utid"].to_numpy(dtype=np.int64)

    rf_cpu = raw_freq_khz["cpu"].to_numpy()
    rf_ts = raw_freq_khz["ts_ns"].to_numpy(dtype=np.int64)
    rf_freq_khz = raw_freq_khz["freq_khz"].to_numpy(dtype=np.float64)

    # Build a utid -> (process_name, thread_name, tid, pid) lookup table.
    # utid uniquely identifies a thread in Perfetto, so we use it as a cheap
    # integer groupby key and resolve the string columns only once at the end.
    utid_lookup = (
        raw_thread[["utid", "process_name", "thread_name", "tid", "pid"]]
        .drop_duplicates(subset="utid")
        .set_index("utid")
    )

    # Map cluster names to integers for the numeric groupby
    cluster_names = sorted(cluster_map.keys())
    cluster_to_int = {name: i for i, name in enumerate(cluster_names)}

    # Accumulate per-CPU results as numeric arrays: (utid, cluster_int, freq_khz, dur_ns)
    cpu_results = []

    for cpu in present_cpus:
        # Filter per-CPU with boolean masks (replaces DataFrame .copy())
        t_mask = rt_cpu == cpu
        thread_ts = rt_ts[t_mask]
        thread_ts_end = rt_ts_end[t_mask]
        thread_utid = rt_utid[t_mask]

        f_mask = rf_cpu == cpu
        freq_ts = rf_ts[f_mask]
        freq_khz_value = rf_freq_khz[f_mask]

        # Deduplicate frequency events at the same timestamp (keep last)
        if len(freq_ts) > 0:
            unique_mask = np.ones(len(freq_ts), dtype=bool)
            unique_mask[:-1] = freq_ts[:-1] != freq_ts[1:]
            if not np.all(unique_mask):
                logging.warning(
                    "CPU %d: duplicate frequency timestamps found, "
                    "deduplicating (keeping last)",
                    cpu,
                )
                freq_ts = freq_ts[unique_mask]
                freq_khz_value = freq_khz_value[unique_mask]

        assert len(thread_ts) == len(np.unique(thread_ts)), (
            "Overlapping thread slice ts_ns values found in thread_activity"
        )
        assert len(thread_ts_end) == len(np.unique(thread_ts_end)), (
            "Overlapping thread slice ts_end_ns values found in thread_activity"
        )

        # Build sorted, deduplicated common timestamp array.
        # All inputs are already sorted, so stable sort (timsort) merges
        # pre-sorted runs in O(n) rather than O(n log n).
        all_ts = np.concatenate(
            [
                thread_ts,
                thread_ts_end,
                freq_ts,
                np.array([ts_start_ns, ts_end_ns], dtype=np.int64),
            ]
        )
        all_ts.sort(kind="stable")
        dedup_mask = np.empty(len(all_ts), dtype=bool)
        dedup_mask[0] = True
        dedup_mask[1:] = all_ts[1:] != all_ts[:-1]
        common_ts = all_ts[dedup_mask]
        n = len(common_ts)

        # Map thread identity via searchsorted (replaces .loc[] writes + ffill)
        thread_idx = np.searchsorted(thread_ts, common_ts, side="right") - 1
        valid_thread = thread_idx >= 0
        if len(thread_ts) > 0:
            safe_idx = np.maximum(thread_idx, 0)
            valid_thread &= common_ts < thread_ts_end[safe_idx]

        # Map frequency via searchsorted (replaces freq .loc[] + ffill)
        freq_idx = np.searchsorted(freq_ts, common_ts, side="right") - 1
        valid_freq = freq_idx >= 0

        out_freq_khz = np.full(n, UNKNOWN_FREQ_VALUE, dtype=np.float64)
        if np.any(valid_freq):
            out_freq_khz[valid_freq] = freq_khz_value[freq_idx[valid_freq]]

        cluster_int = cluster_to_int[get_cluster(cluster_map, cpu)]

        # Vectorised duration (replaces shift(-1) on DataFrame)
        dur_ns = np.empty(n, dtype=np.int64)
        if n > 1:
            dur_ns[:-1] = common_ts[1:] - common_ts[:-1]
        dur_ns[-1] = 0

        # Keep rows within bounds, with an active thread, and positive duration
        keep = (
            (common_ts >= ts_start_ns)
            & (common_ts <= ts_end_ns)
            & valid_thread
            & (dur_ns > 0)
        )
        n_keep = int(np.sum(keep))

        if n_keep > 0:
            kept_dur_ns = dur_ns[keep]
            kept_freq_khz = out_freq_khz[keep]

            # Warn about unknown frequencies
            total_dur_ns = kept_dur_ns.sum()
            unknown_dur_ns = kept_dur_ns[kept_freq_khz == UNKNOWN_FREQ_VALUE].sum()
            if unknown_dur_ns > 0 and total_dur_ns > 0:
                logging.warning(
                    "CPU%d: Frequency is unknown for %.2f%% of CPU time",
                    cpu,
                    unknown_dur_ns / total_dur_ns * 100,
                )
                logging.warning(
                    "CPU%d: Provide frequency at the start of trace to avoid this",
                    cpu,
                )

            # Store only numeric columns: (utid, cluster_int, freq_khz, dur_ns).
            # String columns are resolved once on the small grouped result.
            kept_utid = thread_utid[thread_idx[keep]]

            cpu_results.append(
                (
                    kept_utid,
                    np.full(n_keep, cluster_int, dtype=np.int8),
                    kept_freq_khz,
                    kept_dur_ns,
                )
            )

    # Build one DataFrame from all CPU results with numeric-only columns,
    # then groupby on (utid, cluster_int, freq_khz) — much faster than grouping
    # on 7 mixed object/numeric columns.
    if not cpu_results:
        all_cpu_summary = pd.DataFrame(
            columns=[
                "process_name",
                "thread_name",
                "tid",
                "pid",
                "utid",
                "cluster",
                "freq_khz",
                "dur_ns",
            ]
        )
    else:
        agg_df = pd.DataFrame(
            {
                "utid": np.concatenate([r[0] for r in cpu_results]),
                "cluster_int": np.concatenate([r[1] for r in cpu_results]),
                "freq_khz": np.concatenate([r[2] for r in cpu_results]),
                "dur_ns": np.concatenate([r[3] for r in cpu_results]),
            }
        )
        agg_df = (
            agg_df.groupby(["utid", "cluster_int", "freq_khz"], sort=False)["dur_ns"]
            .sum()
            .reset_index()
        )

        # Resolve string columns from the utid lookup table
        int_to_cluster = {i: name for name, i in cluster_to_int.items()}
        agg_df["cluster"] = agg_df["cluster_int"].map(int_to_cluster)
        agg_df = agg_df.join(utid_lookup, on="utid")
        all_cpu_summary = (
            agg_df[
                [
                    "process_name",
                    "thread_name",
                    "tid",
                    "pid",
                    "utid",
                    "cluster",
                    "freq_khz",
                    "dur_ns",
                ]
            ]
            .sort_values(
                [
                    "process_name",
                    "thread_name",
                    "tid",
                    "pid",
                    "utid",
                    "cluster",
                    "freq_khz",
                ],
            )
            .reset_index(drop=True)
        )

    # Filter threads based on perc_threshold
    bound_dur_ns = ts_end_ns - ts_start_ns
    df = all_cpu_summary.copy()
    df = (
        df[["process_name", "thread_name", "tid", "pid", "utid", "dur_ns"]]
        .groupby(["process_name", "thread_name", "tid", "pid", "utid"])
        .sum()
    )
    df = df.reset_index()
    df.loc[:, "perc_of_bounds"] = df["dur_ns"] / bound_dur_ns * 100
    df = df[df["perc_of_bounds"] >= perc_threshold]
    df = df.sort_values(by="perc_of_bounds", ascending=False)
    key_thread_idx = df.set_index(
        ["process_name", "thread_name", "tid", "pid", "utid"]
    ).index
    all_thread_idx = all_cpu_summary.set_index(
        ["process_name", "thread_name", "tid", "pid", "utid"]
    ).index

    all_cpu_summary = all_cpu_summary[all_thread_idx.isin(key_thread_idx)]
    all_cpu_summary = all_cpu_summary.reset_index(drop=True)

    # Format units (column assignment allows int64 -> float64 promotion)
    all_cpu_summary["dur_ns"] = all_cpu_summary["dur_ns"] / 1e6  # ns to ms

    # Format types
    all_cpu_summary = all_cpu_summary.astype(
        dtype={
            "process_name": "str",
            "thread_name": "str",
            "tid": "str",
            "pid": "str",
            "utid": "str",
            "cluster": "str",
            "freq_khz": "float",
            "dur_ns": "float",
        },
    )
    all_cpu_summary = all_cpu_summary.rename(columns={"dur_ns": "dur_ms"})

    return all_cpu_summary


def calculate_comparison_for_thread_time_and_cluster_residency_bounded(
    thread_info_A: pd.DataFrame,
    thread_info_B: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort_using_A: bool | None = None,
    sort_by_runtime: bool = True,
) -> pd.DataFrame:
    """
    Calculates the difference in runtimes of threads with respect to clusters between two traces A and B.

    It joins the two thread dataframes, obtained from |get_thread_time_and_cluster_residency_bounded|, on the `process_name` and `thread_name` columns.
    The join is an outer join, so all threads from both traces will be included. When threads are only present in one trace, their runtimes
    will be marked as zero for the trace they are absent from.

    :thread_info_A: the dataframe obtained by running |get_thread_time_and_cluster_residency_bounded| on trace A
    :thread_info_B: the dataframe obtained by running |get_thread_time_and_cluster_residency_bounded| on trace B
    :cluster_map: A dict describing which cpus correspond to which cluster
    :trace_A_name: (default: "Trace_A_") trace name used to append column names for trace A dataframe in returning df to resolve conflicts
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :trace_B_name: (default: "Trace_B_") trace name used to append column names for trace B dataframe in returning df to resolve conflicts
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :sort_using_A: (default: True) If trace A's values should be used to sort. If False, trace B's values will be used. If None, result is unsorted
    :sort_by_runtime: (default: True) If True, the result will be sorted by runtime. If False, it will be sorted by the process_name and thread_name

    This function returns a pandas dataframe. For each thread, it reports:
      process_name,
      thread_name,
      pid[`trace_A_name`] (i.e. the process this thread belongs to for trace A),
      runtime_ms[`trace_A_name`] (the time spent executing this thread for trace A),
      perc_of_bounds[`trace_A_name`] (runtime_ms[`trace_A_name`] / bounds for trace A),
      perc_of_cputime[`trace_A_name`] (runtime_ms[`trace_A_name`] / sum(every_thread.runtime_ms) for trace A),
      pid[`trace_B_name`] (i.e. the process this thread belongs to for trace B),
      runtime_ms[`trace_B_name`] (the time spent executing this thread for trace B),
      perc_of_bounds[`trace_B_name`] (runtime_ms[`trace_B_name`] / bounds for trace B),
      perc_of_cputime[`trace_B_name`] (runtime_ms[`trace_B_name`] / sum(every_thread.runtime_ms) for trace B),
      'cluster1_diff' (difference in runtimes between traces A and B (A - B) on the first cluster in |cluster_map| - will have same name as that key (i.e. "big"),
      'cluster1runtime_ms[`trace_A_name`]' (runtime of trace A on the first cluster in ms),
      'cluster1runtime_ms[`trace_B_name`]' (runtime of trace B on the first cluster in ms),
      'cluster2_diff' (difference in runtimes between traces A and B (A - B) on the second cluster in |cluster_map| - will have same name as that key (i.e. "mid"),
      'cluster2runtime_ms[`trace_A_name`]' (runtime of trace A on the first cluster in ms),
      'cluster2runtime_ms[`trace_B_name`]' (runtime of trace B on the first cluster in ms),
      etc
    """
    DIFF = "_diff"
    RUNTIME_MS = "runtime_ms"
    PROCESS_NAME = "process_name"
    THREAD_NAME = "thread_name"
    JOIN_ON = [PROCESS_NAME, THREAD_NAME]

    # warning if there are duplicate threads
    def _warn_for_duplicate_threads(
        thread_info: pd.DataFrame, trace_name: str
    ) -> pd.DataFrame:
        threads = thread_info[PROCESS_NAME] + ":" + thread_info[THREAD_NAME]
        thread_set = set(threads)
        if len(thread_set) != len(threads):
            counter = set()
            duplicates = []
            for thread in threads:
                if thread in counter:
                    duplicates.append(thread)
                else:
                    counter.add(thread)
            logging.warning(
                f"Certain threads are duplicated for trace {trace_name}: {duplicates}. These might result in errors in comparison."
            )

    _warn_for_duplicate_threads(thread_info_A, trace_A_name)
    _warn_for_duplicate_threads(thread_info_B, trace_B_name)

    def _suffix_trace_columns(
        thread_info: pd.DataFrame, trace_name: str
    ) -> pd.DataFrame:
        """add trace name to the ends of column names to ensure no conflicts at join time"""
        new_columns = []
        # copying to prevent affecting original df
        thread_info = thread_info.copy()
        for col in thread_info.columns:
            if col in JOIN_ON:
                new_columns.append(col)
            else:
                new_columns.append(f"{col}{trace_name}")
        thread_info.columns = new_columns
        return thread_info

    thread_info_A = _suffix_trace_columns(thread_info_A, trace_A_name)
    thread_info_B = _suffix_trace_columns(thread_info_B, trace_B_name)

    compare_df = pd.merge(
        thread_info_A,
        thread_info_B,
        on=JOIN_ON,
        how="outer",
        suffixes=[trace_A_name, trace_B_name],
    )

    def _calculate_per_cluster_runtimes(cluster: str, trace_name: str) -> pd.DataFrame:
        """calculate the runtime for each cluster based on total runtime and utilisation"""
        if f"{cluster}{trace_name}" not in compare_df.columns:
            # fill with zeros if absent
            compare_df[f"{cluster}{trace_name}"] = 0
        compare_df[f"{cluster}{trace_name}"] = compare_df[
            f"{cluster}{trace_name}"
        ].fillna(0)
        compare_df[f"{RUNTIME_MS}{trace_name}"] = compare_df[
            f"{RUNTIME_MS}{trace_name}"
        ].fillna(0)

        runtimes = compare_df[f"{cluster}{RUNTIME_MS}{trace_name}"] = (
            compare_df[f"{cluster}{trace_name}"]
            * compare_df[f"{RUNTIME_MS}{trace_name}"]
            / 100
        )
        return runtimes

    for cluster, _ in cluster_map.items():
        # filling in NaN with zeros for the purpose of calculating difference
        runtimes_A = _calculate_per_cluster_runtimes(cluster, trace_A_name)
        runtimes_B = _calculate_per_cluster_runtimes(cluster, trace_B_name)

        compare_df[f"{cluster}{DIFF}"] = runtimes_A - runtimes_B

    if sort_using_A is not None:
        sort_trace_name = trace_A_name if sort_using_A else trace_B_name
        sort_by = (
            f"{RUNTIME_MS}{sort_trace_name}"
            if sort_by_runtime
            else [PROCESS_NAME, THREAD_NAME]
        )

        compare_df.sort_values(by=sort_by, inplace=True, ascending=False)
        compare_df = compare_df.reset_index(drop=True)

    return compare_df


# Public API


@cli_function
def get_thread_activity_bounded(
    trace_filename: str,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    sched = _fetch_sched_thread_activity(
        trace_filename, trace_processor, ts_start_ns=ts_start_ns, ts_end_ns=ts_end_ns
    )
    return _transform_thread_activity(
        sched, ts_start_ns=ts_start_ns, ts_end_ns=ts_end_ns
    )


@cli_function
def get_thread_time_and_cluster_residency_bounded(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    trace_processor: TraceProcessor | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    perc_threshold: float = 1.0,
    thread_activity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Get the CPU time spent in each thread, and percentage of that CPU time spent on different clusters.
    Chart use: Thread summary - largely superseded by thread frequency and residency summary chart - see |get_thread_time_and_freq_cluster_residency_bounded|.

    :trace_filename: The path to a perfetto trace that has 'sched_switch' ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :perc_threshold: (default: 1.0) Only include threads whose percentage of the bounds period is greater than this
                     (i.e. if your ts_start_ns to ts_end_ns cover exactly 1000ms, only threads that had CPUtime greater
                     than 10ms will be returned)
    :thread_activity: Output from |get_thread_activity_bounded|. Will be calculated automatically if not provided.

    This function returns a pandas dataframe. For each thread, it reports:
      tid (the thread identifier),
      process_name,
      thread_name,
      pid (the process this thread belongs to),
      runtime_ms (the time spent executing this thread),
      perc_of_bounds (runtime_ms / bounds),
      perc_of_cputime (runtime_ms / sum(every_thread.runtime_ms)),
      'cluster1' (percentage of runtime_ms on the first cluster in |cluster_map| - will have same name as that key (i.e. "big")
      'cluster2' (percentage of runtime_ms on the second cluster in |cluster_map| - will have same name as that key (i.e. "mid")
      etc
    """
    if not _fetch_sched_switch_error(trace_filename, trace_processor).empty:
        logging.error("mismatched_sched_switch_tids error detected. Exiting...")
        return pd.DataFrame()

    if thread_activity is None:
        sched = get_thread_activity_bounded(
            trace_filename,
            ts_start_ns,
            ts_end_ns,
            trace_processor=trace_processor,
        )
    else:
        sched = thread_activity

    return _compute_thread_cluster_residency(
        sched,
        cluster_map,
        perc_threshold,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
    )


def get_comparison_thread_time_and_cluster_residency_bounded(
    trace_filename_A: str,
    trace_filename_B: str,
    cluster_map: dict[str, list[int]],
    trace_processor_a: TraceProcessor | None = None,
    trace_processor_b: TraceProcessor | None = None,
    ts_start_A_ns: int | None = None,
    ts_end_A_ns: int | None = None,
    ts_start_B_ns: int | None = None,
    ts_end_B_ns: int | None = None,
    perc_threshold_A: float = 1.0,
    perc_threshold_B: float = 1.0,
    thread_activity_A: pd.DataFrame | None = None,
    thread_activity_B: pd.DataFrame | None = None,
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort_using_A: bool | None = None,
    sort_by_runtime: bool = True,
) -> pd.DataFrame:
    """Compares the CPU time spent in each thread, and percentage of that CPU time spent on different clusters for two traces, A and B.
    It joins the two thread dataframes, obtained from |get_thread_time_and_cluster_residency_bounded|, on the `process_name` and `thread_name` columns.
    The output is a dataframe which contains a difference in runtime values (calculated as [trace A runtimes] - [trace B runtimes])

    :trace_filename_A: The path to a perfetto trace that has 'sched_switch' ftrace events.
    :trace_filename_B: The path to a perfetto trace that has 'sched_switch' ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :trace_processor_a: Optional TraceProcessor instance for trace A (from query_runner.get_trace_processor(trace_filename_A)).
    :trace_processor_b: Optional TraceProcessor instance for trace B (from query_runner.get_trace_processor(trace_filename_B)).
    :ts_start_A_ns: Optional start timestamp in nanoseconds for trace A
    :ts_end_A_ns: Optional end timestamp in nanoseconds for trace A
    :ts_start_B_ns: Optional start timestamp in nanoseconds for trace B
    :ts_end_B_ns: Optional end timestamp in nanoseconds for trace B
    :perc_threshold_A: (default: 1.0) For trace A: Only include threads whose percentage of the bounds period is greater than this
                     (i.e. if your ts_start_A_ns to ts_end_A_ns cover exactly 1000ms, only threads that had CPUtime greater
                     than 10ms will be returned)
    :perc_threshold_B: (default: 1.0) For trace B: Only include threads whose percentage of the bounds period is greater than this
                     (i.e. if your ts_start_B_ns to ts_end_B_ns cover exactly 1000ms, only threads that had CPUtime greater
                     than 10ms will be returned)
    :thread_activity_A: (Optional) For trace A: Output from |get_thread_activity_bounded|. Will be calculated automatically if not provided.
    :thread_activity_B: (Optional) For trace B: Output from |get_thread_activity_bounded|. Will be calculated automatically if not provided.
    :trace_A_name: (default: "Trace_A_") trace name used to append column names for trace A dataframe in returning df to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :trace_B_name: (default: "Trace_B_") trace name used to append column names for trace B dataframe in returning df to resolve conflicts
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :sort_using_A: (default: True) If trace A's values should be used to sort. If False, trace B's values will be used. If None, result is unsorted
    :sort_by_runtime: (default: True) If True, the result will be sorted by runtime. If False, it will be sorted by the process_name and thread_name

    This function returns a pandas dataframe. For each thread, it reports:
      process_name,
      thread_name,
      pid[`trace_A_name`] (i.e. the process this thread belongs to for trace A),
      runtime_ms[`trace_A_name`] (the time spent executing this thread for trace A),
      perc_of_bounds[`trace_A_name`] (runtime_ms[`trace_A_name`] / bounds for trace A),
      perc_of_cputime[`trace_A_name`] (runtime_ms[`trace_A_name`] / sum(every_thread.runtime_ms) for trace A),
      pid[`trace_B_name`] (i.e. the process this thread belongs to for trace B),
      runtime_ms[`trace_B_name`] (the time spent executing this thread for trace B),
      perc_of_bounds[`trace_B_name`] (runtime_ms[`trace_B_name`] / bounds for trace B),
      perc_of_cputime[`trace_B_name`] (runtime_ms[`trace_B_name`] / sum(every_thread.runtime_ms) for trace B),
      'cluster1_diff' (difference in runtimes between traces A and B (A - B) on the first cluster in |cluster_map| - will have same name as that key (i.e. "big"),
      'cluster1[`trace_A_name`]runtime_ms' (runtime of trace A on the first cluster in ms),
      'cluster1[`trace_B_name`]runtime_ms' (runtime of trace B on the first cluster in ms),
      'cluster2_diff' (difference in runtimes between traces A and B (A - B) on the second cluster in |cluster_map| - will have same name as that key (i.e. "mid"),
      'cluster2[`trace_A_name`]runtime_ms' (runtime of trace A on the first cluster in ms),
      'cluster2[`trace_B_name`]runtime_ms' (runtime of trace B on the first cluster in ms),
      etc
    """
    thread_df_A = get_thread_time_and_cluster_residency_bounded(
        trace_filename_A,
        cluster_map,
        trace_processor=trace_processor_a,
        ts_start_ns=ts_start_A_ns,
        ts_end_ns=ts_end_A_ns,
        perc_threshold=perc_threshold_A,
        thread_activity=thread_activity_A,
    )

    thread_df_B = get_thread_time_and_cluster_residency_bounded(
        trace_filename_B,
        cluster_map,
        trace_processor=trace_processor_b,
        ts_start_ns=ts_start_B_ns,
        ts_end_ns=ts_end_B_ns,
        perc_threshold=perc_threshold_B,
        thread_activity=thread_activity_B,
    )

    return calculate_comparison_for_thread_time_and_cluster_residency_bounded(
        thread_df_A,
        thread_df_B,
        cluster_map,
        trace_A_name=trace_A_name,
        trace_B_name=trace_B_name,
        sort_using_A=sort_using_A,
        sort_by_runtime=sort_by_runtime,
    )


@cli_function
def get_thread_time_and_freq_cluster_residency_bounded(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    trace_processor: TraceProcessor | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    initial_freqs: dict[int, int] | None = None,
    perc_threshold: float = 1.0,
    thread_activity: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Get the CPU time spent in each thread, at each operating point, on each cluster.
    Chart use: create thread plots using pyfetto-graph.create_thread_freq_summary_graph

    :trace_filename: The path to a perfetto trace with 'cpufreq' and 'sched' ftrace events.
    :cluster_map: Dict describing which CPUs correspond to which cluster.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start_ns: Optional start timestamp in nanoseconds.
    :ts_end_ns: Optional end timestamp in nanoseconds.
    :initial_freqs: Optional dictionary with initial frequencies for each core at ts_start_ns (in kHz).
    :perc_threshold: (Default: 1.0) Only include threads whose percentage of the bounds period is greater than this,
                     i.e. if your ts_start_ns to ts_end_ns cover exactly 1000ms, only threads that had CPU time greater
                     than 10ms will be returned.
    :thread_activity: Optional output from |get_thread_activity_bounded|. Will be calculated automatically if not provided.

    This function returns a pandas.DataFrame. For each thread, it reports:
      process_name: string,
      thread_name: string,
      tid: int64, the thread identifier,
      pid: int64, the process this thread belongs to,
      cluster: string, the cluster this thread ran on,
      freq_khz: float64, the frequency this thread ran on in kHz,
      dur_ms: float64, the time spent in this state in milliseconds.
    """
    if initial_freqs is None:
        initial_freqs = {}

    # When bounds are provided, resolve any missing one and use bounded SQL
    # queries. When both are None, fetch unbounded and derive bounds from the
    # data (preserving original behaviour).
    caller_provided_bounds = ts_start_ns is not None or ts_end_ns is not None
    if caller_provided_bounds:
        ts_start_ns, ts_end_ns = resolve_timestamps(
            trace_filename, ts_start_ns, ts_end_ns, trace_processor
        )

    # Query for thread info
    if thread_activity is not None:
        raw_thread = thread_activity.copy()
    else:
        raw_thread = get_thread_activity_bounded(
            trace_filename,
            ts_start_ns,
            ts_end_ns,
            trace_processor=trace_processor,
        )

    # Query for frequency info — use bounded query only when bounds were given
    raw_freq_khz = fetch_cpufreq_khz_counter(
        trace_filename,
        trace_processor,
        ts_start_ns=ts_start_ns if caller_provided_bounds else None,
        ts_end_ns=ts_end_ns if caller_provided_bounds else None,
    )
    if raw_freq_khz.empty and initial_freqs is None:
        logging.error(
            "No frequency information is present for this trace and initial_freqs was not provided either"
        )
        logging.error("Either use a trace with cpufreq events or provide initial_freqs")
        return pd.DataFrame(
            data=[],
            columns=[
                "process_name",
                "thread_name",
                "tid",
                "pid",
                "utid",
                "cluster",
                "freq_khz",
                "dur_ms",
            ],
        )

    # Find present CPUs — derive from already-fetched freq data to avoid
    # expensive full ftrace_event scan
    present_cpus = sorted(set(raw_freq_khz["cpu"]))

    # Derive bounds from data when caller didn't provide them
    if ts_start_ns is None:
        ts_start_ns = min(raw_thread["ts_ns"].min(), raw_freq_khz["ts_ns"].min())
    if ts_end_ns is None:
        ts_end_ns = max(raw_thread["ts_end_ns"].max(), raw_freq_khz["ts_ns"].max())

    # Add initial frequency information if provided
    if len(initial_freqs) != 0:
        freq_khz_rows_data = [
            {"ts_ns": ts_start_ns, "cpu": cpu, "freq_khz": freq_khz}
            for (cpu, freq_khz) in initial_freqs.items()
            if cpu in present_cpus
        ]
        freq_khz_rows_msgs = [
            f"CPU{cpu} frequency information already exists for ts_start_ns, "
            "overwriting period with initial_freqs"
            for cpu in initial_freqs.keys()
            if cpu in present_cpus
        ]
        raw_freq_khz = append_df_with_overwrite_check(
            df=raw_freq_khz,
            cols_overwrite_check=["cpu"],
            rows_data=freq_khz_rows_data,
            rows_msgs=freq_khz_rows_msgs,
        )

    df_summary = calculate_thread_time_and_freq_cluster_residency_bounded(
        raw_thread,
        raw_freq_khz,
        cluster_map,
        present_cpus,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
        perc_threshold=perc_threshold,
    )

    return df_summary
