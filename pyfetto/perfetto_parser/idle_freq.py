# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging

import numpy as np
import pandas as pd

from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.utility import append_df_with_overwrite_check
from pyfetto.perfetto_parser.utils import (
    BACK_FROM_IDLE_VALUE,
    get_present_cpus,
    resolve_timestamps,
)
from pyfetto.perfetto_parser.cli_registry import cli_function

# Sentinel value assigned by the state machine when CPU frequency is indeterminate
# (e.g. trace starts mid-execution, or back-from-idle with no prior freq event).
UNKNOWN_FREQ_VALUE = -1.0
# ---------------------------------------------------------------------------
# --- Transform (pure DataFrame logic) ---
# ---------------------------------------------------------------------------


def build_trace_single_dfs(
    trace_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Experimental version: return 3 single DataFrames instead of dicts.
    """
    cpuidle_df = trace_df[trace_df["name"] == "cpuidle"].reset_index(drop=True)
    cpufreq_khz_df = trace_df[trace_df["name"] == "cpufreq_khz"].reset_index(drop=True)
    suspend_df = trace_df[trace_df["name"] == "suspend"].reset_index(drop=True)

    return cpuidle_df, cpufreq_khz_df, suspend_df


def calculate_idle_and_freq_residency_activity_for_cpu_bounded(
    cpu_id: int,
    cpuidle_cpu: pd.DataFrame | None,
    cpufreq_khz_cpu: pd.DataFrame | None,
    suspend_cpu: pd.DataFrame | None,
    trace_first_ts_ns: int,
    trace_last_ts_ns: int,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """
    UPDATED version of calculate_idle_and_freq_residency_activity_for_cpu_bounded.

    Inputs are already filtered per CPU and per event type, each containing:
      ts_ns, name, cpu, value

    Each row of the dataframe contains the following information:
      ts_ns: int - the timestamp of the activity (measured in nanoseconds)
      name:  "cpuidle"/"cpufreq_khz" - indicates if this event was a change in frequency or idle state
      cpu: int - which CPU id this event relates to.
      value: float - the value of the frequency (in kHz for "cpufreq_khz" rows) or the idle state, -1.0 means unknown frequency.
      dur_ns: int - the period of time (in nanoseconds) the event was in this frequency or idle state
    """

    def _preprocess_keep(
        df: pd.DataFrame | None,
        ts_start_ns_: int | None,
        ts_end_ns_: int | None,
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(
                columns=["ts_ns", "name", "cpu", "value", "keep_this_row"]
            )

        df = df[["ts_ns", "name", "cpu", "value"]].copy()

        ts_ns_arr = df["ts_ns"].to_numpy(dtype=np.int64)

        # Create NumPy array of dur_ns values in order to calculate each row's end ts_ns.
        dur_ns = np.empty_like(ts_ns_arr)
        if len(ts_ns_arr) > 1:
            dur_ns[:-1] = ts_ns_arr[1:] - ts_ns_arr[:-1]
        dur_ns[-1] = 0

        # Create NumPy array of ts_end_ns values.
        ts_end_ns_arr = ts_ns_arr + dur_ns
        # create NumPy array Boolean mask with all True values
        keep_col = np.ones(len(df), dtype=bool)

        if ts_start_ns_ is not None:
            # keep_col remains True unless ts_start_ns_ is after the current row's ts_end_ns.
            keep_col &= ts_end_ns_arr >= ts_start_ns_
            if ts_ns_arr[-1] < ts_start_ns_:
                keep_col[-1] = True

        if ts_end_ns_ is not None:
            # keep_col remains True (if it currently is) unless ts_end_ns_ is before the current row's ts_ns.
            keep_col &= ts_ns_arr <= ts_end_ns_

        df["keep_this_row"] = keep_col
        return df

    # Preprocess each stream
    cpuidle_cpu = _preprocess_keep(cpuidle_cpu, ts_start_ns, ts_end_ns)
    cpufreq_khz_cpu = _preprocess_keep(cpufreq_khz_cpu, ts_start_ns, ts_end_ns)
    suspend_cpu = _preprocess_keep(suspend_cpu, ts_start_ns, ts_end_ns)

    # Combine and sort by ts_ns
    df_list = [cpufreq_khz_cpu, cpuidle_cpu, suspend_cpu]

    df_list = [df for df in df_list if df is not None and not df.empty]

    if not df_list:
        logging.warning("This trace has no frequency nor idle info for CPU%s.", cpu_id)
        return pd.DataFrame()

    activity_df = pd.concat(df_list, ignore_index=True)
    activity_df.sort_values("ts_ns", inplace=True, ignore_index=True)

    # Move to numpy for fast state-machine processing
    keep = activity_df["keep_this_row"].to_numpy(dtype=bool, copy=True)
    name = activity_df["name"].to_numpy(dtype=object, copy=True)
    value = activity_df["value"].to_numpy(dtype=float, copy=True)
    ts_ns = activity_df["ts_ns"].to_numpy(dtype=np.int64)

    freq_keep_mask = keep & (name == "cpufreq_khz")
    idle_keep_mask = keep & (name == "cpuidle")

    if not np.any(freq_keep_mask):
        if ts_start_ns is None and ts_end_ns is None:
            logging.warning("This trace has no frequency info for CPU%s.", cpu_id)
        else:
            logging.warning(
                "This filtered trace has no frequency info for CPU%s.", cpu_id
            )
        return pd.DataFrame()

    skip_idle = False
    if not np.any(idle_keep_mask):
        if ts_start_ns is None and ts_end_ns is None:
            logging.warning("This trace has no idle info for CPU%s.", cpu_id)
        else:
            logging.warning("This filtered trace has no idle info for CPU%s.", cpu_id)
        logging.warning("Assuming trace started in a non-idle state for CPU%s.", cpu_id)
        skip_idle = True

    first_freq_index = int(np.flatnonzero(freq_keep_mask)[0])

    currently_idle = False
    last_idle_state: float | None = None

    if not skip_idle:
        first_idle_index = int(np.flatnonzero(idle_keep_mask)[0])

        real_ts_start = trace_first_ts_ns if ts_start_ns is None else ts_start_ns
        real_ts_end = trace_last_ts_ns if ts_end_ns is None else ts_end_ns
        trace_dur = real_ts_end - real_ts_start if real_ts_end > real_ts_start else 0

        first_idle_state = value[first_idle_index]
        missing_idle_perc = 0.0
        if trace_dur > 0:
            missing_idle_perc = (
                (ts_ns[first_idle_index] - real_ts_start) / trace_dur * 100.0
            )

        if first_idle_state == BACK_FROM_IDLE_VALUE:
            currently_idle = True
            last_idle_state = 1.0
            if missing_idle_perc > 1:
                logging.warning(
                    "Assuming trace started in idle state 1 for CPU%s.", cpu_id
                )
        else:
            currently_idle = False
            if missing_idle_perc > 1:
                logging.warning(
                    "Assuming trace started in a non-idle state for CPU%s.", cpu_id
                )

        first_index = min(first_freq_index, first_idle_index)
    else:
        first_index = first_freq_index

    # If first event appears after ts_start_ns, insert unknown frequency at ts_start_ns
    if ts_start_ns is not None and len(ts_ns) > 0 and ts_ns[0] > ts_start_ns:
        activity_df.loc[len(activity_df)] = [
            ts_start_ns,
            "cpufreq_khz",
            cpu_id,
            UNKNOWN_FREQ_VALUE,
            True,
        ]
        activity_df.sort_values("ts_ns", inplace=True, ignore_index=True)

        keep = activity_df["keep_this_row"].to_numpy(dtype=bool, copy=True)
        name = activity_df["name"].to_numpy(dtype=object, copy=True)
        value = activity_df["value"].to_numpy(dtype=float, copy=True)
        ts_ns = activity_df["ts_ns"].to_numpy(dtype=np.int64)

        freq_keep_mask = keep & (name == "cpufreq_khz")
        first_freq_index = int(np.flatnonzero(freq_keep_mask)[0])

        if not skip_idle:
            idle_keep_mask = keep & (name == "cpuidle")
            first_idle_index = int(np.flatnonzero(idle_keep_mask)[0])
            first_index = min(first_freq_index, first_idle_index)
        else:
            first_index = first_freq_index

    same_idle_state_transition_warnings = 0
    last_seen_freq: float | None = None

    # State-machine over events (fast: numpy arrays, no df.loc/df.at)
    for i in range(first_index, len(ts_ns)):
        if name[i] == "cpufreq_khz":
            last_seen_freq = float(value[i])
            if currently_idle:
                if i == first_index:
                    name[i] = "cpuidle"
                    value[i] = float(
                        last_idle_state if last_idle_state is not None else 1.0
                    )
                else:
                    keep[i] = False

        elif name[i] == "cpuidle":
            if value[i] == BACK_FROM_IDLE_VALUE:
                if (not currently_idle) and keep[i]:
                    same_idle_state_transition_warnings += 1

                name[i] = "cpufreq_khz"
                value[i] = (
                    UNKNOWN_FREQ_VALUE
                    if last_seen_freq is None
                    else float(last_seen_freq)
                )
                currently_idle = False
            else:
                if (
                    currently_idle
                    and last_idle_state is not None
                    and value[i] == last_idle_state
                    and keep[i]
                ):
                    same_idle_state_transition_warnings += 1
                currently_idle = True
                last_idle_state = float(value[i])

    if same_idle_state_transition_warnings > 0:
        logging.warning(
            "Saw %s transition(s) to the same idle state on CPU%s.",
            same_idle_state_transition_warnings,
            cpu_id,
        )

    if ts_end_ns is None:
        ts_end_ns = int(ts_ns[-1]) if len(ts_ns) else None

    # Adjust any rows before ts_start_ns
    kept_ts_ns = ts_ns[keep]
    if ts_start_ns is not None and len(kept_ts_ns) > 0:
        kept_ts_ns[kept_ts_ns < ts_start_ns] = ts_start_ns

    output_activity_df = pd.DataFrame(
        {
            "ts_ns": kept_ts_ns,
            "name": name[keep],
            "cpu": cpu_id,
            "value": value[keep],
        }
    ).reset_index(drop=True)

    if output_activity_df.empty:
        return output_activity_df

    # Compute duration to next row
    dur_ns = np.empty_like(kept_ts_ns)
    if len(kept_ts_ns) > 1:
        dur_ns[:-1] = kept_ts_ns[1:] - kept_ts_ns[:-1]
    else:
        dur_ns[-1] = 0

    # Adjust last duration using ts_end_ns (matches original behaviour)
    if ts_end_ns is not None and len(kept_ts_ns) > 0:
        dur_ns[-1] = int(ts_end_ns) - kept_ts_ns[-1]

    output_activity_df["dur_ns"] = dur_ns
    output_activity_df = output_activity_df[
        output_activity_df["dur_ns"] > 0
    ].reset_index(drop=True)

    return output_activity_df


def get_activity_breakdown(activity_df: pd.DataFrame) -> pd.DataFrame:
    """Pass the activity dataframe returned by
      calculate_idle_and_freq_residency_activity_for_cpu_bounded.

    This will return the breakdown of how much time was spent at each frequency and idle state.

    Each row of the dataframe contains the following information:
      cpu: int - CPU id
      name: "cpufreq_khz"/"cpuidle" - identifies if this information is about frequency or idle
      value: float - the value of the frequency or the idle state
      dur_ns: float - the period of time (in nanoseconds) the trace spent in this frequency or idle state
    """
    if len(activity_df) == 0:
        return pd.DataFrame()

    df = (
        activity_df[["name", "value", "dur_ns", "cpu"]]
        .groupby(["cpu", "name", "value"], as_index=False)
        .sum()
    )

    # df["cpu_ID"] = df["cpu"].astype(int)
    df["cpu_id"] = df.pop("cpu")

    return df


def prepare_activity_breakdown_for_cores(
    activity_breakdown: pd.DataFrame,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Pivot and normalise a per-CPU breakdown into a wide, percentage-based
    DataFrame suitable for OPP-residency visualisation.

    activity_breakdown: DataFrame with columns [cpu_id, name, value, dur_ns]
    cluster_map: e.g. {"Cortex-A55": [0,1,2,3], "Cortex-A78": [4,5], "Cortex-X1": [6,7]}

    Returns:
        DataFrame with:
          - index = state (freq or idle state)
          - columns = MultiIndex (cluster, CPUx or type)
          - values = percentage of total time per state per CPU column
            (each CPU column sums to ~100 across all rows)
    """
    # Early exit
    if activity_breakdown is None or activity_breakdown.empty:
        return pd.DataFrame()

    activity_breakdown = activity_breakdown.copy()

    # Standardise columns: value -> state, ensure int state
    activity_breakdown = activity_breakdown.rename(columns={"value": "state"})
    activity_breakdown["state"] = activity_breakdown["state"].astype(int)

    # Build / default cluster_map
    if not cluster_map:
        cluster_map = {
            "ALL": sorted(activity_breakdown["cpu_id"].unique().tolist(), key=str)
        }

    # Build a DataFrame mapping cpu_id -> cluster
    cluster_cpu_pairs = []
    for cluster, cores in cluster_map.items():
        # For when cores is a list/tuple/set/array of cpu IDs (per-core mode)
        if isinstance(cores, (list, tuple, set)):
            for cpu in cores:
                cluster_cpu_pairs.append((cluster, cpu))
        else:
            # For when cores is a single label like "0-3" (per-cluster mode)
            cluster_cpu_pairs.append((cluster, cores))

    cluster_map_df = pd.DataFrame(
        [(cpu, cluster) for cluster, cpu in cluster_cpu_pairs],
        columns=["cpu_id", "cluster"],
    )

    # Attach cluster info to each row
    activity_breakdown = activity_breakdown.merge(
        cluster_map_df, on="cpu_id", how="left"
    )

    # Aggregate time per (cluster, cpu_id, name, state)
    match_cols = ["cluster", "cpu_id", "name", "state"]
    if activity_breakdown.duplicated(subset=match_cols).any():
        activity_breakdown = activity_breakdown.groupby(match_cols, as_index=False)[
            "dur_ns"
        ].sum()

    def build_pivot_table_by_type(
        activity_df: pd.DataFrame, type_name: str
    ) -> pd.DataFrame:
        """
        From the aggregated table, build a wide table for one type:
        - rows: (type, state)
        - columns: (cluster, CPUx)
        """
        activity_by_type = activity_df[activity_df["name"] == type_name]
        if activity_by_type.empty:
            return None

        # Pivot to wide: row index is 'state', multi-index columns are 'cluster' and 'cpu_id', values=dur_ns - type_activity_by_cpu
        type_activity_by_cpu = activity_by_type.pivot_table(
            index="state",
            columns=["cluster", "cpu_id"],
            values="dur_ns",
            fill_value=0.0,
            aggfunc="sum",
        )

        # Ensure consistent column set across types, e.g. even if cpu_id has no idle state, that column is still made:
        type_activity_by_cpu = type_activity_by_cpu.reindex(
            columns=pd.MultiIndex.from_tuples(cluster_cpu_pairs),
            fill_value=0.0,
        )

        # Rename cpu_id -> "CPUx" at level 1
        type_activity_by_cpu.columns = pd.MultiIndex.from_tuples(
            [(cluster, f"CPU{cpu}") for cluster, cpu in type_activity_by_cpu.columns]
        )

        # Sort states for consistency
        type_activity_by_cpu = type_activity_by_cpu.sort_index()

        # Use a (type, state) row index so each row is identified by both activity type
        # and state, while the columns remain per-CPU values.
        type_activity_by_cpu.index = pd.MultiIndex.from_arrays(
            [
                # Outer index: "type", repeating the same activity type for every row, e.g. "cpufreq_khz" or "cpuidle".
                pd.Index([type_name] * len(type_activity_by_cpu), name="type"),
                # Inner index: "state", reusing the previous row labels, e.g. frequency or idle state values.
                type_activity_by_cpu.index.rename("state"),
            ]
        )

        return type_activity_by_cpu

    # Build tables for each type
    freq_result = build_pivot_table_by_type(activity_breakdown, "cpufreq_khz")
    idle_result = build_pivot_table_by_type(activity_breakdown, "cpuidle")
    suspend_result = build_pivot_table_by_type(activity_breakdown, "suspend")

    # Drop None tables (if some type is entirely absent)
    dfs_by_type = [
        df for df in [freq_result, idle_result, suspend_result] if df is not None
    ]
    if not dfs_by_type:
        return pd.DataFrame()

    # Stack freq / idle / suspend vertically
    result = pd.concat(dfs_by_type, axis=0)

    # Column-wise normalisation to percentages - number type excludes 'type', and 'state' is not a col
    cpu_cols = result.select_dtypes(include="number").columns

    # For each CPU column, divide by its column sum so each CPU sums to 100% over all states
    result[cpu_cols] = result[cpu_cols].div(result[cpu_cols].sum()) * 100.0

    return result


def get_per_cluster_idle_and_frequency_breakdown_bounded(
    breakdown_df: pd.DataFrame, cluster_map: dict
) -> pd.DataFrame:
    """
    Convert a per-cpu breakdown dataframe into a per-cluster breakdown dataframe.
    Chart use: OPP residency chart per cluster.

    Input columns expected:
      - cpu_id (int)
      - name ("cpufreq_khz"/"cpuidle")
      - value (float)
      - dur_ns (float)

    Output:
      - name
      - value
      - dur_ns  (sum across all cores in the cluster)
      - cpu_id (cluster label, e.g. "0-3")
    """
    if breakdown_df is None or breakdown_df.empty:
        return pd.DataFrame(columns=["name", "value", "dur_ns", "cpu_id"])

    # Build cpu -> cluster_label mapping like {0: "0-3", 1: "0-3", ...}
    cpu_to_cluster = {}
    for cluster in cluster_map:
        cores = list(cluster_map[cluster])
        if not cores:
            continue
        first_core, last_core = cores[0], cores[-1]
        cluster_label = (
            f"{first_core}" if first_core == last_core else f"{first_core}-{last_core}"
        )
        for core in cores:
            cpu_to_cluster[int(core)] = cluster_label

    df = breakdown_df.copy()

    # Ensure cpu is int so it maps reliably
    df["cpu_id"] = df["cpu_id"].astype(int)

    # Assign cluster label; drop CPUs not present in cluster_map
    df["cpu_id"] = df["cpu_id"].map(cpu_to_cluster)
    df = df.dropna(subset=["cpu_id"])

    # Aggregate across CPUs within each cluster for each (name, value)
    result = df.groupby(["cpu_id", "name", "value"], as_index=False)["dur_ns"].sum()

    # Order and sort
    result = (
        result[["name", "value", "dur_ns", "cpu_id"]]
        .sort_values(by=["cpu_id", "name", "value"])
        .reset_index(drop=True)
    )

    return result


def calculate_comparison_for_idle_and_frequency_breakdown_bounded(
    breakdown_A: pd.DataFrame,
    breakdown_B: pd.DataFrame,
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort: bool = True,
    sort_using_A: bool = True,
) -> pd.DataFrame:
    """
    Calculates activity breakdown comparison for two traces and returns a DataFrame with the difference between runtimes at each frequency for two traces. It joins the two traces' breakdowns on `value` and `name`.
    The difference is calculated like this: trace_A's value - trace_B's value.

    :breakdown_A: The breakdown DataFrame obtained from |get_per_cluster_idle_and_frequency_breakdown_bounded| or
        |get_per_cpu_idle_and_frequency_breakdown_bounded| for trace A.
    :breakdown_B: The breakdown DataFrame obtained from |get_per_cluster_idle_and_frequency_breakdown_bounded| or
        |get_per_cpu_idle_and_frequency_breakdown_bounded| for trace B.
    :trace_A_name: (default: "Trace_A_") trace name used to append column names for trace A breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :trace_B_name: (default: "Trace_B_") trace name used to append column names for trace B breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :sort: (default: True) whether to sort the returning dataframes or not.
    :sort_using_A: (default: True) if `sort` is set to True, the returning dataframes will be sorted by trace A's duration
        if this parameter is set to True. Otherwise, it will sort using trace B's duration.

    It returns a DataFrame with the following columns:
        name: "cpufreq_khz"/"cpuidle" - identifies if this information is about freq or idle
        value: float - the value of the frequency or the idle state
        dur_ns[`trace_A_name`]: float - the period of time (in nanoseconds) the trace A spent in this frequency or idle state
        dur_ns[`trace_B_name`]: float - the period of time (in nanoseconds) the trace B spent in this frequency or idle state
        dur_ns_diff: float - the difference in the period of time (in nanoseconds) spent by both traces in this
            frequency or idle state. The difference is calculated: dur_ns[`trace_A_name`] - dur_ns[`trace_B_name`].
        cpu_id: int - the id of the cpu
    """

    DUR_NS = "dur_ns"
    JOIN_ON = ["cpu_id", "name", "value"]

    # Enforce only the columns we need to avoid
    breakdown_A = breakdown_A[JOIN_ON + [DUR_NS]]
    breakdown_B = breakdown_B[JOIN_ON + [DUR_NS]]

    # Outer join so that states present in only one trace still appear
    comparison = pd.merge(
        breakdown_A,
        breakdown_B,
        how="outer",
        on=JOIN_ON,
        suffixes=[trace_A_name, trace_B_name],
    )

    # Fill missing durations with 0 so diff works properly
    comparison[[f"{DUR_NS}{trace_A_name}", f"{DUR_NS}{trace_B_name}"]] = comparison[
        [f"{DUR_NS}{trace_A_name}", f"{DUR_NS}{trace_B_name}"]
    ].fillna(0.0)

    comparison[f"{DUR_NS}_diff"] = (
        comparison[f"{DUR_NS}{trace_A_name}"] - comparison[f"{DUR_NS}{trace_B_name}"]
    ).astype(float)

    if sort:
        sort_trace = trace_A_name if sort_using_A else trace_B_name
        comparison = comparison.sort_values(
            by=["cpu_id", f"{DUR_NS}{sort_trace}"],
            ascending=[True, False],
            kind="mergesort",
            ignore_index=True,
        )

    return comparison


def _compute_per_cpu_breakdown(
    trace_df: pd.DataFrame,
    cpus_present: list[int],
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """Compute per-CPU idle and frequency breakdown from trace data.

    :trace_df: Trace DataFrame, optionally with initial-state rows appended.
    :cpus_present: List of present CPU IDs.
    :ts_start_ns: Start timestamp in nanoseconds.
    :ts_end_ns: End timestamp in nanoseconds.
    """
    cpu_activity_dfs = []

    cpuidle_df, cpufreq_khz_df, suspend_df = build_trace_single_dfs(trace_df)

    ts_series = trace_df["ts_ns"]
    if ts_series.is_monotonic_increasing:
        raw_first_ts = int(ts_series.iloc[0])
        raw_last_ts = int(ts_series.iloc[-1])
    else:
        raw_first_ts = int(ts_series.min())
        raw_last_ts = int(ts_series.max())

    # typed empty DataFrame to preserve schema/dtypes when a CPU has no events
    _EMPTY_PER_CPU = pd.DataFrame(
        {
            "ts_ns": pd.Series(dtype="int64"),
            "name": pd.Series(dtype="object"),
            "cpu": pd.Series(dtype="int64"),
            "value": pd.Series(dtype="float64"),
        }
    )

    for cpu_id in cpus_present:
        _cpuidle = cpuidle_df[cpuidle_df["cpu"] == cpu_id]
        cpuidle_cpu = (
            _cpuidle.reset_index(drop=True)
            if not _cpuidle.empty
            else _EMPTY_PER_CPU.copy()
        )

        _cpufreq_khz = cpufreq_khz_df[cpufreq_khz_df["cpu"] == cpu_id]
        cpufreq_khz_cpu = (
            _cpufreq_khz.reset_index(drop=True)
            if not _cpufreq_khz.empty
            else _EMPTY_PER_CPU.copy()
        )

        _suspend = suspend_df[suspend_df["cpu"] == cpu_id]
        suspend_cpu = (
            _suspend.reset_index(drop=True)
            if not _suspend.empty
            else _EMPTY_PER_CPU.copy()
        )

        activity_df = calculate_idle_and_freq_residency_activity_for_cpu_bounded(
            cpu_id=cpu_id,
            cpuidle_cpu=cpuidle_cpu,
            cpufreq_khz_cpu=cpufreq_khz_cpu,
            suspend_cpu=suspend_cpu,
            trace_first_ts_ns=raw_first_ts,
            trace_last_ts_ns=raw_last_ts,
            ts_start_ns=ts_start_ns,
            ts_end_ns=ts_end_ns,
        )

        df_cpu = get_activity_breakdown(activity_df)
        if df_cpu is None or df_cpu.empty:
            continue

        # Report percentage spent on unknown frequency (kept for diagnostics)
        unknown_freq_df = df_cpu[
            (df_cpu.name == "cpufreq_khz") & (df_cpu.value == UNKNOWN_FREQ_VALUE)
        ]
        if not unknown_freq_df.empty:
            unknown_freq_dur = float(unknown_freq_df.iloc[0].dur_ns)
            total_dur = float(df_cpu.dur_ns.sum())
            if total_dur > 0:
                unknown_perc = unknown_freq_dur / total_dur * 100.0
                logging.warning(
                    "CPU{} spent {:.2f}% of the time at unknown frequency".format(
                        cpu_id, unknown_perc
                    )
                )

        # accumulate
        cpu_activity_dfs.append(df_cpu)

    if cpu_activity_dfs:
        results = pd.concat(cpu_activity_dfs, ignore_index=True)
    else:
        results = pd.DataFrame(columns=["name", "value", "dur_ns", "cpu_id"])

    return results


# ---------------------------------------------------------------------------
# --- Public API ---
# ---------------------------------------------------------------------------


@cli_function
def get_raw_idle_and_freq_residency_info(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """Call this function to extract the raw freq/idle info that is needed to be passed
    to calculate_idle_and_freq_residency_activity_for_cpu.

    :trace_filename: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start_ns: Optional start timestamp in nanoseconds.
    :ts_end_ns: Optional end timestamp in nanoseconds.

    When both ts_start_ns and ts_end_ns are provided, the SQL query filters at the
    database level and includes the last event per CPU per counter type before
    ts_start_ns for state initialisation.

    Returns a pandas DataFrame.
    """
    if ts_start_ns is not None and ts_end_ns is not None:
        query = qb.cpuidle_and_cpufreq_counter_bounded(ts_start_ns, ts_end_ns)
    else:
        query = qb.cpuidle_and_cpufreq_counter
    raw_trace = run_query(trace_filename, query, trace_processor=trace_processor)

    suspend_df = run_query(
        trace_filename, qb.suspend_resume_slices, trace_processor=trace_processor
    )
    if len(suspend_df) != 0:
        cols = ["ts_ns", "name", "cpu", "value"]
        mrts = pd.DataFrame(columns=cols)
        for cpu in raw_trace["cpu"].unique():
            rts = pd.DataFrame(columns=cols)
            rts["ts_ns"] = suspend_df["ts_ns"]
            rts["name"] = "suspend"
            rts["cpu"] = cpu
            rts["value"] = 0

            wts = pd.DataFrame(columns=cols)
            wts["ts_ns"] = suspend_df["ts_ns"] + suspend_df["dur_ns"]
            wts["name"] = "cpuidle"
            wts["value"] = 0xFFFFFFFF
            wts["cpu"] = cpu
            mrts = pd.concat([mrts, rts, wts]).reset_index(drop=True)
        raw_trace = pd.concat([raw_trace, mrts]).reset_index(drop=True)

    return raw_trace


@cli_function
def get_per_cpu_idle_and_frequency_breakdown_bounded(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    raw_trace: pd.DataFrame | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    initial_freqs: dict[int, int] | None = None,
    initial_idle_states: dict[int, int] | None = None,
) -> pd.DataFrame:
    """This is the turn-key solution function for getting frequency and idle information from a trace.
    Chart use: create OPP residency chart using pyfetto-graph.create_freq_and_idle_graph

        :trace_filename: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events.
        :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
        :raw_trace: The pandas DataFrame returned by get_raw_idle_and_freq_residency_info. Will be calculated automatically if not provided.
        :ts_start_ns: Optional start timestamp in nanoseconds
        :ts_end_ns: Optional end timestamp in nanoseconds
        :initial_freqs: Optional dictionary with initial frequencies for each core at ts_start_ns
        :initial_idle_states: Optional dictionary with initial idle state for each core at ts_start_ns:
            BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states

        The function returns a Pandas DataFrame.
        Each row of the dataframe contains the following information:
          name: "cpufreq_khz"/"cpuidle" - identifies if this information is about freq or idle
          value: float - the value of the frequency or the idle state
          dur_ns: float - the period of time (in nanoseconds) the trace spent in this frequency or idle state
          cpu_id: int - the id of the core
    """
    if initial_freqs is None:
        initial_freqs = {}
    if initial_idle_states is None:
        initial_idle_states = {}

    # Get raw trace if not given
    if raw_trace is None:
        raw_trace = get_raw_idle_and_freq_residency_info(
            trace_filename,
            trace_processor=trace_processor,
            ts_start_ns=ts_start_ns,
            ts_end_ns=ts_end_ns,
        )
    else:
        raw_trace = raw_trace.copy(deep=True)

    cpus_present = get_present_cpus(
        raw_trace=raw_trace, trace_processor=trace_processor
    )
    # Set first and last timestamps if not given
    ts_start_ns, ts_end_ns = resolve_timestamps(
        trace_filename, ts_start_ns, ts_end_ns, trace_processor
    )

    # Append initial state for each core that is present in cpus_present
    if len(initial_freqs) != 0:
        freq_rows_data = [
            {
                "ts_ns": ts_start_ns,
                "name": "cpufreq_khz",
                "cpu": cpu,
                "value": freq_khz,
            }
            for (cpu, freq_khz) in initial_freqs.items()
            if cpu in cpus_present
        ]
        freq_rows_msgs = [
            f"CPU{cpu} frequency information already exists for "
            "ts_start_ns, overwriting period with initial_freqs"
            for cpu in initial_freqs.keys()
            if cpu in cpus_present
        ]
        raw_trace = append_df_with_overwrite_check(
            df=raw_trace,
            cols_overwrite_check=["cpu", "name"],
            rows_data=freq_rows_data,
            rows_msgs=freq_rows_msgs,
        )

    if len(initial_idle_states) != 0:
        idle_rows_data = [
            {"ts_ns": ts_start_ns, "name": "cpuidle", "cpu": cpu, "value": idle}
            for (cpu, idle) in initial_idle_states.items()
            if cpu in cpus_present
        ]
        idle_rows_msgs = [
            f"CPU{cpu} frequency information already exists for "
            "ts_start_ns, overwriting period with initial_idle_states"
            for cpu in initial_idle_states.keys()
            if cpu in cpus_present
        ]
        raw_trace = append_df_with_overwrite_check(
            df=raw_trace,
            cols_overwrite_check=["cpu", "name"],
            rows_data=idle_rows_data,
            rows_msgs=idle_rows_msgs,
        )

    return _compute_per_cpu_breakdown(raw_trace, cpus_present, ts_start_ns, ts_end_ns)


def get_per_cpu_comparison_for_idle_and_frequency_breakdown_bounded(
    trace_path_A: str,
    trace_path_B: str,
    trace_processor_a: TraceProcessor | None = None,
    trace_processor_b: TraceProcessor | None = None,
    raw_trace_A: pd.DataFrame | None = None,
    ts_start_A_ns: int | None = None,
    ts_end_A_ns: int | None = None,
    initial_freqs_A: dict[int, int] | None = None,
    initial_idle_states_A: dict[int, int] | None = None,
    raw_trace_B: pd.DataFrame | None = None,
    ts_start_B_ns: int | None = None,
    ts_end_B_ns: int | None = None,
    initial_freqs_B: dict[int, int] | None = None,
    initial_idle_states_B: dict[int, int] | None = None,
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort: bool = True,
    sort_using_A: bool = True,
) -> pd.DataFrame:
    """Get a comparison of frequency and idle information from two traces per cluster.

    :trace_path_A: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace A.
    :trace_path_B: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace B.
    :trace_processor_a: Optional TraceProcessor instance for trace A (from query_runner.get_trace_processor(trace_path_A)).
    :trace_processor_b: Optional TraceProcessor instance for trace B (from query_runner.get_trace_processor(trace_path_B)).
    :raw_trace_A: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace A. Will be calculated automatically if not provided.
    :ts_start_A_ns: Optional start timestamp in nanoseconds for trace A.
    :ts_end_A_ns: Optional end timestamp in nanoseconds for trace A.
    :initial_freqs_A: Optional dictionary with initial frequencies for each core at ts_start_ns for trace A.
    :initial_idle_states_A: Optional dictionary with initial idle state for each core at ts_start_A_ns:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :raw_trace_B: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace B. Will be calculated automatically if not provided.
    :ts_start_B_ns: Optional start timestamp in nanoseconds for trace B.
    :ts_end_B_ns: Optional end timestamp in nanoseconds for trace B.
    :initial_freqs_B: Optional dictionary with initial frequencies for each core at ts_start_ns for trace B.
    :initial_idle_states_B: Optional dictionary with initial idle state for each core at ts_start_B_ns:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :trace_A_name: (default: "Trace_A_") trace name used to append column names for trace A breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :trace_B_name: (default: "Trace_B_") trace name used to append column names for trace B breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :sort: (default: True) whether to sort the returning dataframes or not.
    :sort_using_A: (default: True) if `sort` is set to True, the returning dataframes will be sorted by trace A's duration
        if this parameter is set to True. Otherwise, it will sort using trace B's duration.

    It returns a DataFrame with the following columns:
        name: "cpufreq_khz"/"cpuidle" - identifies if this information is about freq or idle
        value: float - the value of the frequency or the idle state
        dur_ns[`trace_A_name`]: float - the period of time (in nanoseconds) the trace A spent in this frequency or idle state
        dur_ns[`trace_B_name`]: float - the period of time (in nanoseconds) the trace B spent in this frequency or idle state
        dur_ns_diff: float - the difference in the period of time (in nanoseconds) spent by both traces in this frequency or idle state. The difference is calculated: dur_ns[`trace_A_name`] - dur_ns[`trace_B_name`].
        cpu_id: int - the id of the cpu
    """
    if initial_freqs_A is None:
        initial_freqs_A = {}
    if initial_idle_states_A is None:
        initial_idle_states_A = {}
    if initial_freqs_B is None:
        initial_freqs_B = {}
    if initial_idle_states_B is None:
        initial_idle_states_B = {}

    breakdown_A = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_path_A,
        trace_processor=trace_processor_a,
        raw_trace=raw_trace_A,
        ts_start_ns=ts_start_A_ns,
        ts_end_ns=ts_end_A_ns,
        initial_freqs=initial_freqs_A,
        initial_idle_states=initial_idle_states_A,
    )
    breakdown_B = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_path_B,
        trace_processor=trace_processor_b,
        raw_trace=raw_trace_B,
        ts_start_ns=ts_start_B_ns,
        ts_end_ns=ts_end_B_ns,
        initial_freqs=initial_freqs_B,
        initial_idle_states=initial_idle_states_B,
    )

    return calculate_comparison_for_idle_and_frequency_breakdown_bounded(
        breakdown_A,
        breakdown_B,
        trace_A_name=trace_A_name,
        trace_B_name=trace_B_name,
        sort=sort,
        sort_using_A=sort_using_A,
    )


def get_per_cluster_comparison_for_idle_and_frequency_breakdown_bounded(
    trace_filename_A: str,
    trace_filename_B: str,
    cluster_map: dict[str, list[int]],
    trace_processor_a: TraceProcessor | None = None,
    trace_processor_b: TraceProcessor | None = None,
    raw_trace_A: pd.DataFrame | None = None,
    ts_start_A_ns: int | None = None,
    ts_end_A_ns: int | None = None,
    initial_freqs_A: dict[int, int] | None = None,
    initial_idle_states_A: dict[int, int] | None = None,
    raw_trace_B: pd.DataFrame | None = None,
    ts_start_B_ns: int | None = None,
    ts_end_B_ns: int | None = None,
    initial_freqs_B: dict[int, int] | None = None,
    initial_idle_states_B: dict[int, int] | None = None,
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort: bool = True,
    sort_using_A: bool = True,
) -> pd.DataFrame:
    """Get a comparison of frequency and idle information from two traces per cluster.

    :trace_filename_A: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace A.
    :trace_filename_B: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace B.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :trace_processor_a: Optional TraceProcessor instance for trace A (from query_runner.get_trace_processor(trace_filename_A)).
    :trace_processor_b: Optional TraceProcessor instance for trace B (from query_runner.get_trace_processor(trace_filename_B)).
    :raw_trace_A: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace A. Will be calculated automatically if not provided.
    :ts_start_A_ns: Optional start timestamp in nanoseconds for trace A.
    :ts_end_A_ns: Optional end timestamp in nanoseconds for trace A.
    :initial_freqs_A: Optional dictionary with initial frequencies for each core at ts_start_ns for trace A.
    :initial_idle_states_A: Optional dictionary with initial idle state for each core at ts_start_A_ns:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :raw_trace_B: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace B. Will be calculated automatically if not provided.
    :ts_start_B_ns: Optional start timestamp in nanoseconds for trace B.
    :ts_end_B_ns: Optional end timestamp in nanoseconds for trace B.
    :initial_freqs_B: Optional dictionary with initial frequencies for each core at ts_start_ns for trace B.
    :initial_idle_states_B: Optional dictionary with initial idle state for each core at ts_start_B_ns:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :trace_A_name: (default: "Trace_A_") trace name used to append column names for trace A breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :trace_B_name: (default: "Trace_B_") trace name used to append column names for trace B breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :sort: (default: True) whether to sort the returning dataframes or not.
    :sort_using_A: (default: True) if `sort` is set to True, the returning dataframes will be sorted by trace A's duration
        if this parameter is set to True. Otherwise, it will sort using trace B's duration.

    It returns a dictionary which consists of dataframes, each one corresponding to one cluster.
    Each dataframe consists of the following columns:
        name: "cpufreq_khz"/"cpuidle" - identifies if this information is about freq or idle
        value: float - the value of the frequency or the idle state
        dur_ns[`trace_A_name`]: float - the period of time (in nanoseconds) the trace A spent in this frequency or idle state
        dur_ns[`trace_B_name`]: float - the period of time (in nanoseconds) the trace B spent in this frequency or idle state
        dur_ns_diff: float - the difference in the period of time (in nanoseconds) spent by both traces in this
            frequency or idle state. The difference is calculated: dur_ns[`trace_A_name`] - dur_ns[`trace_B_name`].
    """
    if initial_freqs_A is None:
        initial_freqs_A = {}
    if initial_idle_states_A is None:
        initial_idle_states_A = {}
    if initial_freqs_B is None:
        initial_freqs_B = {}
    if initial_idle_states_B is None:
        initial_idle_states_B = {}

    breakdown_A = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_filename_A,
        trace_processor=trace_processor_a,
        raw_trace=raw_trace_A,
        ts_start_ns=ts_start_A_ns,
        ts_end_ns=ts_end_A_ns,
        initial_freqs=initial_freqs_A,
        initial_idle_states=initial_idle_states_A,
    )
    breakdown_B = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_filename_B,
        trace_processor=trace_processor_b,
        raw_trace=raw_trace_B,
        ts_start_ns=ts_start_B_ns,
        ts_end_ns=ts_end_B_ns,
        initial_freqs=initial_freqs_B,
        initial_idle_states=initial_idle_states_B,
    )

    breakdown_A = get_per_cluster_idle_and_frequency_breakdown_bounded(
        breakdown_A, cluster_map
    )
    breakdown_B = get_per_cluster_idle_and_frequency_breakdown_bounded(
        breakdown_B, cluster_map
    )

    return calculate_comparison_for_idle_and_frequency_breakdown_bounded(
        breakdown_A,
        breakdown_B,
        trace_A_name=trace_A_name,
        trace_B_name=trace_B_name,
        sort=sort,
        sort_using_A=sort_using_A,
    )
