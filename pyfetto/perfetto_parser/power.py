# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
from typing import Optional

import numpy as np
import pandas as pd

import intervaltree as ivt
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.utils import get_present_cpus, resolve_timestamps
from pyfetto.perfetto_parser.idle_freq import (
    get_raw_idle_and_freq_residency_info,
    calculate_idle_and_freq_residency_activity_for_cpu_bounded,
)
from pyfetto.perfetto_parser.thread import (
    get_thread_activity_bounded,
    get_thread_time_and_cluster_residency_bounded,
)
from pyfetto.perfetto_parser.cli_registry import cli_function

logger = logging.getLogger(__name__)


# Ingest (calls query_runner)


def _fetch_counter_track_names(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    """Fetch counter track names from the trace."""
    return run_query(
        trace_filename, qb.counter_track_names, trace_processor=trace_processor
    )


def _fetch_energy_rail_by_name(
    trace_filename: str,
    rail_name: str,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Fetch energy data for a specific rail."""
    return run_query(
        trace_filename,
        qb.energy_rail_by_name(rail_name=rail_name),
        trace_processor=trace_processor,
    )


def _fetch_power_rails_cpu_energy(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    """Fetch raw CPU energy data from power rails."""
    return run_query(
        trace_filename, qb.power_rails_cpu_energy, trace_processor=trace_processor
    )


def _decompose_overlaps(
    query_ts: np.ndarray,
    query_ts_end: np.ndarray,
    ref_ts: np.ndarray,
    ref_ts_end: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Break two sets of non-overlapping intervals into micro-intervals and map each to its parents.

    Returns (micro_durs, query_idx, ref_idx, valid) where:
      - micro_durs: duration of each micro-interval
      - query_idx: which query interval each micro-interval belongs to
      - ref_idx: which ref interval each micro-interval belongs to
      - valid: boolean mask — True where a micro-interval sits inside both a query and a ref

    Both interval sets must be sorted by start time and non-overlapping.
    """
    # Breakpoint decomposition: merge all boundaries, create micro-intervals.
    # Each micro-interval is wholly inside at most one query and one ref.
    all_breaks = np.unique(np.concatenate([query_ts, query_ts_end, ref_ts, ref_ts_end]))
    micro_starts = all_breaks[:-1]
    micro_durs = all_breaks[1:] - micro_starts

    # Map each micro-interval to its containing ref interval via binary search.
    # searchsorted(side="right") - 1 gives the index of the largest ref_ts <= micro_start.
    ref_idx = np.searchsorted(ref_ts, micro_starts, side="right") - 1
    ref_idx_clipped = np.clip(ref_idx, 0, len(ref_ts) - 1)
    in_ref = (ref_idx >= 0) & (micro_starts < ref_ts_end[ref_idx_clipped])

    # Same for query intervals.
    n_query = len(query_ts)
    query_idx = np.searchsorted(query_ts, micro_starts, side="right") - 1
    query_idx_clipped = np.clip(query_idx, 0, max(n_query - 1, 0))
    in_query = (query_idx >= 0) & (micro_starts < query_ts_end[query_idx_clipped])

    valid = in_ref & in_query
    return micro_durs, query_idx_clipped, ref_idx_clipped, valid


def _overlap_weighted_sum(
    query_ts: np.ndarray,
    query_ts_end: np.ndarray,
    ref_ts: np.ndarray,
    ref_ts_end: np.ndarray,
    ref_values: np.ndarray,
) -> np.ndarray:
    """For each query interval, compute sum(overlap_duration * ref_value)."""
    n_query = len(query_ts)
    if n_query == 0 or len(ref_ts) == 0:
        return np.zeros(n_query, dtype=np.float64)

    micro_durs, query_idx, ref_idx, valid = _decompose_overlaps(
        query_ts, query_ts_end, ref_ts, ref_ts_end
    )

    # Scatter-add: for each valid micro-interval, add dur * value to its query bucket.
    return np.bincount(
        query_idx[valid],
        weights=(micro_durs[valid] * ref_values[ref_idx[valid]]).astype(np.float64),
        minlength=n_query,
    ).astype(np.float64)


def _overlap_max(
    query_ts: np.ndarray,
    query_ts_end: np.ndarray,
    ref_ts: np.ndarray,
    ref_ts_end: np.ndarray,
    ref_values: np.ndarray,
) -> np.ndarray:
    """For each query interval, compute the max ref_value across overlapping refs.

    Returns NaN for query intervals with no overlap.
    """
    n_query = len(query_ts)
    if n_query == 0 or len(ref_ts) == 0:
        return np.full(n_query, np.nan)

    _micro_durs, query_idx, ref_idx, valid = _decompose_overlaps(
        query_ts, query_ts_end, ref_ts, ref_ts_end
    )

    # Scatter-max. Init with -inf, NOT NaN — NaN propagates through max.
    result = np.full(n_query, -np.inf)
    np.maximum.at(result, query_idx[valid], ref_values[ref_idx[valid]])
    result[result == -np.inf] = np.nan
    return result


# Transform (pure DataFrame logic)


def intervaltree_build(
    interval_df: pd.DataFrame,
) -> ivt.IntervalTree:
    """Convert a |pandas.DataFrame| object with ts and ts_end columns into a IntervalTree.

    :param interval_df: |pandas.DataFrame| to be converted.
    :returns: |intervaltree.IntervalTree| object with the data in an embedded dictionary.
    """
    cols = set(interval_df.columns.values)
    if not ("ts" in cols and "ts_end" in cols):
        logging.debug("interval_df missing ts/ts_end columns:\n%s", interval_df)
    assert "ts" in cols and "ts_end" in cols, (
        "given interval_df does not contain both ts and ts_end columns"
    )

    cols.remove("ts")
    cols.remove("ts_end")
    other_cols = list(cols)
    interval_df_cp = interval_df[interval_df["ts"] < interval_df["ts_end"]]
    records = interval_df_cp[other_cols].to_dict("records")

    tree = ivt.IntervalTree.from_tuples(
        zip(interval_df_cp["ts"], interval_df_cp["ts_end"], records)
    )
    return tree


def intervaltree_query(
    interval_tree: ivt.IntervalTree,
    ts: int,
    ts_end: int,
) -> pd.DataFrame:
    """Query |interval_tree| and return a |pandas.DataFrame| containing all overlapping rows.

    :param interval_tree: |intervaltree.IntervalTree| object.
    :param ts: Start timestamp to query for in tree.
    :param ts_end: End timestamp to query for in tree.
    :returns: |pandas.DataFrame| containing all the rows in original format.
    """
    # TODO(UXPERF-4192): no in-repo callers; re-exported via
    # pyfetto.perfetto_parser.complex via `from .power import *`. Verify no
    # external consumers (uxperf, quickstudy, perfetto_tools, partner
    # notebooks) before deleting.
    intervals = interval_tree.overlap(ts, ts_end)
    intervals = [
        dict([("ts", iv[0]), ("ts_end", iv[1]), *iv[2].items()]) for iv in intervals
    ]
    df = pd.DataFrame(data=intervals)
    return df


def _compute_power_per_cluster(
    raw_energy_df: pd.DataFrame,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Clean up raw energy data and compute per-cluster power between each sampling period.

    :param raw_energy_df: Raw energy DataFrame from the power_rails_cpu_energy query.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :returns: DataFrame with columns cluster, ts, ts_end, dur, acc_energy_uws, energy_uws, power_w.
    """
    # 02. clean up query results
    cluster_seq = ["little", "mid", "big"]
    cluster_name = [name for name in cluster_map]
    cluster_name.sort(key=lambda name: min(cluster_map[name]))
    for seq, name in zip(cluster_seq, cluster_name):
        raw_energy_df.replace(f"power.rails.cpu.{seq}", name, inplace=True)

    raw_energy_df.drop_duplicates(keep="last", inplace=True)
    raw_energy_df.drop(columns="track_id", inplace=True)
    raw_energy_df.reset_index(inplace=True, drop=True)

    raw_energy_df.rename(
        columns={"name": "cluster", "value": "acc_energy_uws"}, inplace=True
    )
    raw_energy_df = raw_energy_df.reindex(columns=["cluster", "ts", "acc_energy_uws"])

    # 03. obtain power information between every sample of power rails for each cluster
    def _get_power(energy_diff: pd.Series, ts_diff: pd.Series) -> pd.Series:
        # input: energy is in uWs (or uJ), ts is in ns
        # output: power is in W
        return (energy_diff * 1e-6) / (ts_diff * 1e-9)

    power_df_list = []
    for cluster in cluster_map.keys():
        curr_power_df = raw_energy_df[raw_energy_df["cluster"] == cluster]
        curr_power_df.sort_values(by="ts", inplace=True)
        curr_power_df["energy_uws"] = curr_power_df["acc_energy_uws"].diff()
        curr_power_df["energy_uws"] = curr_power_df["energy_uws"].shift(-1)
        curr_power_df["dur"] = curr_power_df["ts"].diff()
        curr_power_df["dur"] = curr_power_df["dur"].shift(-1)
        curr_power_df["ts_end"] = curr_power_df["ts"].shift(-1)
        curr_power_df["power_w"] = _get_power(
            curr_power_df["energy_uws"], curr_power_df["dur"]
        )
        curr_power_df = curr_power_df[
            [
                "cluster",
                "ts",
                "ts_end",
                "dur",
                "acc_energy_uws",
                "energy_uws",
                "power_w",
            ]
        ]
        curr_power_df.reset_index(inplace=True, drop=True)
        curr_power_df.drop(index=len(curr_power_df) - 1, inplace=True)
        power_df_list.append(curr_power_df)

    power_df = pd.concat(power_df_list)
    power_df.reset_index(drop=True, inplace=True)

    return power_df


def _compute_power_per_cpu(
    power_df: pd.DataFrame,
    idle_df: pd.DataFrame,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Compute per-CPU power from cluster power data and CPU idle state data.

    :param power_df: DataFrame with per-cluster power data (from calculate_energy_and_power_activity_per_cluster).
    :param idle_df: DataFrame with CPU idle state data (cpuidle events, with 'name' column already dropped).
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :returns: DataFrame with columns ts, ts_end, dur, cpu_0 - cpu_n.
    """
    cpucount = sum(len(cpus) for cpus in cluster_map.values())

    # -- Step 1: build CPU-state timeline (vectorised) -------------------------
    # Old code looped over every idle event maintaining a cpu_states[] list.
    # New approach: for each CPU, put its events into a column and forward-fill.
    # ffill() propagates the last known value forward — same semantics, no loop.
    idle_df = idle_df.sort_values("ts").reset_index(drop=True)
    n = len(idle_df)
    cpu_arr = idle_df["cpu"].values.astype(int)
    val_arr = idle_df["value"].values.astype(np.float64)

    cpu_cols = {}
    for cpu in range(cpucount):
        col = np.full(n, np.nan)
        mask = cpu_arr == cpu
        col[mask] = val_arr[mask]
        col = pd.Series(col).ffill().fillna(0.0).values
        cpu_cols[f"cpu_{cpu}"] = col

    ts_values = idle_df["ts"].values
    ts_end_values = np.empty_like(ts_values)
    ts_end_values[:-1] = ts_values[1:]
    ts_end_values[-1] = ts_values[-1]
    dur_values = ts_end_values - ts_values

    cpu_state_df = pd.DataFrame(
        {"ts": ts_values, "ts_end": ts_end_values, "dur": dur_values, **cpu_cols}
    )
    cpu_state_df = cpu_state_df[cpu_state_df["dur"] > 0].reset_index(drop=True)

    # -- Step 2: compute per-CPU power (vectorised) ----------------------------
    # Old code: for each state row, call _estimate_cpu_power which looped over
    # clusters, queried an interval tree, then looped over overlapping rows.
    # New approach: for each cluster (just 3 iterations), use _overlap_weighted_sum
    # to compute energy for ALL state intervals at once, then divide by active
    # CPU count.
    state_ts = cpu_state_df["ts"].values
    state_ts_end = cpu_state_df["ts_end"].values
    state_dur = cpu_state_df["dur"].values.astype(np.float64)
    n_states = len(cpu_state_df)

    cpu_power_cols: dict[str, np.ndarray] = {
        f"cpu_{cpu}": np.zeros(n_states) for cpu in range(cpucount)
    }

    for cluster, cluster_cpus in cluster_map.items():
        cluster_power = power_df[power_df["cluster"] == cluster].sort_values("ts")
        if cluster_power.empty:
            continue

        energy = _overlap_weighted_sum(
            state_ts,
            state_ts_end,
            cluster_power["ts"].values,
            cluster_power["ts_end"].values,
            cluster_power["power_w"].values.astype(np.float64),
        )

        active_count = np.zeros(n_states)
        for cpu in cluster_cpus:
            active_count += cpu_state_df[f"cpu_{cpu}"].values

        with np.errstate(divide="ignore", invalid="ignore"):
            per_cpu_power = np.where(
                active_count > 0, energy / state_dur / active_count, 0.0
            )

        for cpu in cluster_cpus:
            cpu_power_cols[f"cpu_{cpu}"] = np.where(
                cpu_state_df[f"cpu_{cpu}"].values == 1, per_cpu_power, 0.0
            )

    return pd.DataFrame(
        {"ts": state_ts, "ts_end": state_ts_end, "dur": state_dur, **cpu_power_cols}
    )


def _compute_power_from_energy_rails(
    energy_dict: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Convert per-rail accumulated energy DataFrames into a merged power DataFrame.

    :param energy_dict: Dict of {rail_name: DataFrame} from get_energy_rails().
    :returns: DataFrame indexed by ts with one column per rail containing power in W.
    """
    power_dict = {}
    for rail in energy_dict:
        df = energy_dict[rail]
        df["energy_uws_diff"] = df["value"].diff()
        df["timediff_ns"] = df["ts"].diff()
        column_name = f"{rail}"
        df["energy_uws_diff"] = pd.to_numeric(df["energy_uws_diff"], errors="coerce")
        df["timediff_ns"] = pd.to_numeric(df["timediff_ns"], errors="coerce")
        df["ts"] = pd.to_numeric(df["ts"], errors="coerce")
        # avoid divide-by-zero -> make 0 become NaN
        df.loc[df["timediff_ns"] == 0, "timediff_ns"] = pd.NA
        # Convert ms to seconds
        df[column_name] = (df["energy_uws_diff"] / 1_000_000) / (
            df["timediff_ns"] / 1_000_000_000
        )
        df.drop(["value", "energy_uws_diff", "timediff_ns"], axis=1, inplace=True)
        df.set_index(["ts"], inplace=True)
        power_dict[rail] = df.dropna()
    df_all = pd.DataFrame()
    for rail in power_dict:
        df_rail_power = power_dict[rail]
        if df_all.empty:
            df_all = df_rail_power.copy()
        else:
            df_all = pd.concat([df_all, df_rail_power], axis=1)
    sorted_cols = list(df_all.columns)
    sorted_cols.sort()
    df_all = df_all[sorted_cols]
    df_all.sort_index(inplace=True)
    return df_all


def _compute_thread_slice_energy_power_freq(
    cpu_power_df: pd.DataFrame,
    freq_df: pd.DataFrame,
    thread_df: pd.DataFrame,
    thread_cluster_df: pd.DataFrame,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Compute per-thread-slice energy, power, and frequency from pre-fetched data.

    :param cpu_power_df: Per-CPU power DataFrame (from calculate_power_activity_per_cpu).
    :param freq_df: Per-CPU frequency activity DataFrame (concatenated, with ts_end column).
    :param thread_df: Thread activity DataFrame (from get_thread_activity_bounded).
    :param thread_cluster_df: Thread cluster residency (from get_thread_time_and_cluster_residency_bounded).
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :returns: DataFrame with columns name, dur, energy_wns, power_w, freq, cluster.
    """
    cpucount = sum(len(cpus) for cpus in cluster_map.values())

    # Build CPU -> cluster lookup
    cpu_to_cluster: dict[int, str] = {}
    for cluster, cpus in cluster_map.items():
        for cpu in cpus:
            cpu_to_cluster[cpu] = cluster

    # Filter to threads of interest (same logic as before, just without iterrows)
    toi = set(zip(thread_cluster_df["process_name"], thread_cluster_df["thread_name"]))
    mask = thread_df.set_index(["process_name", "thread_name"]).index.isin(toi)
    filt = thread_df[mask].reset_index(drop=True)

    if filt.empty:
        return pd.DataFrame(
            columns=["name", "dur", "energy_wns", "power_w", "freq", "cluster"]
        )

    # Pre-extract reference data arrays
    pw_ts = cpu_power_df["ts"].values
    pw_ts_end = cpu_power_df["ts_end"].values

    # Pre-filter freq data: drop "Unknown" values, ensure numeric
    freq_clean = freq_df[freq_df["value"] != "Unknown"].copy()
    freq_clean["value"] = freq_clean["value"].astype(float)

    n_slices = len(filt)
    energy_wns_arr = np.zeros(n_slices, dtype=np.float64)
    max_freq_arr = np.full(n_slices, np.nan)

    # Group by CPU (just 8 iterations), process all slices on that CPU at once.
    # Old code: for each of 33K slices, query two interval trees + iterrows.
    # New code: for each of 8 CPUs, two vectorised overlap calls.
    for cpu in range(cpucount):
        cpu_mask = filt["cpu"].values == cpu
        if not cpu_mask.any():
            continue

        indices = np.where(cpu_mask)[0]
        q_ts = filt.loc[indices, "ts"].values
        q_ts_end = filt.loc[indices, "ts_end"].values

        # Energy: overlap thread slices with this CPU's power column
        cpu_col = f"cpu_{cpu}"
        if cpu_col in cpu_power_df.columns:
            energy_wns = _overlap_weighted_sum(
                q_ts,
                q_ts_end,
                pw_ts,
                pw_ts_end,
                cpu_power_df[cpu_col].values.astype(np.float64),
            )
            energy_wns_arr[indices] = energy_wns

        # Max frequency: overlap thread slices with this CPU's freq data
        cpu_freq = freq_clean[freq_clean["cpu"] == cpu].sort_values("ts")
        if not cpu_freq.empty:
            mf = _overlap_max(
                q_ts,
                q_ts_end,
                cpu_freq["ts"].values,
                cpu_freq["ts_end"].values,
                cpu_freq["value"].values.astype(np.float64),
            )
            max_freq_arr[indices] = mf

    # Drop slices with no frequency data (mirrors original behaviour where
    # _summarize_freq_dict returned {"exist": False})
    valid = ~np.isnan(max_freq_arr)
    filt_valid = filt[valid].reset_index(drop=True)
    energy_wns_valid = energy_wns_arr[valid]
    max_freq_valid = max_freq_arr[valid]
    dur_valid = filt_valid["dur"].values.astype(np.float64)

    power_w_valid = np.where(dur_valid > 0, energy_wns_valid / dur_valid, 0.0)
    names = filt_valid["process_name"].values + ":" + filt_valid["thread_name"].values
    clusters = np.array(
        [cpu_to_cluster[c] for c in filt_valid["cpu"].values], dtype=object
    )

    return pd.DataFrame(
        {
            "name": names,
            "dur": dur_valid,
            "energy_wns": energy_wns_valid,
            "power_w": power_w_valid,
            "freq": max_freq_valid,
            "cluster": clusters,
        }
    )


def _compute_thread_energy_summary(
    slice_nrg_pwr_df: pd.DataFrame,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Summarize per-thread energy usage by cluster.

    :param slice_nrg_pwr_df: DataFrame with columns name, dur, energy_wns, power_w, freq, cluster.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :returns: DataFrame with columns thread, energy_wns, cluster.
    """
    # 02. summarise data
    slice_nrg_pwr_df.reset_index(drop=True, inplace=True)
    threads = list(set(slice_nrg_pwr_df["name"]))
    threads.sort(
        key=(
            lambda name: sum(
                slice_nrg_pwr_df[slice_nrg_pwr_df["name"] == name]["energy_wns"]
            )
        ),
        reverse=True,
    )
    nrg_summary_df = pd.DataFrame(columns=["thread", "energy_wns", "cluster"])
    data = []
    for thread in threads:
        for cluster in cluster_map:
            data.append(
                [
                    thread,
                    sum(
                        slice_nrg_pwr_df[
                            (slice_nrg_pwr_df["name"] == thread)
                            & (slice_nrg_pwr_df["cluster"] == cluster)
                        ]["energy_wns"]
                    ),
                    cluster,
                ]
            )

    nrg_summary_df = pd.DataFrame(
        columns=["thread", "energy_wns", "cluster"], data=data
    )
    return nrg_summary_df


# Public API


@cli_function
def get_energy_rails(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> dict[str, pd.DataFrame]:
    """Call this function to extract the energy rails info.

    :trace_filename: The path to a perfetto trace with collect_power_rails enabled.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    Returns a dictionary with the energy info for each rail.
    """
    all_rails = set(
        _fetch_counter_track_names(trace_filename, trace_processor=trace_processor)[
            "name"
        ]
    )

    energy_rails_dict = {}

    for rail in all_rails:
        if rail.startswith("power."):
            energy_rails_dict[rail] = _fetch_energy_rail_by_name(
                trace_filename,
                rail_name=rail,
                trace_processor=trace_processor,
            )
            energy_rails_dict[rail].drop(["name"], axis=1, inplace=True)
    return energy_rails_dict


@cli_function
def get_power_rails(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    """Call this function to extract the average power info.
    Chart use: Create power rails graph using pyfetto-graph.graphs.create_power_rails_graph

    :trace_filename: The path to a perfetto trace with collect_power_rails enabled.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    Returns a pandas DataFrame with the average power for each rail.
    """
    energy_dict = get_energy_rails(trace_filename, trace_processor=trace_processor)
    return _compute_power_from_energy_rails(energy_dict)


@cli_function
def calculate_energy_and_power_activity_per_cluster(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Calculate the energy and power used in between each sampling of power rails. Note that the power rail reports accumulated energy passed through it and NOT just energy within that period.

    :param trace_filename: Path of the trace to be parsed.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :param trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).

    :returns: Dataframe with the columns cluster, ts, ts_end, dur, acc_energy_uws, energy_uws, power_w.
              acc_energy_uws = total energy used by cluster at THE END of the period, in uWs.
              energy_uws = total energy used by cluster DURING the period, in uWs.
              power_w = average power used by cluster DURING the period, in W.
    """

    # 01. obtain raw power rails info by querying Perfetto traces
    raw_energy_df = _fetch_power_rails_cpu_energy(
        trace_filename, trace_processor=trace_processor
    )

    return _compute_power_per_cluster(raw_energy_df, cluster_map)


@cli_function
def calculate_power_activity_per_cpu(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    *,
    trace_processor: TraceProcessor | None = None,
    raw_idle_and_freq_residency: Optional[pd.DataFrame] = None,
    energy_and_power_activity_per_cluster: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Calculate the power drawn by each CPU at any time.

    :param trace_filename: Path of the trace to be parsed.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :param raw_idle_and_freq_residency: Optional dataframe from |pyfetto.complex.get_raw_idle_and_freq_residency_info|, will run function if not provided.
    :param energy_and_power_activity_per_cluster: Optional dataframe from |pyfetto.perfetto_parser.complex.calculate_energy_and_power_activity_per_cluster|, will run function if not provided.

    :returns: Dataframe with the columns ts, ts_end, dur, cpu_0 - cpu_n.
              cpu_n = power drawn by nth cpu within that period of time (in W).
    """
    # 01. obtain energy and power info per cluster and convert to tree
    if energy_and_power_activity_per_cluster is None:
        power_df = calculate_energy_and_power_activity_per_cluster(
            trace_filename, cluster_map, trace_processor=trace_processor
        )
    else:
        power_df = energy_and_power_activity_per_cluster

    # 02. obtain cpu state (on/off) info
    if raw_idle_and_freq_residency is None:
        freq_idle_df = get_raw_idle_and_freq_residency_info(
            trace_filename, trace_processor=trace_processor
        )
    else:
        freq_idle_df = raw_idle_and_freq_residency
    idle_df = freq_idle_df[freq_idle_df["name"] == "cpuidle"]
    idle_df.drop(columns="name", inplace=True)  # drop event name to avoid confusion
    idle_df.replace(4294967295.0, 1.0, inplace=True)
    idle_df.sort_values(by=["ts", "cpu"], inplace=True)
    idle_df.reset_index(drop=True, inplace=True)

    return _compute_power_per_cpu(power_df, idle_df, cluster_map)


def get_raw_thread_slice_freq_energy_power_and_cluster_residency_info(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    *,
    trace_processor: TraceProcessor | None = None,
    ts_start: Optional[int] = None,
    ts_end: Optional[int] = None,
    perc_threshold: float = 1.0,
    raw_idle_and_freq_residency: Optional[pd.DataFrame] = None,
    energy_and_power_activity_per_cluster: Optional[pd.DataFrame] = None,
    power_activity_per_cpu: Optional[pd.DataFrame] = None,
    thread_activity_bounded: Optional[pd.DataFrame] = None,
    thread_time_and_cluster_residency_bounded: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Get the frequency, power, and energy of each scheduled thread slice.

    :param trace_filename: Path of the trace to be parsed.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :param ts_start: Optional start timestamp in nanoseconds.
    :param ts_end: Optional end timestamp in nanoseconds.
    :param perc_threshold: Optional runtime threshold for threads to be featured in analysis (default: 1.0).
    :param raw_idle_and_freq_residency: Optional dataframe from |pyfetto.complex.get_raw_idle_and_freq_residency_info|, will run function if not provided.
    :param energy_and_power_activity_per_cluster: Optional dataframe from |pyfetto.perfetto_parser.complex.calculate_energy_and_power_activity_per_cluster|, will run function if not provided.
    :param power_activity_per_cpu: Optional dataframe from |pyfetto.perfetto_parser.complex.calculate_power_activity_per_cpu|, will run function if not provided.
    :param thread_activity_bounded: Optional dataframe from |pyfetto.complex.get_thread_activity_bounded|, will run function if not provided.
    :param thread_time_and_cluster_residency_bounded: Optional dataframe from |pyfetto.complex.get_thread_time_and_cluster_residency_bounded|, will run function if not provided.

    :returns: Dataframe with the columns name, dur, energy_wns, power_w, freq, cluster.
              name = thread name.
              dur = thread slice duration.
              energy_wns = total energy used in this slice, in watt-nanoseconds (equivalent to nJ).
              power_w = power drawn during this slice, in W.
              freq = maximum frequency used in this slice.
              cluster = which cluster this slice ran on.
    """

    # Fetch raw idle+freq data once, reused by power and OPP calculations
    if raw_idle_and_freq_residency is None:
        raw_idle_and_freq_residency = get_raw_idle_and_freq_residency_info(
            trace_filename, trace_processor=trace_processor
        )

    # 01. utility to find energy used within a slice
    if power_activity_per_cpu is not None:
        cpu_power_df = power_activity_per_cpu
    elif energy_and_power_activity_per_cluster is not None:
        cpu_power_df = calculate_power_activity_per_cpu(
            trace_filename,
            cluster_map,
            trace_processor=trace_processor,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
        )
    else:
        energy_and_power_activity_per_cluster = (
            calculate_energy_and_power_activity_per_cluster(
                trace_filename, cluster_map, trace_processor=trace_processor
            )
        )
        cpu_power_df = calculate_power_activity_per_cpu(
            trace_filename,
            cluster_map,
            trace_processor=trace_processor,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
        )
    # 02. utility to find OPP within a slice
    ts_start, ts_end = resolve_timestamps(
        trace_filename, ts_start, ts_end, trace_processor
    )

    raw_freq_df = raw_idle_and_freq_residency
    cpu_ids = get_present_cpus(raw_trace=raw_freq_df)

    freq_df_list = []
    for cpu_id in cpu_ids:
        curr_cpu_df = calculate_idle_and_freq_residency_activity_for_cpu_bounded(
            cpu_id=cpu_id,
            cpufreq_cpu=raw_freq_df,
            cpuidle_cpu=None,
            suspend_cpu=None,
            raw_trace_first_ts=ts_start,
            raw_trace_last_ts=ts_end,
        )
        curr_cpu_df = curr_cpu_df[curr_cpu_df["name"] == "cpufreq"]
        curr_cpu_df["ts_end"] = curr_cpu_df["ts"] + curr_cpu_df["dur"]
        curr_cpu_df.reset_index(drop=True, inplace=True)
        freq_df_list.append(curr_cpu_df)

    freq_df = pd.concat(freq_df_list)
    freq_df.reset_index(drop=True, inplace=True)

    # 03. putting it all together
    if thread_activity_bounded is not None:
        thread_df = thread_activity_bounded
    else:
        thread_df = get_thread_activity_bounded(
            trace_filename, ts_start, ts_end, trace_processor=trace_processor
        )

    if thread_time_and_cluster_residency_bounded is not None:
        thread_cluster_df = thread_time_and_cluster_residency_bounded
    else:
        thread_cluster_df = get_thread_time_and_cluster_residency_bounded(
            trace_filename,
            cluster_map,
            trace_processor=trace_processor,
            ts_start=ts_start,
            ts_end=ts_end,
            perc_threshold=perc_threshold,
            thread_activity=thread_df,
        )

    return _compute_thread_slice_energy_power_freq(
        cpu_power_df, freq_df, thread_df, thread_cluster_df, cluster_map
    )


def get_thread_energy_cluster_residency_summary(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    trace_processor: TraceProcessor | None = None,
    *,
    ts_start: Optional[int] = None,
    ts_end: Optional[int] = None,
    perc_threshold: float = 1.0,
    raw_thread_slice_freq_energy_power_and_cluster_residency_info: Optional[
        pd.DataFrame
    ] = None,
    raw_idle_and_freq_residency: Optional[pd.DataFrame] = None,
    energy_and_power_activity_per_cluster: Optional[pd.DataFrame] = None,
    power_activity_per_cpu: Optional[pd.DataFrame] = None,
    thread_activity_bounded: Optional[pd.DataFrame] = None,
    thread_time_and_cluster_residency_bounded: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Summarize the per cluster energy usage of each thread.

    :param trace_filename: Path of the trace to be parsed.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :param trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :param ts_start: Optional start timestamp in nanoseconds.
    :param ts_end: Optional end timestamp in nanoseconds.
    :param perc_threshold: Optional runtime threshold for threads to be featured in analysis (default: 1.0).
    :param raw_thread_slice_freq_energy_power_and_cluster_residency_info: Optional dataframe from |pyfetto.perfetto_parser.complex.get_raw_thread_slice_freq_energy_power_and_cluster_residency_info|, will run function if not provided.
    :param raw_idle_and_freq_residency: Optional dataframe from |pyfetto.complex.get_raw_idle_and_freq_residency_info|, will run function if not provided.
    :param energy_and_power_activity_per_cluster: Optional dataframe from |pyfetto.perfetto_parser.complex.calculate_energy_and_power_activity_per_cluster|, will run function if not provided.
    :param power_activity_per_cpu: Optional dataframe from |pyfetto.perfetto_parser.complex.calculate_power_activity_per_cpu|, will run function if not provided.
    :param thread_activity_bounded: Optional dataframe from |pyfetto.complex.get_thread_activity_bounded|, will run function if not provided.
    :param thread_time_and_cluster_residency_bounded: Optional dataframe from |pyfetto.complex.get_thread_time_and_cluster_residency_bounded|, will run function if not provided.

    :returns: Dataframe with the columns thread, energy_wns, cluster.
              thread = thread name.
              energy_wns = total energy used by this thread, in watt-nanoseconds (equivalent to nJ).
              cluster = which cluster.
    """
    # 01. obtain, per thread slice: freq, energy, power, and cluster info
    if raw_thread_slice_freq_energy_power_and_cluster_residency_info is not None:
        slice_nrg_pwr_df = raw_thread_slice_freq_energy_power_and_cluster_residency_info
    else:
        slice_nrg_pwr_df = get_raw_thread_slice_freq_energy_power_and_cluster_residency_info(
            trace_filename,
            cluster_map,
            trace_processor=trace_processor,
            ts_start=ts_start,
            ts_end=ts_end,
            perc_threshold=perc_threshold,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
            power_activity_per_cpu=power_activity_per_cpu,
            thread_activity_bounded=thread_activity_bounded,
            thread_time_and_cluster_residency_bounded=thread_time_and_cluster_residency_bounded,
        )

    return _compute_thread_energy_summary(slice_nrg_pwr_df, cluster_map)
