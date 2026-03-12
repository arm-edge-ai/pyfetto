# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import pandas as pd
from typing import Optional

import intervaltree as ivt
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query, run_query_with_args
from pyfetto.perfetto_parser.utils import get_present_cpus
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


# ---------------------------------------------------------------------------
# --- Ingest (calls query_runner) ---
# ---------------------------------------------------------------------------


def _fetch_counter_track_names(trace_filename, trace_processor=None):
    """Fetch counter track names from the trace."""
    return run_query(
        trace_filename, "counter_track_names", trace_processor=trace_processor
    )


def _fetch_energy_rail_by_name(trace_filename, rail_name, trace_processor=None):
    """Fetch energy data for a specific rail."""
    return run_query_with_args(
        trace_filename,
        "energy_rail_by_name",
        trace_processor=trace_processor,
        rail_name=rail_name,
    )


def _fetch_power_rails_cpu_energy(trace_filename, trace_processor=None):
    """Fetch raw CPU energy data from power rails."""
    return run_query(
        trace_filename, "power_rails_cpu_energy", trace_processor=trace_processor
    )


def _fetch_start_ts(trace_filename, trace_processor=None):
    """Fetch the trace start timestamp."""
    return (
        run_query(trace_filename, "start_ts", trace_processor=trace_processor)
        .iloc[0]
        .start_ts
    )


def _fetch_end_ts(trace_filename, trace_processor=None):
    """Fetch the trace end timestamp."""
    return (
        run_query(trace_filename, "end_ts", trace_processor=trace_processor)
        .iloc[0]
        .end_ts
    )


# ---------------------------------------------------------------------------
# --- Transform (pure DataFrame logic) ---
# ---------------------------------------------------------------------------


def intervaltree_build(
    interval_df: pd.DataFrame,
) -> ivt.IntervalTree:
    """Convert a |pandas.DataFrame| object with ts and ts_end columns into a IntervalTree.

    :param interval_df: |pandas.DataFrame| to be converted.
    :returns: |intervaltree.IntervalTree| object with the data in an embedded dictionary.
    """
    cols = set(interval_df.columns.values)
    if not ("ts" in cols and "ts_end" in cols):
        print(interval_df)
    assert "ts" in cols and "ts_end" in cols, (
        "given interval_df does not contain both ts and ts_end columns"
    )

    cols.remove("ts")
    cols.remove("ts_end")
    interval_df_cp = interval_df.copy()
    interval_df_cp = interval_df_cp[interval_df_cp["ts"] < interval_df_cp["ts_end"]]
    interval_df_cp["obj"] = [
        {col: row[col] for col in cols} for _, row in interval_df_cp.iterrows()
    ]

    tree = ivt.IntervalTree.from_tuples(
        zip(interval_df_cp["ts"], interval_df_cp["ts_end"], interval_df_cp["obj"])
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
    :returns: DataFrame with columns cluster, ts, ts_end, dur, acc_energy, energy, power.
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
        columns={"name": "cluster", "value": "acc_energy"}, inplace=True
    )
    raw_energy_df = raw_energy_df.reindex(columns=["cluster", "ts", "acc_energy"])

    # 03. obtain power information between every sample of power rails for each cluster
    def _get_power(energy_diff, ts_diff):
        # input: energy is in uWs (or uJ), ts is in ns
        # output: power is in W
        return (energy_diff * 1e-6) / (ts_diff * 1e-9)

    power_df_list = []
    for cluster in cluster_map.keys():
        curr_power_df = raw_energy_df[raw_energy_df["cluster"] == cluster]
        curr_power_df.sort_values(by="ts", inplace=True)
        curr_power_df["energy"] = curr_power_df["acc_energy"].diff()
        curr_power_df["energy"] = curr_power_df["energy"].shift(-1)
        curr_power_df["dur"] = curr_power_df["ts"].diff()
        curr_power_df["dur"] = curr_power_df["dur"].shift(-1)
        curr_power_df["ts_end"] = curr_power_df["ts"].shift(-1)
        curr_power_df["power"] = _get_power(
            curr_power_df["energy"], curr_power_df["dur"]
        )
        curr_power_df = curr_power_df[
            ["cluster", "ts", "ts_end", "dur", "acc_energy", "energy", "power"]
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
    power_df_trees = {cluster: None for cluster in cluster_map}
    for cluster in cluster_map:
        tree = intervaltree_build(power_df[power_df["cluster"] == cluster])
        power_df_trees[cluster] = tree

    cpucount = sum([len(cluster_map[cluster]) for cluster in cluster_map.keys()])
    cpus = [i for i in range(cpucount)]
    cpu_state_df = pd.DataFrame(
        columns=["ts", "ts_end", "dur", *[f"cpu_{cpu}" for cpu in cpus]]
    )
    cpu_states = [0 for _ in range(cpucount)]
    start = idle_df.loc[0]["ts"]
    cpu_states[int(idle_df.loc[0]["cpu"])] = idle_df.loc[0]["value"]
    end = idle_df.loc[0]["ts"]
    data = []
    for _, row in idle_df.iterrows():
        end = row["ts"]
        data.append((start, end, end - start, *cpu_states))
        start = row["ts"]
        cpu_states[int(row["cpu"])] = row["value"]

    cpu_state_df = pd.DataFrame(
        columns=["ts", "ts_end", "dur", *[f"cpu_{cpu}" for cpu in cpus]], data=data
    )
    cpu_state_df = cpu_state_df[cpu_state_df["dur"] > 0]
    cpu_state_df.reset_index(drop=True, inplace=True)

    # 03. calculate per cpu power information
    def _estimate_cpu_power(s_cpu_state, s_start, s_end):
        """Given a period of cpu state, find the average power for all cpus within that period.
        This was done under the assumption that cpu states are a lot more often than power measurements.
        """
        s_power_state = [0 for _ in s_cpu_state]
        for cluster in cluster_map:
            info_df = intervaltree_query(power_df_trees[cluster], s_start, s_end)
            energy = 0.0

            for _, row in info_df.iterrows():
                r_start = row["ts"]
                r_end = row["ts_end"]
                o_start = max(s_start, r_start)
                o_end = min(s_end, r_end)

                if o_end < s_start or o_start > s_end:
                    continue

                o_dur = o_end - o_start
                o_pow = row["power"]

                # assert(o_dur > 0)
                # assert(o_pow >= 0)
                energy += o_dur * o_pow  # power is in W, duration is in ns

            alive_cpu_count = sum([s_cpu_state[cpu] for cpu in cluster_map[cluster]])
            s_dur = s_end - s_start
            if alive_cpu_count == 0:
                power = 0
            else:
                power = energy / s_dur / alive_cpu_count  # power is in W

            for cpu in cluster_map[cluster]:
                if s_cpu_state[cpu] == 1:
                    s_power_state[cpu] = power

        return s_power_state

    data = []
    for _, row in cpu_state_df.iterrows():
        s_cpu_state = [row[f"cpu_{cpu}"] for cpu in range(cpucount)]
        s_cpu_power = _estimate_cpu_power(s_cpu_state, row["ts"], row["ts_end"])
        data.append((row["ts"], row["ts_end"], row["dur"], *s_cpu_power))
    cpu_power_df = pd.DataFrame(columns=cpu_state_df.columns, data=data)

    return cpu_power_df


def _compute_power_from_energy_rails(
    energy_dict: dict,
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
    :returns: DataFrame with columns name, dur, energy, power, freq, cluster.
    """
    cpu_power_df_tree = intervaltree_build(cpu_power_df)

    def _find_slice_energy_and_power(cpu, s_start, s_end):
        """Given a period of a thread slice, find the average power drawn and energy used."""
        info_df = intervaltree_query(cpu_power_df_tree, s_start, s_end)
        energy = 0.0

        for _, row in info_df.iterrows():
            r_start = row["ts"]
            r_end = row["ts_end"]
            o_start = max(s_start, r_start)
            o_end = min(s_end, r_end)

            if o_end < s_start or o_start > s_end:
                continue

            o_dur = o_end - o_start
            o_pow = row[f"cpu_{cpu}"]

            energy += o_dur * o_pow

        s_dur = s_end - s_start
        power = energy / s_dur  # power is in W

        return energy, power

    cpucount = sum([len(cluster_map[cluster]) for cluster in cluster_map.keys()])
    freq_df_trees = {cpu: None for cpu in range(cpucount)}
    for cpu in range(cpucount):
        freq_df_trees[cpu] = intervaltree_build(freq_df[freq_df["cpu"] == cpu])

    def _find_slice_freq(cpu, s_start, s_end):
        """Given a period of a thread slice, find the duration spent at each OPP."""
        info_df = intervaltree_query(freq_df_trees[cpu], s_start, s_end)
        if len(info_df.index) == 0:
            return {}
        info_df = info_df[info_df["value"] != "Unknown"]
        frequency = {}

        for _, row in info_df.iterrows():
            r_start = row["ts"]
            r_end = row["ts"] + row["dur"]
            o_start = max(s_start, r_start)
            o_end = min(s_end, r_end)

            if o_end < s_start or o_start > s_end:  # out of range
                continue

            o_event = row["name"]
            if o_event == "cpuidle":  # ignore idle events
                continue

            o_dur = o_end - o_start
            o_freq = row["value"]

            if o_freq not in frequency:
                frequency[o_freq] = o_dur
            else:
                frequency[o_freq] += o_dur

        return frequency

    def _summarize_freq_dict(freq_dict):
        """Given a dictionary of { OPP: duration }, find the max, min, and time-weighted average OPP."""
        if len(freq_dict) == 0:
            return {"exist": False}

        min_freq = min(freq_dict.keys())
        max_freq = max(freq_dict.keys())
        mean_freq = sum([k * freq_dict[k] for k in freq_dict]) / sum(
            [freq_dict[k] for k in freq_dict]
        )

        return {"exist": True, "max": max_freq, "min": min_freq, "mean": mean_freq}

    # Find threads of interest via thread_cluster_df
    threads_of_interest = []
    for _, row in thread_cluster_df.iterrows():
        threads_of_interest.append((row["process_name"], row["thread_name"]))
    filt_thread_df = thread_df[
        thread_df.set_index(["process_name", "thread_name"]).index.isin(
            threads_of_interest
        )
    ]
    filt_thread_df = filt_thread_df.reset_index()

    def _get_cluster(cpu):
        for key in cluster_map:
            if cpu in cluster_map[key]:
                return key

    data = []
    for _, row in filt_thread_df.iterrows():
        frequency = _summarize_freq_dict(
            _find_slice_freq(row["cpu"], row["ts"], row["ts_end"])
        )
        if not frequency["exist"]:
            continue
        energy, power = _find_slice_energy_and_power(
            row["cpu"], row["ts"], row["ts_end"]
        )
        final_name = f"{row['process_name']}:{row['thread_name']}"
        data.append(
            [
                final_name,
                row["dur"],
                energy,
                power,
                frequency["max"],
                _get_cluster(row["cpu"]),
            ]
        )
    slice_nrg_pwr_df = pd.DataFrame(
        columns=["name", "dur", "energy", "power", "freq", "cluster"], data=data
    )
    return slice_nrg_pwr_df


def _compute_thread_energy_summary(
    slice_nrg_pwr_df: pd.DataFrame,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Summarize per-thread energy usage by cluster.

    :param slice_nrg_pwr_df: DataFrame with columns name, dur, energy, power, freq, cluster.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
    :returns: DataFrame with columns thread, energy, cluster.
    """
    # 02. summarize data
    slice_nrg_pwr_df.reset_index(drop=True, inplace=True)
    threads = list(set(slice_nrg_pwr_df["name"]))
    threads.sort(
        key=(
            lambda name: sum(
                slice_nrg_pwr_df[slice_nrg_pwr_df["name"] == name]["energy"]
            )
        ),
        reverse=True,
    )
    nrg_summary_df = pd.DataFrame(columns=["thread", "energy", "cluster"])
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
                        ]["energy"]
                    ),
                    cluster,
                ]
            )

    nrg_summary_df = pd.DataFrame(columns=["thread", "energy", "cluster"], data=data)
    return nrg_summary_df


# ---------------------------------------------------------------------------
# --- Public API ---
# ---------------------------------------------------------------------------


@cli_function
def get_energy_rails(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> dict:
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

    :returns: Dataframe with the columns cluster, ts, ts_end, dur, acc_energy, energy, power.
              acc_energy = total energy used by cluster at THE END of the period.
              energy = total energy used by cluster DURING the period.
              power = average power used by cluster DURING the period.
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

    :returns: Dataframe with the columns name, dur, energy, power, freq, cluster.
              name = thread name.
              dur = thread slice duration.
              energy = total energy used in this slice, in uWs.
              power = power drawn during this slice, in W.
              freq = maximum frequency used in this slice.
              cluster = which cluster this slice ran on.
    """

    # 01. utility to find energy used within a slice
    if power_activity_per_cpu is not None:
        cpu_power_df = power_activity_per_cpu
    elif energy_and_power_activity_per_cluster is not None:
        if raw_idle_and_freq_residency is None:
            raw_idle_and_freq_residency = get_raw_idle_and_freq_residency_info(
                trace_filename, trace_processor=trace_processor
            )
        cpu_power_df = calculate_power_activity_per_cpu(
            trace_filename,
            cluster_map,
            trace_processor=trace_processor,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
        )
    else:
        if raw_idle_and_freq_residency is None:
            raw_idle_and_freq_residency = get_raw_idle_and_freq_residency_info(
                trace_filename, trace_processor=trace_processor
            )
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
    if ts_start is None:
        ts_start = _fetch_start_ts(trace_filename, trace_processor=trace_processor)
    if ts_end is None:
        ts_end = _fetch_end_ts(trace_filename, trace_processor=trace_processor)

    if raw_idle_and_freq_residency is None:
        raw_freq_df = get_raw_idle_and_freq_residency_info(
            trace_filename, trace_processor=trace_processor
        )
    else:
        raw_freq_df = raw_idle_and_freq_residency
    cpu_ids = get_present_cpus(trace_filename, trace_processor=trace_processor)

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

    :returns: Dataframe with the columns thread, energy, cluster.
              thread = thread name.
              energy = total energy used by this thread, in uWs.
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
