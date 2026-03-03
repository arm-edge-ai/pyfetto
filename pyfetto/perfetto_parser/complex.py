# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import numpy as np
import pandas as pd
from collections import defaultdict
from pandas.api.types import CategoricalDtype
from typing import Optional
import intervaltree as ivt

from pyfetto.perfetto_parser.query_runner import run_query, run_query_string
from pyfetto.perfetto_parser.utility import append_df_with_overwrite_check

BACK_FROM_IDLE_VALUE = 4294967295


def get_offline_cpus(trace_filename: str, ts_start=None, ts_end=None) -> list:
    """Return list of CPU IDs that were offline during the trace (or time range).

    :trace_filename: The path to a perfetto trace.
    :ts_start: Optional start timestamp (nanoseconds). If None, uses trace start.
    :ts_end: Optional end timestamp (nanoseconds). If None, uses trace end.

    Offline CPUs are detected by checking for CPUs that exist in the cpu table
    but have no scheduling events in sched_slice within the specified time range.
    """
    from pyfetto.perfetto_parser.query_runner import run_query_with_args

    if ts_start is None and ts_end is None:
        df = run_query(trace_filename, "offline_cpus")
    else:
        # Fill in missing bounds from trace
        if ts_start is None:
            ts_start = run_query(trace_filename, "start_ts").iloc[0, 0]
        if ts_end is None:
            ts_end = run_query(trace_filename, "end_ts").iloc[0, 0]

        df = run_query_with_args(
            trace_filename, "offline_cpus_bounded", ts_start=ts_start, ts_end=ts_end
        )

    return list(df.cpu) if not df.empty else []


def update_cluster_map(cluster_map: dict, present_cpus=[], present_clusters=[]):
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


def get_cluster_utilisation_timeline_bounded(
    trace_filename: str, cluster_map: dict, ts_start=None, ts_end=None, use_sched=True
) -> pd.DataFrame:
    """Return a timeline of the number of active cores in each cluster.

    :trace_filename: The path to a perfetto trace that has sched_switch ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :ts_start: Optional start timestamp in nanoseconds
    :ts_end: Optional end timestamp in nanoseconds
    :use_sched: If true, sched_switch ftrace event will be used to be used for finding if a core is active.
                If false, cpu_idle ftrace event will be used.
                Look at get_cluster_parallelism_bounded() description for further info.

    This function returns a pandas dataframe with the following columns: ts, cluster,
    active_cores and duration:
      - ts: the timestamp in ns when there is the chosen ftrace event in the cluster.
      - cluster: cluster name.  Taken from the keys in the cluster_map dict.
      - active_cores: the number of cpus in the cluster running code (not idle).
      - duration: the amount of time until the next ftrace event.
    """
    if use_sched:
        if not run_query(trace_filename, "sched_switch_error").empty:
            logging.error("mismatched_sched_switch_tids error detected. Exiting...")
            return pd.DataFrame()
        ftr_event = "sched_switch"
        query = """SELECT f.ts, f.cpu, t.tid as prev_pid, a.int_value as next_pid FROM ftrace_event as f
                   LEFT JOIN args a ON a.arg_set_id=f.arg_set_id
                   LEFT JOIN thread t on t.utid=f.utid where f.name='sched_switch' AND a.flat_key='next_pid'"""
    else:
        # TODO: In this case, do we need to check change to the same idle state?
        ftr_event = "cpu_idle"
        query = """SELECT ts, t.name, cpu, value FROM counter AS c LEFT JOIN cpu_counter_track AS t
                   ON c.track_id = t.id WHERE t.name = 'cpuidle'"""

    sched = run_query_string(trace_filename, query)
    if sched.empty:
        logging.warning(f"The trace does not contain {ftr_event} events.")
        return sched
    sched = sched.sort_values("ts").reset_index(drop=True)

    present_cpus = set(sched["cpu"])
    cluster_map = update_cluster_map(cluster_map, present_cpus=present_cpus)
    num_cpus = max(n for c in cluster_map.values() for n in c) + 1

    # Set ts_start and ts_end if missing.
    if ts_start is None:
        ts_start = sched.ts.iloc[0]
    if not ts_end:
        ts_end = sched.ts.iloc[-1]

    # Filter entries based on ts_start.
    start_mask = sched.ts >= ts_start
    # For sched_switch events, we don't need to keep events before ts_start as we have prev_pid.
    if not use_sched:
        # Keep last event before ts_start per cpu for cpu_idle events
        for cpu in range(0, num_cpus):
            prev_events_cpu = sched.loc[(sched.cpu == cpu) & (sched.ts < ts_start)]
            if len(prev_events_cpu) == 0:
                continue
            prev_index = prev_events_cpu.index[-1]
            start_mask.iloc[prev_index] = True
            sched.ts.values[prev_index] = ts_start

    # Filter based on ts_end.
    sched = sched.loc[start_mask & (sched.ts <= ts_end)]

    # Calculate instant utilisation (the contribution to the number of active cores).
    if use_sched:
        # For sched_switch, we check if prev_pid and next_pid are 0 (idle):
        # If prev_pid is 0 and next_pid is not 0, then the current state goes into active from idle.
        # If prev_pid is not 0 and next_pid is 0, then the current state goes into idle from active.
        # Otherwise default should be no change, i.e. active to active or idle to idle.
        sched["comes_from_idle"] = sched.prev_pid == 0
        sched = sched.assign(
            instant_utilisation=lambda d: np.select(
                condlist=[((d.prev_pid == 0) & (d.next_pid != 0)), ((d.prev_pid != 0) & (d.next_pid == 0))],
                choicelist=[1, -1],
                default=0,
            )
        )
        if not sched[(sched.prev_pid == 0) & (sched.next_pid == 0)].empty:
            logging.warning("Idle-to-idle sched_switch event exists in this trace")
        # Check result of calculation per cpu:
        # If CPU was idle to begin with, then cumulative instant_utilisation should be between 0 and 1.
        # If CPU was not idle to begin with, then cumulative instant_utilisation should be between -1 and 0.
        for cpu in present_cpus:
            cpu_active_count_slice = sched[sched.cpu == cpu]["instant_utilisation"].cumsum()
            if sched[sched.cpu == cpu].iloc[0].prev_pid == 0:
                assert (cpu_active_count_slice.max() <= 1), "Calculated CPU{} active core count greater than 1".format(cpu)
                assert (cpu_active_count_slice.min() >= 0), "Calculated CPU{} active core count less than 0".format(cpu)
            elif sched[sched.cpu == cpu].iloc[0].prev_pid != 0:
                assert (cpu_active_count_slice.max() <= 0), "Calculated CPU{} active core count greater than 1".format(cpu)
                assert (cpu_active_count_slice.min() >= -1), "Calculated CPU{} active core count less than 0".format(cpu)
            else:
                raise ValueError("Impossible, CPU{} is neither active nor idle at start".format(cpu))
    else:
        # For cpu_idle, we check if idle state is "back from idle":
        # If True, then the current state goes into no-idle from idle.
        # If False and previous cpu_idle was not 4294967295 (BACK_FROM_IDLE_VALUE), then it goes into idle from no-idle.
        # If False and previous cpu_idle was 4294967295 (BACK_FROM_IDLE_VALUE), then it goes from idle to idle (different idle state).
        sched["previous_value"] = 0
        for cpu in range(0, num_cpus):
            previous_value = (sched[sched.cpu == cpu]["value"]).shift()
            first_event = sched.loc[sched.cpu == cpu, "value"].iloc[0]
            # We have to make an assumption for the first event of each cpu
            if first_event == BACK_FROM_IDLE_VALUE:
                fillna = 0
            else:
                fillna = BACK_FROM_IDLE_VALUE
            sched.loc[sched.cpu == cpu, "previous_value"] = previous_value.fillna(
                fillna
            )
        sched["instant_utilisation"] = 0
        sched.loc[sched.value == BACK_FROM_IDLE_VALUE, "instant_utilisation"] = 1
        sched.loc[
            (sched.value != BACK_FROM_IDLE_VALUE)
            & (sched.previous_value == BACK_FROM_IDLE_VALUE),
            "instant_utilisation",
        ] = -1

    # Calculate total number of active cores per cluster and the duration of the state on each ts.
    cluster_map_new = {cpu: cl for cl, cpus in cluster_map.items() for cpu in cpus}
    sched = sched.assign(
        cluster=lambda d: pd.Categorical(
            d.cpu.map(cluster_map_new), categories=cluster_map.keys(), ordered=True
        ),
        active_cores=np.nan,
        duration=0,
    )
    cluster_at_start = {}
    for cluster, cpus in cluster_map.items():
        # Get number of active cores at start.
        if use_sched:
            cluster_usage_at_start = sum(
                ~(sched.loc[sched.cpu == cpu, "comes_from_idle"].iloc[0])
                for cpu in cpus
            )
        else:
            cluster_usage_at_start = sum(
                ~(sched.loc[sched.cpu == cpu, "value"].iloc[0] == BACK_FROM_IDLE_VALUE)
                for cpu in cpus
            )
        cluster_at_start[cluster] = cluster_usage_at_start

        # Get number of active cores for each cluster on each ts.
        cluster_inst_util = sched.instant_utilisation.where(
            sched.cluster == cluster, 0
        ).cumsum()
        # Add cluster usage at start
        cluster_util = cluster_inst_util + cluster_usage_at_start

        # Get util_duration: The duration to the next event in the cluster
        last_sched_event_dur = ts_end - sched[sched.cluster == cluster].iloc[-1].ts
        util_duration = (
            sched.loc[sched.cluster == cluster, "ts"]
            .diff()
            .shift(-1)
            .fillna(last_sched_event_dur)
        )
        sched = sched.assign(
            active_cores=cluster_util.where(
                sched.cluster == cluster, sched.active_cores
            ),
            duration=sched.duration.add(util_duration, fill_value=0),
        )

    # Remove the temporary columns we added in this function.
    if use_sched:
        drop_columns = [
            "cpu",
            "prev_pid",
            "next_pid",
            "comes_from_idle",
            "instant_utilisation",
        ]
    else:
        drop_columns = [
            "name",
            "value",
            "previous_value",
            "instant_utilisation",
            "cpu",
        ]
    sched = sched.drop(columns=drop_columns)

    # Add the number of active cores at the beginning of the trace.
    rows_data = []
    rows_msgs = []
    for cluster, cpus in cluster_map.items():
        cluster_sched = sched[sched.cluster == cluster]
        if cluster_sched.ts.iloc[0] == ts_start:
            continue
        dur = cluster_sched.ts.iloc[0] - ts_start
        rows_data.append(
            {
                "ts": ts_start,
                "cluster": cluster,
                "active_cores": cluster_at_start[cluster],
                "duration": dur,
            }
        )
        rows_msgs.append(
            f"{cluster} cluster active_cores info already exists for for ts_start, overwriting..."
        )
    return append_df_with_overwrite_check(
        sched,
        cols_overwrite_check=["cluster"],
        rows_data=rows_data,
        rows_msgs=rows_msgs,
    )


def get_cluster_parallelism_bounded(
    trace_filename: str,
    cluster_map: dict,
    ts_start=None,
    ts_end=None,
    use_sched=True,
) -> pd.DataFrame:
    """Get the parallelism of a workload for each cluster
    Chart use: Create parallelism/concurrency charts using pyfetto.graphs.create_cluster_parallelism_graph

    :trace_filename: The path to a perfetto trace that has sched_switch or cpu_idle ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :ts_start: Optional start timestamp in nanoseconds
    :ts_end: Optional end timestamp in nanoseconds
    :use_sched: If true, sched_switch ftrace event will be used to be used for getting the cluster parallelism.
                If false, cpu_idle ftrace event will be used.
                Use of sched_switch: Get the actual 'running' CPU time of the threads.
                                     More accurate if we are looking at the parallelism of a workload.
                Use of cpu_idle: Get the time that CPU is not idle.
                                 Even if no thread is running, the CPU might be active executing instructions in the kernel.
                                 More accurate if we are looking at average power or total energy.
    This function returns a pandas dataframe. For each cluster, it reports the amount of time 0,
    1, 2,... cpus were active at the same time.
    """
    sched = get_cluster_utilisation_timeline_bounded(
        trace_filename, cluster_map, ts_start, ts_end, use_sched
    )

    if sched.empty:
        return sched

    return (
        sched.assign(duration=sched.duration / 1e9)
        .pivot_table(
            index=["cluster", "active_cores"],
            values="duration",
            aggfunc="sum",
            observed=True,
        )
        .reset_index()
    )


def get_thread_activity_bounded(
    trace_filename: str, ts_start=None, ts_end=None
) -> pd.DataFrame:
    # TODO: Renaming tid to pid and pid to tgpid is confusing and inconsistent.
    sched_query = """SELECT process.name AS process_name, thread.name AS thread_name,
                   ts, ts_end, cpu, thread.tid AS pid, process.pid AS tgid
                   FROM sched
                   LEFT JOIN thread USING(utid)
                   LEFT JOIN process USING(upid) ORDER BY ts ASC"""
    sched = run_query_string(trace_filename, sched_query)

    # We do not care about the swapper thread to calculate any of this info -
    # remove it.
    sched = sched.loc[sched.pid != 0]

    # Now do the filtering based on |ts_start| and |ts_end|
    if ts_start is not None:
        # Keep anything that _ends_ after |ts_start|
        sched = sched.loc[sched.ts_end > ts_start]
        # Adjust the ts of any slice that overlaps |ts_start|
        sched.loc[sched.ts < ts_start, "ts"] = ts_start
    if ts_end is not None:
        # Keep anything that _starts_ before |ts_end|
        sched = sched.loc[sched.ts < ts_end]
        # Adjust the ts_end of any slice that overlaps |ts_end|
        sched.loc[sched.ts_end > ts_end, "ts_end"] = ts_end

    # Recalculate the duration now that we have adjusted ts / ts_end
    sched["dur"] = sched.ts_end - sched.ts

    # Remove entries with no valid duration
    sched = sched.loc[sched.dur >= 0]

    # Replace missing process names with pid number
    # TODO: Should we be adding the upid too? UPID is the only guaranteed unique id!
    if not sched[sched["process_name"] == "[NULL]"].empty:
        sched.loc[sched["process_name"] == "[NULL]", "process_name"] = "PID_" + sched[
            sched.process_name == "[NULL]"
        ].tgid.apply(str)

    return sched.reset_index(drop=True)


def get_thread_time_and_cluster_residency_bounded(
    trace_filename: str,
    cluster_map: dict,
    ts_start=None,
    ts_end=None,
    perc_threshold=1.0,
    thread_activity=None,
) -> pd.DataFrame:
    """Get the CPU time spent in each thread, and percentage of that CPU time spent on different clusters.
    Chart use: Thread summary - largely superseded by thread frequency and residency summary chart - see |get_thread_time_and_freq_cluster_residency_bounded|.

    :trace_filename: The path to a perfetto trace that has 'sched_switch' ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :ts_start: Optional start timestamp in nanoseconds
    :ts_end: Optional end timestamp in nanoseconds
    :perc_threshold: (default: 1.0) Only include threads whose percentage of the bounds period is greater than this
                     (i.e. if your ts_start to ts_end cover exactly 1000ms, only threads that had CPUtime greater
                     than 10ms will be returned)
    :thread_activity: Output from |get_thread_activity_bounded|. Will be calculated automatically if not provided.

    This function returns a pandas dataframe. For each thread, it reports:
      pid (i.e. the unique identifier in system),
      process_name,
      thread_name,
      tgid (i.e. the process this thread belongs to),
      runtime_ms (the time spent executing this thread),
      perc_of_bounds (runtime_ms / bounds),
      perc_of_cputime (runtime_ms / sum(every_thread.runtime_ms)),
      'cluster1' (percentage of runtime_ms on the first cluster in |cluster_map| - will have same name as that key (i.e. "big")
      'cluster2' (percentage of runtime_ms on the second cluster in |cluster_map| - will have same name as that key (i.e. "mid")
      etc
    """
    if not run_query(trace_filename, "sched_switch_error").empty:
        logging.error("mismatched_sched_switch_tids error detected. Exiting...")
        return pd.DataFrame()

    if thread_activity is None:
        sched = get_thread_activity_bounded(trace_filename, ts_start, ts_end)
    else:
        sched = thread_activity

    if ts_start is None:
        # ts_start not set; take the first ts seen in sched
        ts_start = sched.ts.min()
    if ts_end is None:
        # ts_end not set; take the last ts_end seen in sched
        ts_end = sched.ts_end.max()

    # Aggregate all slices to show the descending sorted runtime (in ms) for every thread.
    thread_time = sched[["process_name", "thread_name", "pid", "tgid", "dur"]]
    thread_time = (
        thread_time.groupby(["process_name", "thread_name", "pid", "tgid"])
        .sum()
        .reset_index()
    )
    thread_time["runtime_ms"] = thread_time.dur / 1e6
    del thread_time["dur"]

    # Calculate some extra statistics for each thread.
    duration_ms = (ts_end - ts_start) / 1e6
    thread_time["perc_of_bounds"] = (thread_time["runtime_ms"] / duration_ms) * 100.0
    thread_time["perc_of_cputime"] = (
        thread_time["runtime_ms"] / sum(thread_time["runtime_ms"])
    ) * 100.0

    # TODO: There's probably a better way to do this with a pivot table...
    #
    cpu_breakdowns = sched[["pid", "cpu", "dur"]].groupby(["pid", "cpu"]).sum()

    present_cpus = list(set(sched["cpu"]))
    cluster_map = update_cluster_map(cluster_map, present_cpus=present_cpus)

    for index, row in thread_time.iterrows():
        cpu_breakdown_for_pid = (
            cpu_breakdowns.loc[[row.pid]] / cpu_breakdowns.loc[[row.pid]].sum() * 100.0
        )

        for cluster_name, cpus in cluster_map.items():
            cluster_totals = 0
            for cpu in cpus:
                if (row.pid, cpu) in cpu_breakdown_for_pid.index:
                    cluster_totals += cpu_breakdown_for_pid.loc[(row.pid, cpu)].dur
            thread_time.loc[index, cluster_name] = cluster_totals

    # We only care about things that are more than X% of the time.
    if perc_threshold > 0.0:
        thread_time = thread_time.loc[thread_time.perc_of_bounds >= perc_threshold]

    thread_time = thread_time.sort_values(by="runtime_ms", ascending=False)
    thread_time = thread_time.reset_index()
    del thread_time["index"]

    return thread_time


# Write frequency samples
def get_cluster(cluster_map, cpu):
    """
    Get cluster name of |cpu| from |cluster_map|.
    """
    for cluster in cluster_map:
        if cpu in cluster_map[cluster]:
            return cluster
    raise ValueError("get_cluster: Given cpu not found in cluster_map")


def calculate_thread_time_and_freq_cluster_residency_bounded(
    raw_thread: pd.DataFrame,
    raw_freq: pd.DataFrame,
    cluster_map: dict,
    present_cpus: list,
    ts_start: int,
    ts_end: int,
    perc_threshold=1.0,
):
    """
    Do not use directly! Internal function to get the CPU time spent in each
    thread, at each operating point, on each cluster.

    :raw_thread: Obtain from |get_thread_activity_bounded|.
    :raw_freq: Obtain with query in |get_thread_time_and_freq_cluster_residency_bounded|.
    :cluster_map: Dict describing which CPUs correspond to which cluster.
    :present_cpus: List describing which CPUs are present.
    :ts_start: Start timestamp in nanoseconds.
    :ts_end: End timestamp in nanoseconds.
    :perc_threshold: (Default: 1.0) Only include threads whose percentage of the
                     bounds period is greater than this, i.e. if your ts_start
                     to ts_end cover exactly 1000ms, only threads that had CPU
                     time greater than 10ms will be returned.

    This function returns a pandas.DataFrame. For each thread, it reports:
      process_name: string,
      thread_name: string,
      pid: int64, the unique identifier in system,
      tgid: int64, the process this thread belongs to,
      cluster: string, the cluster this thread ran on,
      freq: float64, the frequency this thread ran on in MHz,
      dur_ms: float64, the time spent in this state in milliseconds.
    """

    # Index thread and frequency info together and summarize
    # TODO: multithreading can be used here on per-cpu operations
    all_cpu_summary = pd.DataFrame(
        columns=["process_name", "thread_name", "pid", "tgid", "cluster", "freq"]
    )
    for cpu in present_cpus:
        # Filter for this CPU
        thread = raw_thread[raw_thread["cpu"] == cpu].copy()
        freq = raw_freq[raw_freq["cpu"] == cpu].copy()

        # Check component sampling intex are unique so union-ed index does not have duplicate timestamps
        assert thread["ts"].is_unique, (
            "Overlapping thread slices ts found in thread_activity"
        )
        assert thread["ts_end"].is_unique, (
            "Overlapping thread slice ts_end found in thread_activity"
        )
        assert freq["ts"].is_unique, (
            "Overlapping frequency events for one single CPU found"
        )

        # Create common sampling index and include start and end
        idx = pd.Index([])
        idx = idx.union(thread["ts"], sort=True)
        idx = idx.union(thread["ts_end"], sort=True)
        idx = idx.union(freq["ts"], sort=True)
        idx = idx.union([ts_start], sort=True)
        idx = idx.union([ts_end], sort=True)
        idx = idx.sort_values(ascending=True)

        # Check common sampling index is correct
        assert idx.is_unique, "Common sampling index is not unique"
        assert idx.is_monotonic_increasing, "Common sampling index is not sorted"

        # Create dataframe
        df = pd.DataFrame(
            index=idx,
            columns=["process_name", "thread_name", "pid", "tgid", "cluster", "freq"],
        )
        df.index.name = "ts"

        df.loc[:, "cluster"] = get_cluster(cluster_map, cpu)
        df.loc[freq["ts"], "freq"] = freq["value"].values

        # Write thread samples
        # For example if we want the following pattern where "+" is start of a thread slice and "-" is its end:
        # +.....+.......-
        # First add the "-":
        #       -       -
        # Then add the "+":
        # +     +       -
        # Finally after pandas.DataFrame.ffill we will have:
        # +.....+.......-
        df.loc[thread["ts_end"], ["process_name", "thread_name", "pid", "tgid"]] = "-"
        df.loc[thread["ts"], ["process_name", "thread_name", "pid", "tgid"]] = thread[
            ["process_name", "thread_name", "pid", "tgid"]
        ].values

        # Fill using last valid sample
        df = df.ffill(axis=0)

        # Find duration in between timestamps
        df["dur"] = df.index.values
        df["dur"] = df["dur"].shift(-1) - df["dur"]

        # Replace missing thread info with "-"
        df.loc[:, "process_name"] = df["process_name"].fillna("-")
        df.loc[:, "thread_name"] = df["thread_name"].fillna("-")
        df.loc[:, "pid"] = df["pid"].fillna("-")
        df.loc[:, "tgid"] = df["tgid"].fillna("-")

        # Truncate with ts_start and ts_end
        df = df[(ts_start <= df.index) & (df.index <= ts_end)]

        # Replace missing frequency info with unknown value
        UNKNOWN_VALUE = -1
        df.loc[:, "freq"] = df["freq"].fillna(
            UNKNOWN_VALUE * 1e3
        )  # time 1e3 for the divide from kHz to MHz later

        # Tally all slices
        summary = df.groupby(
            ["process_name", "thread_name", "pid", "tgid", "cluster", "freq"]
        ).sum()
        summary = summary.reset_index()
        summary = summary[summary["process_name"] != "-"]

        # Warn about unknown frequencies
        total_dur = summary["dur"].sum()
        unknown_freq_dur = summary[summary["freq"] == "Unknown"]["dur"].sum()
        if unknown_freq_dur > 0:
            logging.warning(
                f"CPU{cpu}: Frequency is unknown for {unknown_freq_dur / total_dur * 100:.2f}% of CPU time"
            )
            logging.warning(
                f"CPU{cpu}: Provide frequency at the start of trace to avoid this"
            )

        # Add to full dataframe to tally again later
        all_cpu_summary = pd.concat([all_cpu_summary, summary], ignore_index=True)

    # Tally for whole CPU
    all_cpu_summary = all_cpu_summary.groupby(
        ["process_name", "thread_name", "pid", "tgid", "cluster", "freq"]
    ).sum()
    all_cpu_summary = all_cpu_summary.reset_index()

    # Filter threads based on perc_threshold
    bound_time = ts_end - ts_start
    df = all_cpu_summary.copy()
    df = (
        df[["process_name", "thread_name", "pid", "tgid", "dur"]]
        .groupby(["process_name", "thread_name", "pid", "tgid"])
        .sum()
    )
    df = df.reset_index()
    df.loc[:, "perc_of_bounds"] = df["dur"] / bound_time * 100
    df = df[df["perc_of_bounds"] >= perc_threshold]
    df = df.sort_values(by="perc_of_bounds", ascending=False)
    key_thread_idx = df.set_index(["process_name", "thread_name", "pid", "tgid"]).index
    all_thread_idx = all_cpu_summary.set_index(
        ["process_name", "thread_name", "pid", "tgid"]
    ).index

    all_cpu_summary = all_cpu_summary[all_thread_idx.isin(key_thread_idx)]
    all_cpu_summary = all_cpu_summary.reset_index(drop=True)

    # Format units
    all_cpu_summary.loc[:, "freq"] = all_cpu_summary["freq"] / 1e3  # kHz to MHz
    all_cpu_summary.loc[:, "dur"] = all_cpu_summary["dur"] / 1e6  # ns to ms

    # Format types
    all_cpu_summary = all_cpu_summary.astype(
        dtype={
            "process_name": "str",
            "thread_name": "str",
            "pid": "str",
            "tgid": "str",
            "cluster": "str",
            "freq": "float",
            "dur": "float",
        },
        copy=True,
    )
    all_cpu_summary = all_cpu_summary.rename(columns={"dur": "dur_ms"})

    return all_cpu_summary


def get_comparison_thread_time_and_cluster_residency_bounded(
    trace_filename_A: str,
    trace_filename_B: str,
    cluster_map,
    ts_start_A=None,
    ts_end_A=None,
    ts_start_B=None,
    ts_end_B=None,
    perc_threshold_A=1.0,
    perc_threshold_B=1.0,
    thread_activity_A=None,
    thread_activity_B=None,
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort_using_A: bool = None,
    sort_by_runtime: bool = True,
) -> pd.DataFrame:
    """Compares the CPU time spent in each thread, and percentage of that CPU time spent on different clusters for two traces, A and B.
    It joins the two thread dataframes, obtained from |get_thread_time_and_cluster_residency_bounded|, on the `process_name` and `thread_name` columns.
    The output is a dataframe which contains a difference in runtime values (calculated as [trace A runtimes] - [trace B runtimes])

    :trace_filename_A: The path to a perfetto trace that has 'sched_switch' ftrace events.
    :trace_filename_B: The path to a perfetto trace that has 'sched_switch' ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :ts_start_A: Optional start timestamp in nanoseconds for trace A
    :ts_end_A: Optional end timestamp in nanoseconds for trace A
    :ts_start_B: Optional start timestamp in nanoseconds for trace B
    :ts_end_B: Optional end timestamp in nanoseconds for trace B
    :perc_threshold_A: (default: 1.0) For trace A: Only include threads whose percentage of the bounds period is greater than this
                     (i.e. if your ts_start to ts_end cover exactly 1000ms, only threads that had CPUtime greater
                     than 10ms will be returned)
    :perc_threshold_B: (default: 1.0) For trace B: Only include threads whose percentage of the bounds period is greater than this
                     (i.e. if your ts_start to ts_end cover exactly 1000ms, only threads that had CPUtime greater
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
      tgid[`trace_A_name`] (i.e. the process this thread belongs to for trace A),
      runtime_ms[`trace_A_name`] (the time spent executing this thread for trace A),
      perc_of_bounds[`trace_A_name`] (runtime_ms[`trace_A_name`] / bounds for trace A),
      perc_of_cputime[`trace_A_name`] (runtime_ms[`trace_A_name`] / sum(every_thread.runtime_ms) for trace A),
      tgid[`trace_B_name`] (i.e. the process this thread belongs to for trace B),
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

    thread_df_B = get_thread_time_and_cluster_residency_bounded(
        trace_filename_B,
        cluster_map,
        ts_start=ts_start_B,
        ts_end=ts_end_B,
        perc_threshold=perc_threshold_B,
        thread_activity=thread_activity_B,
    )

    thread_df_A = get_thread_time_and_cluster_residency_bounded(
        trace_filename_A,
        cluster_map,
        ts_start=ts_start_A,
        ts_end=ts_end_A,
        perc_threshold=perc_threshold_A,
        thread_activity=thread_activity_A,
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


def calculate_comparison_for_thread_time_and_cluster_residency_bounded(
    thread_info_A,
    thread_info_B,
    cluster_map,
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort_using_A: bool = None,
    sort_by_runtime: bool = True,
):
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
      tgid[`trace_A_name`] (i.e. the process this thread belongs to for trace A),
      runtime_ms[`trace_A_name`] (the time spent executing this thread for trace A),
      perc_of_bounds[`trace_A_name`] (runtime_ms[`trace_A_name`] / bounds for trace A),
      perc_of_cputime[`trace_A_name`] (runtime_ms[`trace_A_name`] / sum(every_thread.runtime_ms) for trace A),
      tgid[`trace_B_name`] (i.e. the process this thread belongs to for trace B),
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
    def _warn_for_duplicate_threads(thread_info, trace_name):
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

    def _suffix_trace_columns(thread_info, trace_name):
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

    def _calculate_per_cluster_runtimes(cluster, trace_name):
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


def get_thread_time_and_freq_cluster_residency_bounded(
    trace_filename: str,
    cluster_map: dict,
    ts_start=None,
    ts_end=None,
    initial_freqs={},
    perc_threshold=1.0,
    thread_activity=None,
) -> pd.DataFrame:
    """Get the CPU time spent in each thread, at each operating point, on each cluster.
    Chart use: create thread plots using pyfetto-graph.create_thread_freq_summary_graph

    :trace_filename: The path to a perfetto trace with 'cpufreq' and 'sched' ftrace events.
    :cluster_map: Dict describing which CPUs correspond to which cluster.
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.
    :initial_freqs: Optional dictionary with initial frequencies for each core at ts_start (in kHz).
    :perc_threshold: (Default: 1.0) Only include threads whose percentage of the bounds period is greater than this,
                     i.e. if your ts_start to ts_end cover exactly 1000ms, only threads that had CPU time greater
                     than 10ms will be returned.
    :thread_activity: Optional output from |get_thread_activity_bounded|. Will be calculated automatically if not provided.

    This function returns a pandas.DataFrame. For each thread, it reports:
      process_name: string,
      thread_name: string,
      pid: int64, the unique identifier in system,
      tgid: int64, the process this thread belongs to,
      cluster: string, the cluster this thread ran on,
      freq: float64, the frequency this thread ran on in MHz,
      dur_ms: float64, the time spent in this state in milliseconds.
    """
    # Query for thread info
    if thread_activity is not None:
        raw_thread = thread_activity.copy()
    else:
        raw_thread = get_thread_activity_bounded(trace_filename, ts_start, ts_end)

    # Query for frequency info
    raw_freq_query = "SELECT ts, cpu, value FROM counter AS c LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id WHERE t.name = 'cpufreq'"
    raw_freq = run_query_string(trace_filename, raw_freq_query)
    if raw_freq.empty and initial_freqs is None:
        logging.error(
            "No frequency information is present for this trace and initial_freqs was not provided either"
        )
        logging.error("Either use a trace with cpufreq events or provide initial_freqs")
        return pd.DataFrame(
            data=[],
            columns=[
                "process_name",
                "thread_name",
                "pid",
                "tgid",
                "cluster",
                "freq",
                "dur_ms",
            ],
        )

    # Find present CPUs
    present_cpus = get_present_cpus(trace_filename)

    # Find starting and ending timestamp
    if ts_start is None:
        ts_start = min(raw_thread["ts"].min(), raw_freq["ts"].min())
    if ts_end is None:
        ts_end = max(raw_thread["ts_end"].max(), raw_freq["ts"].max())

    # Add initial frequency information if provided
    if len(initial_freqs) != 0:
        freq_rows_data = [
            {"ts": ts_start, "cpu": cpu, "value": freq}
            for (cpu, freq) in initial_freqs.items()
            if cpu in present_cpus
        ]
        freq_rows_msgs = [
            f"CPU{cpu} frequency information already exists for ts_start, "
            "overwriting period with initial_freqs"
            for cpu in initial_freqs.keys()
            if cpu in present_cpus
        ]
        raw_freq = append_df_with_overwrite_check(
            df=raw_freq,
            cols_overwrite_check=["cpu"],
            rows_data=freq_rows_data,
            rows_msgs=freq_rows_msgs,
        )

    df_summary = calculate_thread_time_and_freq_cluster_residency_bounded(
        raw_thread,
        raw_freq,
        cluster_map,
        present_cpus,
        ts_start,
        ts_end,
        perc_threshold,
    )

    return df_summary


def get_raw_idle_and_freq_residency_info(trace_filename: str) -> pd.DataFrame:
    """Call this function to extract the raw freq/idle info that is needed to be passed
    to calculate_idle_and_freq_residency_activity_for_cpu.

    :trace_filename: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events.

    Returns a pandas DataFrame.
    """
    raw_trace = run_query_string(
        trace_filename,
        "SELECT ts, t.name, cpu, value FROM counter AS c LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id WHERE t.name = 'cpuidle' OR t.name = 'cpufreq'",
    )

    suspend_df = run_query_string(
        trace_filename,
        "select * from slice where category='Suspend/Resume Latency' and (name like '%syscore_resume%' or name like '%timekeeping_freeze%')",
    )
    if len(suspend_df) != 0:
        cols = ["ts", "name", "cpu", "value"]
        mrts = pd.DataFrame(columns=cols)
        for cpu in raw_trace["cpu"].unique():
            rts = pd.DataFrame(columns=cols)
            rts["ts"] = suspend_df["ts"]
            rts["name"] = "suspend"
            rts["cpu"] = cpu
            rts["value"] = 0

            wts = pd.DataFrame(columns=cols)
            wts["ts"] = suspend_df["ts"] + suspend_df["dur"]
            wts["name"] = "cpuidle"
            wts["value"] = 0xFFFFFFFF
            wts["cpu"] = cpu
            mrts = pd.concat([mrts, rts, wts]).reset_index(drop=True)
        raw_trace = pd.concat([raw_trace, mrts]).reset_index(drop=True)

    return raw_trace


def get_present_cpus(trace_filename=None, raw_trace=None) -> list:
    """Find available cpus from perfetto trace or from raw trace.

    :trace_filename: str - The filename of the trace to be parsed.
    :raw_trace: pd.DataFrame - The pandas DataFrame returned by get_raw_idle_and_freq_residency_info.
    """
    if trace_filename is not None:
        tmp_df = run_query_string(
            trace_filename,
            "SELECT cpu FROM ftrace_event",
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


def build_trace_single_dfs(raw_trace: pd.DataFrame):
    """
    Experimental version: return 3 single DataFrames instead of dicts.
    """
    cpuidle_df = raw_trace[raw_trace["name"] == "cpuidle"].reset_index(drop=True)
    cpufreq_df = raw_trace[raw_trace["name"] == "cpufreq"].reset_index(drop=True)
    suspend_df = raw_trace[raw_trace["name"] == "suspend"].reset_index(drop=True)

    return cpuidle_df, cpufreq_df, suspend_df


def calculate_idle_and_freq_residency_activity_for_cpu_bounded(
    cpu_id: int,
    cpuidle_cpu: Optional[pd.DataFrame],
    cpufreq_cpu: Optional[pd.DataFrame],
    suspend_cpu: Optional[pd.DataFrame],
    raw_trace_first_ts: int,
    raw_trace_last_ts: int,
    ts_start: Optional[int] = None,
    ts_end: Optional[int] = None,
) -> pd.DataFrame:
    """
    UPDATED version of calculate_idle_and_freq_residency_activity_for_cpu_bounded.

    Inputs are already filtered per CPU and per event type, each containing:
      ts, name, cpu, value

    Each row of the dataframe contains the following information:
      ts: int - the timestamp of the activity (measured in nanoseconds)
      name:  "cpuidle"/"cpufreq" - indicates if this event was a change in frequency or idle state
      cpu: int - which CPU id this event relates to.
      value: float - the value of the frequency or the idle state, -1.0 means unknown frequency.
      dur_s: float - the period of time (in nanoseconds) the event was in this frequency or idle state
    """

    def _preprocess_keep(
        df: Optional[pd.DataFrame], ts_start_: Optional[int], ts_end_: Optional[int]
    ) -> pd.DataFrame:
        if df is None or df.empty:
            return pd.DataFrame(columns=["ts", "name", "cpu", "value", "keep_this_row"])

        df = df[["ts", "name", "cpu", "value"]].copy()

        ts_arr = df["ts"].to_numpy(dtype=np.int64)

        # create NumPy array of durations in order to calculate each row's end ts
        dur = np.empty_like(ts_arr)
        if len(ts_arr) > 1:
            dur[:-1] = ts_arr[1:] - ts_arr[:-1]
        dur[-1] = 0

        # create NumPy array of ts end times
        ts_end_arr = ts_arr + dur
        # create NumPy array Boolean mask with all True values
        keep_col = np.ones(len(df), dtype=bool)

        if ts_start_ is not None:
            # keep_col value for each row remains True unless ts_start is after current row's end ts
            keep_col &= ts_end_arr >= ts_start_
            if ts_arr[-1] < ts_start_:
                keep_col[-1] = True

        if ts_end_ is not None:
            # keep_col value for each row remains True (if it currently is) unless ts_end_ is before the current row's ts
            keep_col &= ts_arr <= ts_end_

        df["keep_this_row"] = keep_col
        return df

    # Preprocess each stream
    cpuidle_cpu = _preprocess_keep(cpuidle_cpu, ts_start, ts_end)
    cpufreq_cpu = _preprocess_keep(cpufreq_cpu, ts_start, ts_end)
    suspend_cpu = _preprocess_keep(suspend_cpu, ts_start, ts_end)

    # Combine and sort by ts
    df_list = [cpufreq_cpu, cpuidle_cpu, suspend_cpu]

    df_list = [df for df in df_list if df is not None and not df.empty]

    if not df_list:
        logging.warning("This trace has no frequency nor idle info for CPU%s.", cpu_id)
        return pd.DataFrame()

    activity_df = pd.concat(df_list, ignore_index=True)
    activity_df.sort_values("ts", inplace=True, ignore_index=True)

    # Move to numpy for fast state-machine processing
    keep = activity_df["keep_this_row"].to_numpy(dtype=bool, copy=True)
    name = activity_df["name"].to_numpy(dtype=object, copy=True)
    value = activity_df["value"].to_numpy(dtype=float, copy=True)
    ts = activity_df["ts"].to_numpy(dtype=np.int64)

    freq_keep_mask = keep & (name == "cpufreq")
    idle_keep_mask = keep & (name == "cpuidle")

    if not np.any(freq_keep_mask):
        if ts_start is None and ts_end is None:
            logging.warning("This trace has no frequency info for CPU%s.", cpu_id)
        else:
            logging.warning(
                "This filtered trace has no frequency info for CPU%s.", cpu_id
            )
        return pd.DataFrame()

    skip_idle = False
    if not np.any(idle_keep_mask):
        if ts_start is None and ts_end is None:
            logging.warning("This trace has no idle info for CPU%s.", cpu_id)
        else:
            logging.warning("This filtered trace has no idle info for CPU%s.", cpu_id)
        logging.warning("Assuming trace started in a non-idle state for CPU%s.", cpu_id)
        skip_idle = True

    first_freq_index = int(np.flatnonzero(freq_keep_mask)[0])

    currently_idle = False
    last_idle_state = None  # type: Optional[float]

    if not skip_idle:
        first_idle_index = int(np.flatnonzero(idle_keep_mask)[0])

        real_ts_start = raw_trace_first_ts if ts_start is None else ts_start
        real_ts_end = raw_trace_last_ts if ts_end is None else ts_end
        trace_dur = real_ts_end - real_ts_start if real_ts_end > real_ts_start else 0

        first_idle_state = value[first_idle_index]
        missing_idle_perc = 0.0
        if trace_dur > 0:
            missing_idle_perc = (
                (ts[first_idle_index] - real_ts_start) / trace_dur * 100.0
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

    # If first event appears after ts_start, insert unknown frequency at ts_start
    if ts_start is not None and len(ts) > 0 and ts[0] > ts_start:
        activity_df.loc[len(activity_df)] = [ts_start, "cpufreq", cpu_id, -1.0, True]
        activity_df.sort_values("ts", inplace=True, ignore_index=True)

        keep = activity_df["keep_this_row"].to_numpy(dtype=bool, copy=True)
        name = activity_df["name"].to_numpy(dtype=object, copy=True)
        value = activity_df["value"].to_numpy(dtype=float, copy=True)
        ts = activity_df["ts"].to_numpy(dtype=np.int64)

        freq_keep_mask = keep & (name == "cpufreq")
        first_freq_index = int(np.flatnonzero(freq_keep_mask)[0])

        if not skip_idle:
            idle_keep_mask = keep & (name == "cpuidle")
            first_idle_index = int(np.flatnonzero(idle_keep_mask)[0])
            first_index = min(first_freq_index, first_idle_index)
        else:
            first_index = first_freq_index

    same_idle_state_transition_warnings = 0
    last_seen_freq = None  # type: Optional[float]

    # State-machine over events (fast: numpy arrays, no df.loc/df.at)
    for i in range(first_index, len(ts)):
        if name[i] == "cpufreq":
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

                name[i] = "cpufreq"
                value[i] = -1.0 if last_seen_freq is None else float(last_seen_freq)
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

    if ts_end is None:
        ts_end = int(ts[-1]) if len(ts) else None

    # Adjust any rows before ts_start
    kept_ts = ts[keep]
    if ts_start is not None and len(kept_ts) > 0:
        kept_ts[kept_ts < ts_start] = ts_start

    output_activity_df = pd.DataFrame(
        {
            "ts": kept_ts,
            "name": name[keep],
            "cpu": cpu_id,
            "value": value[keep],
        }
    ).reset_index(drop=True)

    if output_activity_df.empty:
        return output_activity_df

    # Compute duration to next row
    dur = np.empty_like(kept_ts)
    if len(kept_ts) > 1:
        dur[:-1] = kept_ts[1:] - kept_ts[:-1]
    else:
        dur[-1] = 0

    # Adjust last duration using ts_end (matches original behaviour)
    if ts_end is not None and len(kept_ts) > 0:
        dur[-1] = int(ts_end) - kept_ts[-1]

    output_activity_df["dur"] = dur
    output_activity_df = output_activity_df[output_activity_df["dur"] > 0].reset_index(
        drop=True
    )

    return output_activity_df


def get_activity_breakdown(activity_df: pd.DataFrame) -> pd.DataFrame:
    """Pass the activity dataframe returned by
      calculate_idle_and_freq_residency_activity_for_cpu_bounded.

    This will return the breakdown of how much time was spent at each frequency and idle state.

    Each row of the dataframe contains the following information:
      cpu: int - CPU id
      name: "cpufreq"/"cpuidle" - identifies if this information is about freq or idle
      value: float - the value of the frequency or the idle state
      dur_s: float - the period of time (in seconds) the trace spent in this frequency or idle state
    """
    if len(activity_df) == 0:
        return pd.DataFrame()

    df = (
        activity_df[["name", "value", "dur", "cpu"]]
        .groupby(["cpu", "name", "value"], as_index=False)
        .sum()
    )

    df["dur_s"] = df.pop("dur") / 1e9
    # df["cpu_ID"] = df["cpu"].astype(int)
    df["cpu_id"] = df.pop("cpu")

    return df


def get_per_cpu_idle_and_frequency_breakdown_bounded(
    trace_filename: str,
    raw_trace=None,
    ts_start=None,
    ts_end=None,
    initial_freqs=None,
    initial_idle_states=None,
) -> pd.DataFrame:
    """This is the turn-key solution function for getting frequency and idle information from a trace.
    Chart use: create OPP residency chart using pyfetto-graph.create_freq_and_idle_graph

        :trace_filename: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events.
        :raw_trace: The pandas DataFrame returned by get_raw_idle_and_freq_residency_info. Will be calculated automatically if not provided.
        :ts_start: Optional start timestamp in nanoseconds
        :ts_end: Optional end timestamp in nanoseconds
        :initial_freqs: Optional dictionary with initial frequencies for each core at ts_start
        :initial_idle_states: Optional dictionary with initial idle state for each core at ts_start:
            BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states

        The function returns a Pandas DataFrame.
        Each row of the dataframe contains the following information:
          name: "cpufreq"/"cpuidle" - identifies if this information is about freq or idle
          value: float - the value of the frequency or the idle state
          dur_s: float - the period of time (in seconds) the trace spent in this frequency or idle state
          cpu_id: int - the id of the core
    """
    if initial_freqs is None:
        initial_freqs = {}
    if initial_idle_states is None:
        initial_idle_states = {}

    # Get raw trace if not given
    if raw_trace is None:
        raw_trace = get_raw_idle_and_freq_residency_info(trace_filename)
    else:
        raw_trace = raw_trace.copy(deep=True)

    cpus_present = get_present_cpus(raw_trace=raw_trace)
    # Set first and last timestamps if not given
    if ts_start is None:
        ts_start = run_query(trace_filename, "start_ts").iloc[0].start_ts
    if ts_end is None:
        ts_end = run_query(trace_filename, "end_ts").iloc[0].end_ts

    # Append initial state for each core that is present in cpus_present
    if len(initial_freqs) != 0:
        freq_rows_data = [
            {"ts": ts_start, "name": "cpufreq", "cpu": cpu, "value": freq}
            for (cpu, freq) in initial_freqs.items()
            if cpu in cpus_present
        ]
        freq_rows_msgs = [
            f"CPU{cpu} frequency information already exists for "
            "ts_start, overwriting period with initial_freqs"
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
            {"ts": ts_start, "name": "cpuidle", "cpu": cpu, "value": idle}
            for (cpu, idle) in initial_idle_states.items()
            if cpu in cpus_present
        ]
        idle_rows_msgs = [
            f"CPU{cpu} frequency information already exists for "
            "ts_start, overwriting period with initial_idle_states"
            for cpu in initial_idle_states.keys()
            if cpu in cpus_present
        ]
        raw_trace = append_df_with_overwrite_check(
            df=raw_trace,
            cols_overwrite_check=["cpu", "name"],
            rows_data=idle_rows_data,
            rows_msgs=idle_rows_msgs,
        )

    cpu_activity_dfs = []

    # Build single DFs from raw_trace once
    cpuidle_df, cpufreq_df, suspend_df = build_trace_single_dfs(raw_trace)

    # find start and end depending on if raw_trace is sorted
    ts_series = raw_trace["ts"]
    if ts_series.is_monotonic_increasing:
        raw_first_ts = int(ts_series.iloc[0])
        raw_last_ts = int(ts_series.iloc[-1])
    else:
        raw_first_ts = int(ts_series.min())
        raw_last_ts = int(ts_series.max())

    # typed empty DataFrame to preserve schema/dtypes when a CPU has no events
    _EMPTY_PER_CPU = pd.DataFrame(
        {
            "ts": pd.Series(dtype="int64"),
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

        _cpufreq = cpufreq_df[cpufreq_df["cpu"] == cpu_id]
        cpufreq_cpu = (
            _cpufreq.reset_index(drop=True)
            if not _cpufreq.empty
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
            cpufreq_cpu=cpufreq_cpu,
            suspend_cpu=suspend_cpu,
            raw_trace_first_ts=raw_first_ts,
            raw_trace_last_ts=raw_last_ts,
            ts_start=ts_start,
            ts_end=ts_end,
        )

        df_cpu = get_activity_breakdown(activity_df)
        # print(f"Got activity_breakdown: {datetime.now() - start}")
        if df_cpu is None or df_cpu.empty:
            continue

        # Report percentage spent on unknown frequency
        unknown_freq_df = df_cpu[(df_cpu.name == "cpufreq") & (df_cpu.value == -1.0)]
        if not unknown_freq_df.empty:
            unknown_freq_dur = float(unknown_freq_df.iloc[0].dur_s)
            total_dur = float(df_cpu.dur_s.sum())
            if total_dur > 0:
                unknown_perc = unknown_freq_dur / total_dur * 100.0
                logging.warning(
                    "CPU{} spent {:.2f}% of the time at unknown frequency".format(
                        cpu_id, unknown_perc
                    )
                )

        # Drop unknown frequency entries
        df_cpu = df_cpu[
            (df_cpu.name == "suspend")
            | (df_cpu.name == "cpuidle")
            | ((df_cpu.name == "cpufreq") & (df_cpu.value != -1.0))
        ].reset_index(drop=True)

        # accumulate
        cpu_activity_dfs.append(df_cpu)
        # print(f"end of cpu_id {cpu_id}: {datetime.now() - start}")

    # print("After cpu_id loop")

    if cpu_activity_dfs:
        results = pd.concat(cpu_activity_dfs, ignore_index=True)
    else:
        results = pd.DataFrame(columns=["name", "value", "dur_s", "cpu_id"])

    return results


def get_per_cluster_idle_and_frequency_breakdown_bounded(
    breakdown_df: pd.DataFrame, cluster_map: dict
) -> pd.DataFrame:
    """
    Convert a per-cpu breakdown dataframe into a per-cluster breakdown dataframe.
    Chart use: OPP residency chart per cluster.

    Input columns expected:
      - cpu_id (int)
      - name ("cpufreq"/"cpuidle")
      - value (float)
      - dur_s (float)

    Output:
      - name
      - value
      - dur_s  (sum across all cores in the cluster)
      - cpu_id (cluster label, e.g. "0-3")
    """
    if breakdown_df is None or breakdown_df.empty:
        return pd.DataFrame(columns=["name", "value", "dur_s", "cpu_id"])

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
    result = df.groupby(["cpu_id", "name", "value"], as_index=False)["dur_s"].sum()

    # Order and sort
    result = (
        result[["name", "value", "dur_s", "cpu_id"]]
        .sort_values(by=["cpu_id", "name", "value"])
        .reset_index(drop=True)
    )

    return result


def get_per_cpu_comparison_for_idle_and_frequency_breakdown_bounded(
    trace_path_A,
    trace_path_B,
    raw_trace_A=None,
    ts_start_A=None,
    ts_end_A=None,
    initial_freqs_A={},
    initial_idle_states_A={},
    raw_trace_B=None,
    ts_start_B=None,
    ts_end_B=None,
    initial_freqs_B={},
    initial_idle_states_B={},
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort: bool = True,
    sort_using_A: bool = True,
) -> pd.DataFrame:
    """Get a comparison of frequency and idle information from two traces per cluster.

    :trace_filename_A: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace A.
    :trace_filename_B: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace B.
    :raw_trace_A: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace A. Will be calculated automatically if not provided.
    :ts_start_A: Optional start timestamp in nanoseconds for trace A.
    :ts_end_A: Optional end timestamp in nanoseconds for trace A.
    :initial_freqs_A: Optional dictionary with initial frequencies for each core at ts_start for trace A.
    :initial_idle_states_A: Optional dictionary with initial idle state for each core at ts_start_A:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :raw_trace_B: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace B. Will be calculated automatically if not provided.
    :ts_start_B: Optional start timestamp in nanoseconds for trace B.
    :ts_end_B: Optional end timestamp in nanoseconds for trace B.
    :initial_freqs_B: Optional dictionary with initial frequencies for each core at ts_start for trace B.
    :initial_idle_states_B: Optional dictionary with initial idle state for each core at ts_start_B:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :trace_A_name: (default: "Trace_A_") trace name used to append column names for trace A breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :trace_B_name: (default: "Trace_B_") trace name used to append column names for trace B breakdown dataframes in returning dict to resolve conflicts.
                   If it starts with an underscore (_), then it will not appear in the legend of a subsequent graph made using the returning df.
    :sort: (default: True) whether to sort the returning dataframes or not.
    :sort_using_A: (default: True) if `sort` is set to True, the returning dataframes will be sorted by trace A's duration
        if this parameter is set to True. Otherwise, it will sort using trace B's duration.

    It returns a DataFrame with the following columns:
        name: "cpufreq"/"cpuidle" - identifies if this information is about freq or idle
        value: float - the value of the frequency or the idle state
        dur_s[`trace_A_name`]: float - the period of time (in seconds) the trace A spent in this frequency or idle state
        dur_s[`trace_B_name`]: float - the period of time (in seconds) the trace B spent in this frequency or idle state
        dur_s_diff: float - the difference in the period of time (in seconds) spent by both traces in this frequency or idle state. The difference is calculated: dur_s[`trace_A_name`] - dur_s[`trace_B_name`].
        cpu_id: int - the id of the cpu
    """
    breakdown_A = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_path_A,
        raw_trace=raw_trace_A,
        ts_start=ts_start_A,
        ts_end=ts_end_A,
        initial_freqs=initial_freqs_A,
        initial_idle_states=initial_idle_states_A,
    )
    breakdown_B = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_path_B,
        raw_trace=raw_trace_B,
        ts_start=ts_start_B,
        ts_end=ts_end_B,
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
    trace_filename_A,
    trace_filename_B,
    cluster_map,
    raw_trace_A=None,
    ts_start_A=None,
    ts_end_A=None,
    initial_freqs_A={},
    initial_idle_states_A={},
    raw_trace_B=None,
    ts_start_B=None,
    ts_end_B=None,
    initial_freqs_B={},
    initial_idle_states_B={},
    trace_A_name: str = "Trace_A_",
    trace_B_name: str = "Trace_B_",
    sort: bool = True,
    sort_using_A: bool = True,
):
    """Get a comparison of frequency and idle information from two traces per cluster.

    :trace_filename_A: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace A.
    :trace_filename_B: The path to a perfetto trace that has 'cpufreq' and 'cpuidle' ftrace events for trace B.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :raw_trace_A: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace A. Will be calculated automatically if not provided.
    :ts_start_A: Optional start timestamp in nanoseconds for trace A.
    :ts_end_A: Optional end timestamp in nanoseconds for trace A.
    :initial_freqs_A: Optional dictionary with initial frequencies for each core at ts_start for trace A.
    :initial_idle_states_A: Optional dictionary with initial idle state for each core at ts_start_A:
        BACK_FROM_IDLE_VALUE value is 4294967295 and other >= 0 values are power saving idle states
    :raw_trace_B: (Optional) The pandas DataFrame returned by get_raw_idle_and_freq_residency_info for trace B. Will be calculated automatically if not provided.
    :ts_start_B: Optional start timestamp in nanoseconds for trace B.
    :ts_end_B: Optional end timestamp in nanoseconds for trace B.
    :initial_freqs_B: Optional dictionary with initial frequencies for each core at ts_start for trace B.
    :initial_idle_states_B: Optional dictionary with initial idle state for each core at ts_start_B:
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
        name: "cpufreq"/"cpuidle" - identifies if this information is about freq or idle
        value: float - the value of the frequency or the idle state
        dur_s[`trace_A_name`]: float - the period of time (in seconds) the trace A spent in this frequency or idle state
        dur_s[`trace_B_name`]: float - the period of time (in seconds) the trace B spent in this frequency or idle state
        dur_s_diff: float - the difference in the period of time (in seconds) spent by both traces in this
            frequency or idle state. The difference is calculated: dur_s[`trace_A_name`] - dur_s[`trace_B_name`].
    """
    breakdown_A = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_filename_A,
        raw_trace=raw_trace_A,
        ts_start=ts_start_A,
        ts_end=ts_end_A,
        initial_freqs=initial_freqs_A,
        initial_idle_states=initial_idle_states_A,
    )
    breakdown_B = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_filename_B,
        raw_trace=raw_trace_B,
        ts_start=ts_start_B,
        ts_end=ts_end_B,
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
        name: "cpufreq"/"cpuidle" - identifies if this information is about freq or idle
        value: float - the value of the frequency or the idle state
        dur_s[`trace_A_name`]: float - the period of time (in seconds) the trace A spent in this frequency or idle state
        dur_s[`trace_B_name`]: float - the period of time (in seconds) the trace B spent in this frequency or idle state
        dur_s_diff: float - the difference in the period of time (in seconds) spent by both traces in this
            frequency or idle state. The difference is calculated: dur_s[`trace_A_name`] - dur_s[`trace_B_name`].
        cpu_id: int - the id of the cpu
    """

    DUR_S = "dur_s"
    JOIN_ON = ["cpu_id", "name", "value"]

    # Enforce only the columns we need to avoid
    breakdown_A = breakdown_A[JOIN_ON + [DUR_S]]
    breakdown_B = breakdown_B[JOIN_ON + [DUR_S]]

    # Outer join so that states present in only one trace still appear
    comparison = pd.merge(
        breakdown_A,
        breakdown_B,
        how="outer",
        on=JOIN_ON,
        suffixes=[trace_A_name, trace_B_name],
    )

    # Fill missing durations with 0 so diff works properly
    comparison[[f"{DUR_S}{trace_A_name}", f"{DUR_S}{trace_B_name}"]] = comparison[
        [f"{DUR_S}{trace_A_name}", f"{DUR_S}{trace_B_name}"]
    ].fillna(0.0)

    comparison[f"{DUR_S}_diff"] = (
        comparison[f"{DUR_S}{trace_A_name}"] - comparison[f"{DUR_S}{trace_B_name}"]
    ).astype(float)

    if sort:
        sort_trace = trace_A_name if sort_using_A else trace_B_name
        comparison = comparison.sort_values(
            by=["cpu_id", f"{DUR_S}{sort_trace}"],
            ascending=[True, False],
            kind="mergesort",
            ignore_index=True,
        )

    return comparison


def get_energy_rails(trace_filename: str) -> dict:
    """Call this function to extract the energy rails info.

    :trace_filename: The path to a perfetto trace with collect_power_rails enabled.

    Returns a dictionary with the energy info for each rail.
    """
    all_rails = set(
        run_query_string(
            trace_filename,
            "SELECT t.name FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id",
        )["name"]
    )

    energy_rails_dict = {}

    for rail in all_rails:
        if rail.startswith("power."):
            energy_rails_dict[rail] = run_query_string(
                trace_filename,
                'SELECT ts, t.name, value FROM counter AS c LEFT JOIN counter_track t ON c.track_id = t.id WHERE t.name="'
                + rail
                + '"',
            )
            energy_rails_dict[rail].drop(["name"], axis=1, inplace=True)
    return energy_rails_dict


def get_power_rails(trace_filename: str) -> pd.DataFrame:
    """Call this function to extract the average power info.
    Chart use: Create power rails graph using pyfetto-graph.graphs.create_power_rails_graph

    :trace_filename: The path to a perfetto trace with collect_power_rails enabled.

    Returns a pandas DataFrame with the average power for each rail.
    """
    energy_dict = get_energy_rails(trace_filename)
    power_dict = {}
    for rail in energy_dict:
        df = energy_dict[rail]
        df["energy_uws_diff"] = df["value"].diff()
        df["timediff_ns"] = df["ts"].diff()
        column_name = f"{rail}"
        # Convert ms to seconds
        df[column_name] = (df["energy_uws_diff"] / 1000000) / (
            df["timediff_ns"] / 1000000000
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


# Returns all PMUs sampled in the trace
def _get_pmu_samples(trace_filename: str):
    return run_query_string(
        trace_filename=trace_filename,
        query_string="""
            SELECT
                ts,
                cpu,
                t.name as counter_name,
                value as counter_value
            FROM counter c
            JOIN perf_counter_track t ON c.track_id = t.id
            WHERE counter_name != "sched/sched_switch"
        """,
    )


# Returns the sampled frequency of each cpu, at a certain timestsamp
def _get_freq_samples(trace_filename: str):
    return run_query_string(
        trace_filename=trace_filename,
        query_string="""
                SELECT
                    ts,
                    cpu,
                    value AS freq
                FROM counter AS c JOIN cpu_counter_track AS t
                ON c.track_id = t.id
                WHERE t.name = 'cpufreq'
            """,
    )


# Returns all thread utids and names, along with the total time they ran
# and their corresponding process name
def _get_thread_durations(trace_filename: str):
    return run_query_string(
        trace_filename=trace_filename,
        query_string="""
                SELECT
                    SUM(dur) AS duration,
                    t.utid AS utid,
                    t.name AS thread_name,
                    p.name AS process_name
                FROM sched AS s JOIN thread AS t ON s.utid = t.utid
                JOIN process AS p ON t.upid = p.upid
                WHERE p.name IS NOT NULL
                GROUP BY t.utid, t.name, p.name
            """,
    )


# Returns thread utids and names, along with the timestamps at which and the cpus
# from which they were scheduled out
def _get_thread_sched_out_samples(trace_filename: str):
    return run_query_string(
        trace_filename=trace_filename,
        query_string="""
                SELECT
                    ts_end AS ts,
                    cpu,
                    t.utid AS utid,
                    t.name AS thread_name
                FROM sched AS s JOIN thread AS t ON s.utid = t.utid
            """,
    )


def _get_top_threads(thread_durations: pd.DataFrame, num: int):
    return thread_durations.nlargest(num, "duration")[["thread_name", "process_name"]]


def _get_top_thread_utids(top_threads: pd.DataFrame, thread_durations: pd.DataFrame):
    merged = pd.merge(
        top_threads,
        thread_durations,
        on=["thread_name", "process_name"],
    ).nlargest(5, "duration")
    return merged["utid"]


def _merge_pmus_and_thread_samples(
    pmu_samples: pd.DataFrame, thread_samples: pd.DataFrame
):
    # Associate PMU values with their respective thread and cpu
    pivoted_samples = (
        pmu_samples.pivot(
            index=["ts", "cpu"], columns="counter_name", values="counter_value"
        )
        .reset_index()
        .sort_values(["ts", "cpu"])
    )
    pivoted_samples.columns.name = None
    if "sched/sched_switch" in pivoted_samples.columns:
        pivoted_samples = pivoted_samples.drop(columns=["sched/sched_switch"])
    thread_samples = thread_samples.sort_values(["ts", "cpu"]).reset_index(drop=True)
    merged_samples = pd.merge_asof(pivoted_samples, thread_samples, on="ts", by="cpu")
    return merged_samples.dropna().reset_index(drop=True)


def get_per_thread_ipc(
    trace_filename: str, cluster_map: dict, num_threads=5, epsilon=0.1
):
    def add_frequency_information(
        freq_samples: pd.DataFrame, pmu_thread_samples: pd.DataFrame
    ):
        freq_samples = freq_samples.sort_values(["ts", "cpu"]).reset_index(drop=True)
        merged_freq_samples = pd.merge_asof(
            pmu_thread_samples, freq_samples, on="ts", by="cpu"
        )

        return (
            merged_freq_samples[merged_freq_samples["utid"].isin(top_thread_utids)]
            .dropna()
            .reset_index(drop=True)
        )

    def calculate_ipc(df: pd.DataFrame):
        delta = df.copy()
        delta["DELTA_INST"] = delta.groupby("cpu")["INST_RETIRED"].diff()
        delta["DELTA_CPU_CYCLES"] = delta.groupby("cpu")["CPU_CYCLES"].diff()
        delta["IPC"] = delta["DELTA_INST"] / delta["DELTA_CPU_CYCLES"]
        ipc = (
            delta[["ts", "cpu", "IPC", "freq", "thread_name"]]
            .dropna()
            .reset_index(drop=True)
        )
        ipc["IPC"] = (ipc["IPC"] / epsilon).round() * epsilon
        ipc["cluster"] = ipc["cpu"].apply(lambda cpu: get_cluster(cluster_map, cpu))
        return ipc

    pmu_samples = _get_pmu_samples(trace_filename)
    thread_durations = _get_thread_durations(trace_filename)
    thread_samples = _get_thread_sched_out_samples(trace_filename)
    freq_samples = _get_freq_samples(trace_filename)
    top_threads = _get_top_threads(thread_durations, num_threads)
    top_thread_utids = _get_top_thread_utids(top_threads, thread_durations)
    merged_pmu_thread_samples = _merge_pmus_and_thread_samples(
        pmu_samples, thread_samples
    )
    merged_freq_samples = add_frequency_information(
        freq_samples, merged_pmu_thread_samples
    )
    return calculate_ipc(merged_freq_samples)


# Assumes the configuration for a Tensor G4 SoC, used by the Pixel 9
# TODO: Extend this to work for any configuration
def get_tda_data(
    stage1_trace_filename: str,
    stage2_frontend_trace_filename: str,
    stage2_backend_trace_filename: str,
    cluster_map: dict,
    cluster_slots: dict,
    num_threads=5,
):
    def get_stage_data(trace_filename: str):
        pmu_samples = _get_pmu_samples(trace_filename)
        thread_durations = _get_thread_durations(trace_filename)
        thread_samples = _get_thread_sched_out_samples(trace_filename)
        return pmu_samples, thread_durations, thread_samples

    (stage1_pmu_samples, stage1_thread_durations, stage1_thread_samples) = (
        get_stage_data(stage1_trace_filename)
    )

    (
        stage2_frontend_pmu_samples,
        stage2_frontend_thread_durations,
        stage2_frontend_thread_samples,
    ) = get_stage_data(stage2_frontend_trace_filename)

    (
        stage2_backend_pmu_samples,
        stage2_backend_thread_durations,
        stage2_backend_thread_samples,
    ) = get_stage_data(stage2_backend_trace_filename)

    top_threads = _get_top_threads(stage1_thread_durations, num_threads)

    def calculate_deltas(
        merged_pmu_thread_samples: pd.DataFrame, top_thread_utids: pd.DataFrame
    ):
        # Grouping PMUs for TDA
        merged_samples = merged_pmu_thread_samples.sort_values(
            ["cpu", "ts"]
        ).reset_index(drop=True)
        pmu_cols = [
            col
            for col in merged_samples.columns
            if col not in ["ts", "cpu", "thread_name", "utid"]
        ]
        delta = merged_samples.copy()
        delta[pmu_cols] = merged_samples.groupby("cpu")[pmu_cols].diff()
        delta = (
            delta[delta["utid"].isin(top_thread_utids)].dropna().reset_index(drop=True)
        )
        delta = delta.assign(
            cluster=delta["cpu"].apply(lambda cpu: get_cluster(cluster_map, cpu))
        ).drop(columns=["cpu"])
        cluster_type = CategoricalDtype(categories=cluster_map.keys(), ordered=True)
        delta["cluster"] = delta["cluster"].astype(cluster_type)
        return (
            delta.groupby(["thread_name", "cluster"], observed=False)[pmu_cols]
            .sum()
            .reset_index()
        )

    def aggregate_pmus(pmu_samples, thread_durations, thread_samples):
        top_thread_utids = _get_top_thread_utids(top_threads, thread_durations)
        merged_pmu_thread_samples = _merge_pmus_and_thread_samples(
            pmu_samples, thread_samples
        )
        delta = calculate_deltas(merged_pmu_thread_samples, top_thread_utids)
        return delta

    # Aggregate PMUs for all 3 traces
    stage1_aggregated_pmus = aggregate_pmus(
        stage1_pmu_samples, stage1_thread_durations, stage1_thread_samples
    )
    stage2_frontend_aggregated_pmus = aggregate_pmus(
        stage2_frontend_pmu_samples,
        stage2_frontend_thread_durations,
        stage2_frontend_thread_samples,
    )
    stage2_backend_aggregated_pmus = aggregate_pmus(
        stage2_backend_pmu_samples,
        stage2_backend_thread_durations,
        stage2_backend_thread_samples,
    )

    # Fill in missing stage 1 Frontend bound metrics
    def calculate_frontend_bound_missing_metrics(row):
        if row["STALL_FRONTEND_CPUBOUND"] == 0:
            row["STALL_FRONTEND_CPUBOUND"] = (
                row["STALL_FRONTEND"] - row["STALL_FRONTEND_MEMBOUND"]
            )
        elif row["STALL_FRONTEND_MEMBOUND"] == 0:
            row["STALL_FRONTEND_MEMBOUND"] = (
                row["STALL_FRONTEND"] - row["STALL_FRONTEND_CPUBOUND"]
            )

        if row["STALL_FRONTEND_FLOW"] == 0:
            row["STALL_FRONTEND_FLOW"] = (
                row["STALL_FRONTEND_CPUBOUND"] - row["STALL_FRONTEND_FLUSH"]
            )
        elif row["STALL_FRONTEND_FLUSH"] == 0:
            row["STALL_FRONTEND_FLUSH"] = (
                row["STALL_FRONTEND_CPUBOUND"] - row["STALL_FRONTEND_FLOW"]
            )

        return row

    # Fill in missing stage 1 Backend bound metrics
    def calculate_backend_bound_missing_metrics(row):
        if row["STALL_BACKEND_CPUBOUND"] == 0:
            row["STALL_BACKEND_CPUBOUND"] = (
                row["STALL_BACKEND"] - row["STALL_BACKEND_MEMBOUND"]
            )
        elif row["STALL_BACKEND_MEMBOUND"] == 0:
            row["STALL_BACKEND_MEMBOUND"] = (
                row["STALL_BACKEND"] - row["STALL_BACKEND_CPUBOUND"]
            )

        return row

    stage2_frontend_aggregated_pmus = stage2_frontend_aggregated_pmus.apply(
        calculate_frontend_bound_missing_metrics, axis=1
    )
    stage2_backend_aggregated_pmus = stage2_backend_aggregated_pmus.apply(
        calculate_backend_bound_missing_metrics, axis=1
    )

    # Create the TDA data tree

    # TDA data dictionary initialisation
    def tree():
        return defaultdict(tree)

    def set_category(d, thread, cluster, path, pct):
        cur = d[thread][cluster]["root"]
        for cat in path:
            cur = cur["children"][cat]
        cur["pct_of_parent"] = pct
        cur["children"] = tree()

    def update_data(d, df, path):
        cols = [col for col in df.columns if col not in ["thread_name", "cluster"]]
        for _, row in df.iterrows():
            for col in cols:
                set_category(
                    d, row["thread_name"], row["cluster"], path + [col], row[col]
                )

    def initialise_data_tree(threads, clusters):
        tda_data = tree()
        for t in threads:
            for c in clusters:
                set_category(tda_data, t, c, [], 100)
        return tda_data

    tda_data = initialise_data_tree(top_threads["thread_name"], cluster_map.keys())

    def apply_stage(get_stage_metrics, aggregated_pmus: pd.DataFrame, path: list):
        pct_df = aggregated_pmus.apply(get_stage_metrics, axis=1)
        update_data(tda_data, pct_df, path)

    # Stage 1 TDA
    def get_s1_metrics(row):
        slots = cluster_slots[row["cluster"]]
        stall_slot_frontend = row["STALL_SLOT_FRONTEND"]
        stall_slot_backend = row["STALL_SLOT_BACKEND"]
        stall_slot = row["STALL_SLOT"]
        stall_frontend_flush = row["STALL_FRONTEND_FLUSH"]
        cpu_cycles = row["CPU_CYCLES"]
        op_retired = row["OP_RETIRED"]
        op_spec = row["OP_SPEC"]
        if cpu_cycles == 0:
            res = pd.Series(
                {
                    "frontend_bound": 0,
                    "backend_bound": 0,
                    "bad_speculation": 0,
                    "retiring": 0,
                }
            )
        else:
            retired_perc = op_retired / op_spec if op_spec != 0 else 0
            res = pd.Series(
                {
                    "frontend_bound": (
                        stall_slot_frontend / (slots * cpu_cycles)
                        - stall_frontend_flush / cpu_cycles
                    )
                    * 100,
                    "backend_bound": stall_slot_backend / (slots * cpu_cycles) * 100,
                    "bad_speculation": (1 - stall_slot / (slots * cpu_cycles))
                    * (1 - retired_perc)
                    * 100
                    + stall_frontend_flush / cpu_cycles * 100,
                    "retiring": (1 - stall_slot / (slots * cpu_cycles))
                    * retired_perc
                    * 100,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Frontend TDA
    def get_s2_frontend_metrics(row):
        stall_frontend = row["STALL_FRONTEND"]
        stall_frontend_cpubound = row["STALL_FRONTEND_CPUBOUND"]
        stall_frontend_membound = row["STALL_FRONTEND_MEMBOUND"]
        if stall_frontend == 0:
            res = pd.Series({"frontend_core_bound": 0, "frontend_mem_bound": 0})
        else:
            # This should really be if cpu == A520
            frontend_mem_bound = stall_frontend_membound / stall_frontend * 100
            if row["cluster"] == "LITTLE":
                frontend_core_bound = 100 - frontend_mem_bound
            else:
                frontend_core_bound = stall_frontend_cpubound / stall_frontend * 100
            res = pd.Series(
                {
                    "frontend_core_bound": frontend_core_bound,
                    "frontend_mem_bound": frontend_mem_bound,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Frontend CPU bound TDA
    def get_s2_frontend_cpubound_metrics(row):
        stall_frontend_cpubound = row["STALL_FRONTEND_CPUBOUND"]
        # STALL_FRONTEND_FLOW presumably not implemented for A720 and A725
        stall_frontend_flow = row["STALL_FRONTEND_FLOW"]
        stall_frontend_flush = row["STALL_FRONTEND_FLUSH"]
        if stall_frontend_cpubound == 0:
            res = pd.Series(
                {"frontend_core_flow_bound": 0, "frontend_core_flush_bound": 0}
            )
        else:
            res = pd.Series(
                {
                    "frontend_core_flow_bound": stall_frontend_flow
                    / stall_frontend_cpubound
                    * 100,
                    "frontend_core_flush_bound": stall_frontend_flush
                    / stall_frontend_cpubound
                    * 100,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Frontend membound TDA
    def get_s2_frontend_membound_metrics(row):
        stall_frontend_membound = row["STALL_FRONTEND_MEMBOUND"]
        stall_frontend_mem = row["STALL_FRONTEND_MEM"]
        stall_frontend_l1i = row["STALL_FRONTEND_L1I"]
        stall_frontend_tlb = row["STALL_FRONTEND_TLB"]
        if stall_frontend_membound == 0:
            res = pd.Series(
                {"frontend_mem_cache_bound": 0, "frontend_mem_tlb_bound": 0}
            )
        else:
            # This should really be if cpu == A720
            if row["cluster"] == "MID":
                frontend_mem_cache_bound = (
                    stall_frontend_l1i / stall_frontend_membound * 100
                )
            else:
                frontend_mem_cache_bound = (
                    (stall_frontend_l1i + stall_frontend_mem)
                    / stall_frontend_membound
                    * 100
                )
            frontend_mem_tlb_bound = stall_frontend_tlb / stall_frontend_membound * 100
            res = pd.Series(
                {
                    "frontend_mem_cache_bound": frontend_mem_cache_bound,
                    "frontend_mem_tlb_bound": frontend_mem_tlb_bound,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Frontend memcache bound TDA
    def get_s2_frontend_memcachebound_metrics(row):
        stall_frontend_l1i = row["STALL_FRONTEND_L1I"]
        stall_frontend_mem = row["STALL_FRONTEND_MEM"]
        if stall_frontend_mem + stall_frontend_l1i == 0:
            res = pd.Series(
                {"frontend_cache_l1i_bound": 0, "frontend_cache_l2i_bound": 0}
            )
        else:
            res = pd.Series(
                {
                    "frontend_cache_l1i_bound": stall_frontend_l1i
                    / (stall_frontend_l1i + stall_frontend_mem)
                    * 100,
                    "frontend_cache_l2i_bound": stall_frontend_mem
                    / (stall_frontend_l1i + stall_frontend_mem)
                    * 100,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Backend TDA
    def get_s2_backend_metrics(row):
        stall_backend = row["STALL_BACKEND"]
        stall_backend_cpubound = row["STALL_BACKEND_CPUBOUND"]
        stall_backend_membound = row["STALL_BACKEND_MEMBOUND"]
        if stall_backend == 0:
            res = pd.Series({"backend_core_bound": 0, "backend_mem_bound": 0})
        else:
            res = pd.Series(
                {
                    "backend_core_bound": stall_backend_cpubound / stall_backend * 100,
                    "backend_mem_bound": stall_backend_membound / stall_backend * 100,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Backend core bound TDA
    def get_s2_backend_corebound_metrics(row):
        stall_backend_cpubound = row["STALL_BACKEND_CPUBOUND"]
        # Not implemented on little cores
        stall_backend_rename = row["STALL_BACKEND_RENAME"]
        if stall_backend_cpubound == 0:
            res = pd.Series({"backend_core_rename_bound": 0})
        else:
            res = pd.Series(
                {
                    "backend_core_rename_bound": stall_backend_rename
                    / stall_backend_cpubound
                    * 100
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Backend membound bound TDA
    def get_s2_backend_membound_metrics(row):
        stall_backend_membound = row["STALL_BACKEND_MEMBOUND"]
        stall_backend_l1d = row["STALL_BACKEND_L1D"]
        stall_backend_mem = row["STALL_BACKEND_MEM"]
        stall_backend_st = row["STALL_BACKEND_ST"]
        stall_backend_tlb = row["STALL_BACKEND_TLB"]
        if stall_backend_membound == 0:
            res = pd.Series(
                {
                    "backend_mem_cache_bound": 0,
                    "backend_mem_store_bound": 0,
                    "backend_mem_tlb_bound": 0,
                }
            )
        else:
            # Really should be if cpu == A720
            if row["cluster"] == "MID":
                backend_mem_cache_bound = (
                    stall_backend_l1d / stall_backend_membound * 100
                )
            else:
                backend_mem_cache_bound = (
                    (stall_backend_l1d + stall_backend_mem)
                    / stall_backend_membound
                    * 100
                )
            backend_mem_store_bound = stall_backend_st / stall_backend_membound * 100
            backend_mem_tlb_bound = stall_backend_tlb / stall_backend_membound * 100
            res = pd.Series(
                {
                    "backend_mem_cache_bound": backend_mem_cache_bound,
                    "backend_mem_store_bound": backend_mem_store_bound,
                    "backend_mem_tlb_bound": backend_mem_tlb_bound,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    # Stage 2 Backend memcache bound bound TDA
    def get_s2_backend_memcache_bound_metrics(row):
        stall_backend_l1d = row["STALL_BACKEND_L1D"]
        stall_backend_mem = row["STALL_BACKEND_MEM"]
        if stall_backend_l1d + stall_backend_mem == 0:
            res = pd.Series(
                {"backend_cache_l1d_bound": 0, "backend_cache_l2d_bound": 0}
            )
        else:
            res = pd.Series(
                {
                    "backend_cache_l1d_bound": stall_backend_l1d
                    / (stall_backend_l1d + stall_backend_mem)
                    * 100,
                    "backend_cache_l2d_bound": stall_backend_mem
                    / (stall_backend_l1d + stall_backend_mem)
                    * 100,
                }
            )
        return pd.concat([row[["thread_name", "cluster"]], res])

    def apply_stage1():
        apply_stage(get_s1_metrics, stage1_aggregated_pmus, [])

    def apply_stage2_frontend():
        apply_stage(
            get_s2_frontend_metrics, stage2_frontend_aggregated_pmus, ["frontend_bound"]
        )
        apply_stage(
            get_s2_frontend_cpubound_metrics,
            stage2_frontend_aggregated_pmus,
            ["frontend_bound", "frontend_core_bound"],
        )
        apply_stage(
            get_s2_frontend_membound_metrics,
            stage2_frontend_aggregated_pmus,
            ["frontend_bound", "frontend_mem_bound"],
        )
        apply_stage(
            get_s2_frontend_memcachebound_metrics,
            stage2_frontend_aggregated_pmus,
            ["frontend_bound", "frontend_mem_bound", "frontend_mem_cache_bound"],
        )

    def apply_stage2_backend():
        apply_stage(
            get_s2_backend_metrics, stage2_backend_aggregated_pmus, ["backend_bound"]
        )
        apply_stage(
            get_s2_backend_corebound_metrics,
            stage2_backend_aggregated_pmus,
            ["backend_bound", "backend_core_bound"],
        )
        apply_stage(
            get_s2_backend_membound_metrics,
            stage2_backend_aggregated_pmus,
            ["backend_bound", "backend_mem_bound"],
        )
        apply_stage(
            get_s2_backend_memcache_bound_metrics,
            stage2_backend_aggregated_pmus,
            ["backend_bound", "backend_mem_bound", "backend_mem_cache_bound"],
        )

    apply_stage1()
    apply_stage2_frontend()
    apply_stage2_backend()

    return tda_data


# CPU Utility and Throughput Calculations

def get_cpu_utility_activity(
    trace_filename: str,
    util_ftrace_event_list: list,
    util_arg_set_key_list: list,
    ts_start=None,
    ts_end=None,
) -> pd.DataFrame:
    """Get throughput and idle information for every CPU at any point in time.
    
    :trace_filename: Path to a Perfetto trace with 'cpufreq' and 'cpuidle' ftrace events and 'armv8_pmuv3-inst_retired' PMU counter.
    :util_ftrace_event_list: List of ftrace event names to use. Analysis sums all utility reported by events in list.
    :util_arg_set_key_list: List of argument set keys to use. 
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.
    
    This function returns a pandas.DataFrame. For every bit of time, it reports:
      index (number of row, no meaning),
      ts (starting timestamp of time range in nanoseconds),
      {cpu}_util (CPU utility as reported by the scheduler within the time range).
      {cpu}_on (CPU is idle or not within time range),
      dur (duration of time range in nanoseconds),
      util_sum (CPU utility of whole chipset within the time range),
    """
    
    # 1. Obtain utility information for any CPU at any time
    # Find starting and ending time
    if ts_start is not None and ts_end is None:
        logging.warning("No end timestamp information provided, inferring automatically from trace")
        ts_end = run_query(trace_filename, "end_ts").iloc[0].end_ts
    elif ts_start is None and ts_end is not None:
        logging.warning("No start timestamp information provided, inferring automatically from trace")
        ts_start = run_query(trace_filename, "start_ts").iloc[0].start_ts
    else:
        logging.warning("No start and stop timestamp information provided, inferring automatically from trace")
        ts_start = run_query(trace_filename, "start_ts").iloc[0].start_ts
        ts_end = run_query(trace_filename, "end_ts").iloc[0].end_ts

    # Obtain raw utility information
    raw_util_dfs = []
    for (name, key) in zip(util_ftrace_event_list, util_arg_set_key_list):
        query = f"SELECT ts, EXTRACT_ARG(arg_set_id, 'cpu') AS cpu, EXTRACT_ARG(arg_set_id, '{key}') AS util FROM ftrace_event WHERE name='{name}'"
        df = run_query_string(trace_filename, query)
        raw_util_dfs.append(df)

    # Filter out empty frames and warn
    for name, df in zip(util_ftrace_event_list, raw_util_dfs):
        if df.index.size == 0:
            logging.warning(f"Ftrace event \"{name}\" yielded an empty data frame, utility reported by this event was not included")
    raw_util_dfs = [df for df in filter(lambda df: df.index.size != 0, raw_util_dfs)]

    # Filter out NaN values and warn
    for name, df in zip(util_ftrace_event_list, raw_util_dfs):
        if df.isna().values.any():
            logging.warning(f"nan values are present in {name} but replaced with previous value (ffill)")
            df.ffill(inplace=True)

    # Remove duplicates: multiple host cpus can report on the same target cpus at the same time
    for df in raw_util_dfs:
        df.drop_duplicates(keep="first", inplace=True)
        df.index = df["ts"]
        df.drop(columns=["ts"], inplace=True)

    # Find list of present cpus
    present_cpus = set()
    for df in raw_util_dfs:
        present_cpus = present_cpus.union(df["cpu"].values)
    present_cpus = list(present_cpus)
    present_cpus.sort()

    # Split into ts/0, 1, 2, ... (similar to split into core)
    split_util_dfs = []
    for df in raw_util_dfs:
        split_df = pd.DataFrame(index=df.index, columns=["_"], dtype="float")
        for cpu in present_cpus:
            core_df = df[df["cpu"] == cpu]
            core_df = core_df.reindex(index=df.index, method="ffill")
            split_df[f"{cpu}_util"] = core_df["util"]
        split_df.drop(columns=["_"], inplace=True)
        split_df = split_df[(split_df.shift(-1) != split_df).any(axis=1)] # remove_duplicates: utility can be reported even if it has not changed
        split_util_dfs.append(split_df)

    # Find common index of all util dfs
    common_index = pd.Index([])
    for df in split_util_dfs:
        common_index = common_index.union(df.index)

    # Add all utility and report together
    for index in range(len(split_util_dfs)):
        split_util_dfs[index] = split_util_dfs[index].reindex(index=df.index, method="ffill")
    summed_util_df = pd.DataFrame(0, index=common_index, columns=[f"{cpu}_util" for cpu in present_cpus])
    for cpu in present_cpus:
        for df in split_util_dfs:
            summed_util_df[f"{cpu}_util"] += df[f"{cpu}_util"]

    # 2. Obtain idle information for any CPU at any point in time
    # Get raw idle information
    query = f"SELECT ts, t.name, cpu, value FROM counter AS c LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id WHERE t.name = 'cpuidle'"
    raw_idle_df = run_query_string(trace_filename, query)
    raw_idle_df.index = raw_idle_df["ts"]
    raw_idle_df["on"] = raw_idle_df["value"] == 4294967295
    raw_idle_df = raw_idle_df[["ts", "cpu", "on"]]

    # Split into ts/0, 1, 2, ... (similar to split into core)
    split_idle_df = pd.DataFrame(index=raw_idle_df.index, columns=["_"], dtype="float")
    for cpu in present_cpus:
        core_df = raw_idle_df[raw_idle_df["cpu"] == cpu]
        core_df = core_df.reindex(index=raw_idle_df.index, method="ffill")
        split_idle_df[cpu] = core_df["on"]
    split_idle_df.replace(to_replace=[True, False], value=[1., 0.], inplace=True)
    split_idle_df.drop(columns=["_"], inplace=True)

    # 3. Merge and reformat
    # Merge with utility info
    split_idle_df["ts"] = split_idle_df.index
    split_idle_df.drop_duplicates(keep="first", inplace=True)
    summed_util_df["ts"] = summed_util_df.index
    summed_util_df.drop_duplicates(keep="first", inplace=True)

    common_index = summed_util_df.index
    common_index = common_index.union(split_idle_df.index)
    common_index = common_index.union([ts_start, ts_end]) # add additional sampling for start and end
    common_index = common_index.sort_values()
    common_index = common_index.astype("uint64")

    common_split_idle_df = split_idle_df.reindex(index=common_index, method="ffill")
    combined_idle_util_df = summed_util_df.reindex(axis=0, labels=common_index, method="ffill")
    for cpu in present_cpus:
        combined_idle_util_df[f"{cpu}_on"] = common_split_idle_df[cpu]
    combined_idle_util_df.drop(columns=["ts"], inplace=True)

    # Check for nan values
    combined_idle_util_df = combined_idle_util_df.where(combined_idle_util_df.isna().any(axis=1) != True)
    na_ratio = 1 - ((combined_idle_util_df.last_valid_index() - combined_idle_util_df.first_valid_index())/(combined_idle_util_df.index.max() - combined_idle_util_df.index.min()))
    na_ratio *= 100
    logging.warning(f"Initial values not present for some CPUs, dataframe was therefore truncated, {na_ratio:.2f}% of complete trace duration was cut")
    combined_idle_util_df.dropna(inplace=True)
    combined_idle_util_df = combined_idle_util_df.astype("int64")

    # Sum all cores together
    combined_idle_util_df = combined_idle_util_df[(combined_idle_util_df.shift(-1) != combined_idle_util_df).any(axis=1)]
    combined_idle_util_df["util_sum"] = 0
    for cpu in present_cpus:
        combined_idle_util_df["util_sum"] += combined_idle_util_df[f"{cpu}_util"] * combined_idle_util_df[f"{cpu}_on"]

    # Find duration
    combined_idle_util_df["ts"] = combined_idle_util_df.index
    combined_idle_util_df["dur"] = combined_idle_util_df["ts"].shift(-1) - combined_idle_util_df["ts"]
    combined_idle_util_df.dropna(inplace=True)
    combined_idle_util_df.drop(columns=["ts"], inplace=True)

    # Format dataframe
    combined_idle_util_df = combined_idle_util_df.reset_index()
    combined_idle_util_df.rename(columns={"index": "ts"}, inplace=True)

    # Truncate dataframe with start and end timestamps
    combined_idle_util_df = combined_idle_util_df[(ts_start <= combined_idle_util_df["ts"]) & (combined_idle_util_df["ts"] < ts_end)]

    # TODO: Set index as timestamp

    return combined_idle_util_df


def get_cpu_utility_summary(
    utility_activity: pd.DataFrame,
    utility_bin_count=24,
    utility_lim=None,
) -> pd.DataFrame:
    """
    Get per CPU utility statistics per utility range.

    :utility_activity: Output from |pyfetto.perfetto_parser.complex.get_cpu_utility_activity|.
    :utility_bin_count: (Default: 24) Number of utility ranges to report summary in.
    :utility_lim: Optional limit to reported utility range. E.g. |(0, 128)|.

    This function returns a pandas.DataFrame. For every throughput range, it reports:
      mips_start (start of throughput range),
      mips_end (end of throughput range),
      {cpu}_avg_mips (average throughput for that CPU in throughput range; will have one column for each CPU),
      {cpu}_finst_sum_perc (percentage of est. instructions executed by that CPU in throughput range; will have one column for each CPU),
      dur (runtime in nanoseconds spent in throughput range),
      dur_perc (percentage of total runtime spent in throughput range).
    """

    # Obtain cpus present in utility activity
    present_cpus = []
    for name in utility_activity.columns:
        if "_util" in name:
            present_cpus.append(int(name.replace("_util", "")))
    present_cpus.sort()

    # Find utility range
    if utility_lim is None:
        util_min = 0
        util_max = int(np.ceil(utility_activity["util_sum"].max()/utility_bin_count)+1)*utility_bin_count
    else:
        util_min = int(np.ceil(utility_lim[0]/utility_bin_count))*utility_bin_count
        util_max = int(np.ceil(utility_lim[1]/utility_bin_count)+1)*utility_bin_count
    util_step = int((util_max-util_min)/utility_bin_count)
    range_list = [(start, start+util_step) for start in range(util_min, util_max, util_step)]

    # Obtain per cpu per slice average utility and duration
    summary_data = []
    dur_total = sum(utility_activity["dur"])
    for start, end in range_list:
        util_slice_df = utility_activity[(start < utility_activity["util_sum"]) & (utility_activity["util_sum"] <= end)]
        
        summary_row = [start, end]

        core_avg_util = {}
        for cpu in present_cpus:
            core_slice_df = util_slice_df[(util_slice_df[f"{cpu}_on"] == 1)] # take cpu is on
            core_slice_df = util_slice_df
            if sum(core_slice_df["dur"]) == 0: # cpu was not on at all
                core_util_avg = -1
            elif sum(core_slice_df[f"{cpu}_util"] * core_slice_df["dur"]) == 0: # cpu was on but 0 utility was assigned
                core_util_avg = 0
            else:
                core_util_avg = sum(core_slice_df[f"{cpu}_util"] * core_slice_df["dur"])/sum(core_slice_df["dur"])
            core_avg_util[cpu] = core_util_avg

        core_avg_util_sum = sum([core_avg_util[cpu] for cpu in present_cpus if core_avg_util[cpu] >= 0])
        core_avg_util_perc = {}
        for cpu in present_cpus:
            core_avg_util_perc[cpu] = core_avg_util[cpu]/core_avg_util_sum if core_avg_util[cpu] >= 0 else 0
        summary_row += [core_avg_util[cpu] for cpu in present_cpus]
        summary_row += [core_avg_util_perc[cpu] for cpu in present_cpus]
        
        dur = sum(util_slice_df[util_slice_df[[f"{cpu}_on" for cpu in present_cpus]].sum(axis=1) > 0]["dur"])
        dur_perc = dur/dur_total
        summary_row.append(dur)
        summary_row.append(dur_perc)

        summary_data.append(summary_row)

    summary_df = pd.DataFrame(data=summary_data, 
                            columns=["util_start", "util_end", *[f"{cpu}_avg_util" for cpu in present_cpus], *[f"{cpu}_avg_util_perc" for cpu in present_cpus], "dur", "dur_perc"])
    
    return summary_df


def get_cpu_throughput_activity(
    trace_filename: str,
    ts_start=None,
    ts_end=None,
) -> pd.DataFrame:
    """Get throughput and idle information for every CPU at any point in time.
    
    :trace_filename: Path to a Perfetto trace with 'cpufreq' and 'cpuidle' ftrace events and 'armv8_pmuv3-inst_retired' PMU counter.
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.
    
    This function returns a pandas.DataFrame. For every bit of time, it reports:
      index (starting timestamp of time range in nanoseconds),
      dur (duration of time range in nanoseconds),
      {cpu}_on (CPU is idle or not within time range),
      {cpu}_finst (est. instructions retired within time range),
      {cpu}_mips (CPU throughput as million instructions per second within time range),
      mips_sum (CPU througput of whole chipset within the time range),
    """

    # Query for necessary data and check
    _run = lambda query: run_query_string(trace_filename, query)

    raw_freq_query = f"SELECT ts, cpu, value FROM counter AS c LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id WHERE t.name = 'cpufreq'"
    raw_freq_df = _run(raw_freq_query)
    assert raw_freq_df.index.size > 0, "Provided trace does not contain any cpufreq information"

    raw_idle_query = f"SELECT ts, cpu, value FROM counter AS c LEFT JOIN cpu_counter_track AS t ON c.track_id = t.id WHERE t.name = 'cpuidle'"
    raw_idle_df = _run(raw_idle_query)
    assert raw_idle_df.index.size > 0, "Provided trace does not contain any cpuidle information"

    raw_inst_query = f"SELECT ts, cpu, value FROM counters AS c JOIN perf_counter_track AS t ON c.track_id = t.id WHERE c.name = 'armv8_pmuv3-inst_retired'"
    raw_inst_df = _run(raw_inst_query)
    assert raw_inst_df.index.size > 0, "Provided trace does not contain any armv8_pmuv3-inst_retired information"

    if ts_start is not None and ts_end is None:
        logging.warning("No end timestamp information provided, inferring automatically from trace")
        ts_end = run_query(trace_filename, "end_ts").iloc[0].end_ts
    elif ts_start is None and ts_end is not None:
        logging.warning("No start timestamp information provided, inferring automatically from trace")
        ts_start = run_query(trace_filename, "start_ts").iloc[0].start_ts
    else:
        logging.warning("No start and stop timestamp information provided, inferring automatically from trace")
        ts_start = run_query(trace_filename, "start_ts").iloc[0].start_ts
        ts_end = run_query(trace_filename, "end_ts").iloc[0].end_ts
    ts_df = pd.DataFrame(data=[[ts_start, "start"], [ts_end, "end"]], columns=["ts", "name"])

    # Split into cores
    present_cpus = get_present_cpus(trace_filename)
    present_cpus.sort()

    def format_by_cpus(in_df: pd.DataFrame, cpus: list) -> pd.DataFrame:
        """
        Format |in_df| from a series of CPU events into the state of each CPU at any time using ffill.
        Considers only the CPUs listed in |cpus|.
        """
        # Find union-ed Index
        common_idx = pd.Index([])
        cpu_df_dict = {}
        for cpu in cpus:
            cpu_df = in_df[in_df['cpu'] == cpu].copy()
            cpu_df.index = cpu_df['ts']
            cpu_df = cpu_df[['value']]
            common_idx = common_idx.union(cpu_df.index)
            cpu_df_dict[f"{cpu}"] = cpu_df

        # Write split values back into main DataFrame
        out_df = pd.DataFrame(0, index=common_idx, columns=[f"{cpu}" for cpu in present_cpus])
        out_df.index.name = "ts"
        for cpu in cpus:
            cpu_df = cpu_df_dict[f"{cpu}"]
            cpu_df = cpu_df.reindex(index=common_idx, method="ffill")
            out_df[f"{cpu}"] = cpu_df["value"]
        
        # Remove no-change reporting rows
        out_df = out_df[(out_df.shift(-1) != out_df).any(axis=1)]
        
        return out_df

    split_freq_df = format_by_cpus(raw_freq_df, present_cpus)
    split_idle_df = format_by_cpus(raw_idle_df, present_cpus)
    split_inst_df = format_by_cpus(raw_inst_df, present_cpus)

    # Reindex all together
    index = pd.Index([])
    index = index.union(split_freq_df.index, sort=True)
    index = index.union(split_idle_df.index, sort=True)
    index = index.union(split_inst_df.index, sort=True)

    ts_start = min(ts_df["ts"])
    ts_end = max(ts_df["ts"])
    index = index.union([ts_start, ts_end], sort=True)

    com_freq_df = split_freq_df.reindex(index=index, method="ffill")
    com_idle_df = split_idle_df.reindex(index=index, method="ffill")
    com_inst_df = split_inst_df.reindex(index=index, method="ffill")

    # Remove missing values and truncate to start/end timestamps
    _has_na = lambda df: df.isna().values.any()
    _last_na_idx = lambda df: df[df.isna().any(axis=1)].index.max()

    freq_start = _last_na_idx(split_freq_df) if _has_na(split_freq_df) else -1.
    idle_start = _last_na_idx(split_idle_df) if _has_na(split_idle_df) else -1.
    inst_start = _last_na_idx(split_inst_df) if _has_na(split_inst_df) else -1.

    actual_start = min(split_freq_df.index.min(), split_idle_df.index.min(), split_inst_df.index.min()) # where the first bit of info starts
    actual_end = max(split_freq_df.index.max(), split_idle_df.index.max(), split_inst_df.index.max()) # where the last bit of info ends

    valid_start = max(actual_start, freq_start, idle_start, inst_start, ts_start) # within the requested, where we start to have all the info
    valid_end = min(actual_end, ts_end) # within the requested, where we start to have all the info

    if valid_start - ts_start > 0:
        missing_ratio = (valid_start - ts_start) / (ts_end - ts_start) * 100
        logging.warning(f"Automatically truncated {missing_ratio:.2f}% within the requested start and end timestamp")

    def format_by_timestamps(in_df: pd.DataFrame, ts_start: int, ts_end: int):
        """
        Truncate |in_df| to only time ranges within |ts_start| and |ts_end|.
        """
        out_df = in_df[(ts_start < in_df.index) & (in_df.index < ts_end)].copy()
        return out_df

    trun_freq_df = format_by_timestamps(com_freq_df, valid_start, valid_end)
    trun_idle_df = format_by_timestamps(com_idle_df, valid_start, valid_end)
    trun_inst_df = format_by_timestamps(com_inst_df, valid_start, valid_end)

    # CPU by CPU calculations
    com_mips_df = pd.DataFrame(0, 
                               index=trun_freq_df.index, 
                               columns=["dur", 
                                        *[f"{cpu}_on" for cpu in present_cpus], 
                                        *[f"{cpu}_finst" for cpu in present_cpus], 
                                        *[f"{cpu}_mips" for cpu in present_cpus]])

    total_instructions = 0
    leaked_instructions = 0

    for cpu in present_cpus:
        # Create dataframe for this cpu and fill exisiting information
        working_df = pd.DataFrame(0, index=index, columns=["dur", "freq", "idle", "fcycl", "fcycl_sum", "fcycl_delta", "inst_sum", "inst_delta", "ipc", "finst", "mips"])
        working_df["freq"] = trun_freq_df[f"{cpu}"]
        working_df["idle"] = trun_idle_df[f"{cpu}"].apply(lambda state: 1 if state == 4294967295 else 0) # 4294967295: on, 1 & 0: off
        working_df["inst_sum"] = trun_inst_df[f"{cpu}"] # inst_sum = instructions retired up till the START of the "sampling" range
        working_df["dur"] = working_df.index
        working_df["dur"] = working_df["dur"].shift(-1) - working_df["dur"] - 1
        working_df["dur"] = working_df["dur"].astype("float64")
        working_df = working_df[working_df.isna().values.any(axis=1) == False] # clear initial missing

        # Calculate "fake" cycles at every interval
        working_df["fcycl"] = working_df["dur"] * working_df["freq"] * working_df["idle"] * 1e-6
        working_df["fcycl"] = working_df["fcycl"].astype("float64")
        working_df["fcycl"] = working_df["fcycl"].round(0)
        working_df["fcycl_sum"] = working_df["fcycl"].cumsum() # fcycle_sum = cycles elapsed up till END of range

        # Restore PMU sampling to their positions
        # Note: "sampling range" = time in between PMU samplings
        working_df["inst_delta"] = working_df["inst_sum"].shift(-1) - working_df["inst_sum"] # inst_delta = instructions retired up till the END of the "sampling" range 
        working_df["inst_delta"] = working_df["inst_delta"].replace(np.nan, 0) # replacing is fine because we ACTUALLY don't have information, TODO: Where is the info missing?

        # Extract "fake" cycle sum for each sampling range 
        inst_sampling_mask = working_df["inst_delta"] != 0
        fcycle_sum_sampling = working_df.loc[inst_sampling_mask, "fcycl_sum"]
        fcycle_delta_sampling = fcycle_sum_sampling - fcycle_sum_sampling.shift(1)
        working_df.loc[inst_sampling_mask, "fcycl_delta"] = fcycle_delta_sampling # fcycl_delta = cycles elaspsed till the END of the "sampling" range
        working_df["fcycl_delta"] = working_df["fcycl_delta"].fillna(value=working_df["fcycl_sum"])

        # Calculate instruction per "fake" cycle (IPC) for each sampling range and spread
        working_df["ipc"] = np.nan
        working_df.loc[inst_sampling_mask, "ipc"] = working_df.loc[inst_sampling_mask, "inst_delta"] / working_df.loc[inst_sampling_mask, "fcycl_delta"]
        working_df["ipc"] = working_df["ipc"].bfill()
        working_df["ipc"] = working_df["ipc"].replace(np.nan, 0)

        # Caculate instructions and MIPS for each duration
        working_df["finst"] = (working_df["fcycl"] * working_df["ipc"]).round(0)
        working_df["mips"] = working_df["finst"] / working_df["dur"] * 1e3

        # Copy cpu data to common dataframe
        com_mips_df["dur"] = working_df["dur"].copy()
        com_mips_df[f"{cpu}_on"] = working_df["idle"].copy()
        com_mips_df[f"{cpu}_finst"] = working_df["finst"].copy()
        com_mips_df[f"{cpu}_mips"] = working_df["mips"].copy()

        # Print statements to debug leaking instructions
        # print("Reported Instruction Count: ", )
        # print("Sum of Calculated Delta Instructions: ", sum(working_df["inst_delta"]))
        # print("Sum of Calculated Distributed Instructions: ", sum(working_df["finst"]))
        # print("Min of MIPS: ", min(working_df["mips"]))
        # print("Max of MIPS: ", max(working_df["mips"]))

        # Tally leaked instructions
        total_instructions += trun_inst_df[f"{cpu}"].max() - trun_inst_df[f"{cpu}"].min()
        leaked_instructions += trun_inst_df[f"{cpu}"].max() - trun_inst_df[f"{cpu}"].min() - sum(working_df["finst"])

    # Warn percentage of instructions leaked
    if leaked_instructions > 0:
        logging.warning(f"{leaked_instructions/total_instructions*100:.2f}% of instructions leaked during calculation")

    # Calculate total MIPS of the whole CPU
    com_mips_df = com_mips_df.dropna(axis=0)
    com_mips_df["mips_sum"] = 0.
    for cpu in present_cpus:
        com_mips_df["mips_sum"] += com_mips_df[f"{cpu}_mips"]

    return com_mips_df


def get_cpu_throughput_max_dict(
    throughput_activity: pd.DataFrame,
) -> dict:
    """Get the max throughput for every CPU.

    :throughput_activity: Output from |get_cpu_throughput_activity|.

    This function returns a dict. It reports:
      key: CPU ID,
      value: max million instructions per second observed for the CPU.
    """

    # Obtain present cpus from activity dataframe based on columns
    present_cpus = []
    for name in throughput_activity.columns:
        if "_mips" in name:
            present_cpus.append(int(name.replace("_mips", "")))
    present_cpus.sort()

    # Find max throughput
    cpu_max_throughput_dict = {}
    for cpu in present_cpus:
        cpu_max_throughput_dict[str(cpu)] = throughput_activity[f"{cpu}_mips"].max()

    return cpu_max_throughput_dict


def get_cpu_throughput_summary(        
    throughput_activity: pd.DataFrame,
    throughput_bin_count=24,
    throughput_lim=None,
) -> pd.DataFrame:
    """
    Get per CPU throughput statistics per throughput range.

    :throughput_activity: Output from |get_cpu_throughput_activity|.
    :throughput_bin_step: (Default: 24) Size of each throughput range to report statistics in.
    :throughput_lim: Optional limit to reported throughput range. E.g. |[0, 128]|.

    This function returns a pandas.DataFrame. For every throughput range, it reports:
      mips_start (start of throughput range),
      mips_end (end of throughput range),
      {cpu}_avg_mips (average throughput for that CPU in throughput range; will have one column for each CPU),
      {cpu}_finst_sum_perc (percentage of est. instructions executed by that CPU in throughput range; will have one column for each CPU),
      dur (runtime in nanoseconds spent in throughput range),
      dur_perc (percentage of total runtime spent in throughput range).
    """

    # Obtain present cpus from activity dataframe based on columns
    present_cpus = []
    for name in throughput_activity.columns:
        if "_mips" in name:
            present_cpus.append(int(name.replace("_mips", "")))
    present_cpus.sort()

    # Calculate MIPS range and calculate
    if throughput_lim is None:
        tput_min = 0
        tput_max = int(np.ceil(throughput_activity["mips_sum"].max()/throughput_bin_count)+1)*throughput_bin_count
    else:
        tput_min = int(np.ceil(throughput_lim[0]/throughput_bin_count))*throughput_bin_count
        tput_max = int(np.ceil(throughput_lim[1]/throughput_bin_count)+1)*throughput_bin_count
        tput_min, tput_max = throughput_lim
    tput_step = int((tput_max-tput_min)/throughput_bin_count)
    range_list = [(start, start+tput_step) for start in range(tput_min, tput_max, tput_step)]

    # Obtain per throughput slice statistics: average MIPS per CPU and duration
    dur_total = sum(throughput_activity["dur"])
    summary_data = []
    for start, end in range_list:
        mips_slice_df = throughput_activity[(start < throughput_activity["mips_sum"]) & (throughput_activity["mips_sum"] <= end)]
        summary_row = [start, end]

        cpu_avg_mips_dict = {}
        cpu_finst_sum_dict = {}
        for cpu in present_cpus:
            cpu_slice_df = mips_slice_df[(mips_slice_df[f"{cpu}_on"] == 1)] # take cpu is on
            if sum(cpu_slice_df["dur"]) == 0: # cpu was not on at all
                cpu_mips_avg = -1
            elif sum(cpu_slice_df[f"{cpu}_mips"] * cpu_slice_df["dur"]) == 0: # cpu was on but 0 mipsity was assigned
                cpu_mips_avg = 0
            else:
                cpu_mips_avg = sum(cpu_slice_df[f"{cpu}_mips"] * cpu_slice_df["dur"])/sum(cpu_slice_df["dur"])
            cpu_avg_mips_dict[cpu] = cpu_mips_avg
            cpu_finst_sum_dict[cpu] = sum(cpu_slice_df[f"{cpu}_finst"])

        cpu_finst_sum_sum = sum([cpu_finst_sum_dict[cpu] for cpu in present_cpus if cpu_avg_mips_dict[cpu] >= 0])
        cpu_finst_sum_perc = {}
        for cpu in present_cpus:
            cpu_finst_sum_perc[cpu] = cpu_finst_sum_dict[cpu]/cpu_finst_sum_sum if cpu_avg_mips_dict[cpu] >= 0 else 0
        summary_row += [cpu_avg_mips_dict[cpu] for cpu in present_cpus]
        summary_row += [cpu_finst_sum_perc[cpu] for cpu in present_cpus]
        
        dur = sum(mips_slice_df[mips_slice_df[[f"{cpu}_on" for cpu in present_cpus]].sum(axis=1) > 0]["dur"])
        dur_perc = dur/dur_total
        summary_row.append(dur)
        summary_row.append(dur_perc)

        summary_data.append(summary_row)

    # Report back into dataframe
    summary_df = pd.DataFrame(data=summary_data, 
                              columns=["mips_start", "mips_end", 
                                       *[f"{cpu}_avg_mips" for cpu in present_cpus], 
                                       *[f"{cpu}_finst_sum_perc" for cpu in present_cpus], 
                                       "dur", 
                                       "dur_perc"])
    return summary_df


# Misc Thread Calculations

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
    assert "ts" in cols and "ts_end" in cols, "given interval_df does not contain both ts and ts_end columns"

    cols.remove("ts")
    cols.remove("ts_end")
    interval_df_cp = interval_df.copy()
    interval_df_cp = interval_df_cp[interval_df_cp["ts"] < interval_df_cp["ts_end"]]
    interval_df_cp["obj"] = [{col: row[col] for col in cols} for _, row in interval_df_cp.iterrows()]

    tree = ivt.IntervalTree.from_tuples(zip(interval_df_cp["ts"], interval_df_cp["ts_end"], interval_df_cp["obj"]))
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
    intervals = [dict([("ts", iv[0]), ("ts_end", iv[1]), *iv[2].items()]) for iv in intervals]
    df = pd.DataFrame(data=intervals)
    return df


def calculate_energy_and_power_activity_per_cluster(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
) -> pd.DataFrame:
    """Calculate the energy and power used in between each sampling of power rails. Note that the power rail reports accumulated energy passed through it and NOT just energy within that period.

    :param trace_filename: Path of the trace to be parsed.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.

    :returns: Dataframe with the columns cluster, ts, ts_end, dur, acc_energy, energy, power.
              acc_energy = total energy used by cluster at THE END of the period.
              energy = total energy used by cluster DURING the period.
              power = average power used by cluster DURING the period.
    """

    # 01. obtain raw power rails info by querying Perfetto traces
    raw_energy_df = run_query_string(
        trace_filename,
        "select track_id, ts, value, counter_track.name as name from counter INNER JOIN counter_track where (track_id == counter_track.id and counter_track.name like '%power.rails.cpu%')",
    )

    # 02. clean up query results
    cluster_seq = ["little", "mid", "big"]
    cluster_name = [name for name in cluster_map]
    cluster_name.sort(key=lambda name: min(cluster_map[name]))
    for seq, name in zip(cluster_seq, cluster_name):
        raw_energy_df.replace(f"power.rails.cpu.{seq}", name, inplace=True)

    raw_energy_df.drop_duplicates(keep="last", inplace=True)
    raw_energy_df.drop(columns="track_id", inplace=True)
    raw_energy_df.reset_index(inplace=True, drop=True)

    raw_energy_df.rename(columns={"name": "cluster", "value": "acc_energy"}, inplace=True)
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
        curr_power_df["power"] = _get_power(curr_power_df["energy"], curr_power_df["dur"])
        curr_power_df = curr_power_df[["cluster", "ts", "ts_end", "dur", "acc_energy", "energy", "power"]]
        curr_power_df.reset_index(inplace=True, drop=True)
        curr_power_df.drop(index=len(curr_power_df) - 1, inplace=True)
        power_df_list.append(curr_power_df)

    power_df = pd.concat(power_df_list)
    power_df.reset_index(drop=True, inplace=True)

    return power_df


def calculate_power_activity_per_cpu(
    trace_filename: str,
    cluster_map: dict[str,list[int]],
    *,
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
        power_df = calculate_energy_and_power_activity_per_cluster(trace_filename, cluster_map)
    else:
        power_df = energy_and_power_activity_per_cluster

    power_df_trees = {cluster: None for cluster in cluster_map}
    for cluster in cluster_map:
        tree = intervaltree_build(power_df[power_df["cluster"] == cluster])
        power_df_trees[cluster] = tree

    # 02. obtain cpu state (on/off) info
    if raw_idle_and_freq_residency is None:
        freq_idle_df = get_raw_idle_and_freq_residency_info(trace_filename)
    else:
        freq_idle_df = raw_idle_and_freq_residency
    idle_df = freq_idle_df[freq_idle_df["name"] == "cpuidle"]
    idle_df.drop(columns="name", inplace=True)  # drop event name to avoid confusion
    idle_df.replace(4294967295.0, 1.0, inplace=True)
    idle_df.sort_values(by=["ts", "cpu"], inplace=True)
    idle_df.reset_index(drop=True, inplace=True)

    cpucount = sum([len(cluster_map[cluster]) for cluster in cluster_map.keys()])
    cpus = [i for i in range(cpucount)]
    cpu_state_df = pd.DataFrame(columns=["ts", "ts_end", "dur", *[f"cpu_{cpu}" for cpu in cpus]])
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

    cpu_state_df = pd.DataFrame(columns=["ts", "ts_end", "dur", *[f"cpu_{cpu}" for cpu in cpus]], data=data)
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


def get_raw_thread_slice_freq_energy_power_and_cluster_residency_info(
    trace_filename: str,
    cluster_map: dict[str,list[int]],
    *,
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
            raw_idle_and_freq_residency = get_raw_idle_and_freq_residency_info(trace_filename)
        cpu_power_df = calculate_power_activity_per_cpu(
            trace_filename,
            cluster_map,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
        )
    else:
        if raw_idle_and_freq_residency is None:
            raw_idle_and_freq_residency = get_raw_idle_and_freq_residency_info(trace_filename)
        energy_and_power_activity_per_cluster = calculate_energy_and_power_activity_per_cluster(
            trace_filename, cluster_map
        )
        cpu_power_df = calculate_power_activity_per_cpu(
            trace_filename,
            cluster_map,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
        )
    cpu_power_df_tree = intervaltree_build(cpu_power_df)

    def _find_slice_energy_and_power(cpu, s_start, s_end):
        """Given a period of a thread slice, find the average power drawn and energy used within that period."""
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

            # assert(o_dur >= 0)
            # assert(o_pow >= 0)

            energy += o_dur * o_pow

        s_dur = s_end - s_start
        power = energy / s_dur  # power is in W

        return energy, power

    # 02. utility to find OPP within a slice
    if ts_start is None:
        ts_start = run_query(trace_filename, "start_ts").iloc[0].start_ts
    if ts_end is None:
        ts_end = run_query(trace_filename, "end_ts").iloc[0].end_ts

    if raw_idle_and_freq_residency is None:
        raw_freq_df = get_raw_idle_and_freq_residency_info(trace_filename)
    else:
        raw_freq_df = raw_idle_and_freq_residency
    cpu_ids = get_present_cpus(trace_filename)

    freq_df_list = []
    for cpu_id in cpu_ids:
        curr_cpu_df = calculate_idle_and_freq_residency_activity_for_cpu_bounded(cpu_id=cpu_id, cpufreq_cpu=raw_freq_df, cpuidle_cpu=None, suspend_cpu=None, raw_trace_first_ts=ts_start, raw_trace_last_ts=ts_end)
        curr_cpu_df = curr_cpu_df[curr_cpu_df["name"] == "cpufreq"]
        curr_cpu_df["ts_end"] = curr_cpu_df["ts"] + curr_cpu_df["dur"]
        curr_cpu_df.reset_index(drop=True, inplace=True)
        freq_df_list.append(curr_cpu_df)

    freq_df = pd.concat(freq_df_list)
    freq_df.reset_index(drop=True, inplace=True)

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

            # assert(o_freq > 1)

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
        mean_freq = sum([k * freq_dict[k] for k in freq_dict]) / sum([freq_dict[k] for k in freq_dict])

        return {"exist": True, "max": max_freq, "min": min_freq, "mean": mean_freq}

    # 03. putting it all together
    if thread_activity_bounded is not None:
        thread_df = thread_activity_bounded
    else:
        thread_df = get_thread_activity_bounded(trace_filename, ts_start, ts_end)

    if thread_time_and_cluster_residency_bounded is not None:
        thread_cluster_df = thread_time_and_cluster_residency_bounded
    else:
        thread_cluster_df = get_thread_time_and_cluster_residency_bounded(
            trace_filename, cluster_map, ts_start, ts_end, perc_threshold, thread_activity=thread_df
        )

    # TODO: there is a better and right way to do this instead of using exisiting funcs
    threads_of_interest = []  # find threads via thread_cluster_df
    for _, row in thread_cluster_df.iterrows():
        threads_of_interest.append((row["process_name"], row["thread_name"]))
    filt_thread_df = thread_df[thread_df.set_index(["process_name", "thread_name"]).index.isin(threads_of_interest)]
    filt_thread_df = filt_thread_df.reset_index()

    def _get_cluster(cpu):
        for key in cluster_map:
            if cpu in cluster_map[key]:
                return key

    data = []  # gathering data
    for _, row in filt_thread_df.iterrows():
        frequency = _summarize_freq_dict(_find_slice_freq(row["cpu"], row["ts"], row["ts_end"]))
        if not frequency["exist"]:
            continue
        energy, power = _find_slice_energy_and_power(row["cpu"], row["ts"], row["ts_end"])
        final_name = f"{row['process_name']}:{row['thread_name']}"
        data.append([final_name, row["dur"], energy, power, frequency["max"], _get_cluster(row["cpu"])])
    slice_nrg_pwr_df = pd.DataFrame(columns=["name", "dur", "energy", "power", "freq", "cluster"], data=data)
    return slice_nrg_pwr_df


def get_thread_energy_cluster_residency_summary(
    trace_filename: str,
    cluster_map: dict[str,list[int]],
    *,
    ts_start: Optional[int] = None,
    ts_end: Optional[int] = None,
    perc_threshold: float = 1.0,
    raw_thread_slice_freq_energy_power_and_cluster_residency_info: Optional[pd.DataFrame] = None,
    raw_idle_and_freq_residency: Optional[pd.DataFrame] = None,
    energy_and_power_activity_per_cluster: Optional[pd.DataFrame] = None,
    power_activity_per_cpu: Optional[pd.DataFrame] = None,
    thread_activity_bounded: Optional[pd.DataFrame] = None,
    thread_time_and_cluster_residency_bounded: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Summarize the per cluster energy usage of each thread.

    :param trace_filename: Path of the trace to be parsed.
    :param cluster_map: Dictionary describing which cpus correspond to which cluster.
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
            ts_start=ts_start,
            ts_end=ts_end,
            perc_threshold=perc_threshold,
            raw_idle_and_freq_residency=raw_idle_and_freq_residency,
            energy_and_power_activity_per_cluster=energy_and_power_activity_per_cluster,
            power_activity_per_cpu=power_activity_per_cpu,
            thread_activity_bounded=thread_activity_bounded,
            thread_time_and_cluster_residency_bounded=thread_time_and_cluster_residency_bounded,
        )

    # 02. summarize data
    slice_nrg_pwr_df.reset_index(drop=True, inplace=True)
    threads = list(set(slice_nrg_pwr_df["name"]))
    threads.sort(key=(lambda name: sum(slice_nrg_pwr_df[slice_nrg_pwr_df["name"] == name]["energy"])), reverse=True)
    nrg_summary_df = pd.DataFrame(columns=["thread", "energy", "cluster"])
    data = []
    for thread in threads:
        for cluster in cluster_map:
            data.append(
                [
                    thread,
                    sum(
                        slice_nrg_pwr_df[
                            (slice_nrg_pwr_df["name"] == thread) & (slice_nrg_pwr_df["cluster"] == cluster)
                        ]["energy"]
                    ),
                    cluster,
                ]
            )

    nrg_summary_df = pd.DataFrame(columns=["thread", "energy", "cluster"], data=data)
    return nrg_summary_df


# NB: Only add your function to this list if it can be used from the command line.
# There's no mechanism to give args from the command line to complex queries yet.
AVAILABLE_FUNCTIONS = []
