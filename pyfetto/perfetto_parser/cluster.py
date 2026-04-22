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
    update_cluster_map,
)
from pyfetto.perfetto_parser.thread import _fetch_sched_switch_error
from pyfetto.perfetto_parser.cli_registry import cli_function


# ---------------------------------------------------------------------------
# --- Transform (pure DataFrame logic) ---
# ---------------------------------------------------------------------------


def _compute_cluster_utilisation(
    sched: pd.DataFrame,
    cluster_map: dict[str, list[int]],
    use_sched: bool,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
) -> pd.DataFrame:
    """Compute cluster utilisation timeline from raw sched events.

    :sched: Raw sched DataFrame (already validated non-empty).
    :cluster_map: Dict describing which cpus correspond to which cluster.
    :ts_start_ns: Start timestamp in nanoseconds (or None).
    :ts_end_ns: End timestamp in nanoseconds (or None).
    :use_sched: If True, sched_switch events; if False, cpu_idle events.
    """
    sched = sched.sort_values("ts_ns").reset_index(drop=True)

    present_cpus = set(sched["cpu"])
    cluster_map = update_cluster_map(cluster_map, present_cpus=present_cpus)
    num_cpus = max(n for c in cluster_map.values() for n in c) + 1

    # Set ts_start_ns and ts_end_ns if missing.
    if ts_start_ns is None:
        ts_start_ns = sched.ts_ns.iloc[0]
    if ts_end_ns is None:
        ts_end_ns = sched.ts_ns.iloc[-1]

    # Filter entries based on ts_start_ns.
    start_mask = sched.ts_ns >= ts_start_ns
    # For sched_switch events, we don't need to keep events before ts_start_ns as we have prev_pid.
    if not use_sched:
        # Keep the last event before ts_start_ns per CPU for cpu_idle events.
        for cpu in range(0, num_cpus):
            prev_events_cpu = sched.loc[
                (sched.cpu == cpu) & (sched.ts_ns < ts_start_ns)
            ]
            if len(prev_events_cpu) == 0:
                continue
            prev_index = prev_events_cpu.index[-1]
            start_mask.iloc[prev_index] = True
            sched.ts_ns.values[prev_index] = ts_start_ns

    # Filter based on ts_end_ns.
    sched = sched.loc[start_mask & (sched.ts_ns <= ts_end_ns)]

    # Calculate instant utilisation (the contribution to the number of active cores).
    if use_sched:
        # For sched_switch, we check if prev_pid and next_pid are 0 (idle):
        # If prev_pid is 0 and next_pid is not 0, then the current state goes into active from idle.
        # If prev_pid is not 0 and next_pid is 0, then the current state goes into idle from active.
        # Otherwise default should be no change, i.e. active to active or idle to idle.
        sched["comes_from_idle"] = sched.prev_pid == 0
        sched = sched.assign(
            instant_utilisation=lambda d: np.select(
                condlist=[
                    ((d.prev_pid == 0) & (d.next_pid != 0)),
                    ((d.prev_pid != 0) & (d.next_pid == 0)),
                ],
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
            cpu_active_count_slice = sched[sched.cpu == cpu][
                "instant_utilisation"
            ].cumsum()
            if sched[sched.cpu == cpu].iloc[0].prev_pid == 0:
                assert cpu_active_count_slice.max() <= 1, (
                    "Calculated CPU{} active core count greater than 1".format(cpu)
                )
                assert cpu_active_count_slice.min() >= 0, (
                    "Calculated CPU{} active core count less than 0".format(cpu)
                )
            elif sched[sched.cpu == cpu].iloc[0].prev_pid != 0:
                assert cpu_active_count_slice.max() <= 0, (
                    "Calculated CPU{} active core count greater than 1".format(cpu)
                )
                assert cpu_active_count_slice.min() >= -1, (
                    "Calculated CPU{} active core count less than 0".format(cpu)
                )
            else:
                raise ValueError(
                    "Impossible, CPU{} is neither active nor idle at start".format(cpu)
                )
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
        # Warn about same-state transitions (treated as no-ops).
        if (
            (sched.value == BACK_FROM_IDLE_VALUE)
            & (sched.previous_value == BACK_FROM_IDLE_VALUE)
        ).any():
            logging.warning("Active-to-active cpu_idle transition exists in this trace")
        if (
            (sched.value != BACK_FROM_IDLE_VALUE)
            & (sched.value == sched.previous_value)
        ).any():
            logging.warning("Same idle-state cpu_idle transition exists in this trace")
        sched["instant_utilisation"] = 0
        sched.loc[
            (sched.value == BACK_FROM_IDLE_VALUE)
            & (sched.previous_value != BACK_FROM_IDLE_VALUE),
            "instant_utilisation",
        ] = 1
        sched.loc[
            (sched.value != BACK_FROM_IDLE_VALUE)
            & (sched.previous_value == BACK_FROM_IDLE_VALUE),
            "instant_utilisation",
        ] = -1

    # Calculate total number of active cores per cluster and the duration of the state on each ts_ns.
    cluster_map_new = {cpu: cl for cl, cpus in cluster_map.items() for cpu in cpus}
    sched = sched.assign(
        cluster=lambda d: pd.Categorical(
            d.cpu.map(cluster_map_new), categories=cluster_map.keys(), ordered=True
        ),
        active_cores=np.nan,
        dur_ns=0,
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

        # Get number of active cores for each cluster on each ts_ns.
        cluster_inst_util = sched.instant_utilisation.where(
            sched.cluster == cluster, 0
        ).cumsum()
        # Add cluster usage at start
        cluster_util = cluster_inst_util + cluster_usage_at_start

        # Get util_duration: The duration to the next event in the cluster
        last_sched_event_dur_ns = (
            ts_end_ns - sched[sched.cluster == cluster].iloc[-1].ts_ns
        )
        util_duration = (
            sched.loc[sched.cluster == cluster, "ts_ns"]
            .diff()
            .shift(-1)
            .fillna(last_sched_event_dur_ns)
        )
        sched = sched.assign(
            active_cores=cluster_util.where(
                sched.cluster == cluster, sched.active_cores
            ),
            dur_ns=sched.dur_ns.add(util_duration, fill_value=0),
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
        if cluster_sched.ts_ns.iloc[0] == ts_start_ns:
            continue
        dur_ns = cluster_sched.ts_ns.iloc[0] - ts_start_ns
        rows_data.append(
            {
                "ts_ns": ts_start_ns,
                "cluster": cluster,
                "active_cores": cluster_at_start[cluster],
                "dur_ns": dur_ns,
            }
        )
        rows_msgs.append(
            f"{cluster} cluster active_cores info already exists for ts_start_ns, overwriting..."
        )
    return append_df_with_overwrite_check(
        sched,
        cols_overwrite_check=["cluster"],
        rows_data=rows_data,
        rows_msgs=rows_msgs,
        ts_col="ts_ns",
    )


# ---------------------------------------------------------------------------
# --- Public API ---
# ---------------------------------------------------------------------------


@cli_function
def get_cluster_utilisation_timeline_bounded(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    use_sched: bool = True,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Return a timeline of the number of active cores in each cluster.

    :trace_filename: The path to a perfetto trace that has sched_switch ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
    :use_sched: If true, sched_switch ftrace event will be used to be used for finding if a core is active.
                If false, cpu_idle ftrace event will be used.
                Look at get_cluster_parallelism_bounded() description for further info.

    This function returns a pandas dataframe with the following columns: ts_ns, cluster,
    active_cores and dur_ns:
      - ts_ns: the timestamp in ns when there is the chosen ftrace event in the cluster.
      - cluster: cluster name.  Taken from the keys in the cluster_map dict.
      - active_cores: the number of cpus in the cluster running code (not idle).
      - dur_ns: the amount of time until the next ftrace event.
    """
    if use_sched:
        if not _fetch_sched_switch_error(trace_filename, trace_processor).empty:
            logging.error("mismatched_sched_switch_tids error detected. Exiting...")
            return pd.DataFrame()
        ftr_event = "sched_switch"
        query_sql = qb.sched_switch_ftrace
    else:
        ftr_event = "cpu_idle"
        if ts_start_ns is not None and ts_end_ns is not None:
            query_sql = qb.cpuidle_counter_with_name_bounded(ts_start_ns, ts_end_ns)
        else:
            query_sql = qb.cpuidle_counter_with_name

    sched = run_query(trace_filename, query_sql, trace_processor=trace_processor)
    if sched.empty:
        logging.warning(f"The trace does not contain {ftr_event} events.")
        return sched

    return _compute_cluster_utilisation(
        sched, cluster_map, use_sched, ts_start_ns, ts_end_ns
    )


@cli_function
def get_cluster_parallelism_bounded(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    trace_processor: TraceProcessor | None = None,
    ts_start_ns: int | None = None,
    ts_end_ns: int | None = None,
    use_sched: bool = True,
) -> pd.DataFrame:
    """Get the parallelism of a workload for each cluster
    Chart use: Create parallelism/concurrency charts using pyfetto.graphs.create_cluster_parallelism_graph

    :trace_filename: The path to a perfetto trace that has sched_switch or cpu_idle ftrace events.
    :cluster_map: A dict describing which cpus correspond to which cluster.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start_ns: Optional start timestamp in nanoseconds
    :ts_end_ns: Optional end timestamp in nanoseconds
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
        trace_filename,
        cluster_map,
        ts_start_ns,
        ts_end_ns,
        use_sched,
        trace_processor=trace_processor,
    )

    if sched.empty:
        return sched

    return sched.pivot_table(
        index=["cluster", "active_cores"],
        values="dur_ns",
        aggfunc="sum",
        observed=True,
    ).reset_index()
