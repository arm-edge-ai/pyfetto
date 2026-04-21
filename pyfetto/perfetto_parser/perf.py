# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import logging
import numpy as np
import pandas as pd

from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.utils import (
    get_cluster,
    fetch_cpufreq_khz_counter,
    fetch_cpuidle_counter,
    fetch_cpufreq_khz_and_cpuidle_counters,
    resolve_timestamps,
)
from pyfetto.perfetto_parser.cli_registry import cli_function


# --- Ingest (calls query_runner) ---


# Returns all PMUs sampled in the trace
def _get_pmu_samples(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    return run_query(trace_filename, qb.pmu_samples, trace_processor=trace_processor)


# Returns the sampled frequency of each cpu, at a certain timestamp
def _get_freq_khz_samples(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> pd.DataFrame:
    return fetch_cpufreq_khz_counter(
        trace_filename,
        trace_processor=trace_processor,
        ts_start_ns=ts_start,
        ts_end_ns=ts_end,
    )


# Returns all thread utids and names, along with the total time they ran
# and their corresponding process name
def _get_thread_durations(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    return run_query(
        trace_filename, qb.thread_durations, trace_processor=trace_processor
    )


# Returns thread utids and names, along with the timestamps at which and the cpus
# from which they were scheduled out
def _get_thread_sched_out_samples(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    return run_query(
        trace_filename, qb.thread_sched_out_samples, trace_processor=trace_processor
    )


def _fetch_inst_retired_pmu(
    trace_filename: str, trace_processor: TraceProcessor | None = None
) -> pd.DataFrame:
    """Fetch instruction retired PMU counter."""
    return run_query(
        trace_filename, qb.inst_retired_pmu, trace_processor=trace_processor
    )


def _fetch_ftrace_event_util(
    trace_filename: str,
    name: str,
    key: str,
    trace_processor: TraceProcessor | None = None,
) -> pd.DataFrame:
    """Fetch utility ftrace event data."""
    return run_query(
        trace_filename,
        qb.ftrace_event_util(name=name, key=key),
        trace_processor=trace_processor,
    )


# --- Transform (pure DataFrame logic) ---


def _get_top_threads(thread_durations: pd.DataFrame, num: int) -> pd.DataFrame:
    return thread_durations.nlargest(num, "duration")[["thread_name", "process_name"]]


def _get_top_thread_utids(
    top_threads: pd.DataFrame, thread_durations: pd.DataFrame
) -> pd.Series:
    merged = pd.merge(
        top_threads,
        thread_durations,
        on=["thread_name", "process_name"],
    ).nlargest(5, "duration")
    return merged["utid"]


def _merge_pmus_and_thread_samples(
    pmu_samples: pd.DataFrame, thread_samples: pd.DataFrame
) -> pd.DataFrame:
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


def _prepare_utility_dfs(
    raw_util_dfs: list[pd.DataFrame], util_ftrace_event_list: list[str]
) -> list[pd.DataFrame]:
    """Clean raw utility DataFrames: ffill NaN, deduplicate, set ts as index.

    :raw_util_dfs: List of raw utility DataFrames (one per ftrace event).
    :util_ftrace_event_list: Event names (for warning messages).
    :returns: Cleaned list of DataFrames (empty frames removed).
    """
    # Filter out empty frames and warn
    for name, df in zip(util_ftrace_event_list, raw_util_dfs):
        if df.index.size == 0:
            logging.warning(
                f'Ftrace event "{name}" yielded an empty data frame, utility reported by this event was not included'
            )
    raw_util_dfs = [df for df in filter(lambda df: df.index.size != 0, raw_util_dfs)]

    # Filter out NaN values and warn
    for name, df in zip(util_ftrace_event_list, raw_util_dfs):
        if df.isna().values.any():
            logging.warning(
                f"nan values are present in {name} but replaced with previous value (ffill)"
            )
            df.ffill(inplace=True)

    # Remove duplicates: multiple host cpus can report on the same target cpus at the same time
    for df in raw_util_dfs:
        df.drop_duplicates(keep="first", inplace=True)
        df.index = df["ts"]
        df.drop(columns=["ts"], inplace=True)

    return raw_util_dfs


def _add_frequency_information(
    freq_khz_samples: pd.DataFrame,
    pmu_thread_samples: pd.DataFrame,
    top_thread_utids: pd.Series,
) -> pd.DataFrame:
    """Merge frequency data with PMU thread samples and filter to top threads.

    :freq_khz_samples: CPU frequency samples DataFrame in kHz.
    :pmu_thread_samples: Merged PMU + thread samples DataFrame.
    :top_thread_utids: Series of utids for the top threads.
    :returns: Filtered DataFrame with frequency information added.
    """
    freq_khz_samples = freq_khz_samples.sort_values(["ts_ns", "cpu"]).reset_index(
        drop=True
    )
    merged_freq_samples = pd.merge_asof(
        pmu_thread_samples,
        freq_khz_samples,
        left_on="ts",
        right_on="ts_ns",
        by="cpu",
    )
    merged_freq_samples.drop(columns=["ts_ns"], inplace=True)

    return (
        merged_freq_samples[merged_freq_samples["utid"].isin(top_thread_utids)]
        .dropna()
        .reset_index(drop=True)
    )


def _calculate_ipc(
    df: pd.DataFrame,
    cluster_map: dict,
    epsilon: float = 0.1,
) -> pd.DataFrame:
    """Calculate per-sample IPC from merged PMU + frequency data.

    :df: DataFrame with INST_RETIRED, CPU_CYCLES, freq_khz, thread_name columns.
    :cluster_map: Dict describing which cpus correspond to which cluster.
    :epsilon: Rounding granularity for IPC values.
    :returns: DataFrame with ts, cpu, IPC, freq_khz, thread_name, cluster columns.
    """
    delta = df.copy()
    delta["DELTA_INST"] = delta.groupby("cpu")["INST_RETIRED"].diff()
    delta["DELTA_CPU_CYCLES"] = delta.groupby("cpu")["CPU_CYCLES"].diff()
    delta["IPC"] = delta["DELTA_INST"] / delta["DELTA_CPU_CYCLES"]
    ipc = (
        delta[["ts", "cpu", "IPC", "freq_khz", "thread_name"]]
        .dropna()
        .reset_index(drop=True)
    )
    ipc["IPC"] = (ipc["IPC"] / epsilon).round() * epsilon
    ipc["cluster"] = ipc["cpu"].apply(lambda cpu: get_cluster(cluster_map, cpu))
    return ipc


def _compute_utility_activity(
    raw_util_dfs: list[pd.DataFrame],
    raw_idle_df: pd.DataFrame,
    ts_start_ns: int,
    ts_end_ns: int,
) -> pd.DataFrame:
    """Compute utility activity from raw DataFrames.

    :raw_util_dfs: List of per-event utility DataFrames (validated, ffilled, deduped, ts as index).
    :raw_idle_df: Raw idle counter DataFrame (ts, cpu, value columns).
    :ts_start_ns: Start timestamp in nanoseconds.
    :ts_end_ns: End timestamp in nanoseconds.
    """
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
        split_df = split_df[
            (split_df.shift(-1) != split_df).any(axis=1)
        ]  # remove_duplicates: utility can be reported even if it has not changed
        split_util_dfs.append(split_df)

    # Find common index of all util dfs
    common_index = pd.Index([])
    for df in split_util_dfs:
        common_index = common_index.union(df.index)

    # Add all utility and report together
    for index in range(len(split_util_dfs)):
        split_util_dfs[index] = split_util_dfs[index].reindex(
            index=df.index, method="ffill"
        )
    summed_util_df = pd.DataFrame(
        0, index=common_index, columns=[f"{cpu}_util" for cpu in present_cpus]
    )
    for cpu in present_cpus:
        for df in split_util_dfs:
            summed_util_df[f"{cpu}_util"] += df[f"{cpu}_util"]

    # 2. Obtain idle information for any CPU at any point in time
    # Get raw idle information
    raw_idle_df.index = raw_idle_df["ts_ns"]
    raw_idle_df["on"] = raw_idle_df["value"] == 4294967295
    raw_idle_df = raw_idle_df[["ts_ns", "cpu", "on"]]

    # Split into ts/0, 1, 2, ... (similar to split into core)
    split_idle_df = pd.DataFrame(index=raw_idle_df.index, columns=["_"], dtype="float")
    for cpu in present_cpus:
        core_df = raw_idle_df[raw_idle_df["cpu"] == cpu]
        core_df = core_df.reindex(index=raw_idle_df.index, method="ffill")
        split_idle_df[cpu] = core_df["on"]
    split_idle_df.replace(to_replace=[True, False], value=[1.0, 0.0], inplace=True)
    split_idle_df.drop(columns=["_"], inplace=True)

    # 3. Merge and reformat
    # Merge with utility info
    split_idle_df["ts_ns"] = split_idle_df.index
    split_idle_df.drop_duplicates(keep="first", inplace=True)
    summed_util_df["ts_ns"] = summed_util_df.index
    summed_util_df.drop_duplicates(keep="first", inplace=True)

    common_index = summed_util_df.index
    common_index = common_index.union(split_idle_df.index)
    common_index = common_index.union(
        [ts_start_ns, ts_end_ns]
    )  # add additional sampling for start and end
    common_index = common_index.sort_values()
    common_index = common_index.astype("uint64")

    common_split_idle_df = split_idle_df.reindex(index=common_index, method="ffill")
    combined_idle_util_df = summed_util_df.reindex(
        axis=0, labels=common_index, method="ffill"
    )
    for cpu in present_cpus:
        combined_idle_util_df[f"{cpu}_on"] = common_split_idle_df[cpu]
    combined_idle_util_df.drop(columns=["ts_ns"], inplace=True)

    # Check for nan values
    combined_idle_util_df = combined_idle_util_df.where(
        combined_idle_util_df.isna().any(axis=1) != True
    )
    na_ratio = 1 - (
        (
            combined_idle_util_df.last_valid_index()
            - combined_idle_util_df.first_valid_index()
        )
        / (combined_idle_util_df.index.max() - combined_idle_util_df.index.min())
    )
    na_ratio *= 100
    logging.warning(
        f"Initial values not present for some CPUs, dataframe was therefore truncated, {na_ratio:.2f}% of complete trace duration was cut"
    )
    combined_idle_util_df.dropna(inplace=True)
    combined_idle_util_df = combined_idle_util_df.astype("int64")

    # Sum all cores together
    combined_idle_util_df = combined_idle_util_df[
        (combined_idle_util_df.shift(-1) != combined_idle_util_df).any(axis=1)
    ]
    combined_idle_util_df["util_sum"] = 0
    for cpu in present_cpus:
        combined_idle_util_df["util_sum"] += (
            combined_idle_util_df[f"{cpu}_util"] * combined_idle_util_df[f"{cpu}_on"]
        )

    # Find duration
    combined_idle_util_df["ts_ns"] = combined_idle_util_df.index
    combined_idle_util_df["dur_ns"] = (
        combined_idle_util_df["ts_ns"].shift(-1) - combined_idle_util_df["ts_ns"]
    )
    combined_idle_util_df.dropna(inplace=True)
    combined_idle_util_df.drop(columns=["ts_ns"], inplace=True)

    # Format dataframe
    combined_idle_util_df = combined_idle_util_df.reset_index()
    combined_idle_util_df.rename(columns={"index": "ts_ns"}, inplace=True)

    # Truncate dataframe with start and end timestamps
    combined_idle_util_df = combined_idle_util_df[
        (ts_start_ns <= combined_idle_util_df["ts_ns"])
        & (combined_idle_util_df["ts_ns"] < ts_end_ns)
    ]

    combined_idle_util_df.set_index(["ts_ns"], inplace=True)

    return combined_idle_util_df


def _compute_throughput_activity(
    raw_freq_khz_df: pd.DataFrame,
    raw_idle_df: pd.DataFrame,
    raw_inst_df: pd.DataFrame,
    present_cpus: list[int],
    ts_start_ns: int,
    ts_end_ns: int,
) -> pd.DataFrame:
    """Compute throughput activity from raw DataFrames.

    :raw_freq_khz_df: CPU frequency counter DataFrame.
    :raw_idle_df: CPU idle counter DataFrame.
    :raw_inst_df: Instruction retired PMU DataFrame.
    :present_cpus: Sorted list of present CPU IDs.
    :ts_start_ns: Start timestamp in nanoseconds.
    :ts_end_ns: End timestamp in nanoseconds.
    """
    ts_df = pd.DataFrame(
        data=[[ts_start_ns, "start"], [ts_end_ns, "end"]], columns=["ts_ns", "name"]
    )

    def format_by_cpus(
        in_df: pd.DataFrame,
        cpus: list[int],
        *,
        value_col: str = "value",
        ts_col: str = "ts_ns",
    ) -> pd.DataFrame:
        """
        Format |in_df| from a series of CPU events into the state of each CPU at any time using ffill.
        Considers only the CPUs listed in |cpus|.
        """
        # Find union-ed Index
        common_idx = pd.Index([])
        cpu_df_dict = {}
        for cpu in cpus:
            cpu_df = in_df[in_df["cpu"] == cpu].copy()
            cpu_df.index = cpu_df[ts_col]
            cpu_df = cpu_df[[value_col]]
            common_idx = common_idx.union(cpu_df.index)
            cpu_df_dict[f"{cpu}"] = cpu_df

        # Write split values back into main DataFrame
        out_df = pd.DataFrame(
            0, index=common_idx, columns=[f"{cpu}" for cpu in present_cpus]
        )
        out_df.index.name = "ts_ns"
        for cpu in cpus:
            cpu_df = cpu_df_dict[f"{cpu}"]
            cpu_df = cpu_df.reindex(index=common_idx, method="ffill")
            out_df[f"{cpu}"] = cpu_df[value_col]

        # Remove no-change reporting rows
        out_df = out_df[(out_df.shift(-1) != out_df).any(axis=1)]

        return out_df

    split_freq_df = format_by_cpus(
        raw_freq_khz_df, present_cpus, value_col="freq_khz", ts_col="ts_ns"
    )
    split_idle_df = format_by_cpus(raw_idle_df, present_cpus, ts_col="ts_ns")
    split_inst_df = format_by_cpus(raw_inst_df, present_cpus, ts_col="ts")

    # Reindex all together
    index = pd.Index([])
    index = index.union(split_freq_df.index, sort=True)
    index = index.union(split_idle_df.index, sort=True)
    index = index.union(split_inst_df.index, sort=True)

    ts_start_ns = min(ts_df["ts_ns"])
    ts_end_ns = max(ts_df["ts_ns"])
    index = index.union([ts_start_ns, ts_end_ns], sort=True)

    com_freq_df = split_freq_df.reindex(index=index, method="ffill")
    com_idle_df = split_idle_df.reindex(index=index, method="ffill")
    com_inst_df = split_inst_df.reindex(index=index, method="ffill")

    # Remove missing values and truncate to start/end timestamps
    def _has_na(df: pd.DataFrame) -> bool:
        return df.isna().values.any()

    def _last_na_idx(df: pd.DataFrame) -> int:
        if not _has_na(df):
            raise ValueError("_last_na_idx called on DataFrame with no missing values")
        return int(df[df.isna().any(axis=1)].index.max())

    freq_start = _last_na_idx(split_freq_df) if _has_na(split_freq_df) else -1
    idle_start = _last_na_idx(split_idle_df) if _has_na(split_idle_df) else -1
    inst_start = _last_na_idx(split_inst_df) if _has_na(split_inst_df) else -1

    actual_start = min(
        split_freq_df.index.min(), split_idle_df.index.min(), split_inst_df.index.min()
    )  # where the first bit of info starts
    actual_end = max(
        split_freq_df.index.max(), split_idle_df.index.max(), split_inst_df.index.max()
    )  # where the last bit of info ends

    valid_start = max(
        actual_start, freq_start, idle_start, inst_start, ts_start_ns
    )  # within the requested, where we start to have all the info
    valid_end = min(
        actual_end, ts_end_ns
    )  # within the requested, where we start to have all the info

    if valid_start - ts_start_ns > 0:
        missing_ratio = (valid_start - ts_start_ns) / (ts_end_ns - ts_start_ns) * 100
        logging.warning(
            f"Automatically truncated {missing_ratio:.2f}% within the requested start and end timestamp"
        )

    def format_by_timestamps(
        in_df: pd.DataFrame, ts_start_ns: int, ts_end_ns: int
    ) -> pd.DataFrame:
        """
        Truncate |in_df| to only time ranges within |ts_start_ns| and |ts_end_ns|.
        """
        out_df = in_df[(ts_start_ns < in_df.index) & (in_df.index < ts_end_ns)].copy()
        return out_df

    trun_freq_df = format_by_timestamps(com_freq_df, valid_start, valid_end)
    trun_idle_df = format_by_timestamps(com_idle_df, valid_start, valid_end)
    trun_inst_df = format_by_timestamps(com_inst_df, valid_start, valid_end)

    # CPU by CPU calculations
    com_mips_df = pd.DataFrame(
        0,
        index=trun_freq_df.index,
        columns=[
            "dur_ns",
            *[f"{cpu}_on" for cpu in present_cpus],
            *[f"{cpu}_finst" for cpu in present_cpus],
            *[f"{cpu}_mips" for cpu in present_cpus],
        ],
    )

    total_instructions = 0
    leaked_instructions = 0

    for cpu in present_cpus:
        # Create dataframe for this cpu and fill exisiting information
        working_df = pd.DataFrame(
            0,
            index=index,
            columns=[
                "dur_ns",
                "freq_khz",
                "idle",
                "fcycl",
                "fcycl_sum",
                "fcycl_delta",
                "inst_sum",
                "inst_delta",
                "ipc",
                "finst",
                "mips",
            ],
        )
        working_df["freq_khz"] = trun_freq_df[f"{cpu}"]
        working_df["idle"] = trun_idle_df[f"{cpu}"].apply(
            lambda state: 1 if state == 4294967295 else 0
        )  # 4294967295: on, 1 & 0: off
        working_df["inst_sum"] = trun_inst_df[
            f"{cpu}"
        ]  # inst_sum = instructions retired up till the START of the "sampling" range
        working_df["dur_ns"] = working_df.index
        working_df["dur_ns"] = working_df["dur_ns"].shift(-1) - working_df["dur_ns"] - 1
        working_df["dur_ns"] = working_df["dur_ns"].astype("float64")

        # Compute inst_delta before the NaN filter so that both shift(-1)
        # operations (dur_ns and inst_delta) produce NaN on the same last row.
        # This preserves the last valid interval's instruction delta that
        # would otherwise be lost when the filter drops the trailing row.
        working_df["inst_delta"] = (
            working_df["inst_sum"].shift(-1) - working_df["inst_sum"]
        )  # inst_delta = instructions retired up till the END of the "sampling" range

        working_df = working_df[
            working_df.isna().values.any(axis=1) == False
        ]  # clear initial missing and trailing row (dur_ns & inst_delta both NaN)

        # Calculate "fake" cycles at every interval
        working_df["fcycl"] = (
            working_df["dur_ns"] * working_df["freq_khz"] * working_df["idle"] * 1e-6
        )
        working_df["fcycl"] = working_df["fcycl"].astype("float64")
        working_df["fcycl"] = working_df["fcycl"].round(0)
        working_df["fcycl_sum"] = working_df[
            "fcycl"
        ].cumsum()  # fcycle_sum = cycles elapsed up till END of range

        # Extract "fake" cycle sum for each sampling range
        inst_sampling_mask = working_df["inst_delta"] != 0
        fcycle_sum_sampling = working_df.loc[inst_sampling_mask, "fcycl_sum"]
        fcycle_delta_sampling = fcycle_sum_sampling - fcycle_sum_sampling.shift(1)
        working_df.loc[inst_sampling_mask, "fcycl_delta"] = (
            fcycle_delta_sampling  # fcycl_delta = cycles elaspsed till the END of the "sampling" range
        )
        working_df["fcycl_delta"] = working_df["fcycl_delta"].fillna(
            value=working_df["fcycl_sum"]
        )

        # Calculate instruction per "fake" cycle (IPC) for each sampling range and spread
        working_df["ipc"] = np.nan
        working_df.loc[inst_sampling_mask, "ipc"] = (
            working_df.loc[inst_sampling_mask, "inst_delta"]
            / working_df.loc[inst_sampling_mask, "fcycl_delta"]
        )
        working_df["ipc"] = working_df["ipc"].bfill()
        # Trailing rows after the last PMU sampling boundary have no
        # subsequent IPC to bfill from, so they remain NaN. Zero is the
        # only safe default (no instructions attributable).
        working_df["ipc"] = working_df["ipc"].replace(np.nan, 0)

        # Caculate instructions and MIPS for each duration
        working_df["finst"] = (working_df["fcycl"] * working_df["ipc"]).round(0)
        working_df["mips"] = working_df["finst"] / working_df["dur_ns"] * 1e3

        # Copy cpu data to common dataframe
        com_mips_df["dur_ns"] = working_df["dur_ns"].copy()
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
        total_instructions += (
            trun_inst_df[f"{cpu}"].max() - trun_inst_df[f"{cpu}"].min()
        )
        leaked_instructions += (
            trun_inst_df[f"{cpu}"].max()
            - trun_inst_df[f"{cpu}"].min()
            - sum(working_df["finst"])
        )

    # Warn percentage of instructions leaked
    if leaked_instructions > 0:
        logging.warning(
            f"{leaked_instructions / total_instructions * 100:.2f}% of instructions leaked during calculation"
        )

    # Calculate total MIPS of the whole CPU
    com_mips_df = com_mips_df.dropna(axis=0)
    com_mips_df["mips_sum"] = 0.0
    for cpu in present_cpus:
        com_mips_df["mips_sum"] += com_mips_df[f"{cpu}_mips"]

    return com_mips_df


def get_cpu_utility_summary(
    utility_activity: pd.DataFrame,
    utility_bin_count: int = 24,
    utility_lim: tuple[int, int] | None = None,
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
      dur_ns (runtime in nanoseconds spent in throughput range),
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
        util_max = (
            int(np.ceil(utility_activity["util_sum"].max() / utility_bin_count) + 1)
            * utility_bin_count
        )
    else:
        util_min = int(np.ceil(utility_lim[0] / utility_bin_count)) * utility_bin_count
        util_max = (
            int(np.ceil(utility_lim[1] / utility_bin_count) + 1) * utility_bin_count
        )
    util_step = int((util_max - util_min) / utility_bin_count)
    range_list = [
        (start, start + util_step) for start in range(util_min, util_max, util_step)
    ]

    # Obtain per cpu per slice average utility and duration
    summary_data = []
    dur_total = sum(utility_activity["dur_ns"])
    for start, end in range_list:
        util_slice_df = utility_activity[
            (start < utility_activity["util_sum"])
            & (utility_activity["util_sum"] <= end)
        ]

        summary_row = [start, end]

        core_avg_util = {}
        for cpu in present_cpus:
            core_slice_df = util_slice_df[
                (util_slice_df[f"{cpu}_on"] == 1)
            ]  # take cpu is on
            core_slice_df = util_slice_df
            if sum(core_slice_df["dur_ns"]) == 0:  # cpu was not on at all
                core_util_avg = -1
            elif (
                sum(core_slice_df[f"{cpu}_util"] * core_slice_df["dur_ns"]) == 0
            ):  # cpu was on but 0 utility was assigned
                core_util_avg = 0
            else:
                core_util_avg = sum(
                    core_slice_df[f"{cpu}_util"] * core_slice_df["dur_ns"]
                ) / sum(core_slice_df["dur_ns"])
            core_avg_util[cpu] = core_util_avg

        core_avg_util_sum = sum(
            [core_avg_util[cpu] for cpu in present_cpus if core_avg_util[cpu] >= 0]
        )
        core_avg_util_perc = {}
        for cpu in present_cpus:
            core_avg_util_perc[cpu] = (
                core_avg_util[cpu] / core_avg_util_sum if core_avg_util[cpu] >= 0 else 0
            )
        summary_row += [core_avg_util[cpu] for cpu in present_cpus]
        summary_row += [core_avg_util_perc[cpu] for cpu in present_cpus]

        dur_ns = sum(
            util_slice_df[
                util_slice_df[[f"{cpu}_on" for cpu in present_cpus]].sum(axis=1) > 0
            ]["dur_ns"]
        )
        dur_perc = dur_ns / dur_total
        summary_row.append(dur_ns)
        summary_row.append(dur_perc)

        summary_data.append(summary_row)

    summary_df = pd.DataFrame(
        data=summary_data,
        columns=[
            "util_start",
            "util_end",
            *[f"{cpu}_avg_util" for cpu in present_cpus],
            *[f"{cpu}_avg_util_perc" for cpu in present_cpus],
            "dur_ns",
            "dur_perc",
        ],
    )

    return summary_df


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
    throughput_bin_size: int = 24,
    throughput_lim: tuple[int, int] | None = None,
) -> pd.DataFrame:
    """
    Get per CPU throughput statistics per throughput range.

    :throughput_activity: Output from |get_cpu_throughput_activity|.
    :throughput_bin_size: (Default: 24) Size of each throughput range to report statistics in.
    :throughput_lim: Optional limit to reported throughput range. E.g. |(0, 128)|.

    This function returns a pandas.DataFrame. For every throughput range, it reports:
      mips_start (start of throughput range),
      mips_end (end of throughput range),
      {cpu}_avg_mips (average throughput for that CPU in throughput range; will have one column for each CPU),
      {cpu}_finst_sum_perc (percentage of est. instructions executed by that CPU in throughput range; will have one column for each CPU),
      dur_ns (runtime in nanoseconds spent in throughput range),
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
        tput_max = (
            int(
                np.ceil(throughput_activity["mips_sum"].max() / throughput_bin_size) + 1
            )
            * throughput_bin_size
        )
    else:
        tput_min = (
            int(np.ceil(throughput_lim[0] / throughput_bin_size)) * throughput_bin_size
        )
        tput_max = (
            int(np.ceil(throughput_lim[1] / throughput_bin_size) + 1)
            * throughput_bin_size
        )
        tput_min, tput_max = throughput_lim
    tput_step = int((tput_max - tput_min) / throughput_bin_size)
    range_list = [
        (start, start + tput_step) for start in range(tput_min, tput_max, tput_step)
    ]

    # Obtain per throughput slice statistics: average MIPS per CPU and duration
    dur_total = sum(throughput_activity["dur_ns"])
    summary_data = []
    for start, end in range_list:
        mips_slice_df = throughput_activity[
            (start < throughput_activity["mips_sum"])
            & (throughput_activity["mips_sum"] <= end)
        ]
        summary_row = [start, end]

        cpu_avg_mips_dict = {}
        cpu_finst_sum_dict = {}
        for cpu in present_cpus:
            cpu_slice_df = mips_slice_df[
                (mips_slice_df[f"{cpu}_on"] == 1)
            ]  # take cpu is on
            if sum(cpu_slice_df["dur_ns"]) == 0:  # cpu was not on at all
                cpu_mips_avg = -1
            elif (
                sum(cpu_slice_df[f"{cpu}_mips"] * cpu_slice_df["dur_ns"]) == 0
            ):  # cpu was on but 0 mipsity was assigned
                cpu_mips_avg = 0
            else:
                cpu_mips_avg = sum(
                    cpu_slice_df[f"{cpu}_mips"] * cpu_slice_df["dur_ns"]
                ) / sum(cpu_slice_df["dur_ns"])
            cpu_avg_mips_dict[cpu] = cpu_mips_avg
            cpu_finst_sum_dict[cpu] = sum(cpu_slice_df[f"{cpu}_finst"])

        cpu_finst_sum_sum = sum(
            [
                cpu_finst_sum_dict[cpu]
                for cpu in present_cpus
                if cpu_avg_mips_dict[cpu] >= 0
            ]
        )
        cpu_finst_sum_perc = {}
        for cpu in present_cpus:
            cpu_finst_sum_perc[cpu] = (
                cpu_finst_sum_dict[cpu] / cpu_finst_sum_sum
                if cpu_avg_mips_dict[cpu] >= 0
                else 0
            )
        summary_row += [cpu_avg_mips_dict[cpu] for cpu in present_cpus]
        summary_row += [cpu_finst_sum_perc[cpu] for cpu in present_cpus]

        dur_ns = sum(
            mips_slice_df[
                mips_slice_df[[f"{cpu}_on" for cpu in present_cpus]].sum(axis=1) > 0
            ]["dur_ns"]
        )
        dur_perc = dur_ns / dur_total
        summary_row.append(dur_ns)
        summary_row.append(dur_perc)

        summary_data.append(summary_row)

    # Report back into dataframe
    summary_df = pd.DataFrame(
        data=summary_data,
        columns=[
            "mips_start",
            "mips_end",
            *[f"{cpu}_avg_mips" for cpu in present_cpus],
            *[f"{cpu}_finst_sum_perc" for cpu in present_cpus],
            "dur_ns",
            "dur_perc",
        ],
    )
    return summary_df


# --- Public API ---


def get_cpu_utility_activity(
    trace_filename: str,
    util_ftrace_event_list: list[str],
    util_arg_set_key_list: list[str],
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> pd.DataFrame:
    """Get throughput and idle information for every CPU at any point in time.

    :trace_filename: Path to a Perfetto trace with 'cpufreq' and 'cpuidle' ftrace events and 'armv8_pmuv3-inst_retired' PMU counter.
    :util_ftrace_event_list: List of ftrace event names to use. Analysis sums all utility reported by events in list.
    :util_arg_set_key_list: List of argument set keys to use.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.

    This function returns a pandas.DataFrame. For every bit of time, it reports:
      ts (index, starting timestamp of time range in nanoseconds),
      {cpu}_util (CPU utility as reported by the scheduler within the time range).
      {cpu}_on (CPU is idle or not within time range),
      dur_ns (duration of time range in nanoseconds),
      util_sum (CPU utility of whole chipset within the time range),
    """

    # 1. Obtain utility information for any CPU at any time
    # Find starting and ending time
    if ts_start is None or ts_end is None:
        if ts_start is not None:
            logging.warning(
                "No end timestamp information provided, inferring automatically from trace"
            )
        elif ts_end is not None:
            logging.warning(
                "No start timestamp information provided, inferring automatically from trace"
            )
        else:
            logging.warning(
                "No start and stop timestamp information provided, inferring automatically from trace"
            )
        ts_start_ns, ts_end_ns = resolve_timestamps(
            trace_filename, ts_start, ts_end, trace_processor
        )
    else:
        ts_start_ns = ts_start
        ts_end_ns = ts_end

    # Obtain raw utility information
    raw_util_dfs = []
    for name, key in zip(util_ftrace_event_list, util_arg_set_key_list):
        df = _fetch_ftrace_event_util(
            trace_filename,
            name,
            key,
            trace_processor=trace_processor,
        )
        raw_util_dfs.append(df)

    raw_util_dfs = _prepare_utility_dfs(raw_util_dfs, util_ftrace_event_list)

    # Get raw idle information
    raw_idle_df = fetch_cpuidle_counter(
        trace_filename,
        trace_processor=trace_processor,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
    )

    return _compute_utility_activity(
        raw_util_dfs, raw_idle_df, ts_start_ns=ts_start_ns, ts_end_ns=ts_end_ns
    )


@cli_function
def get_cpu_throughput_activity(
    trace_filename: str,
    trace_processor: TraceProcessor | None = None,
    ts_start: int | None = None,
    ts_end: int | None = None,
) -> pd.DataFrame:
    """Get throughput and idle information for every CPU at any point in time.

    :trace_filename: Path to a Perfetto trace with 'cpufreq' and 'cpuidle' ftrace events and 'armv8_pmuv3-inst_retired' PMU counter.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace_filename)).
    :ts_start: Optional start timestamp in nanoseconds.
    :ts_end: Optional end timestamp in nanoseconds.

    This function returns a pandas.DataFrame. For every bit of time, it reports:
      index (starting timestamp of time range in nanoseconds),
      dur_ns (duration of time range in nanoseconds),
      {cpu}_on (CPU is idle or not within time range),
      {cpu}_finst (est. instructions retired within time range),
      {cpu}_mips (CPU throughput as million instructions per second within time range),
      mips_sum (CPU througput of whole chipset within the time range),
    """

    # Query for necessary data and check — single combined query for both
    raw_freq_khz_df, raw_idle_df = fetch_cpufreq_khz_and_cpuidle_counters(
        trace_filename,
        trace_processor=trace_processor,
        ts_start_ns=ts_start,
        ts_end_ns=ts_end,
    )
    assert raw_freq_khz_df.index.size > 0, (
        "Provided trace does not contain any cpufreq information"
    )
    assert raw_idle_df.index.size > 0, (
        "Provided trace does not contain any cpuidle information"
    )

    raw_inst_df = _fetch_inst_retired_pmu(
        trace_filename,
        trace_processor=trace_processor,
    )
    assert raw_inst_df.index.size > 0, (
        "Provided trace does not contain any armv8_pmuv3-inst_retired information"
    )

    if ts_start is None or ts_end is None:
        if ts_start is not None:
            logging.warning(
                "No end timestamp information provided, inferring automatically from trace"
            )
        elif ts_end is not None:
            logging.warning(
                "No start timestamp information provided, inferring automatically from trace"
            )
        else:
            logging.warning(
                "No start and stop timestamp information provided, inferring automatically from trace"
            )
        ts_start_ns, ts_end_ns = resolve_timestamps(
            trace_filename, ts_start, ts_end, trace_processor
        )
    else:
        ts_start_ns = ts_start
        ts_end_ns = ts_end

    # Split into cores — derive from already-fetched data to avoid
    # expensive full ftrace_event scan
    present_cpus = sorted(set(raw_freq_khz_df["cpu"]) | set(raw_idle_df["cpu"]))

    return _compute_throughput_activity(
        raw_freq_khz_df,
        raw_idle_df,
        raw_inst_df,
        present_cpus,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
    )


@cli_function
def get_per_thread_ipc(
    trace_filename: str,
    cluster_map: dict[str, list[int]],
    trace_processor: TraceProcessor | None = None,
    num_threads: int = 5,
    epsilon: float = 0.1,
) -> pd.DataFrame:
    pmu_samples = _get_pmu_samples(trace_filename, trace_processor=trace_processor)
    thread_durations = _get_thread_durations(
        trace_filename, trace_processor=trace_processor
    )
    thread_samples = _get_thread_sched_out_samples(
        trace_filename, trace_processor=trace_processor
    )
    freq_khz_samples = _get_freq_khz_samples(
        trace_filename, trace_processor=trace_processor
    )
    top_threads = _get_top_threads(thread_durations, num_threads)
    top_thread_utids = _get_top_thread_utids(top_threads, thread_durations)
    merged_pmu_thread_samples = _merge_pmus_and_thread_samples(
        pmu_samples, thread_samples
    )
    merged_freq_samples = _add_frequency_information(
        freq_khz_samples, merged_pmu_thread_samples, top_thread_utids
    )
    return _calculate_ipc(merged_freq_samples, cluster_map, epsilon)
