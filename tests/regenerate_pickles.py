#!/usr/bin/env python3
"""Regenerate golden pickle fixtures from trace files.

Requires TRACE_PROCESSOR_SHELL env var or trace_processor_shell on PATH.

Each trace file group runs in a separate thread with a shared
TraceProcessor instance, so trace loading happens once per file.

Usage:
    TRACE_PROCESSOR_SHELL=~/src/trace_processor uv run python tests/regenerate_pickles.py
"""

import pickle
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

DIR_TRACE = Path(__file__).parent / "traces"

PIXEL9_CLUSTER_MAP = {"A520": [0, 1, 2, 3], "A720": [4, 5, 6], "X4": [7]}
PMU_CLUSTER_MAP = {"little": [0, 1, 2, 3], "mid": [4, 5, 6], "big": [7]}

TRACE_CPU_TPUT = str(DIR_TRACE / "pixel9-youtube-cpu-tput.pftrace")
TRACE_CPU_UTIL = str(DIR_TRACE / "pixel7-youtube-cpu-util.pftrace")
TRACE_SCHED_POWER = str(DIR_TRACE / "pixel9-youtube-sched-power.pftrace")
TRACE_PMU = str(DIR_TRACE / "pmu-counters.pftrace")


def _dump(obj, name):
    path = DIR_TRACE / name
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"  wrote {path}")


def _gen_cpu_tput():
    """pixel9-youtube-cpu-tput.pftrace -- independent fixtures + dependents."""
    from pyfetto.perfetto_parser.complex import (
        calculate_comparison_for_idle_and_frequency_breakdown_bounded,
        get_cluster_parallelism_bounded,
        get_cluster_utilisation_timeline_bounded,
        get_comparison_thread_time_and_cluster_residency_bounded,
        get_cpu_throughput_activity,
        get_cpu_throughput_max_dict,
        get_cpu_throughput_summary,
        get_per_cpu_idle_and_frequency_breakdown_bounded,
        get_present_cpus,
        get_raw_idle_and_freq_residency_info,
        get_thread_activity_bounded,
        get_thread_time_and_cluster_residency_bounded,
        get_thread_time_and_freq_cluster_residency_bounded,
    )
    from pyfetto.perfetto_parser.query_runner import get_trace_processor

    tp = get_trace_processor(TRACE_CPU_TPUT)

    cluster_util = get_cluster_utilisation_timeline_bounded(
        trace_filename=TRACE_CPU_TPUT,
        cluster_map=PIXEL9_CLUSTER_MAP,
        trace_processor=tp,
    )
    _dump(cluster_util, "cluster-util-timeline.pickle")

    cluster_par = get_cluster_parallelism_bounded(
        trace_filename=TRACE_CPU_TPUT,
        cluster_map=PIXEL9_CLUSTER_MAP,
        trace_processor=tp,
    )
    _dump(cluster_par, "cluster-parallelism.pickle")

    present_cpus = get_present_cpus(trace_filename=TRACE_CPU_TPUT, trace_processor=tp)
    _dump(present_cpus, "present-cpus.pickle")

    raw_idle_freq = get_raw_idle_and_freq_residency_info(
        trace_filename=TRACE_CPU_TPUT, trace_processor=tp
    )
    _dump(raw_idle_freq, "raw-idle-freq-info.pickle")

    per_cpu_breakdown = get_per_cpu_idle_and_frequency_breakdown_bounded(
        trace_filename=TRACE_CPU_TPUT, trace_processor=tp
    )
    _dump(per_cpu_breakdown, "per-cpu-idle-freq-breakdown.pickle")

    thread_activity = get_thread_activity_bounded(
        trace_filename=TRACE_CPU_TPUT, trace_processor=tp
    )
    _dump(thread_activity, "thread-activity.pickle")

    thread_cluster_res = get_thread_time_and_cluster_residency_bounded(
        trace_filename=TRACE_CPU_TPUT,
        cluster_map=PIXEL9_CLUSTER_MAP,
        trace_processor=tp,
    )
    _dump(thread_cluster_res, "thread-time-cluster-residency.pickle")

    thread_freq_res = get_thread_time_and_freq_cluster_residency_bounded(
        trace_filename=TRACE_CPU_TPUT,
        cluster_map=PIXEL9_CLUSTER_MAP,
        trace_processor=tp,
    )
    _dump(thread_freq_res, "thread-time-freq-cluster-residency.pickle")

    # cpu throughput (has dependent pickles)
    cpu_tput_activity = get_cpu_throughput_activity(
        trace_filename=TRACE_CPU_TPUT, trace_processor=tp
    )
    _dump(cpu_tput_activity, "cpu-tput-activity.pickle")

    cpu_tput_max_dict = get_cpu_throughput_max_dict(
        throughput_activity=cpu_tput_activity
    )
    _dump(cpu_tput_max_dict, "cpu-tput-throughput-max-dict.pickle")

    cpu_tput_summary = get_cpu_throughput_summary(throughput_activity=cpu_tput_activity)
    _dump(cpu_tput_summary, "cpu-tput-summary.pickle")

    # comparison fixtures (depend on per_cpu_breakdown)
    comparison_freq_idle = (
        calculate_comparison_for_idle_and_frequency_breakdown_bounded(
            per_cpu_breakdown,
            per_cpu_breakdown,
            trace_A_name="Trace_A_",
            trace_B_name="Trace_B_",
        )
    )
    _dump(comparison_freq_idle, "comparison-freq-idle-breakdown.pickle")

    comparison_thread_res = get_comparison_thread_time_and_cluster_residency_bounded(
        TRACE_CPU_TPUT,
        TRACE_CPU_TPUT,
        PIXEL9_CLUSTER_MAP,
    )
    _dump(comparison_thread_res, "comparison-thread-residency.pickle")

    return "cpu-tput"


def _gen_cpu_util():
    """pixel7-youtube-cpu-util.pftrace -- utility fixtures."""
    from pyfetto.perfetto_parser.complex import (
        get_cpu_utility_activity,
        get_cpu_utility_summary,
    )
    from pyfetto.perfetto_parser.query_runner import get_trace_processor

    tp = get_trace_processor(TRACE_CPU_UTIL)

    cpu_util_activity = get_cpu_utility_activity(
        trace_filename=TRACE_CPU_UTIL,
        util_ftrace_event_list=["sched_cpu_util_cfs", "sched_cpu_util_rt"],
        util_arg_set_key_list=["cpu_util", "util"],
        trace_processor=tp,
    )
    _dump(cpu_util_activity, "cpu-util-activity.pickle")

    cpu_util_summary = get_cpu_utility_summary(utility_activity=cpu_util_activity)
    _dump(cpu_util_summary, "cpu-util-summary.pickle")

    return "cpu-util"


def _gen_sched_power():
    """pixel9-youtube-sched-power.pftrace -- power/energy fixtures."""
    from pyfetto.perfetto_parser.complex import (
        get_power_rails,
        get_raw_thread_slice_freq_energy_power_and_cluster_residency_info,
        get_thread_energy_cluster_residency_summary,
    )
    from pyfetto.perfetto_parser.query_runner import get_trace_processor

    tp = get_trace_processor(TRACE_SCHED_POWER)

    power_rails = get_power_rails(trace_filename=TRACE_SCHED_POWER, trace_processor=tp)
    _dump(power_rails, "power-rails.pickle")

    raw_slice = get_raw_thread_slice_freq_energy_power_and_cluster_residency_info(
        trace_filename=TRACE_SCHED_POWER,
        cluster_map=PIXEL9_CLUSTER_MAP,
        trace_processor=tp,
    )
    _dump(raw_slice, "thread-slice-raw-power-residency.pickle")

    thread_energy = get_thread_energy_cluster_residency_summary(
        trace_filename=TRACE_SCHED_POWER,
        cluster_map=PIXEL9_CLUSTER_MAP,
        raw_thread_slice_freq_energy_power_and_cluster_residency_info=raw_slice,
        trace_processor=tp,
    )
    _dump(thread_energy, "thread-energy-residency.pickle")

    return "sched-power"


def _gen_pmu():
    """pmu-counters.pftrace -- IPC fixture."""
    from pyfetto.perfetto_parser.complex import get_per_thread_ipc
    from pyfetto.perfetto_parser.query_runner import get_trace_processor

    tp = get_trace_processor(TRACE_PMU)

    ipc_data = get_per_thread_ipc(
        TRACE_PMU,
        PMU_CLUSTER_MAP,
        num_threads=10,
        epsilon=0.1,
        trace_processor=tp,
    )
    _dump(ipc_data, "ipc-per-thread.pickle")

    return "pmu"


def main():
    start = time.perf_counter()

    generators = [_gen_cpu_tput, _gen_cpu_util, _gen_sched_power, _gen_pmu]

    with ThreadPoolExecutor(max_workers=len(generators)) as pool:
        futures = {
            pool.submit(fn): fn.__doc__.split("--")[0].strip() for fn in generators
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                future.result()
                print(f"  [{name}] done")
            except Exception as exc:
                print(f"  [{name}] FAILED: {exc}")
                raise

    elapsed = time.perf_counter() - start
    print(f"\nDone in {elapsed:.1f}s. Pickle fixtures regenerated in {DIR_TRACE}")


if __name__ == "__main__":
    main()
