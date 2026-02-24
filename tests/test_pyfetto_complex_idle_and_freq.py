# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

import pandas as pd
import pandas.testing as pdt
from pyfetto import perfetto_parser

BACK_FROM_IDLE_VALUE = 4294967295


def execute_and_compare_per_cpu(
    read_timeline,
    expected_activity_list,
    expected_activity_breakdown_list,
    ts_start=None,
    ts_end=None,
):
    assert len(expected_activity_list) == len(expected_activity_breakdown_list)

    cpuidle_df, cpufreq_df, suspend_df = perfetto_parser.complex.build_trace_single_dfs(
        read_timeline
    )

    ts_series = read_timeline["ts"]
    if ts_series.is_monotonic_increasing:
        raw_first_ts = int(ts_series.iloc[0])
        raw_last_ts = int(ts_series.iloc[-1])
    else:
        raw_first_ts = int(ts_series.min())
        raw_last_ts = int(ts_series.max())

    for cpu_id in range(len(expected_activity_list)):
        cpuidle_cpu = cpuidle_df[cpuidle_df.cpu == cpu_id].reset_index(drop=True)
        cpufreq_cpu = cpufreq_df[cpufreq_df.cpu == cpu_id].reset_index(drop=True)
        suspend_cpu = suspend_df[suspend_df.cpu == cpu_id].reset_index(drop=True)

        activity = perfetto_parser.complex.calculate_idle_and_freq_residency_activity_for_cpu_bounded(
            cpu_id=cpu_id,
            cpuidle_cpu=cpuidle_cpu,
            cpufreq_cpu=cpufreq_cpu,
            suspend_cpu=suspend_cpu,
            raw_trace_first_ts=raw_first_ts,
            raw_trace_last_ts=raw_last_ts,
            ts_start=ts_start,
            ts_end=ts_end,
        )
        activity_breakdown = perfetto_parser.complex.get_activity_breakdown(activity)

        pdt.assert_frame_equal(
            activity, expected_activity_list[cpu_id], check_dtype=False
        )
        pdt.assert_frame_equal(
            activity_breakdown,
            expected_activity_breakdown_list[cpu_id],
            check_dtype=False,
        )


#
# TEST basic
# Tests basic calculation of frequency duration.
#
input_basic = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
    ]
)

expected_activity_basic_cpu0 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 100.0},
    ]
)

expected_activity_breakdown_basic_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 100 / 1e9, "cpu_id": 0},
    ]
)


def test_basic():
    execute_and_compare_per_cpu(
        input_basic,
        [expected_activity_basic_cpu0],
        [expected_activity_breakdown_basic_cpu0],
    )


#
# TEST basic_ts_start_set
# Tests basic calculation with ts_start set.
#
input_basic_ts_start_set = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
    ]
)

expected_activity_basic_ts_start_set_cpu0 = pd.DataFrame(
    [
        {"ts": 140, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 60.0},
    ]
)

expected_activity_breakdown_basic_ts_start_set_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 60 / 1e9, "cpu_id": 0},
    ]
)


def test_basic_ts_start_set():
    execute_and_compare_per_cpu(
        input_basic_ts_start_set,
        [expected_activity_basic_ts_start_set_cpu0],
        [expected_activity_breakdown_basic_ts_start_set_cpu0],
        ts_start=140,
    )


#
# TEST basic_ts_start_and_ts_end_set
# Tests basic calculation with ts_start and ts_end set.
#
input_basic_ts_start_and_ts_end_set = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
    ]
)

expected_activity_basic_ts_start_and_ts_end_set_cpu0 = pd.DataFrame(
    [
        {"ts": 140, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 20.0},
    ]
)

expected_activity_breakdown_basic_ts_start_and_ts_end_set_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 20 / 1e9, "cpu_id": 0},
    ]
)


def test_basic_ts_start_and_ts_end_set():
    execute_and_compare_per_cpu(
        input_basic_ts_start_and_ts_end_set,
        [expected_activity_basic_ts_start_and_ts_end_set_cpu0],
        [expected_activity_breakdown_basic_ts_start_and_ts_end_set_cpu0],
        ts_start=140,
        ts_end=160,
    )


#
# TEST basic_ts_end_set
# Tests basic calculation with ts_end set.
#
input_basic_ts_end_set = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
    ]
)

expected_activity_basic_ts_end_set_cpu0 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 60.0},
    ]
)

expected_activity_breakdown_basic_ts_end_set_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 60 / 1e9, "cpu_id": 0},
    ]
)


def test_basic_ts_end_set():
    execute_and_compare_per_cpu(
        input_basic_ts_end_set,
        [expected_activity_basic_ts_end_set_cpu0],
        [expected_activity_breakdown_basic_ts_end_set_cpu0],
        ts_end=160,
    )


#
# TEST basic_two_cpus
# Tests basic calculation of frequency duration with two CPUs.
#
input_basic_two_cpus = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
        {"ts": 100, "name": "cpufreq", "cpu": 1, "value": 3000},
        {"ts": 200, "name": "cpufreq", "cpu": 1, "value": 4000},
    ]
)

expected_activity_basic_two_cpus_cpu0 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 100.0},
    ]
)

expected_activity_basic_two_cpus_cpu1 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 1, "value": 3000, "dur": 100.0},
    ]
)

expected_activity_breakdown_basic_two_cpus_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 100 / 1e9, "cpu_id": 0},
    ]
)

expected_activity_breakdown_basic_two_cpus_cpu1 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 3000, "dur_s": 100 / 1e9, "cpu_id": 1},
    ]
)


def test_basic_two_cpus():
    execute_and_compare_per_cpu(
        input_basic_two_cpus,
        [expected_activity_basic_two_cpus_cpu0, expected_activity_basic_two_cpus_cpu1],
        [
            expected_activity_breakdown_basic_two_cpus_cpu0,
            expected_activity_breakdown_basic_two_cpus_cpu1,
        ],
    )


#
# TEST basic_two_freqs_two_cpus
# Tests calculation of two frequency durations with two CPUs.
#
input_basic_two_freqs_two_cpus = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
        {"ts": 260, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 100, "name": "cpufreq", "cpu": 1, "value": 3000},
        {"ts": 200, "name": "cpufreq", "cpu": 1, "value": 4000},
        {"ts": 260, "name": "cpufreq", "cpu": 1, "value": 1000},
    ]
)

expected_activity_basic_two_freqs_two_cpus_cpu0 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 100.0},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000, "dur": 60.0},
    ]
)

expected_activity_basic_two_freqs_two_cpus_cpu1 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 1, "value": 3000, "dur": 100.0},
        {"ts": 200, "name": "cpufreq", "cpu": 1, "value": 4000, "dur": 60.0},
    ]
)

expected_activity_breakdown_basic_two_freqs_two_cpus_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 100 / 1e9, "cpu_id": 0},
        {"name": "cpufreq", "value": 2000, "dur_s": 60 / 1e9, "cpu_id": 0},
    ]
)

expected_activity_breakdown_basic_two_freqs_two_cpus_cpu1 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 3000, "dur_s": 100 / 1e9, "cpu_id": 1},
        {"name": "cpufreq", "value": 4000, "dur_s": 60 / 1e9, "cpu_id": 1},
    ]
)


def test_basic_two_freqs_two_cpus():
    execute_and_compare_per_cpu(
        input_basic_two_freqs_two_cpus,
        [
            expected_activity_basic_two_freqs_two_cpus_cpu0,
            expected_activity_basic_two_freqs_two_cpus_cpu1,
        ],
        [
            expected_activity_breakdown_basic_two_freqs_two_cpus_cpu0,
            expected_activity_breakdown_basic_two_freqs_two_cpus_cpu1,
        ],
    )


#
# TEST freq_into_idle
# Tests calculation of frequency duration which goes to idle.
#
input_freq_into_idle = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 150, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
    ]
)

expected_activity_freq_into_idle_cpu0 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 50.0},
        {"ts": 150, "name": "cpuidle", "cpu": 0, "value": 0, "dur": 50.0},
    ]
)


expected_activity_breakdown_freq_into_idle_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 50 / 1e9, "cpu_id": 0},
        {"name": "cpuidle", "value": 0, "dur_s": 50 / 1e9, "cpu_id": 0},
    ]
)


def test_freq_into_idle():
    execute_and_compare_per_cpu(
        input_freq_into_idle,
        [expected_activity_freq_into_idle_cpu0],
        [expected_activity_breakdown_freq_into_idle_cpu0],
    )


#
# TEST from_idle_into_freq_freq_changes_during_idle
# Tests calculation of frequency duration when starting off idle. Frequency changes during idle period.
#
input_from_idle_into_freq_freq_changes_during_idle = pd.DataFrame(
    [
        {"ts": 50, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
        {"ts": 350, "name": "cpufreq", "cpu": 0, "value": 4000},
    ]
)

expected_activity_from_idle_into_freq_freq_changes_during_idle_cpu0 = pd.DataFrame(
    [
        {"ts": 50, "name": "cpuidle", "cpu": 0, "value": 0, "dur": 100.0},
        {"ts": 150, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 50.0},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000, "dur": 150.0},
    ]
)


expected_activity_breakdown_from_idle_into_freq_freq_changes_during_idle_cpu0 = (
    pd.DataFrame(
        [
            {"name": "cpufreq", "value": 1000, "dur_s": 50 / 1e9, "cpu_id": 0},
            {"name": "cpufreq", "value": 2000, "dur_s": 150 / 1e9, "cpu_id": 0},
            {"name": "cpuidle", "value": 0, "dur_s": 100 / 1e9, "cpu_id": 0},
        ]
    )
)


def test_from_idle_into_freq_freq_changes_during_idle():
    execute_and_compare_per_cpu(
        input_from_idle_into_freq_freq_changes_during_idle,
        [expected_activity_from_idle_into_freq_freq_changes_during_idle_cpu0],
        [expected_activity_breakdown_from_idle_into_freq_freq_changes_during_idle_cpu0],
    )


#
# TEST from_idle_into_freq_infer_was_idle
# Tests calculation of frequency duration when already idle, but idle state is inferred.
# But does not include idle time.
#
input_from_idle_into_freq_infer_was_idle = pd.DataFrame(
    [
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
        {"ts": 350, "name": "cpufreq", "cpu": 0, "value": 4000},
    ]
)

expected_activity_from_idle_into_freq_infer_was_idle_cpu0 = pd.DataFrame(
    [
        {"ts": 100, "name": "cpuidle", "cpu": 0, "value": 1, "dur": 50.0},
        {"ts": 150, "name": "cpufreq", "cpu": 0, "value": 1000, "dur": 50.0},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000, "dur": 150.0},
    ]
)


expected_activity_breakdown_from_idle_into_freq_infer_was_idle_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 1000, "dur_s": 50 / 1e9, "cpu_id": 0},
        {"name": "cpufreq", "value": 2000, "dur_s": 150 / 1e9, "cpu_id": 0},
        {"name": "cpuidle", "value": 1, "dur_s": 50 / 1e9, "cpu_id": 0},
    ]
)


def test_from_idle_into_freq_infer_was_idle():
    execute_and_compare_per_cpu(
        input_from_idle_into_freq_infer_was_idle,
        [expected_activity_from_idle_into_freq_infer_was_idle_cpu0],
        [expected_activity_breakdown_from_idle_into_freq_infer_was_idle_cpu0],
    )


#
# TEST from_idle_into_freq_unknown_initial_freq
# Tests calculation of frequency duration when starting off idle. Frequency is unknown in initial period.
# Behaviour is that we just say the CPU was still idle. This will only affect very small fractions of the
# data.
#
input_from_idle_into_freq_unknown_initial_freq = pd.DataFrame(
    [
        {"ts": 50, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000},
        {"ts": 350, "name": "cpufreq", "cpu": 0, "value": 4000},
    ]
)

expected_activity_from_idle_into_freq_unknown_initial_freq_cpu0 = pd.DataFrame(
    [
        {"ts": 50, "name": "cpuidle", "cpu": 0, "value": 0, "dur": 100.0},
        {"ts": 150, "name": "cpufreq", "cpu": 0, "value": -1, "dur": 50.0},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 2000, "dur": 150.0},
    ]
)


expected_activity_breakdown_from_idle_into_freq_unknown_initial_freq_cpu0 = (
    pd.DataFrame(
        [
            {"name": "cpufreq", "value": -1, "dur_s": 50 / 1e9, "cpu_id": 0},
            {"name": "cpufreq", "value": 2000, "dur_s": 150 / 1e9, "cpu_id": 0},
            {"name": "cpuidle", "value": 0, "dur_s": 100 / 1e9, "cpu_id": 0},
        ]
    )
)


def test_from_idle_into_freq_unknown_initial_freq():
    execute_and_compare_per_cpu(
        input_from_idle_into_freq_unknown_initial_freq,
        [expected_activity_from_idle_into_freq_unknown_initial_freq_cpu0],
        [expected_activity_breakdown_from_idle_into_freq_unknown_initial_freq_cpu0],
    )


#
# TEST no_freq_info
# Makes sure we just return empty dataframes if we have no freq data.
#
input_no_freq_info = pd.DataFrame(
    [
        {"ts": 50, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
    ]
)

expected_activity_no_freq_info_cpu0 = pd.DataFrame()


expected_activity_breakdown_no_freq_info_cpu0 = pd.DataFrame()


def test_no_freq_info():
    execute_and_compare_per_cpu(
        input_no_freq_info,
        [expected_activity_no_freq_info_cpu0],
        [expected_activity_breakdown_no_freq_info_cpu0],
    )


#
# TEST longer_filtering
#
input_longer_filtering = pd.DataFrame(
    [
        {"ts": 0, "name": "cpufreq", "cpu": 0, "value": 1000},
        {"ts": 100, "name": "cpufreq", "cpu": 0, "value": 2000},
        {"ts": 200, "name": "cpufreq", "cpu": 0, "value": 3000},
        {"ts": 300, "name": "cpufreq", "cpu": 0, "value": 4000},
        {"ts": 400, "name": "cpufreq", "cpu": 0, "value": 5000},
        {"ts": 500, "name": "cpufreq", "cpu": 0, "value": 6000},
        {"ts": 600, "name": "cpufreq", "cpu": 0, "value": 7000},
        {"ts": 700, "name": "cpufreq", "cpu": 0, "value": 8000},
    ]
)

expected_activity_longer_filtering_cpu0 = pd.DataFrame(
    [
        {"ts": 300, "name": "cpufreq", "cpu": 0, "value": 4000, "dur": 100.0},
        {"ts": 400, "name": "cpufreq", "cpu": 0, "value": 5000, "dur": 100.0},
    ]
)

expected_activity_breakdown_longer_filtering_cpu0 = pd.DataFrame(
    [
        {"name": "cpufreq", "value": 4000, "dur_s": 100 / 1e9, "cpu_id": 0},
        {"name": "cpufreq", "value": 5000, "dur_s": 100 / 1e9, "cpu_id": 0},
    ]
)


def test_longer_filtering():
    execute_and_compare_per_cpu(
        input_longer_filtering,
        [expected_activity_longer_filtering_cpu0],
        [expected_activity_breakdown_longer_filtering_cpu0],
        ts_start=300,
        ts_end=500,
    )
