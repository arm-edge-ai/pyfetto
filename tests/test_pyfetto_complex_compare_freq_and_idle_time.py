# Copyright 2025 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for frequency and idle time breakdown comparison."""

import pytest
import pandas as pd

from pyfetto import perfetto_parser

NS_PER_S = 1_000_000_000

input_two_states_A = pd.DataFrame(
    [
        {"name": "cpufreq_khz", "value": 100000, "dur_ns": 11 * NS_PER_S, "cpu_id": 1},
        {"name": "cpuidle", "value": 0, "dur_ns": 9 * NS_PER_S, "cpu_id": 1},
        {"name": "cpufreq_khz", "value": 1200000, "dur_ns": 8 * NS_PER_S, "cpu_id": 2},
        {"name": "cpuidle", "value": 1, "dur_ns": 12 * NS_PER_S, "cpu_id": 2},
    ]
)

input_two_states_B = pd.DataFrame(
    [
        {"name": "cpufreq_khz", "value": 100000, "dur_ns": 7 * NS_PER_S, "cpu_id": 1},
        {"name": "cpuidle", "value": 0, "dur_ns": 13 * NS_PER_S, "cpu_id": 1},
        {"name": "cpufreq_khz", "value": 1200000, "dur_ns": 15 * NS_PER_S, "cpu_id": 2},
        {"name": "cpuidle", "value": 1, "dur_ns": 5 * NS_PER_S, "cpu_id": 2},
    ]
)

# order is important in DataFrame (sorted by A's duration)
expected_two_A_two_B_states_comparison = pd.DataFrame(
    [
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 100000,
            "dur_nsTrace_A_": 11 * NS_PER_S,
            "dur_nsTrace_B_": 7 * NS_PER_S,
            "dur_ns_diff": 4.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpuidle",
            "value": 0,
            "dur_nsTrace_A_": 9 * NS_PER_S,
            "dur_nsTrace_B_": 13 * NS_PER_S,
            "dur_ns_diff": -4.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpuidle",
            "value": 1,
            "dur_nsTrace_A_": 12 * NS_PER_S,
            "dur_nsTrace_B_": 5 * NS_PER_S,
            "dur_ns_diff": 7.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpufreq_khz",
            "value": 1200000,
            "dur_nsTrace_A_": 8 * NS_PER_S,
            "dur_nsTrace_B_": 15 * NS_PER_S,
            "dur_ns_diff": -7.0 * NS_PER_S,
        },
    ]
)

input_three_states_A = pd.DataFrame(
    [
        {"name": "cpufreq_khz", "value": 100000, "dur_ns": 11 * NS_PER_S, "cpu_id": 1},
        {"name": "cpufreq_khz", "value": 200000, "dur_ns": 10 * NS_PER_S, "cpu_id": 1},
        {"name": "cpuidle", "value": 0, "dur_ns": 9 * NS_PER_S, "cpu_id": 1},
        {"name": "cpufreq_khz", "value": 1200000, "dur_ns": 8 * NS_PER_S, "cpu_id": 2},
        {"name": "cpufreq_khz", "value": 2200000, "dur_ns": 15 * NS_PER_S, "cpu_id": 2},
        {"name": "cpuidle", "value": 1, "dur_ns": 12 * NS_PER_S, "cpu_id": 2},
    ]
)

input_three_states_B = pd.DataFrame(
    [
        {"name": "cpufreq_khz", "value": 100000, "dur_ns": 7 * NS_PER_S, "cpu_id": 1},
        {"name": "cpufreq_khz", "value": 300000, "dur_ns": 14 * NS_PER_S, "cpu_id": 1},
        {"name": "cpuidle", "value": 0, "dur_ns": 13 * NS_PER_S, "cpu_id": 1},
        {"name": "cpufreq_khz", "value": 1200000, "dur_ns": 15 * NS_PER_S, "cpu_id": 2},
        {"name": "cpuidle", "value": 0, "dur_ns": 10 * NS_PER_S, "cpu_id": 2},
        {"name": "cpuidle", "value": 1, "dur_ns": 5 * NS_PER_S, "cpu_id": 2},
    ]
)

expected_three_A_three_B_states_comparison = pd.DataFrame(
    [
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 100000,
            "dur_nsTrace_A_": 11.0 * NS_PER_S,
            "dur_nsTrace_B_": 7.0 * NS_PER_S,
            "dur_ns_diff": 4.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 200000,
            "dur_nsTrace_A_": 10.0 * NS_PER_S,
            "dur_nsTrace_B_": 0.0 * NS_PER_S,
            "dur_ns_diff": 10.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpuidle",
            "value": 0,
            "dur_nsTrace_A_": 9.0 * NS_PER_S,
            "dur_nsTrace_B_": 13.0 * NS_PER_S,
            "dur_ns_diff": -4.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 300000,
            "dur_nsTrace_A_": 0.0 * NS_PER_S,
            "dur_nsTrace_B_": 14.0 * NS_PER_S,
            "dur_ns_diff": -14.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpufreq_khz",
            "value": 2200000,
            "dur_nsTrace_A_": 15.0 * NS_PER_S,
            "dur_nsTrace_B_": 0.0 * NS_PER_S,
            "dur_ns_diff": 15.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpuidle",
            "value": 1,
            "dur_nsTrace_A_": 12.0 * NS_PER_S,
            "dur_nsTrace_B_": 5.0 * NS_PER_S,
            "dur_ns_diff": 7.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpufreq_khz",
            "value": 1200000,
            "dur_nsTrace_A_": 8.0 * NS_PER_S,
            "dur_nsTrace_B_": 15.0 * NS_PER_S,
            "dur_ns_diff": -7.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpuidle",
            "value": 0,
            "dur_nsTrace_A_": 0.0 * NS_PER_S,
            "dur_nsTrace_B_": 10.0 * NS_PER_S,
            "dur_ns_diff": -10.0 * NS_PER_S,
        },
    ]
)

expected_two_A_three_B_states_comparison = pd.DataFrame(
    [
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 100000,
            "dur_nsTrace_A_": 11.0 * NS_PER_S,
            "dur_nsTrace_B_": 7.0 * NS_PER_S,
            "dur_ns_diff": 4.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpuidle",
            "value": 0,
            "dur_nsTrace_A_": 9.0 * NS_PER_S,
            "dur_nsTrace_B_": 13.0 * NS_PER_S,
            "dur_ns_diff": -4.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 300000,
            "dur_nsTrace_A_": 0.0 * NS_PER_S,
            "dur_nsTrace_B_": 14.0 * NS_PER_S,
            "dur_ns_diff": -14.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpuidle",
            "value": 1,
            "dur_nsTrace_A_": 12.0 * NS_PER_S,
            "dur_nsTrace_B_": 5.0 * NS_PER_S,
            "dur_ns_diff": 7.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpufreq_khz",
            "value": 1200000,
            "dur_nsTrace_A_": 8.0 * NS_PER_S,
            "dur_nsTrace_B_": 15.0 * NS_PER_S,
            "dur_ns_diff": -7.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpuidle",
            "value": 0,
            "dur_nsTrace_A_": 0.0 * NS_PER_S,
            "dur_nsTrace_B_": 10.0 * NS_PER_S,
            "dur_ns_diff": -10.0 * NS_PER_S,
        },
    ]
)

expected_three_A_two_B_states_comparison = pd.DataFrame(
    [
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 100000,
            "dur_nsTrace_A_": 11.0 * NS_PER_S,
            "dur_nsTrace_B_": 7.0 * NS_PER_S,
            "dur_ns_diff": 4.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpufreq_khz",
            "value": 200000,
            "dur_nsTrace_A_": 10.0 * NS_PER_S,
            "dur_nsTrace_B_": 0.0 * NS_PER_S,
            "dur_ns_diff": 10.0 * NS_PER_S,
        },
        {
            "cpu_id": 1,
            "name": "cpuidle",
            "value": 0,
            "dur_nsTrace_A_": 9.0 * NS_PER_S,
            "dur_nsTrace_B_": 13.0 * NS_PER_S,
            "dur_ns_diff": -4.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpufreq_khz",
            "value": 2200000,
            "dur_nsTrace_A_": 15.0 * NS_PER_S,
            "dur_nsTrace_B_": 0.0 * NS_PER_S,
            "dur_ns_diff": 15.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpuidle",
            "value": 1,
            "dur_nsTrace_A_": 12.0 * NS_PER_S,
            "dur_nsTrace_B_": 5.0 * NS_PER_S,
            "dur_ns_diff": 7.0 * NS_PER_S,
        },
        {
            "cpu_id": 2,
            "name": "cpufreq_khz",
            "value": 1200000,
            "dur_nsTrace_A_": 8.0 * NS_PER_S,
            "dur_nsTrace_B_": 15.0 * NS_PER_S,
            "dur_ns_diff": -7.0 * NS_PER_S,
        },
    ]
)

# each test case is a tuple of arguments that are supplied to the testing functions
test_cases = [
    (
        input_two_states_A,
        input_two_states_B,
        expected_two_A_two_B_states_comparison,
    ),
    (
        input_three_states_A,
        input_three_states_B,
        expected_three_A_three_B_states_comparison,
    ),
    (
        input_two_states_A,
        input_three_states_B,
        expected_two_A_three_B_states_comparison,
    ),
    (
        input_three_states_A,
        input_two_states_B,
        expected_three_A_two_B_states_comparison,
    ),
]

test_names = [
    "two_A_two_B_states test",
    "three_A_three_B_states test",
    "two_A_three_B_states test",
    "three_A_two_B_states test",
]


@pytest.mark.parametrize(
    "activity_dataframe_A, activity_dataframe_B, expected_comparison_info_A_B",
    test_cases,
    ids=test_names,
)
def test_dataframes_are_equal(
    activity_dataframe_A, activity_dataframe_B, expected_comparison_info_A_B
):
    actual_comparison_info_A_B = perfetto_parser.complex.calculate_comparison_for_idle_and_frequency_breakdown_bounded(
        activity_dataframe_A,
        activity_dataframe_B,
    )

    pd.testing.assert_frame_equal(
        expected_comparison_info_A_B,
        actual_comparison_info_A_B,
        check_dtype=False,
    )
