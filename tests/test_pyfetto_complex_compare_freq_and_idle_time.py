# Copyright 2025 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for frequency and idle time breakdown comparison."""

import pytest
import pandas as pd

from pyfetto import perfetto_parser
from pyfetto.perfetto_parser.idle_freq import _rename_cpufreq_to_cpufreq_khz

input_two_states_A = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {"name": "cpufreq", "value": 100000, "dur_s": 11, "cpu_id": 1},
            {"name": "cpuidle", "value": 0, "dur_s": 9, "cpu_id": 1},
            {"name": "cpufreq", "value": 1200000, "dur_s": 8, "cpu_id": 2},
            {"name": "cpuidle", "value": 1, "dur_s": 12, "cpu_id": 2},
        ]
    )
)

input_two_states_B = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {"name": "cpufreq", "value": 100000, "dur_s": 7, "cpu_id": 1},
            {"name": "cpuidle", "value": 0, "dur_s": 13, "cpu_id": 1},
            {"name": "cpufreq", "value": 1200000, "dur_s": 15, "cpu_id": 2},
            {"name": "cpuidle", "value": 1, "dur_s": 5, "cpu_id": 2},
        ]
    )
)

# order is important in DataFrame (sorted by A's duration)
expected_two_A_two_B_states_comparison = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 100000,
                "dur_sTrace_A_": 11,
                "dur_sTrace_B_": 7,
                "dur_s_diff": 4.0,
            },
            {
                "cpu_id": 1,
                "name": "cpuidle",
                "value": 0,
                "dur_sTrace_A_": 9,
                "dur_sTrace_B_": 13,
                "dur_s_diff": -4.0,
            },
            {
                "cpu_id": 2,
                "name": "cpuidle",
                "value": 1,
                "dur_sTrace_A_": 12,
                "dur_sTrace_B_": 5,
                "dur_s_diff": 7.0,
            },
            {
                "cpu_id": 2,
                "name": "cpufreq",
                "value": 1200000,
                "dur_sTrace_A_": 8,
                "dur_sTrace_B_": 15,
                "dur_s_diff": -7.0,
            },
        ]
    )
)

input_three_states_A = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {"name": "cpufreq", "value": 100000, "dur_s": 11, "cpu_id": 1},
            {"name": "cpufreq", "value": 200000, "dur_s": 10, "cpu_id": 1},
            {"name": "cpuidle", "value": 0, "dur_s": 9, "cpu_id": 1},
            {"name": "cpufreq", "value": 1200000, "dur_s": 8, "cpu_id": 2},
            {"name": "cpufreq", "value": 2200000, "dur_s": 15, "cpu_id": 2},
            {"name": "cpuidle", "value": 1, "dur_s": 12, "cpu_id": 2},
        ]
    )
)

input_three_states_B = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {"name": "cpufreq", "value": 100000, "dur_s": 7, "cpu_id": 1},
            {"name": "cpufreq", "value": 300000, "dur_s": 14, "cpu_id": 1},
            {"name": "cpuidle", "value": 0, "dur_s": 13, "cpu_id": 1},
            {"name": "cpufreq", "value": 1200000, "dur_s": 15, "cpu_id": 2},
            {"name": "cpuidle", "value": 0, "dur_s": 10, "cpu_id": 2},
            {"name": "cpuidle", "value": 1, "dur_s": 5, "cpu_id": 2},
        ]
    )
)

expected_three_A_three_B_states_comparison = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 100000,
                "dur_sTrace_A_": 11.0,
                "dur_sTrace_B_": 7.0,
                "dur_s_diff": 4.0,
            },
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 200000,
                "dur_sTrace_A_": 10.0,
                "dur_sTrace_B_": 0.0,
                "dur_s_diff": 10.0,
            },
            {
                "cpu_id": 1,
                "name": "cpuidle",
                "value": 0,
                "dur_sTrace_A_": 9.0,
                "dur_sTrace_B_": 13.0,
                "dur_s_diff": -4.0,
            },
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 300000,
                "dur_sTrace_A_": 0.0,
                "dur_sTrace_B_": 14.0,
                "dur_s_diff": -14.0,
            },
            {
                "cpu_id": 2,
                "name": "cpufreq",
                "value": 2200000,
                "dur_sTrace_A_": 15.0,
                "dur_sTrace_B_": 0.0,
                "dur_s_diff": 15.0,
            },
            {
                "cpu_id": 2,
                "name": "cpuidle",
                "value": 1,
                "dur_sTrace_A_": 12.0,
                "dur_sTrace_B_": 5.0,
                "dur_s_diff": 7.0,
            },
            {
                "cpu_id": 2,
                "name": "cpufreq",
                "value": 1200000,
                "dur_sTrace_A_": 8.0,
                "dur_sTrace_B_": 15.0,
                "dur_s_diff": -7.0,
            },
            {
                "cpu_id": 2,
                "name": "cpuidle",
                "value": 0,
                "dur_sTrace_A_": 0.0,
                "dur_sTrace_B_": 10.0,
                "dur_s_diff": -10.0,
            },
        ]
    )
)

expected_two_A_three_B_states_comparison = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 100000,
                "dur_sTrace_A_": 11.0,
                "dur_sTrace_B_": 7.0,
                "dur_s_diff": 4.0,
            },
            {
                "cpu_id": 1,
                "name": "cpuidle",
                "value": 0,
                "dur_sTrace_A_": 9.0,
                "dur_sTrace_B_": 13.0,
                "dur_s_diff": -4.0,
            },
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 300000,
                "dur_sTrace_A_": 0.0,
                "dur_sTrace_B_": 14.0,
                "dur_s_diff": -14.0,
            },
            {
                "cpu_id": 2,
                "name": "cpuidle",
                "value": 1,
                "dur_sTrace_A_": 12.0,
                "dur_sTrace_B_": 5.0,
                "dur_s_diff": 7.0,
            },
            {
                "cpu_id": 2,
                "name": "cpufreq",
                "value": 1200000,
                "dur_sTrace_A_": 8.0,
                "dur_sTrace_B_": 15.0,
                "dur_s_diff": -7.0,
            },
            {
                "cpu_id": 2,
                "name": "cpuidle",
                "value": 0,
                "dur_sTrace_A_": 0.0,
                "dur_sTrace_B_": 10.0,
                "dur_s_diff": -10.0,
            },
        ]
    )
)

expected_three_A_two_B_states_comparison = _rename_cpufreq_to_cpufreq_khz(
    pd.DataFrame(
        [
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 100000,
                "dur_sTrace_A_": 11.0,
                "dur_sTrace_B_": 7.0,
                "dur_s_diff": 4.0,
            },
            {
                "cpu_id": 1,
                "name": "cpufreq",
                "value": 200000,
                "dur_sTrace_A_": 10.0,
                "dur_sTrace_B_": 0.0,
                "dur_s_diff": 10.0,
            },
            {
                "cpu_id": 1,
                "name": "cpuidle",
                "value": 0,
                "dur_sTrace_A_": 9.0,
                "dur_sTrace_B_": 13.0,
                "dur_s_diff": -4.0,
            },
            {
                "cpu_id": 2,
                "name": "cpufreq",
                "value": 2200000,
                "dur_sTrace_A_": 15.0,
                "dur_sTrace_B_": 0.0,
                "dur_s_diff": 15.0,
            },
            {
                "cpu_id": 2,
                "name": "cpuidle",
                "value": 1,
                "dur_sTrace_A_": 12.0,
                "dur_sTrace_B_": 5.0,
                "dur_s_diff": 7.0,
            },
            {
                "cpu_id": 2,
                "name": "cpufreq",
                "value": 1200000,
                "dur_sTrace_A_": 8.0,
                "dur_sTrace_B_": 15.0,
                "dur_s_diff": -7.0,
            },
        ]
    )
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
