# Copyright 2025 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for thread time and cluster residency comparison."""

import numpy as np
import pandas as pd
import pytest

from pyfetto import perfetto_parser

BASIC_CLUSTER_MAP = {"c1": [0], "c2": [1]}

input_two_thread_info_A = pd.DataFrame(
    [
        {
            "pid": 1,
            "process_name": "p1",
            "thread_name": "t1",
            "tgid": 1,
            "utid": 1,
            "runtime_ms": 5000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 25.0,
            "c1": 10.0,
            "c2": 90.0,
        },
        {
            "pid": 2,
            "process_name": "p2",
            "thread_name": "t2",
            "tgid": 2,
            "utid": 2,
            "runtime_ms": 3000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 35.0,
            "c1": 60.0,
            "c2": 40.0,
        },
    ]
)


input_two_thread_info_B = pd.DataFrame(
    [
        {
            "pid": 100,
            "process_name": "p1",
            "thread_name": "t1",
            "tgid": 10,
            "utid": 100,
            "runtime_ms": 6000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 25.0,
            "c1": 10.0,
            "c2": 90.0,
        },
        {
            "pid": 200,
            "process_name": "p2",
            "thread_name": "t2",
            "tgid": 20,
            "utid": 200,
            "runtime_ms": 1000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 35.0,
            "c1": 60.0,
            "c2": 40.0,
        },
    ]
)


output_two_A_two_B_thread_info_comparison = pd.DataFrame(
    [
        {
            "process_name": "p1",
            "thread_name": "t1",
            "pid_B_": 100,
            "tgid_B_": 10,
            "utid_B_": 100,
            "runtime_ms_B_": 6000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 25.0,
            "c1_B_": 10.0,
            "c2_B_": 90.0,
            "c1runtime_ms_B_": 600.0,
            "c2runtime_ms_B_": 5400.0,
            "pid_A_": 1,
            "tgid_A_": 1,
            "utid_A_": 1,
            "runtime_ms_A_": 5000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 25.0,
            "c1_A_": 10.0,
            "c2_A_": 90.0,
            "c1runtime_ms_A_": 500.0,
            "c2runtime_ms_A_": 4500.0,
            "c1_diff": -100.0,
            "c2_diff": -900.0,
        },
        {
            "process_name": "p2",
            "thread_name": "t2",
            "pid_B_": 200,
            "tgid_B_": 20,
            "utid_B_": 200,
            "runtime_ms_B_": 1000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 35.0,
            "c1_B_": 60.0,
            "c2_B_": 40.0,
            "c1runtime_ms_B_": 600.0,
            "c2runtime_ms_B_": 400.0,
            "pid_A_": 2,
            "tgid_A_": 2,
            "utid_A_": 2,
            "runtime_ms_A_": 3000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 35.0,
            "c1_A_": 60.0,
            "c2_A_": 40.0,
            "c1runtime_ms_A_": 1800.0,
            "c2runtime_ms_A_": 1200.0,
            "c1_diff": 1200.0,
            "c2_diff": 800.0,
        },
    ]
)

input_three_thread_info_A = pd.DataFrame(
    [
        {
            "pid": 1,
            "process_name": "p1",
            "thread_name": "t1",
            "tgid": 1,
            "utid": 1,
            "runtime_ms": 5000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 25.0,
            "c1": 10.0,
            "c2": 90.0,
        },
        {
            "pid": 2,
            "process_name": "p2",
            "thread_name": "t2",
            "tgid": 2,
            "utid": 2,
            "runtime_ms": 3000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 35.0,
            "c1": 60.0,
            "c2": 40.0,
        },
        {
            "pid": 3,
            "process_name": "p3",
            "thread_name": "t3",
            "tgid": 3,
            "utid": 3,
            "runtime_ms": 7000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 35.0,
            "c1": 70.0,
            "c2": 30.0,
        },
    ]
)


input_three_thread_info_B = pd.DataFrame(
    [
        {
            "pid": 400,
            "process_name": "p4",
            "thread_name": "t4",
            "tgid": 40,
            "utid": 400,
            "runtime_ms": 6000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 25.0,
            "c1": 20.0,
            "c2": 80.0,
        },
        {
            "pid": 200,
            "process_name": "p2",
            "thread_name": "t2",
            "tgid": 20,
            "utid": 200,
            "runtime_ms": 1000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 35.0,
            "c1": 60.0,
            "c2": 40.0,
        },
        {
            "pid": 300,
            "process_name": "p3",
            "thread_name": "t3",
            "tgid": 30,
            "utid": 300,
            "runtime_ms": 11000,
            "perc_of_bounds": 100.0,
            "perc_of_cputime": 35.0,
            "c1": 70.0,
            "c2": 30.0,
        },
    ]
)

output_three_A_three_B_thread_info_comparison = pd.DataFrame(
    [
        {
            "process_name": "p1",
            "thread_name": "t1",
            "pid_A_": 1,
            "tgid_A_": 1,
            "utid_A_": 1,
            "runtime_ms_A_": 5000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 25.0,
            "c1_A_": 10.0,
            "c2_A_": 90.0,
            "c1runtime_ms_A_": 500.0,
            "c2runtime_ms_A_": 4500.0,
            "pid_B_": np.nan,
            "tgid_B_": np.nan,
            "utid_B_": np.nan,
            "runtime_ms_B_": 0.0,
            "perc_of_bounds_B_": np.nan,
            "perc_of_cputime_B_": np.nan,
            "c1_B_": 0.0,
            "c2_B_": 0.0,
            "c1runtime_ms_B_": 0.0,
            "c2runtime_ms_B_": 0.0,
            "c1_diff": 500.0,
            "c2_diff": 4500.0,
        },
        {
            "process_name": "p2",
            "thread_name": "t2",
            "pid_B_": 200,
            "tgid_B_": 20,
            "utid_B_": 200,
            "runtime_ms_B_": 1000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 35.0,
            "c1_B_": 60.0,
            "c2_B_": 40.0,
            "c1runtime_ms_B_": 600.0,
            "c2runtime_ms_B_": 400.0,
            "pid_A_": 2,
            "tgid_A_": 2,
            "utid_A_": 2,
            "runtime_ms_A_": 3000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 35.0,
            "c1_A_": 60.0,
            "c2_A_": 40.0,
            "c1runtime_ms_A_": 1800.0,
            "c2runtime_ms_A_": 1200.0,
            "c1_diff": 1200.0,
            "c2_diff": 800.0,
        },
        {
            "process_name": "p3",
            "thread_name": "t3",
            "pid_B_": 300,
            "tgid_B_": 30,
            "utid_B_": 300,
            "runtime_ms_B_": 11000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 35.0,
            "c1_B_": 70.0,
            "c2_B_": 30.0,
            "c1runtime_ms_B_": 7700.0,
            "c2runtime_ms_B_": 3300.0,
            "pid_A_": 3,
            "tgid_A_": 3,
            "utid_A_": 3,
            "runtime_ms_A_": 7000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 35.0,
            "c1_A_": 70.0,
            "c2_A_": 30.0,
            "c1runtime_ms_A_": 4900.0,
            "c2runtime_ms_A_": 2100.0,
            "c1_diff": -2800.0,
            "c2_diff": -1200.0,
        },
        {
            "process_name": "p4",
            "thread_name": "t4",
            "pid_B_": 400,
            "tgid_B_": 40,
            "utid_B_": 400,
            "runtime_ms_B_": 6000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 25.0,
            "c1_B_": 20.0,
            "c2_B_": 80.0,
            "c1runtime_ms_B_": 1200.0,
            "c2runtime_ms_B_": 4800.0,
            "pid_A_": np.nan,
            "tgid_A_": np.nan,
            "utid_A_": np.nan,
            "runtime_ms_A_": 0.0,
            "perc_of_bounds_A_": np.nan,
            "perc_of_cputime_A_": np.nan,
            "c1_A_": 0.0,
            "c2_A_": 0.0,
            "c1runtime_ms_A_": 0.0,
            "c2runtime_ms_A_": 0.0,
            "c1_diff": -1200.0,
            "c2_diff": -4800.0,
        },
    ]
)

output_two_A_three_B_thread_info_comparison = pd.DataFrame(
    [
        {
            "process_name": "p1",
            "thread_name": "t1",
            "pid_A_": 1,
            "tgid_A_": 1,
            "utid_A_": 1,
            "runtime_ms_A_": 5000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 25.0,
            "c1_A_": 10.0,
            "c2_A_": 90.0,
            "c1runtime_ms_A_": 500.0,
            "c2runtime_ms_A_": 4500.0,
            "pid_B_": np.nan,
            "tgid_B_": np.nan,
            "utid_B_": np.nan,
            "runtime_ms_B_": 0.0,
            "perc_of_bounds_B_": np.nan,
            "perc_of_cputime_B_": np.nan,
            "c1_B_": 0.0,
            "c2_B_": 0.0,
            "c1runtime_ms_B_": 0.0,
            "c2runtime_ms_B_": 0.0,
            "c1_diff": 500.0,
            "c2_diff": 4500.0,
        },
        {
            "process_name": "p2",
            "thread_name": "t2",
            "pid_B_": 200,
            "tgid_B_": 20,
            "utid_B_": 200,
            "runtime_ms_B_": 1000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 35.0,
            "c1_B_": 60.0,
            "c2_B_": 40.0,
            "c1runtime_ms_B_": 600.0,
            "c2runtime_ms_B_": 400.0,
            "pid_A_": 2,
            "tgid_A_": 2,
            "utid_A_": 2,
            "runtime_ms_A_": 3000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 35.0,
            "c1_A_": 60.0,
            "c2_A_": 40.0,
            "c1runtime_ms_A_": 1800.0,
            "c2runtime_ms_A_": 1200.0,
            "c1_diff": 1200.0,
            "c2_diff": 800.0,
        },
        {
            "process_name": "p3",
            "thread_name": "t3",
            "pid_B_": 300,
            "tgid_B_": 30,
            "utid_B_": 300,
            "runtime_ms_B_": 11000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 35.0,
            "c1_B_": 70.0,
            "c2_B_": 30.0,
            "c1runtime_ms_B_": 7700.0,
            "c2runtime_ms_B_": 3300.0,
            "pid_A_": np.nan,
            "tgid_A_": np.nan,
            "utid_A_": np.nan,
            "runtime_ms_A_": 0,
            "perc_of_bounds_A_": np.nan,
            "perc_of_cputime_A_": np.nan,
            "c1_A_": 0.0,
            "c2_A_": 0.0,
            "c1runtime_ms_A_": 0.0,
            "c2runtime_ms_A_": 0.0,
            "c1_diff": -7700.0,
            "c2_diff": -3300.0,
        },
        {
            "process_name": "p4",
            "thread_name": "t4",
            "pid_B_": 400,
            "tgid_B_": 40,
            "utid_B_": 400,
            "runtime_ms_B_": 6000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 25.0,
            "c1_B_": 20.0,
            "c2_B_": 80.0,
            "c1runtime_ms_B_": 1200.0,
            "c2runtime_ms_B_": 4800.0,
            "pid_A_": np.nan,
            "tgid_A_": np.nan,
            "utid_A_": np.nan,
            "runtime_ms_A_": 0.0,
            "perc_of_bounds_A_": np.nan,
            "perc_of_cputime_A_": np.nan,
            "c1_A_": 0.0,
            "c2_A_": 0.0,
            "c1runtime_ms_A_": 0.0,
            "c2runtime_ms_A_": 0.0,
            "c1_diff": -1200.0,
            "c2_diff": -4800.0,
        },
    ]
)

output_three_A_two_B_thread_info_comparison = pd.DataFrame(
    [
        {
            "process_name": "p1",
            "thread_name": "t1",
            "pid_A_": 1,
            "tgid_A_": 1,
            "utid_A_": 1,
            "runtime_ms_A_": 5000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 25.0,
            "c1_A_": 10.0,
            "c2_A_": 90.0,
            "c1runtime_ms_A_": 500.0,
            "c2runtime_ms_A_": 4500.0,
            "pid_B_": 100,
            "tgid_B_": 10,
            "utid_B_": 100,
            "runtime_ms_B_": 6000.0,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 25.0,
            "c1_B_": 10.0,
            "c2_B_": 90.0,
            "c1runtime_ms_B_": 600.0,
            "c2runtime_ms_B_": 5400.0,
            "c1_diff": -100.0,
            "c2_diff": -900.0,
        },
        {
            "process_name": "p2",
            "thread_name": "t2",
            "pid_B_": 200,
            "tgid_B_": 20,
            "utid_B_": 200,
            "runtime_ms_B_": 1000,
            "perc_of_bounds_B_": 100.0,
            "perc_of_cputime_B_": 35.0,
            "c1_B_": 60.0,
            "c2_B_": 40.0,
            "c1runtime_ms_B_": 600.0,
            "c2runtime_ms_B_": 400.0,
            "pid_A_": 2,
            "tgid_A_": 2,
            "utid_A_": 2,
            "runtime_ms_A_": 3000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 35.0,
            "c1_A_": 60.0,
            "c2_A_": 40.0,
            "c1runtime_ms_A_": 1800.0,
            "c2runtime_ms_A_": 1200.0,
            "c1_diff": 1200.0,
            "c2_diff": 800.0,
        },
        {
            "process_name": "p3",
            "thread_name": "t3",
            "pid_B_": np.nan,
            "tgid_B_": np.nan,
            "utid_B_": np.nan,
            "runtime_ms_B_": 0.0,
            "perc_of_bounds_B_": np.nan,
            "perc_of_cputime_B_": np.nan,
            "c1_B_": 0.0,
            "c2_B_": 0.0,
            "c1runtime_ms_B_": 0.0,
            "c2runtime_ms_B_": 0.0,
            "pid_A_": 3,
            "tgid_A_": 3,
            "utid_A_": 3,
            "runtime_ms_A_": 7000,
            "perc_of_bounds_A_": 100.0,
            "perc_of_cputime_A_": 35.0,
            "c1_A_": 70.0,
            "c2_A_": 30.0,
            "c1runtime_ms_A_": 4900.0,
            "c2runtime_ms_A_": 2100.0,
            "c1_diff": 4900.0,
            "c2_diff": 2100.0,
        },
    ]
)


# testcases are tuples of arguments: (thread info for A, thread info for B, expected output comparison)
testcases = [
    (
        input_two_thread_info_A,
        input_two_thread_info_B,
        output_two_A_two_B_thread_info_comparison,
    ),
    (
        input_three_thread_info_A,
        input_three_thread_info_B,
        output_three_A_three_B_thread_info_comparison,
    ),
    (
        input_two_thread_info_A,
        input_three_thread_info_B,
        output_two_A_three_B_thread_info_comparison,
    ),
    (
        input_three_thread_info_A,
        input_two_thread_info_B,
        output_three_A_two_B_thread_info_comparison,
    ),
]

# names corresponding to the testcases above
testnames = [
    "two A two B test",
    "three A three B test",
    "two A three B test",
    "three A two B test",
]


@pytest.mark.parametrize(
    "thread_info_A, thread_info_B, expected_comparison_info_A_B",
    testcases,
    ids=testnames,
)
def test_compare_two_trace_files_columns(
    thread_info_A, thread_info_B, expected_comparison_info_A_B
):
    trace_A_name = "_A_"
    trace_B_name = "_B_"
    columns_to_check = [
        "process_name",
        "thread_name",
        f"tgid{trace_A_name}",
        f"runtime_ms{trace_A_name}",
        f"perc_of_bounds{trace_A_name}",
        f"perc_of_cputime{trace_A_name}",
        f"tgid{trace_B_name}",
        f"runtime_ms{trace_B_name}",
        f"perc_of_bounds{trace_B_name}",
        f"perc_of_cputime{trace_B_name}",
    ]

    for cluster in BASIC_CLUSTER_MAP.keys():
        columns_to_check.extend(
            [
                f"{cluster}_diff",
                f"{cluster}runtime_ms{trace_A_name}",
                f"{cluster}runtime_ms{trace_B_name}",
            ]
        )

    comparison_info_A_B = perfetto_parser.complex.calculate_comparison_for_thread_time_and_cluster_residency_bounded(
        thread_info_A,
        thread_info_B,
        BASIC_CLUSTER_MAP,
        trace_A_name=trace_A_name,
        trace_B_name=trace_B_name,
    )

    assert all(
        [column in comparison_info_A_B.columns for column in columns_to_check]
    ), (
        f"columns not found in result: {[column for column in columns_to_check if column not in comparison_info_A_B.columns]}"
    )

    assert all(
        [column in expected_comparison_info_A_B.columns for column in columns_to_check]
    ), (
        f"columns not found in result: {[column for column in columns_to_check if column not in expected_comparison_info_A_B.columns]}"
    )


@pytest.mark.parametrize(
    "thread_info_A, thread_info_B, expected_comparison_info_A_B",
    testcases,
    ids=testnames,
)
def test_all_threads_captured(
    thread_info_A, thread_info_B, expected_comparison_info_A_B
):
    trace_A_name = "_A_"
    trace_B_name = "_B_"
    comparison_info_A_B = perfetto_parser.complex.calculate_comparison_for_thread_time_and_cluster_residency_bounded(
        thread_info_A,
        thread_info_B,
        BASIC_CLUSTER_MAP,
        trace_A_name=trace_A_name,
        trace_B_name=trace_B_name,
    )

    def get_threads(thread_info):
        return set(thread_info["process_name"] + "." + thread_info["thread_name"])

    threads_in_comparison = get_threads(comparison_info_A_B)

    expected_threads = get_threads(expected_comparison_info_A_B)

    assert expected_threads == threads_in_comparison, (
        f"Threads missing: {expected_threads - threads_in_comparison}; Extra threads: {threads_in_comparison - expected_threads}"
    )


@pytest.mark.parametrize(
    "thread_info_A, thread_info_B, expected_comparison_info_A_B",
    testcases,
    ids=testnames,
)
def test_difference_of_runtime_values(
    thread_info_A, thread_info_B, expected_comparison_info_A_B
):
    trace_A_name = "_A_"
    trace_B_name = "_B_"
    comparison_info_A_B = perfetto_parser.complex.calculate_comparison_for_thread_time_and_cluster_residency_bounded(
        thread_info_A,
        thread_info_B,
        BASIC_CLUSTER_MAP,
        trace_A_name=trace_A_name,
        trace_B_name=trace_B_name,
    )

    for cluster in BASIC_CLUSTER_MAP.keys():
        right_side = comparison_info_A_B[f"{cluster}_diff"].to_numpy()
        left_side = expected_comparison_info_A_B[f"{cluster}_diff"].to_numpy()
        result = right_side == left_side
        assert all(result), (
            f"Mismatch difference for cluster {cluster}: {result}, {right_side} - {left_side}"
        )


@pytest.mark.parametrize(
    "thread_info_A, thread_info_B, expected_comparison_info_A_B",
    testcases,
    ids=testnames,
)
def test_thread_info_values_remain_unchanged(
    thread_info_A, thread_info_B, expected_comparison_info_A_B
):
    values = ["pid", "tgid", "utid", "runtime_ms", "perc_of_bounds", "perc_of_cputime"]
    values.extend(BASIC_CLUSTER_MAP.keys())
    TRACE_NAME_A = "_A_"
    TRACE_NAME_B = "_B_"

    comparison_info_A_B = perfetto_parser.complex.calculate_comparison_for_thread_time_and_cluster_residency_bounded(
        thread_info_A,
        thread_info_B,
        BASIC_CLUSTER_MAP,
        trace_A_name=TRACE_NAME_A,
        trace_B_name=TRACE_NAME_B,
    )

    for value in values:
        for trace_name in [TRACE_NAME_A, TRACE_NAME_B]:
            right = comparison_info_A_B[f"{value}{trace_name}"].dropna().to_numpy()
            left = (
                expected_comparison_info_A_B[f"{value}{trace_name}"].dropna().to_numpy()
            )
            assert all(left == right), f"{value} values changed for trace {trace_name}"
