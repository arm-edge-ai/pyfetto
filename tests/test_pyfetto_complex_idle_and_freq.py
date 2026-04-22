# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for idle and frequency residency activity calculation."""

import pandas as pd
import pandas.testing as pdt
import pytest

from pyfetto import perfetto_parser

BACK_FROM_IDLE_VALUE = 4294967295


def execute_and_compare_per_cpu(
    read_timeline,
    expected_activity_list,
    expected_activity_breakdown_list,
    ts_start_ns=None,
    ts_end_ns=None,
):
    assert len(expected_activity_list) == len(expected_activity_breakdown_list)

    cpuidle_df, cpufreq_khz_df, suspend_df = (
        perfetto_parser.complex.build_trace_single_dfs(read_timeline)
    )

    ts_series = read_timeline["ts_ns"]
    if ts_series.is_monotonic_increasing:
        raw_first_ts = int(ts_series.iloc[0])
        raw_last_ts = int(ts_series.iloc[-1])
    else:
        raw_first_ts = int(ts_series.min())
        raw_last_ts = int(ts_series.max())

    for cpu_id in range(len(expected_activity_list)):
        cpuidle_cpu = cpuidle_df[cpuidle_df.cpu == cpu_id].reset_index(drop=True)
        cpufreq_khz_cpu = cpufreq_khz_df[cpufreq_khz_df.cpu == cpu_id].reset_index(
            drop=True
        )
        suspend_cpu = suspend_df[suspend_df.cpu == cpu_id].reset_index(drop=True)

        activity = perfetto_parser.complex.calculate_idle_and_freq_residency_activity_for_cpu_bounded(
            cpu_id=cpu_id,
            cpuidle_cpu=cpuidle_cpu,
            cpufreq_khz_cpu=cpufreq_khz_cpu,
            suspend_cpu=suspend_cpu,
            trace_first_ts_ns=raw_first_ts,
            trace_last_ts_ns=raw_last_ts,
            ts_start_ns=ts_start_ns,
            ts_end_ns=ts_end_ns,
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


# -- Test data definitions --

INPUT_BASIC = pd.DataFrame(
    [
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
    ]
)

INPUT_BASIC_TWO_CPUS = pd.DataFrame(
    [
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 1, "value": 3000},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 1, "value": 4000},
    ]
)

INPUT_TWO_FREQS_TWO_CPUS = pd.DataFrame(
    [
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
        {"ts_ns": 260, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 1, "value": 3000},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 1, "value": 4000},
        {"ts_ns": 260, "name": "cpufreq_khz", "cpu": 1, "value": 1000},
    ]
)

INPUT_FREQ_INTO_IDLE = pd.DataFrame(
    [
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 150, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
    ]
)

INPUT_FROM_IDLE_FREQ_CHANGES_DURING_IDLE = pd.DataFrame(
    [
        {"ts_ns": 50, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
        {"ts_ns": 350, "name": "cpufreq_khz", "cpu": 0, "value": 4000},
    ]
)

INPUT_FROM_IDLE_INFER_WAS_IDLE = pd.DataFrame(
    [
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
        {"ts_ns": 350, "name": "cpufreq_khz", "cpu": 0, "value": 4000},
    ]
)

INPUT_FROM_IDLE_UNKNOWN_INITIAL_FREQ = pd.DataFrame(
    [
        {"ts_ns": 50, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts_ns": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
        {"ts_ns": 350, "name": "cpufreq_khz", "cpu": 0, "value": 4000},
    ]
)

INPUT_NO_FREQ_INFO = pd.DataFrame(
    [
        {"ts_ns": 50, "name": "cpuidle", "cpu": 0, "value": 0},
        {"ts_ns": 150, "name": "cpuidle", "cpu": 0, "value": BACK_FROM_IDLE_VALUE},
    ]
)

INPUT_LONGER_FILTERING = pd.DataFrame(
    [
        {"ts_ns": 0, "name": "cpufreq_khz", "cpu": 0, "value": 1000},
        {"ts_ns": 100, "name": "cpufreq_khz", "cpu": 0, "value": 2000},
        {"ts_ns": 200, "name": "cpufreq_khz", "cpu": 0, "value": 3000},
        {"ts_ns": 300, "name": "cpufreq_khz", "cpu": 0, "value": 4000},
        {"ts_ns": 400, "name": "cpufreq_khz", "cpu": 0, "value": 5000},
        {"ts_ns": 500, "name": "cpufreq_khz", "cpu": 0, "value": 6000},
        {"ts_ns": 600, "name": "cpufreq_khz", "cpu": 0, "value": 7000},
        {"ts_ns": 700, "name": "cpufreq_khz", "cpu": 0, "value": 8000},
    ]
)


@pytest.mark.parametrize(
    (
        "test_name",
        "input_timeline",
        "expected_activities",
        "expected_breakdowns",
        "ts_start_ns",
        "ts_end_ns",
    ),
    (
        (
            "basic",
            INPUT_BASIC,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 100.0,
                        }
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        }
                    ]
                )
            ],
            None,
            None,
        ),
        (
            "basic_ts_start_set",
            INPUT_BASIC,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 140,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 60.0,
                        }
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 60 / 1e9,
                            "cpu_id": 0,
                        }
                    ]
                )
            ],
            140,
            None,
        ),
        (
            "basic_ts_start_and_ts_end_set",
            INPUT_BASIC,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 140,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 20.0,
                        }
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 20 / 1e9,
                            "cpu_id": 0,
                        }
                    ]
                )
            ],
            140,
            160,
        ),
        (
            "basic_ts_end_set",
            INPUT_BASIC,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 60.0,
                        }
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 60 / 1e9,
                            "cpu_id": 0,
                        }
                    ]
                )
            ],
            None,
            160,
        ),
        (
            "basic_two_cpus",
            INPUT_BASIC_TWO_CPUS,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 100.0,
                        }
                    ]
                ),
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 1,
                            "value": 3000,
                            "dur_ns": 100.0,
                        }
                    ]
                ),
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        }
                    ]
                ),
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 3000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 1,
                        }
                    ]
                ),
            ],
            None,
            None,
        ),
        (
            "basic_two_freqs_two_cpus",
            INPUT_TWO_FREQS_TWO_CPUS,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 100.0,
                        },
                        {
                            "ts_ns": 200,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 2000,
                            "dur_ns": 60.0,
                        },
                    ]
                ),
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 1,
                            "value": 3000,
                            "dur_ns": 100.0,
                        },
                        {
                            "ts_ns": 200,
                            "name": "cpufreq_khz",
                            "cpu": 1,
                            "value": 4000,
                            "dur_ns": 60.0,
                        },
                    ]
                ),
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpufreq_khz",
                            "value": 2000,
                            "dur_s": 60 / 1e9,
                            "cpu_id": 0,
                        },
                    ]
                ),
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 3000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 1,
                        },
                        {
                            "name": "cpufreq_khz",
                            "value": 4000,
                            "dur_s": 60 / 1e9,
                            "cpu_id": 1,
                        },
                    ]
                ),
            ],
            None,
            None,
        ),
        (
            "freq_into_idle",
            INPUT_FREQ_INTO_IDLE,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 50.0,
                        },
                        {
                            "ts_ns": 150,
                            "name": "cpuidle",
                            "cpu": 0,
                            "value": 0,
                            "dur_ns": 50.0,
                        },
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 50 / 1e9,
                            "cpu_id": 0,
                        },
                        {"name": "cpuidle", "value": 0, "dur_s": 50 / 1e9, "cpu_id": 0},
                    ]
                )
            ],
            None,
            None,
        ),
        (
            "from_idle_freq_changes_during_idle",
            INPUT_FROM_IDLE_FREQ_CHANGES_DURING_IDLE,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 50,
                            "name": "cpuidle",
                            "cpu": 0,
                            "value": 0,
                            "dur_ns": 100.0,
                        },
                        {
                            "ts_ns": 150,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 50.0,
                        },
                        {
                            "ts_ns": 200,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 2000,
                            "dur_ns": 150.0,
                        },
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 50 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpufreq_khz",
                            "value": 2000,
                            "dur_s": 150 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpuidle",
                            "value": 0,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        },
                    ]
                )
            ],
            None,
            None,
        ),
        (
            "from_idle_infer_was_idle",
            INPUT_FROM_IDLE_INFER_WAS_IDLE,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 100,
                            "name": "cpuidle",
                            "cpu": 0,
                            "value": 1,
                            "dur_ns": 50.0,
                        },
                        {
                            "ts_ns": 150,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 1000,
                            "dur_ns": 50.0,
                        },
                        {
                            "ts_ns": 200,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 2000,
                            "dur_ns": 150.0,
                        },
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 1000,
                            "dur_s": 50 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpufreq_khz",
                            "value": 2000,
                            "dur_s": 150 / 1e9,
                            "cpu_id": 0,
                        },
                        {"name": "cpuidle", "value": 1, "dur_s": 50 / 1e9, "cpu_id": 0},
                    ]
                )
            ],
            None,
            None,
        ),
        (
            "from_idle_unknown_initial_freq",
            INPUT_FROM_IDLE_UNKNOWN_INITIAL_FREQ,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 50,
                            "name": "cpuidle",
                            "cpu": 0,
                            "value": 0,
                            "dur_ns": 100.0,
                        },
                        {
                            "ts_ns": 150,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": -1,
                            "dur_ns": 50.0,
                        },
                        {
                            "ts_ns": 200,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 2000,
                            "dur_ns": 150.0,
                        },
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": -1,
                            "dur_s": 50 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpufreq_khz",
                            "value": 2000,
                            "dur_s": 150 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpuidle",
                            "value": 0,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        },
                    ]
                )
            ],
            None,
            None,
        ),
        (
            "no_freq_info",
            INPUT_NO_FREQ_INFO,
            [pd.DataFrame()],
            [pd.DataFrame()],
            None,
            None,
        ),
        (
            "longer_filtering",
            INPUT_LONGER_FILTERING,
            [
                pd.DataFrame(
                    [
                        {
                            "ts_ns": 300,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 4000,
                            "dur_ns": 100.0,
                        },
                        {
                            "ts_ns": 400,
                            "name": "cpufreq_khz",
                            "cpu": 0,
                            "value": 5000,
                            "dur_ns": 100.0,
                        },
                    ]
                )
            ],
            [
                pd.DataFrame(
                    [
                        {
                            "name": "cpufreq_khz",
                            "value": 4000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        },
                        {
                            "name": "cpufreq_khz",
                            "value": 5000,
                            "dur_s": 100 / 1e9,
                            "cpu_id": 0,
                        },
                    ]
                )
            ],
            300,
            500,
        ),
    ),
)
def test_idle_and_freq_residency(
    test_name,
    input_timeline,
    expected_activities,
    expected_breakdowns,
    ts_start_ns,
    ts_end_ns,
):
    execute_and_compare_per_cpu(
        input_timeline,
        expected_activities,
        expected_breakdowns,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
    )
