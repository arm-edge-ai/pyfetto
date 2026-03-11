# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for CPU utility activity and summary."""

from pathlib import Path
import pickle

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_cpu_utility_activity,
    get_cpu_utility_summary,
)


pytestmark = pytest.mark.integration
DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE_CPU_UTIL = DIR_TRACE / "pixel7-youtube-cpu-util.pftrace"
PATH_DATA_CPU_UTIL_ACTIVITY = DIR_TRACE / "cpu-util-activity.pickle"
PATH_DATA_CPU_UTIL_SUMMARY = DIR_TRACE / "cpu-util-summary.pickle"


def test_get_cpu_utility_activity():
    with open(str(PATH_DATA_CPU_UTIL_ACTIVITY), "rb") as file:
        data_out = pickle.load(file)

    out = get_cpu_utility_activity(
        trace_filename=str(PATH_TRACE_CPU_UTIL),
        util_ftrace_event_list=["sched_cpu_util_cfs", "sched_cpu_util_rt"],
        util_arg_set_key_list=["cpu_util", "util"],
    )
    assert isinstance(out, pd.DataFrame)
    pd.testing.assert_frame_equal(out, data_out, check_dtype=False)


def test_get_cpu_utility_summary():
    with open(str(PATH_DATA_CPU_UTIL_ACTIVITY), "rb") as file:
        data_in = pickle.load(file)
    with open(str(PATH_DATA_CPU_UTIL_SUMMARY), "rb") as file:
        data_out = pickle.load(file)

    out = get_cpu_utility_summary(
        utility_activity=data_in,
    )
    assert isinstance(out, pd.DataFrame)
    pd.testing.assert_frame_equal(out, data_out, check_dtype=False)
