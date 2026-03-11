# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for CPU throughput activity and summary."""

from pathlib import Path
import pickle

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_cpu_throughput_activity,
    get_cpu_throughput_max_dict,
    get_cpu_throughput_summary,
)


pytestmark = pytest.mark.integration
DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE_CPU_TPUT = DIR_TRACE / "pixel9-youtube-cpu-tput.pftrace"
PATH_DATA_CPU_TPUT_ACTIVITY = DIR_TRACE / "cpu-tput-activity.pickle"
PATH_DATA_CPU_TPUT_THROUGHPUT_MAX_DICT = (
    DIR_TRACE / "cpu-tput-throughput-max-dict.pickle"
)
PATH_DATA_CPU_TPUT_SUMMARY = DIR_TRACE / "cpu-tput-summary.pickle"


def test_get_cpu_throughput_activity():
    with open(str(PATH_DATA_CPU_TPUT_ACTIVITY), "rb") as file:
        data_out = pickle.load(file)

    out = get_cpu_throughput_activity(
        trace_filename=str(PATH_TRACE_CPU_TPUT),
    )
    assert isinstance(out, pd.DataFrame)
    pd.testing.assert_frame_equal(out, data_out, check_dtype=False)


def test_get_cpu_throughput_max_dict():
    with open(str(PATH_DATA_CPU_TPUT_ACTIVITY), "rb") as file:
        data_in = pickle.load(file)
    with open(str(PATH_DATA_CPU_TPUT_THROUGHPUT_MAX_DICT), "rb") as file:
        data_out = pickle.load(file)

    out = get_cpu_throughput_max_dict(
        throughput_activity=data_in,
    )
    assert isinstance(out, dict) and out == data_out


def test_get_cpu_throughput_summary():
    with open(str(PATH_DATA_CPU_TPUT_ACTIVITY), "rb") as file:
        data_in = pickle.load(file)
    with open(str(PATH_DATA_CPU_TPUT_SUMMARY), "rb") as file:
        data_out = pickle.load(file)

    out = get_cpu_throughput_summary(
        throughput_activity=data_in,
    )
    assert isinstance(out, pd.DataFrame)
    pd.testing.assert_frame_equal(out, data_out, check_dtype=False)
