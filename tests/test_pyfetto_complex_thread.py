# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for thread energy and cluster residency."""

from pathlib import Path
import pickle

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_thread_energy_cluster_residency_summary,
    get_raw_thread_slice_freq_energy_power_and_cluster_residency_info,
)


pytestmark = pytest.mark.integration
DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE_TEST = DIR_TRACE / "pixel9-youtube-sched-power.pftrace"
PATH_DATA_THREAD_ENERGY_RESIDENCY = DIR_TRACE / "thread-energy-residency.pickle"
PATH_DATA_THREAD_SLICE_RAW_POWER_RESIDENCY = (
    DIR_TRACE / "thread-slice-raw-power-residency.pickle"
)
PIXEL9_CLUSTER_MAP = {"A520": [0, 1, 2, 3], "A720": [4, 5, 6], "X4": [7]}  # pixel 9


def _normalize_raw_slice_columns(df):
    """Allow local fixtures to keep the pre-rename frequency column."""
    if "freq" in df.columns and "freq_khz" not in df.columns:
        df = df.rename(columns={"freq": "freq_khz"})
    return df


@pytest.fixture(scope="module")
def raw_slice_df():
    return get_raw_thread_slice_freq_energy_power_and_cluster_residency_info(
        trace_filename=str(PATH_TRACE_TEST),
        cluster_map=PIXEL9_CLUSTER_MAP,
    )


def test_get_raw_thread_slice_freq_energy_power_and_cluster_residency_info(
    raw_slice_df,
):
    with open(str(PATH_DATA_THREAD_SLICE_RAW_POWER_RESIDENCY), "rb") as file:
        data_out = _normalize_raw_slice_columns(pickle.load(file))

    assert isinstance(raw_slice_df, pd.DataFrame)
    pd.testing.assert_frame_equal(raw_slice_df, data_out, check_dtype=False)


def test_get_thread_energy_cluster_residency_summary(raw_slice_df):
    with open(str(PATH_DATA_THREAD_ENERGY_RESIDENCY), "rb") as file:
        data_out = pickle.load(file)

    out = get_thread_energy_cluster_residency_summary(
        trace_filename=str(PATH_TRACE_TEST),
        cluster_map=PIXEL9_CLUSTER_MAP,
        raw_thread_slice_freq_energy_power_and_cluster_residency_info=raw_slice_df,
    )
    assert isinstance(out, pd.DataFrame)
    pd.testing.assert_frame_equal(out, data_out, check_dtype=False)
