# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for cluster utilisation and parallelism functions.

Uses the smallest available trace (pixel9-youtube-cpu-tput, 5MB) which has
sched_switch events for all 8 CPUs.
"""

import pickle
from pathlib import Path

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import (
    get_cluster_utilisation_timeline_bounded,
    get_cluster_parallelism_bounded,
)

pytestmark = pytest.mark.integration
DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE = DIR_TRACE / "pixel9-youtube-cpu-tput.pftrace"
PATH_DATA_CLUSTER_UTIL = DIR_TRACE / "cluster-util-timeline.pickle"
PATH_DATA_PARALLELISM = DIR_TRACE / "cluster-parallelism.pickle"
PIXEL9_CLUSTER_MAP = {"A520": [0, 1, 2, 3], "A720": [4, 5, 6], "X4": [7]}


def test_get_cluster_utilisation_timeline_bounded():
    with open(str(PATH_DATA_CLUSTER_UTIL), "rb") as f:
        expected = pickle.load(f)

    result = get_cluster_utilisation_timeline_bounded(
        str(PATH_TRACE), PIXEL9_CLUSTER_MAP
    )

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)


def test_get_cluster_parallelism_bounded():
    with open(str(PATH_DATA_PARALLELISM), "rb") as f:
        expected = pickle.load(f)

    result = get_cluster_parallelism_bounded(str(PATH_TRACE), PIXEL9_CLUSTER_MAP)

    assert isinstance(result, pd.DataFrame)
    assert result.shape == expected.shape
    assert result.columns.tolist() == expected.columns.tolist()
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
