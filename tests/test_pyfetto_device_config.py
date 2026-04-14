# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests for device configuration parsing (build info, cluster map, freq ranges)."""

from pathlib import Path

import pytest

from pyfetto.perfetto_parser.device_config import (
    get_device_build,
    get_cluster_map,
    get_freq_ranges_mhz,
    get_freq_ranges,
)

# Mark all tests in this module as integration tests (require trace files)
pytestmark = pytest.mark.integration

TRACES_DIR = Path(__file__).parent / "traces"
NO_SYSINFO_TRACE = str(TRACES_DIR / "no-sysinfo.pftrace")
YES_SYSINFO_TRACE = str(TRACES_DIR / "yes-sysinfo.pftrace")


def test_get_device_build_pass():
    assert get_device_build(YES_SYSINFO_TRACE) == "samsung/pa1qxeea/pa1q", (
        "device fingerprint not matched"
    )


def test_get_device_build_no_sysinfo():
    assert get_device_build(NO_SYSINFO_TRACE) == "samsung/pa1qxeea/pa1q", (
        "device fingerprint not matched"
    )


def test_get_cluster_map_pass():
    assert get_cluster_map(YES_SYSINFO_TRACE) == {
        "0": [0, 1, 2, 3, 4, 5],
        "1": [6, 7],
    }, "cluster_map not matched"


def test_get_freq_ranges_pass():
    assert get_freq_ranges_mhz(YES_SYSINFO_TRACE) == [
        (384.0, 3532.8),
        (1017.6, 4473.6),
    ], "freq_ranges_mhz not matched"


def test_get_freq_ranges_wrapper_pass():
    assert get_freq_ranges(YES_SYSINFO_TRACE) == get_freq_ranges_mhz(YES_SYSINFO_TRACE)


def test_get_cluster_map_fail():
    with pytest.raises(ValueError) as err:
        get_cluster_map(NO_SYSINFO_TRACE)
    assert err.type is ValueError, "raised error not matched"


def test_get_freq_ranges_fail():
    with pytest.raises(ValueError) as err:
        get_freq_ranges(NO_SYSINFO_TRACE)
    assert err.type is ValueError, "raised error not matched"
