# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for idle/freq calculation with different starting trace conditions.

Handwritten synthetic events with invented timestamps and frequencies.
These tests complement test_pyfetto_complex_idle_and_freq.py by covering
additional starting condition permutations not tested there.
"""

import pandas as pd
import pytest

import pyfetto.perfetto_parser.complex as complex_module
from pyfetto.perfetto_parser.idle_freq import (
    UNKNOWN_FREQ_VALUE,
    _compute_per_cpu_breakdown,
    prepare_activity_breakdown_for_cores,
)

BACK_FROM_IDLE_VALUE = 4294967295.0


def calculate_activity(
    raw_trace: pd.DataFrame,
    cpu_id: int,
    ts_start_ns=None,
    ts_end_ns=None,
):
    cpuidle_df, cpufreq_khz_df, suspend_df = complex_module.build_trace_single_dfs(
        raw_trace
    )

    cpuidle_cpu = cpuidle_df[cpuidle_df.cpu == cpu_id].reset_index(drop=True)
    cpufreq_khz_cpu = cpufreq_khz_df[cpufreq_khz_df.cpu == cpu_id].reset_index(
        drop=True
    )
    suspend_cpu = suspend_df[suspend_df.cpu == cpu_id].reset_index(drop=True)

    ts_series = raw_trace["ts_ns"]
    if ts_series.is_monotonic_increasing:
        raw_first_ts = int(ts_series.iloc[0])
        raw_last_ts = int(ts_series.iloc[-1])
    else:
        raw_first_ts = int(ts_series.min())
        raw_last_ts = int(ts_series.max())

    return complex_module.calculate_idle_and_freq_residency_activity_for_cpu_bounded(
        cpu_id=cpu_id,
        cpuidle_cpu=cpuidle_cpu,
        cpufreq_khz_cpu=cpufreq_khz_cpu,
        suspend_cpu=suspend_cpu,
        trace_first_ts_ns=raw_first_ts,
        trace_last_ts_ns=raw_last_ts,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
    )


# Starting condition: freq -> idle -> back-from-idle
# Expected: No unknown frequency (freq known before any active period)
DATA_FREQ_IDLE_BACK = pd.DataFrame(
    [
        {"ts_ns": 1_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 800_000.0},
        {"ts_ns": 2_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 8_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 10_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 600_000.0},
        {"ts_ns": 11_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 18_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 20_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {"ts_ns": 25_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 400_000.0},
        {"ts_ns": 37_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 200_000.0},
        {
            "ts_ns": 50_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 53_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
    ]
)

# Starting condition: idle -> freq -> back-from-idle
# Expected: No unknown frequency (freq known before back-from-idle)
DATA_IDLE_FREQ_BACK = pd.DataFrame(
    [
        {"ts_ns": 20_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {"ts_ns": 25_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 400_000.0},
        {"ts_ns": 37_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 200_000.0},
        {
            "ts_ns": 50_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 53_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
    ]
)

# Starting condition: back-from-idle -> freq -> idle
# Expected: Some unknown frequency (freq unknown when exiting idle)
DATA_BACK_FREQ_IDLE = pd.DataFrame(
    [
        {
            "ts_ns": 1_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 2_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 200_000.0},
        {"ts_ns": 7_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 9_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 10_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 14_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 17_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 23_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 29_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 31_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 33_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
    ]
)

# Starting condition: back-from-idle -> idle -> freq
# Expected: Some unknown frequency (freq unknown during initial active period)
DATA_BACK_IDLE_FREQ = pd.DataFrame(
    [
        {
            "ts_ns": 1_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 3_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {"ts_ns": 25_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 1_000_000.0},
        {
            "ts_ns": 31_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 33_000_000, "name": "cpuidle", "cpu": 0, "value": 1.0},
        {
            "ts_ns": 37_000_000,
            "name": "cpuidle",
            "cpu": 0,
            "value": BACK_FROM_IDLE_VALUE,
        },
        {"ts_ns": 41_000_000, "name": "cpufreq_khz", "cpu": 0, "value": 800_000.0},
    ]
)


def get_unknown_freq_perc(activity_df: pd.DataFrame) -> float:
    """Calculate percentage of time at unknown frequency (-1)."""
    breakdown = complex_module.get_activity_breakdown(activity_df)
    if breakdown.empty:
        return 0.0
    unknown = breakdown[
        (breakdown["name"] == "cpufreq_khz")
        & (breakdown["value"] == UNKNOWN_FREQ_VALUE)
    ]
    if unknown.empty:
        return 0.0
    total = breakdown.dur_s.sum()
    return unknown.dur_s.iloc[0] / total * 100 if total > 0 else 0.0


@pytest.mark.parametrize(
    ("test_name", "raw_trace", "cpu_id", "expected_unknown_freq_pct"),
    (
        (
            "freq_idle_back",
            DATA_FREQ_IDLE_BACK,
            0,
            0.0,
        ),
        (
            "idle_freq_back",
            DATA_IDLE_FREQ_BACK,
            0,
            0.0,
        ),
        (
            "back_freq_idle",
            DATA_BACK_FREQ_IDLE,
            0,
            pytest.approx(3.125),  # 1 ms unknown out of a 32 ms window.
        ),
        (
            "back_idle_freq",
            DATA_BACK_IDLE_FREQ,
            0,
            pytest.approx(5.0),  # 2 ms unknown out of a 40 ms window.
        ),
    ),
)
def test_starting_trace_scenarios(
    test_name: str,
    raw_trace: pd.DataFrame,
    cpu_id: int,
    expected_unknown_freq_pct: float,
):
    """Test unknown frequency percentage for different trace starting conditions."""
    activity = calculate_activity(raw_trace, cpu_id)
    actual_unknown_pct = get_unknown_freq_perc(activity)
    assert actual_unknown_pct == expected_unknown_freq_pct


@pytest.mark.parametrize(
    ("test_name", "raw_trace", "cpu_id"),
    (
        ("freq_idle_back", DATA_FREQ_IDLE_BACK, 0),
        ("idle_freq_back", DATA_IDLE_FREQ_BACK, 0),
        ("back_freq_idle", DATA_BACK_FREQ_IDLE, 0),
        ("back_idle_freq", DATA_BACK_IDLE_FREQ, 0),
    ),
)
def test_activity_has_valid_structure(
    test_name: str,
    raw_trace: pd.DataFrame,
    cpu_id: int,
):
    """Test that activity DataFrame has expected columns and non-empty result."""
    activity = calculate_activity(raw_trace, cpu_id)
    assert not activity.empty
    assert "ts_ns" in activity.columns
    assert "name" in activity.columns
    assert "cpu" in activity.columns
    assert "value" in activity.columns
    assert "dur_ns" in activity.columns
    assert (activity["dur_ns"] >= 0).all()


class TestUnknownFreqPreserved:
    """Verify unknown freq (-1) flows through the breakdown pipeline."""

    def _get_breakdown(self, raw_trace, cpu_id=0):
        """Run the full _compute_per_cpu_breakdown for a single-CPU trace."""
        ts_start_ns = int(raw_trace["ts_ns"].min())
        ts_end_ns = int(raw_trace["ts_ns"].max())
        return _compute_per_cpu_breakdown(raw_trace, [cpu_id], ts_start_ns, ts_end_ns)

    def test_unknown_freq_preserved_in_breakdown(self):
        """back_freq_idle scenario produces unknown freq rows in breakdown."""
        result = self._get_breakdown(DATA_BACK_FREQ_IDLE)
        unknown = result[
            (result["name"] == "cpufreq_khz") & (result["value"] == UNKNOWN_FREQ_VALUE)
        ]
        assert not unknown.empty, "Unknown freq rows should be preserved"

    def test_no_unknown_when_freq_known(self):
        """freq_idle_back has no unknown freq -- still no -1 rows."""
        result = self._get_breakdown(DATA_FREQ_IDLE_BACK)
        unknown = result[
            (result["name"] == "cpufreq_khz") & (result["value"] == UNKNOWN_FREQ_VALUE)
        ]
        assert unknown.empty, "Should have no unknown freq rows"

    def test_breakdown_durations_sum_correctly(self):
        """Total duration (known + unknown) should match the trace window."""
        raw = DATA_BACK_FREQ_IDLE
        ts_start_ns = int(raw["ts_ns"].min())
        ts_end_ns = int(raw["ts_ns"].max())
        result = self._get_breakdown(raw)
        total_dur = result["dur_s"].sum()
        expected_dur = (ts_end_ns - ts_start_ns) / 1e9
        assert total_dur == pytest.approx(expected_dur, rel=1e-6)

    def test_prepare_activity_breakdown_uses_type_and_state_index(self):
        """The pivoted breakdown uses a (type, state) row multi-index."""
        result = self._get_breakdown(DATA_BACK_FREQ_IDLE)
        result["cpu_id"] = 0
        pivoted = prepare_activity_breakdown_for_cores(result, {"cluster0": [0]})
        if pivoted.empty:
            pytest.skip("Empty pivoted result")
        assert isinstance(pivoted.index, pd.MultiIndex)
        assert pivoted.index.names == ["type", "state"]

    def test_prepare_activity_breakdown_percentages_sum_to_100(self):
        """The values in the CPU column should sum to 100% when unknown freq is included."""
        result = self._get_breakdown(DATA_BACK_FREQ_IDLE)
        result["cpu_id"] = 0
        pivoted = prepare_activity_breakdown_for_cores(result, {"cluster0": [0]})
        if pivoted.empty:
            pytest.skip("Empty pivoted result")
        cpu_cols = pivoted.select_dtypes(include="number").columns
        for col in cpu_cols:
            assert pivoted[col].sum() == pytest.approx(100.0, abs=0.01)
