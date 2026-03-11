# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for power rails data extraction and computation."""

import pickle
from pathlib import Path

import pytest
import pandas as pd

from pyfetto.perfetto_parser.complex import get_power_rails


DIR_TRACE = Path(__file__).parent / "traces"
PATH_TRACE_POWER = DIR_TRACE / "pixel9-youtube-sched-power.pftrace"
PATH_DATA_POWER_RAILS = DIR_TRACE / "power-rails.pickle"


def _make_mock_run_query(rails_data):
    """Create a mock run_query that returns counter_track_names data.

    rails_data: dict mapping rail name to list of (ts, value) tuples.
    Values use realistic types: ts as int64 (nanoseconds), value as float64
    (cumulative energy in microwatt-seconds).
    """
    all_names = list(rails_data.keys()) + ["cpu_frequency", "cpu_idle"]

    def mock_run_query(trace_filename, query_name, trace_processor=None):
        if query_name == "counter_track_names":
            return pd.DataFrame({"name": all_names})
        raise ValueError(f"Unexpected query: {query_name}")

    return mock_run_query


def _make_mock_run_query_with_args(rails_data):
    """Create a mock run_query_with_args that returns per-rail energy data."""

    def mock_run_query_with_args(
        trace_filename, query_name, trace_processor=None, **kwargs
    ):
        if query_name == "energy_rail_by_name":
            rail_name = kwargs["rail_name"]
            if rail_name in rails_data:
                rows = [
                    {"ts": ts, "name": rail_name, "value": float(val)}
                    for ts, val in rails_data[rail_name]
                ]
                return pd.DataFrame(rows)
            return pd.DataFrame(columns=["ts", "name", "value"])
        raise ValueError(f"Unexpected query: {query_name}")

    return mock_run_query_with_args


class TestGetPowerRails:
    def test_single_rail(self, monkeypatch):
        """Basic power computation: power = energy_diff(uWs) / time_diff(ns) converted to watts."""
        # Two energy samples: diff = 2_000_000 uWs over 1_000_000_000 ns = 2.0 W
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 14152071693.0),
                (1410291410000000, 14154071693.0),  # +2_000_000 uWs over 1e9 ns
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert isinstance(result, pd.DataFrame)
        assert "power.rails.cpu.little" in result.columns
        assert result.index.name == "ts"
        assert result.index.dtype == "int64"
        assert len(result) == 1  # first row dropped due to diff NaN
        assert result["power.rails.cpu.little"].iloc[0] == pytest.approx(2.0)

    def test_multiple_rails_with_different_timestamps(self, monkeypatch):
        """Multiple rails with non-overlapping timestamps produce NaN in the merged result."""
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 0.0),
                (1410291410000000, 1_000_000.0),  # 1W
            ],
            "power.rails.gpu": [
                (1410290410000000, 0.0),
                (1410290910000000, 1_500_000.0),  # 3W (over 0.5s)
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert list(result.columns) == ["power.rails.cpu.little", "power.rails.gpu"]
        # Different timestamps means NaN where rails don't overlap
        assert result.isna().any().any()

    def test_multiple_rails_same_timestamps(self, monkeypatch):
        """Multiple rails with matching timestamps produce no NaN."""
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 0.0),
                (1410291410000000, 1_000_000.0),  # 1W
            ],
            "power.rails.gpu": [
                (1410290410000000, 0.0),
                (1410291410000000, 3_000_000.0),  # 3W
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert list(result.columns) == ["power.rails.cpu.little", "power.rails.gpu"]
        assert result["power.rails.cpu.little"].iloc[0] == pytest.approx(1.0)
        assert result["power.rails.gpu"].iloc[0] == pytest.approx(3.0)
        assert not result.isna().any().any()

    def test_non_power_rails_excluded(self, monkeypatch):
        """Counters not starting with 'power.' are excluded."""
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 0.0),
                (1410291410000000, 1_000_000.0),
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert "cpu_frequency" not in result.columns
        assert "cpu_idle" not in result.columns

    def test_zero_timediff_produces_no_row(self, monkeypatch):
        """Duplicate timestamps (zero time diff) should be dropped."""
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 0.0),
                (1410290410000000, 1_000_000.0),  # same ts -> zero timediff
                (1410291410000000, 3_000_000.0),  # valid
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        # First row: NaN from diff, dropped. Second row: zero timediff, dropped.
        # Third row: valid (diff from row 1->2: energy=2_000_000, time=1e9 ns -> 2W)
        assert len(result) == 1
        assert result["power.rails.cpu.little"].iloc[0] == pytest.approx(2.0)

    def test_empty_trace_returns_empty_dataframe(self, monkeypatch):
        """A trace with no power rails returns an empty DataFrame."""

        def mock_run_query(trace_filename, query_name, trace_processor=None):
            if query_name == "counter_track_names":
                return pd.DataFrame({"name": ["cpu_frequency", "cpu_idle"]})
            raise ValueError(f"Unexpected query: {query_name}")

        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            mock_run_query,
        )

        result = get_power_rails("dummy.pftrace")

        assert isinstance(result, pd.DataFrame)
        assert result.empty

    def test_multiple_samples_power_values(self, monkeypatch):
        """Verify power computation across several samples with realistic values."""
        # Energy increments: 1M, 2M, 3M uWs each over 1s intervals -> 1W, 2W, 3W
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 14152071693.0),
                (1410291410000000, 14153071693.0),
                (1410292410000000, 14155071693.0),
                (1410293410000000, 14158071693.0),
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert len(result) == 3
        expected_powers = [1.0, 2.0, 3.0]
        for i, expected in enumerate(expected_powers):
            assert result["power.rails.cpu.little"].iloc[i] == pytest.approx(expected)

    def test_index_is_sorted_by_timestamp(self, monkeypatch):
        """Result DataFrame index (ts) should be sorted."""
        rails_data = {
            "power.rails.cpu.little": [
                (1410290410000000, 0.0),
                (1410292410000000, 2_000_000.0),
                (1410291410000000, 1_000_000.0),
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert result.index.is_monotonic_increasing

    def test_columns_are_sorted_alphabetically(self, monkeypatch):
        """Output columns should be sorted alphabetically."""
        rails_data = {
            "power.rails.gpu": [
                (1410290410000000, 0.0),
                (1410291410000000, 1_000_000.0),
            ],
            "power.rails.cpu.little": [
                (1410290410000000, 0.0),
                (1410291410000000, 1_000_000.0),
            ],
            "power.rails.ddr.a": [
                (1410290410000000, 0.0),
                (1410291410000000, 1_000_000.0),
            ],
        }
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query",
            _make_mock_run_query(rails_data),
        )
        monkeypatch.setattr(
            "pyfetto.perfetto_parser.complex.run_query_with_args",
            _make_mock_run_query_with_args(rails_data),
        )

        result = get_power_rails("dummy.pftrace")

        assert list(result.columns) == sorted(result.columns)


@pytest.mark.integration
def test_get_power_rails_integration():
    with open(str(PATH_DATA_POWER_RAILS), "rb") as f:
        expected = pickle.load(f)

    result = get_power_rails(str(PATH_TRACE_POWER))

    assert isinstance(result, pd.DataFrame)
    assert result.index.name == "ts"
    assert result.index.dtype == "int64"
    assert all(result.dtypes == "float64")
    assert result.columns.tolist() == expected.columns.tolist()
    assert result.shape == expected.shape
    pd.testing.assert_frame_equal(result, expected, check_dtype=False)
