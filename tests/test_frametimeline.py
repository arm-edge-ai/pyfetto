# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for get_frame_duration_percentiles function."""

import pandas as pd
import pytest

from pyfetto.perfetto_parser.frametimeline import get_frame_duration_percentiles


class TestGetFrameDurationPercentiles:
    """Tests for get_frame_duration_percentiles."""

    def _make_frame_duration_df(self):
        """Build a DataFrame mimicking get_total_frame_duration_bounded output."""
        return pd.DataFrame(
            {
                "app_ts_ns": [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000],
                "app_dur_ns": [10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
                "app_end_ts_ns": [110, 220, 330, 440, 550, 660, 770, 880, 990, 1100],
                "sf_ts_ns": [110, 220, 330, 440, 550, 660, 770, 880, 990, 1100],
                "sf_dur_ns": [5, 10, 15, 20, 25, 30, 35, 40, 45, 50],
                "sf_end_ts_ns": [115, 230, 345, 460, 575, 690, 805, 920, 1035, 1150],
                "total_dur_ns": [15, 30, 45, 60, 75, 90, 105, 120, 135, 150],
            }
        )

    def test_default_percentiles(self):
        df = self._make_frame_duration_df()
        result = get_frame_duration_percentiles(df)

        assert list(result.index) == [0.5, 0.9, 0.95]
        assert set(result.columns) == {"app_dur_ns", "sf_dur_ns", "total_dur_ns"}
        assert result.loc[0.5, "app_dur_ns"] == 55.0
        assert result.loc[0.5, "sf_dur_ns"] == 27.5
        assert result.loc[0.5, "total_dur_ns"] == 82.5

    def test_custom_percentiles(self):
        df = self._make_frame_duration_df()
        result = get_frame_duration_percentiles(df, percentiles=[25, 75])

        assert list(result.index) == [0.25, 0.75]
        assert set(result.columns) == {"app_dur_ns", "sf_dur_ns", "total_dur_ns"}

    def test_excludes_non_duration_columns(self):
        df = self._make_frame_duration_df()
        result = get_frame_duration_percentiles(df)

        assert "app_ts_ns" not in result.columns
        assert "app_end_ts_ns" not in result.columns
        assert "sf_ts_ns" not in result.columns
        assert "sf_end_ts_ns" not in result.columns

    def test_empty_dataframe(self):
        df = pd.DataFrame()
        result = get_frame_duration_percentiles(df)

        assert result.empty

    def test_app_duration_only(self):
        """Works with get_app_frame_duration_bounded output shape."""
        df = pd.DataFrame(
            {
                "app_ts_ns": [100, 200, 300],
                "app_dur_ns": [10, 20, 30],
                "app_end_ts_ns": [110, 220, 330],
            }
        )
        result = get_frame_duration_percentiles(df)

        assert set(result.columns) == {"app_dur_ns"}
        assert result.loc[0.5, "app_dur_ns"] == 20.0

    def test_sf_duration_only(self):
        """Works with get_sf_frame_duration_bounded output shape."""
        df = pd.DataFrame(
            {
                "sf_ts_ns": [100, 200, 300],
                "sf_dur_ns": [5, 10, 15],
                "sf_end_ts_ns": [105, 210, 315],
            }
        )
        result = get_frame_duration_percentiles(df)

        assert set(result.columns) == {"sf_dur_ns"}
        assert result.loc[0.5, "sf_dur_ns"] == 10.0

    def test_no_duration_columns(self):
        """Returns empty DataFrame when no columns contain 'dur'."""
        df = pd.DataFrame({"ts_ns": [100, 200], "end_ts_ns": [110, 210]})
        result = get_frame_duration_percentiles(df)

        assert result.empty

    def test_invalid_percentile_negative(self):
        df = self._make_frame_duration_df()
        with pytest.raises(ValueError, match="between 0 and 100"):
            get_frame_duration_percentiles(df, percentiles=[-10, 50])

    def test_invalid_percentile_over_100(self):
        df = self._make_frame_duration_df()
        with pytest.raises(ValueError, match="between 0 and 100"):
            get_frame_duration_percentiles(df, percentiles=[50, 150])

    def test_single_row(self):
        """All percentiles equal the single value."""
        df = pd.DataFrame({"app_dur_ns": [42], "app_ts_ns": [100]})
        result = get_frame_duration_percentiles(df)

        assert result.loc[0.5, "app_dur_ns"] == 42.0
        assert result.loc[0.9, "app_dur_ns"] == 42.0
        assert result.loc[0.95, "app_dur_ns"] == 42.0

    def test_per_frame_metrics_output(self):
        """Works with get_per_frame_metrics_bounded output shape."""
        df = pd.DataFrame(
            {
                "frame_id": ["F1", "F2", "F3"],
                "display_frame_token": [1, 2, 3],
                "ts_ns": [100, 200, 300],
                "dur_ns": [10, 20, 30],
                "cpu_dur_ns": [8, 16, 24],
                "rest_dur_ns": [2, 4, 6],
                "app_vsync_delay_ns": [1, 2, 3],
                "overrun_ns": [0, 1, 2],
                "ui_time_ns": [5, 10, 15],
                "do_frame_dur_ns": [3, 6, 9],
                "draw_frame_dur_ns": [4, 8, 12],
                "cpu_time_ns": [7, 14, 21],
                "was_jank": [0, 1, 0],
                "was_slow_frame": [0, 0, 1],
                "was_big_jank": [0, 0, 0],
                "was_huge_jank": [0, 0, 0],
                "jank_type": ["No Jank", "Buffer Stuffing", "No Jank"],
                "process_name": ["app", "app", "app"],
            }
        )
        result = get_frame_duration_percentiles(df)

        expected_dur_cols = {
            "dur_ns",
            "cpu_dur_ns",
            "rest_dur_ns",
            "do_frame_dur_ns",
            "draw_frame_dur_ns",
        }
        assert set(result.columns) == expected_dur_cols
        assert "ts_ns" not in result.columns
        assert "cpu_time_ns" not in result.columns
        assert result.loc[0.5, "dur_ns"] == 20.0
        assert result.loc[0.5, "cpu_dur_ns"] == 16.0
