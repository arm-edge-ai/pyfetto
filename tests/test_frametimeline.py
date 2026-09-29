# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for frame-timeline analysis."""

import pandas as pd
import pytest

from pyfetto.perfetto_parser.frametimeline import (
    get_frame_duration_percentiles,
    get_jank_frames_per_process_bounded,
)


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


@pytest.mark.parametrize(
    ("ts_start_ns", "ts_end_ns", "expected_rows"),
    [
        (None, None, [[1, 2, 0, 3, 200 / 3], [1, 0, 1, 2, 50], [2, 2, 1, 5, 60]]),
        (200, 400, [[0, 2, 0, 2, 100], [1, 0, 0, 1, 0], [1, 2, 0, 3, 200 / 3]]),
    ],
    ids=["all-frames", "bounded-frames"],
)
def test_jank_counts_per_process(
    ts_start_ns: int | None,
    ts_end_ns: int | None,
    expected_rows: list[list[float]],
) -> None:
    """Count distinct valid frames and retain the last slice of each frame."""
    frames = pd.DataFrame(
        {
            "ts_ns": [100, 200, 210, 300, 400, 500, 600],
            "dur_ns": [10, 10, 10, 10, 10, 10, -1],
            "slice_name": ["a1", "a2", "a2", "a3", "b1", "b2", "b3"],
            "process_name": ["app_a"] * 4 + ["app_b"] * 3,
            "jank_type": [
                "No Jank",
                "No Jank",
                "App Deadline Missed",
                "App Deadline Missed",
                None,
                "Buffer Stuffing",
                "App Deadline Missed",
            ],
        }
    )
    original = frames.copy(deep=True)

    result = get_jank_frames_per_process_bounded(
        trace_filename="unused",
        df_actual_frametimeline=frames,
        ts_start_ns=ts_start_ns,
        ts_end_ns=ts_end_ns,
    ).set_index("process_name")

    expected = pd.DataFrame(
        expected_rows,
        index=pd.Index(["app_a", "app_b", "All Processes"], name="process_name"),
        columns=[
            "No Jank",
            "App Deadline Missed",
            "Buffer Stuffing",
            "Total Frames",
            "janks%",
        ],
    )
    if ts_start_ns is not None:
        expected = expected.drop(columns="Buffer Stuffing")
    pd.testing.assert_frame_equal(result, expected, check_dtype=False, check_like=True)
    pd.testing.assert_frame_equal(frames, original)


@pytest.mark.parametrize(
    ("jank_type", "expected_percentage"),
    [("No Jank", 0), (None, 0), ("App Deadline Missed", 100)],
)
def test_jank_counts_with_one_category(
    jank_type: str | None, expected_percentage: int
) -> None:
    frames = pd.DataFrame(
        {
            "ts_ns": [100, 200],
            "dur_ns": [10, 10],
            "slice_name": ["frame1", "frame2"],
            "process_name": ["app", "app"],
            "jank_type": [jank_type, jank_type],
        }
    )

    result = get_jank_frames_per_process_bounded(
        trace_filename="unused", df_actual_frametimeline=frames
    ).set_index("process_name")

    assert set(result.index) == {"app", "All Processes"}
    assert (result[jank_type or "No Jank"] == 2).all()
    assert (result["Total Frames"] == 2).all()
    assert (result["janks%"] == expected_percentage).all()
