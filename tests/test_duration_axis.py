# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Unit tests for duration axis tick formatting helpers in graphs.py."""

import math

import pytest

from pyfetto.graphs.graphs import (
    _preferred_duration_step,
    _seconds_formatter_for_duration_span,
)


# -- _preferred_duration_step ------------------------------------------------


class TestPreferredDurationStep:
    @pytest.mark.parametrize(
        "span_s, expected_step",
        [
            (10, 2),  # 10/7=1.43, next nice number is 2
            (5, 1),  # 5/7=0.71
            (50, 10),  # 50/7=7.14
            (500, 100),  # 500/7=71.4
            (0.5, 0.1),  # 0.5/7=0.071
            (0.001, 0.0002),  # 0.001/7=0.000143
            (1, 0.2),  # 1/7=0.143
            (100, 20),  # 100/7=14.3
        ],
    )
    def test_picks_nice_step(self, span_s, expected_step):
        result = _preferred_duration_step(span_s)
        assert result == pytest.approx(expected_step)

    def test_zero_span_returns_default(self):
        assert _preferred_duration_step(0) == 1.0

    def test_negative_span_returns_default(self):
        assert _preferred_duration_step(-5) == 1.0

    def test_step_always_produces_nice_labels(self):
        """Step should always be a multiple of 1, 2, 5, or 10 at some decade."""
        for span_s in [0.001, 0.01, 0.1, 0.5, 1, 3, 7, 10, 30, 60, 120, 500, 3600]:
            step = _preferred_duration_step(span_s)
            decade = 10 ** math.floor(math.log10(step))
            normalised = round(step / decade, 10)
            assert normalised in (1, 2, 5, 10), (
                f"span_s={span_s} gave step={step}, normalised={normalised}"
            )


# -- _seconds_formatter_for_duration_span ------------------------------------


class TestSecondsFormatterForDurationSpan:
    def _format(self, span_s, step_s, value):
        formatter = _seconds_formatter_for_duration_span(span_s, step_s)
        return formatter(value, 0)

    @pytest.mark.parametrize(
        "span_s, step_s, value, expected",
        [
            # Large step, no decimals
            (100, 20, 40, "40"),
            (100, 20, 0, "0"),
            # Medium step
            (10, 2, 4, "4"),
            (10, 2, 2.0, "2"),
            # Small step, more decimals
            (1, 0.2, 0.4, "0.4"),
            (0.5, 0.1, 0.3, "0.3"),
            # Very small step
            (0.001, 0.0002, 0.0004, "0.0004"),
            # Trailing zeros stripped
            (10, 2, 6.0, "6"),
        ],
    )
    def test_formats_tick_value(self, span_s, step_s, value, expected):
        assert self._format(span_s, step_s, value) == expected

    def test_fallback_without_step(self):
        """When step_s is None, falls back to span-based decimals."""
        formatter = _seconds_formatter_for_duration_span(10.0)
        assert formatter(2.5, 0) == "2.5"

        formatter = _seconds_formatter_for_duration_span(200.0)
        assert formatter(50, 0) == "50"
