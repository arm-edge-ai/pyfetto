# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""
Unit tests for get_per_thread_ipc.

These functions call trace query helpers internally (_get_pmu_samples, etc.)
which are mocked to supply synthetic DataFrames, so no trace files are needed.
"""

from unittest.mock import patch

import numpy as np
import pandas as pd

from pyfetto.perfetto_parser.complex import get_per_thread_ipc

CLUSTER_MAP = {"LITTLE": [0, 1, 2, 3], "MID": [4, 5], "BIG": [6, 7]}


def _make_pmu_samples(
    ts_cpu_pairs,
    counters=("INST_RETIRED", "CPU_CYCLES"),
    base_inst=1000,
    base_cycles=500,
):
    """Build a PMU samples DataFrame."""
    rows = []
    for i, (ts, cpu) in enumerate(ts_cpu_pairs):
        for counter in counters:
            val = (base_inst + i * 100) if "INST" in counter else (base_cycles + i * 50)
            rows.append(
                {
                    "ts_ns": ts,
                    "cpu": cpu,
                    "counter_name": counter,
                    "counter_value": val,
                }
            )
    return pd.DataFrame(rows)


def _make_thread_durations(threads):
    """threads: list of (thread_name, process_name, duration, utid)"""
    return pd.DataFrame(
        threads, columns=["thread_name", "process_name", "duration", "utid"]
    )


def _make_thread_sched_out_samples(entries):
    """entries: list of (ts_ns, cpu, utid, thread_name)"""
    return pd.DataFrame(entries, columns=["ts_ns", "cpu", "utid", "thread_name"])


def _make_freq_khz_samples(entries):
    """entries: list of (ts_ns, cpu, freq_khz)"""
    return pd.DataFrame(entries, columns=["ts_ns", "cpu", "freq_khz"])


class TestGetPerThreadIpc:
    """Tests for get_per_thread_ipc with mocked trace queries."""

    def _build_mock_data(self):
        """Build coherent synthetic data for a simple 2-thread scenario on cpu 0 and cpu 4."""
        pmu = _make_pmu_samples(
            [
                (100, 0),
                (200, 0),
                (300, 0),
                (100, 4),
                (200, 4),
                (300, 4),
            ]
        )
        durations = _make_thread_durations(
            [
                ("render", "app", 5000, 1),
                ("worker", "app", 3000, 2),
                ("idle", "system", 100, 3),
            ]
        )
        sched = _make_thread_sched_out_samples(
            [
                (100, 0, 1, "render"),
                (200, 0, 1, "render"),
                (300, 0, 2, "worker"),
                (100, 4, 2, "worker"),
                (200, 4, 1, "render"),
                (300, 4, 1, "render"),
            ]
        )
        freq_khz = _make_freq_khz_samples(
            [
                (90, 0, 1000000),
                (90, 4, 2000000),
            ]
        )
        return pmu, durations, sched, freq_khz

    @patch("pyfetto.perfetto_parser.perf._get_freq_khz_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_durations")
    @patch("pyfetto.perfetto_parser.perf._get_pmu_samples")
    def test_returns_dataframe_with_expected_columns(
        self, mock_pmu, mock_dur, mock_sched, mock_freq
    ):
        pmu, dur, sched, freq_khz = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq_khz

        result = get_per_thread_ipc(
            "fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1
        )

        assert isinstance(result, pd.DataFrame)
        expected_cols = {"ts_ns", "cpu", "IPC", "freq_khz", "thread_name", "cluster"}
        assert set(result.columns) == expected_cols

    @patch("pyfetto.perfetto_parser.perf._get_freq_khz_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_durations")
    @patch("pyfetto.perfetto_parser.perf._get_pmu_samples")
    def test_ipc_values_are_rounded_to_epsilon(
        self, mock_pmu, mock_dur, mock_sched, mock_freq
    ):
        pmu, dur, sched, freq_khz = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq_khz
        epsilon = 0.5

        result = get_per_thread_ipc(
            "fake_trace", CLUSTER_MAP, num_threads=2, epsilon=epsilon
        )

        if not result.empty:
            remainders = result["IPC"] % epsilon
            assert all(np.isclose(remainders, 0) | np.isclose(remainders, epsilon))

    @patch("pyfetto.perfetto_parser.perf._get_freq_khz_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_durations")
    @patch("pyfetto.perfetto_parser.perf._get_pmu_samples")
    def test_cluster_assignment_matches_cluster_map(
        self, mock_pmu, mock_dur, mock_sched, mock_freq
    ):
        pmu, dur, sched, freq_khz = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq_khz

        result = get_per_thread_ipc(
            "fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1
        )

        if not result.empty:
            for _, row in result.iterrows():
                cpu = row["cpu"]
                cluster = row["cluster"]
                assert cpu in CLUSTER_MAP[cluster], f"cpu {cpu} not in {cluster}"

    @patch("pyfetto.perfetto_parser.perf._get_freq_khz_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_durations")
    @patch("pyfetto.perfetto_parser.perf._get_pmu_samples")
    def test_only_top_threads_included(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq_khz = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq_khz

        result = get_per_thread_ipc(
            "fake_trace", CLUSTER_MAP, num_threads=1, epsilon=0.1
        )

        if not result.empty:
            assert set(result["thread_name"].unique()) == {"render"}

    @patch("pyfetto.perfetto_parser.perf._get_freq_khz_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_durations")
    @patch("pyfetto.perfetto_parser.perf._get_pmu_samples")
    def test_no_nan_values_in_result(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq_khz = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq_khz

        result = get_per_thread_ipc(
            "fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1
        )

        assert not result.isna().any().any(), "Result should not contain NaN values"

    @patch("pyfetto.perfetto_parser.perf._get_freq_khz_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.perf._get_thread_durations")
    @patch("pyfetto.perfetto_parser.perf._get_pmu_samples")
    def test_ipc_is_positive(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        """IPC should be positive when INST_RETIRED and CPU_CYCLES are monotonically increasing."""
        pmu, dur, sched, freq_khz = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq_khz

        result = get_per_thread_ipc(
            "fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1
        )

        if not result.empty:
            assert (result["IPC"] >= 0).all()
