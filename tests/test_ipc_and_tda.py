# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""
Unit tests for get_per_thread_ipc and get_tda_data.

These functions call trace query helpers internally (_get_pmu_samples, etc.)
which are mocked to supply synthetic DataFrames, so no trace files are needed.
"""

from collections import defaultdict
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from pyfetto.perfetto_parser.complex import (
    get_per_thread_ipc,
    get_tda_data,
)

CLUSTER_MAP = {"LITTLE": [0, 1, 2, 3], "MID": [4, 5], "BIG": [6, 7]}

# -- Shared synthetic data builders --

def _make_pmu_samples(ts_cpu_pairs, counters=("INST_RETIRED", "CPU_CYCLES"), base_inst=1000, base_cycles=500):
    """Build a PMU samples DataFrame.
    ts_cpu_pairs: list of (ts, cpu) tuples.  Each pair generates one row per counter.
    """
    rows = []
    for i, (ts, cpu) in enumerate(ts_cpu_pairs):
        for counter in counters:
            val = (base_inst + i * 100) if "INST" in counter else (base_cycles + i * 50)
            rows.append({"ts": ts, "cpu": cpu, "counter_name": counter, "counter_value": val})
    return pd.DataFrame(rows)


def _make_thread_durations(threads):
    """threads: list of (thread_name, process_name, duration, utid)"""
    return pd.DataFrame(threads, columns=["thread_name", "process_name", "duration", "utid"])


def _make_thread_sched_out_samples(entries):
    """entries: list of (ts, cpu, utid, thread_name)"""
    return pd.DataFrame(entries, columns=["ts", "cpu", "utid", "thread_name"])


def _make_freq_samples(entries):
    """entries: list of (ts, cpu, freq)"""
    return pd.DataFrame(entries, columns=["ts", "cpu", "freq"])


# ============================================================
# Tests for get_per_thread_ipc
# ============================================================

class TestGetPerThreadIpc:
    """Tests for get_per_thread_ipc with mocked trace queries."""

    def _build_mock_data(self):
        """Build coherent synthetic data for a simple 2-thread scenario on cpu 0 and cpu 4."""
        pmu = _make_pmu_samples([
            (100, 0), (200, 0), (300, 0),
            (100, 4), (200, 4), (300, 4),
        ])
        durations = _make_thread_durations([
            ("render", "app", 5000, 1),
            ("worker", "app", 3000, 2),
            ("idle", "system", 100, 3),
        ])
        sched = _make_thread_sched_out_samples([
            (100, 0, 1, "render"),
            (200, 0, 1, "render"),
            (300, 0, 2, "worker"),
            (100, 4, 2, "worker"),
            (200, 4, 1, "render"),
            (300, 4, 1, "render"),
        ])
        freq = _make_freq_samples([
            (90, 0, 1000000),
            (90, 4, 2000000),
        ])
        return pmu, durations, sched, freq

    @patch("pyfetto.perfetto_parser.complex._get_freq_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_returns_dataframe_with_expected_columns(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq

        result = get_per_thread_ipc("fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1)

        assert isinstance(result, pd.DataFrame)
        expected_cols = {"ts", "cpu", "IPC", "freq", "thread_name", "cluster"}
        assert set(result.columns) == expected_cols

    @patch("pyfetto.perfetto_parser.complex._get_freq_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_ipc_values_are_rounded_to_epsilon(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq
        epsilon = 0.5

        result = get_per_thread_ipc("fake_trace", CLUSTER_MAP, num_threads=2, epsilon=epsilon)

        if not result.empty:
            # All IPC values should be multiples of epsilon
            remainders = result["IPC"] % epsilon
            assert all(np.isclose(remainders, 0) | np.isclose(remainders, epsilon))

    @patch("pyfetto.perfetto_parser.complex._get_freq_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_cluster_assignment_matches_cluster_map(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq

        result = get_per_thread_ipc("fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1)

        if not result.empty:
            for _, row in result.iterrows():
                cpu = row["cpu"]
                cluster = row["cluster"]
                assert cpu in CLUSTER_MAP[cluster], f"cpu {cpu} not in {cluster}"

    @patch("pyfetto.perfetto_parser.complex._get_freq_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_only_top_threads_included(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq

        result = get_per_thread_ipc("fake_trace", CLUSTER_MAP, num_threads=1, epsilon=0.1)

        if not result.empty:
            # Only "render" (highest duration=5000) should remain
            assert set(result["thread_name"].unique()) == {"render"}

    @patch("pyfetto.perfetto_parser.complex._get_freq_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_no_nan_values_in_result(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        pmu, dur, sched, freq = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq

        result = get_per_thread_ipc("fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1)

        assert not result.isna().any().any(), "Result should not contain NaN values"

    @patch("pyfetto.perfetto_parser.complex._get_freq_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_ipc_is_positive(self, mock_pmu, mock_dur, mock_sched, mock_freq):
        """IPC should be positive when INST_RETIRED and CPU_CYCLES are monotonically increasing."""
        pmu, dur, sched, freq = self._build_mock_data()
        mock_pmu.return_value = pmu
        mock_dur.return_value = dur
        mock_sched.return_value = sched
        mock_freq.return_value = freq

        result = get_per_thread_ipc("fake_trace", CLUSTER_MAP, num_threads=2, epsilon=0.1)

        if not result.empty:
            assert (result["IPC"] >= 0).all()


# ============================================================
# Tests for get_tda_data
# ============================================================

# Tensor G4 (Pixel 9) cluster config
PIXEL9_CLUSTER_MAP = {"LITTLE": [0, 1, 2, 3], "MID": [4, 5, 6], "BIG": [7]}
PIXEL9_CLUSTER_SLOTS = {"LITTLE": 4, "MID": 8, "BIG": 8}

# Stage 1 PMU counters
STAGE1_COUNTERS = [
    "STALL_SLOT_FRONTEND", "STALL_SLOT_BACKEND", "STALL_SLOT",
    "STALL_FRONTEND_FLUSH", "CPU_CYCLES", "OP_RETIRED", "OP_SPEC",
]

# Stage 2 frontend PMU counters
STAGE2_FE_COUNTERS = [
    "STALL_FRONTEND", "STALL_FRONTEND_CPUBOUND", "STALL_FRONTEND_MEMBOUND",
    "STALL_FRONTEND_FLOW", "STALL_FRONTEND_FLUSH",
    "STALL_FRONTEND_MEM", "STALL_FRONTEND_L1I", "STALL_FRONTEND_TLB",
]

# Stage 2 backend PMU counters
STAGE2_BE_COUNTERS = [
    "STALL_BACKEND", "STALL_BACKEND_CPUBOUND", "STALL_BACKEND_MEMBOUND",
    "STALL_BACKEND_RENAME",
    "STALL_BACKEND_L1D", "STALL_BACKEND_MEM",
    "STALL_BACKEND_ST", "STALL_BACKEND_TLB",
]


def _make_tda_pmu_samples(ts_cpu_pairs, counters, base_value=1000):
    """Build PMU samples for TDA stages."""
    rows = []
    for i, (ts, cpu) in enumerate(ts_cpu_pairs):
        for counter in counters:
            rows.append({
                "ts": ts, "cpu": cpu,
                "counter_name": counter,
                "counter_value": base_value + i * 100,
            })
    return pd.DataFrame(rows)


def _make_stage1_pmu_samples_realistic(ts_cpu_pairs):
    """Build stage1 PMU samples satisfying STALL_SLOT = STALL_SLOT_FRONTEND + STALL_SLOT_BACKEND.

    Two samples per CPU are needed so that diffs produce meaningful deltas.
    Counter values are cumulative (monotonically increasing) -- the diff logic
    computes deltas per CPU.

    Target deltas per CPU:
      STALL_SLOT_FRONTEND=100, STALL_SLOT_BACKEND=200, STALL_SLOT=300,
      STALL_FRONTEND_FLUSH=10, CPU_CYCLES=1000, OP_RETIRED=500, OP_SPEC=600
    """
    counter_base = {
        "STALL_SLOT_FRONTEND": 1000,
        "STALL_SLOT_BACKEND": 2000,
        "STALL_SLOT": 3000,
        "STALL_FRONTEND_FLUSH": 100,
        "CPU_CYCLES": 10000,
        "OP_RETIRED": 5000,
        "OP_SPEC": 6000,
    }
    counter_delta = {
        "STALL_SLOT_FRONTEND": 100,
        "STALL_SLOT_BACKEND": 200,
        "STALL_SLOT": 300,  # = 100 + 200
        "STALL_FRONTEND_FLUSH": 10,
        "CPU_CYCLES": 1000,
        "OP_RETIRED": 500,
        "OP_SPEC": 600,
    }
    rows = []
    # Track cumulative value per cpu
    cpu_sample_count = {}
    for ts, cpu in ts_cpu_pairs:
        n = cpu_sample_count.get(cpu, 0)
        for counter, base in counter_base.items():
            rows.append({
                "ts": ts, "cpu": cpu,
                "counter_name": counter,
                "counter_value": base + n * counter_delta[counter],
            })
        cpu_sample_count[cpu] = n + 1
    return pd.DataFrame(rows)


class TestGetTdaData:
    """Tests for get_tda_data with mocked trace queries."""

    def _build_stage_data(self, counters, base_value=1000):
        """Build synthetic trace query results for a single TDA stage."""
        ts_cpu = [(100, 0), (200, 0), (300, 0), (100, 4), (200, 4), (300, 4)]
        pmu = _make_tda_pmu_samples(ts_cpu, counters, base_value)
        durations = _make_thread_durations([
            ("render", "app", 5000, 1),
            ("worker", "app", 3000, 2),
            ("idle", "system", 100, 3),
        ])
        sched = _make_thread_sched_out_samples([
            (100, 0, 1, "render"), (200, 0, 1, "render"), (300, 0, 2, "worker"),
            (100, 4, 2, "worker"), (200, 4, 1, "render"), (300, 4, 1, "render"),
        ])
        return pmu, durations, sched

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_returns_nested_dict_structure(self, mock_pmu, mock_dur, mock_sched):
        s1_pmu, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        # 3 calls to each: stage1, stage2_frontend, stage2_backend
        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1_trace", "s2fe_trace", "s2be_trace",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=2,
        )

        assert isinstance(result, defaultdict)

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_has_entries_for_top_threads_and_all_clusters(self, mock_pmu, mock_dur, mock_sched):
        s1_pmu, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1", "s2fe", "s2be",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=2,
        )

        # Top 2 threads by duration: "render" (5000) and "worker" (3000)
        for thread in ["render", "worker"]:
            assert thread in result, f"Missing thread {thread}"
            for cluster in PIXEL9_CLUSTER_MAP:
                assert cluster in result[thread], f"Missing cluster {cluster} for {thread}"

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_stage1_categories_present(self, mock_pmu, mock_dur, mock_sched):
        s1_pmu, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1", "s2fe", "s2be",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=2,
        )

        # Stage 1 categories should exist at root level
        stage1_categories = {"frontend_bound", "backend_bound", "bad_speculation", "retiring"}
        for thread in ["render", "worker"]:
            for cluster in PIXEL9_CLUSTER_MAP:
                root_children = result[thread][cluster]["root"]["children"]
                for cat in stage1_categories:
                    assert cat in root_children, (
                        f"Missing stage1 category {cat} for {thread}/{cluster}"
                    )

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_stage2_frontend_subcategories_present(self, mock_pmu, mock_dur, mock_sched):
        s1_pmu, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1", "s2fe", "s2be",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=2,
        )

        for thread in ["render", "worker"]:
            for cluster in PIXEL9_CLUSTER_MAP:
                fe = result[thread][cluster]["root"]["children"]["frontend_bound"]
                fe_children = fe["children"]
                assert "frontend_core_bound" in fe_children
                assert "frontend_mem_bound" in fe_children

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_stage2_backend_subcategories_present(self, mock_pmu, mock_dur, mock_sched):
        s1_pmu, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1", "s2fe", "s2be",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=2,
        )

        for thread in ["render", "worker"]:
            for cluster in PIXEL9_CLUSTER_MAP:
                be = result[thread][cluster]["root"]["children"]["backend_bound"]
                be_children = be["children"]
                assert "backend_core_bound" in be_children
                assert "backend_mem_bound" in be_children

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_stage1_percentages_sum_to_100(self, mock_pmu, mock_dur, mock_sched):
        """Stage 1 categories (frontend, backend, bad_spec, retiring) should sum to ~100%.

        This requires realistic PMU data where STALL_SLOT = STALL_SLOT_FRONTEND + STALL_SLOT_BACKEND.
        """
        ts_cpu = [(100, 0), (200, 0), (300, 0), (100, 4), (200, 4), (300, 4)]
        s1_pmu = _make_stage1_pmu_samples_realistic(ts_cpu)
        _, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1", "s2fe", "s2be",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=2,
        )

        for thread in ["render", "worker"]:
            for cluster in PIXEL9_CLUSTER_MAP:
                root = result[thread][cluster]["root"]["children"]
                cats = ["frontend_bound", "backend_bound", "bad_speculation", "retiring"]
                values = [
                    root[cat]["pct_of_parent"]
                    for cat in cats
                    if "pct_of_parent" in root[cat]
                ]
                if not values:
                    continue
                total = sum(values)
                # Clusters with no PMU data get all-zero percentages (cpu_cycles==0 branch)
                if total == 0:
                    continue
                assert abs(total - 100) < 0.01, (
                    f"Stage 1 sum for {thread}/{cluster} = {total}, expected 100"
                )

    @patch("pyfetto.perfetto_parser.complex._get_thread_sched_out_samples")
    @patch("pyfetto.perfetto_parser.complex._get_thread_durations")
    @patch("pyfetto.perfetto_parser.complex._get_pmu_samples")
    def test_num_threads_controls_output(self, mock_pmu, mock_dur, mock_sched):
        s1_pmu, s1_dur, s1_sched = self._build_stage_data(STAGE1_COUNTERS)
        s2fe_pmu, s2fe_dur, s2fe_sched = self._build_stage_data(STAGE2_FE_COUNTERS)
        s2be_pmu, s2be_dur, s2be_sched = self._build_stage_data(STAGE2_BE_COUNTERS)

        mock_pmu.side_effect = [s1_pmu, s2fe_pmu, s2be_pmu]
        mock_dur.side_effect = [s1_dur, s2fe_dur, s2be_dur]
        mock_sched.side_effect = [s1_sched, s2fe_sched, s2be_sched]

        result = get_tda_data(
            "s1", "s2fe", "s2be",
            PIXEL9_CLUSTER_MAP, PIXEL9_CLUSTER_SLOTS, num_threads=1,
        )

        # Only the top thread "render" should be in the tree
        assert "render" in result
        # "worker" should still exist as a key (defaultdict) but shouldn't have stage1 data
        # populated through apply_stage -- check it has no root children with pct_of_parent
        if "worker" in result:
            for cluster in PIXEL9_CLUSTER_MAP:
                root = result["worker"][cluster]["root"]
                # If it was initialised, root has pct_of_parent=100 from initialise_data_tree
                # but only for threads in top_threads
                children = root.get("children", {})
                has_data = any(
                    "pct_of_parent" in children.get(cat, {})
                    for cat in ["frontend_bound", "backend_bound"]
                )
                # worker shouldn't have been initialised since num_threads=1
                assert not has_data
