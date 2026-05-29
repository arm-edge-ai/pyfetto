# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for cpu_idle same-state transition handling in _compute_cluster_utilisation."""

import logging

import pandas as pd

from pyfetto.perfetto_parser.cluster import _compute_cluster_utilisation
from pyfetto.perfetto_parser.utils import BACK_FROM_IDLE_VALUE

CLUSTER_MAP = {"little": [0]}
WAKE = BACK_FROM_IDLE_VALUE
C1 = 1


def _make_cpuidle_df(values, ts_step=1_000_000):
    """Build a minimal cpu_idle DataFrame for a single CPU."""
    return pd.DataFrame(
        {
            "ts_ns": [i * ts_step for i in range(len(values))],
            "name": "cpuidle",
            "cpu": 0,
            "value": values,
        }
    )


class TestCpuIdleSameStateTransitions:
    """Verify that same-state cpu_idle events are treated as no-ops."""

    def test_active_to_active_no_double_count(self):
        """Consecutive BACK_FROM_IDLE events must not inflate active_cores."""
        # idle -> wake -> wake (duplicate) -> idle -> wake
        df = _make_cpuidle_df([C1, WAKE, WAKE, C1, WAKE])
        result = _compute_cluster_utilisation(
            df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
        )
        assert (result.active_cores <= 1).all(), (
            "active_cores exceeded 1 due to duplicate BACK_FROM_IDLE event"
        )
        assert (result.active_cores >= 0).all()

    def test_same_idle_state_no_spurious_change(self):
        """Repeated same idle state must not change active_cores."""
        # wake -> idle(C1) -> idle(C1 again) -> wake
        df = _make_cpuidle_df([WAKE, C1, C1, WAKE])
        result = _compute_cluster_utilisation(
            df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
        )
        assert (result.active_cores <= 1).all()
        assert (result.active_cores >= 0).all()

    def test_active_to_active_warns(self, caplog):
        """Consecutive BACK_FROM_IDLE events should emit a warning."""
        df = _make_cpuidle_df([C1, WAKE, WAKE, C1])
        with caplog.at_level(logging.WARNING):
            _compute_cluster_utilisation(
                df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
            )
        assert any(
            "Active-to-active cpu_idle transition" in msg for msg in caplog.messages
        )

    def test_same_idle_state_warns(self, caplog):
        """Repeated same idle state should emit a warning."""
        df = _make_cpuidle_df([WAKE, C1, C1, WAKE])
        with caplog.at_level(logging.WARNING):
            _compute_cluster_utilisation(
                df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
            )
        assert any(
            "Same idle-state cpu_idle transition" in msg for msg in caplog.messages
        )

    def test_normal_alternating_no_warning(self, caplog):
        """Clean alternating idle/wake pattern should not warn."""
        df = _make_cpuidle_df([C1, WAKE, C1, WAKE])
        with caplog.at_level(logging.WARNING):
            _compute_cluster_utilisation(
                df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
            )
        assert not any(
            "same" in msg.lower() or "Active-to-active" in msg
            for msg in caplog.messages
        )


class TestCpuIdleUtilisationValues:
    """Verify instant_utilisation correctness for the cpu_idle path."""

    def test_simple_idle_wake_cycle(self):
        """Single idle/wake cycle: starts idle, wakes, idles, wakes."""
        df = _make_cpuidle_df([C1, WAKE, C1, WAKE])
        result = _compute_cluster_utilisation(
            df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
        )
        cores = result.active_cores.tolist()
        # starts idle(0), wakes(1), idles(0), wakes(1)
        assert cores == [0, 1, 0, 1]

    def test_idle_to_deeper_idle(self):
        """Transition from one idle state to a deeper one stays idle."""
        C2 = 2
        # wake -> C1 -> C2 -> wake
        df = _make_cpuidle_df([WAKE, C1, C2, WAKE])
        result = _compute_cluster_utilisation(
            df, CLUSTER_MAP, ts_start_ns=None, ts_end_ns=None, use_sched=False
        )
        cores = result.active_cores.tolist()
        # starts active(1), idles(0), stays idle(0), wakes(1)
        assert cores == [1, 0, 0, 1]
