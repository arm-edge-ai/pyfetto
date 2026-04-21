# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for offline CPU detection functionality.

Integration tests that verify get_offline_cpus() correctly identifies
CPUs that were offline during trace capture.
"""

from pathlib import Path

import pytest

import pyfetto.perfetto_parser.complex as complex_module

# Mark all tests in this module as integration tests (require trace files)
pytestmark = pytest.mark.integration

TRACES_DIR = Path(__file__).parent / "traces"

# Trace requirements:
# - ALL_ONLINE_TRACE: A trace where all CPUs have sched_slice events
# - CPU_OFFLINE_TRACE: A trace where specific CPU(s) have no sched_slice events
#
# To swap traces: update the filename and EXPECTED_OFFLINE_CPUS value below
ALL_ONLINE_TRACE = str(TRACES_DIR / "all-cpus-online.pftrace")
CPU_OFFLINE_TRACE = str(TRACES_DIR / "pixel9-cpu7-offline.pftrace")
EXPECTED_OFFLINE_CPUS = [7]  # Update this if using a different trace


class TestGetOfflineCpus:
    """Tests for get_offline_cpus function."""

    def test_all_cpus_online(self):
        """Trace with all CPUs online should return empty list."""
        result = complex_module.get_offline_cpus(ALL_ONLINE_TRACE)
        assert result == []

    def test_cpu_offline(self):
        """Trace with offline CPU(s) should return list of offline CPU IDs."""
        result = complex_module.get_offline_cpus(CPU_OFFLINE_TRACE)
        assert result == EXPECTED_OFFLINE_CPUS

    def test_with_ts_start_only(self):
        """Test with ts_start_ns parameter only."""
        # Get trace start time to use as ts_start_ns
        from pyfetto import perfetto_parser

        start_ts_ns = perfetto_parser.run_query(
            CPU_OFFLINE_TRACE, perfetto_parser.query_bank.start_ts
        ).iloc[0, 0]

        result = complex_module.get_offline_cpus(
            CPU_OFFLINE_TRACE, ts_start_ns=start_ts_ns
        )
        assert result == EXPECTED_OFFLINE_CPUS

    def test_with_ts_end_only(self):
        """Test with ts_end_ns parameter only."""
        from pyfetto import perfetto_parser

        end_ts_ns = perfetto_parser.run_query(
            CPU_OFFLINE_TRACE, perfetto_parser.query_bank.end_ts
        ).iloc[0, 0]

        result = complex_module.get_offline_cpus(CPU_OFFLINE_TRACE, ts_end_ns=end_ts_ns)
        assert result == EXPECTED_OFFLINE_CPUS

    def test_with_both_bounds(self):
        """Test with both ts_start_ns and ts_end_ns parameters."""
        from pyfetto import perfetto_parser

        start_ts_ns = perfetto_parser.run_query(
            CPU_OFFLINE_TRACE, perfetto_parser.query_bank.start_ts
        ).iloc[0, 0]
        end_ts_ns = perfetto_parser.run_query(
            CPU_OFFLINE_TRACE, perfetto_parser.query_bank.end_ts
        ).iloc[0, 0]

        result = complex_module.get_offline_cpus(
            CPU_OFFLINE_TRACE, ts_start_ns=start_ts_ns, ts_end_ns=end_ts_ns
        )
        assert result == EXPECTED_OFFLINE_CPUS

    def test_partial_time_range(self):
        """Test with a subset of the trace time range."""
        from pyfetto import perfetto_parser

        start_ts_ns = perfetto_parser.run_query(
            CPU_OFFLINE_TRACE, perfetto_parser.query_bank.start_ts
        ).iloc[0, 0]
        end_ts_ns = perfetto_parser.run_query(
            CPU_OFFLINE_TRACE, perfetto_parser.query_bank.end_ts
        ).iloc[0, 0]
        mid_ts_ns = (start_ts_ns + end_ts_ns) // 2

        # First half
        result = complex_module.get_offline_cpus(
            CPU_OFFLINE_TRACE, ts_start_ns=start_ts_ns, ts_end_ns=mid_ts_ns
        )
        assert result == EXPECTED_OFFLINE_CPUS

        # Second half
        result = complex_module.get_offline_cpus(
            CPU_OFFLINE_TRACE, ts_start_ns=mid_ts_ns, ts_end_ns=end_ts_ns
        )
        assert result == EXPECTED_OFFLINE_CPUS
