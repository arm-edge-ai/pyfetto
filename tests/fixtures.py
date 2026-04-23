"""Reusable test doubles and factories for pyfetto tests."""

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class DummyClusterMap:
    """Reusable cluster map configurations for testing."""

    standard: dict = field(default_factory=dict)
    two_cluster: dict = field(default_factory=dict)

    def __post_init__(self):
        self.standard = {"little": [0, 1, 2, 3], "mid": [4, 5, 6], "big": [7]}
        self.two_cluster = {"c1": [0], "c2": [1]}


def make_cpufreq_khz_timeline(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    """Factory for cpufreq_khz timeline DataFrames.

    Args:
        rows: List of (ts_ns, cpu, value) tuples

    Returns:
        DataFrame with ts_ns, name, cpu, value columns
    """
    return pd.DataFrame(
        [
            {"ts_ns": ts_ns, "name": "cpufreq_khz", "cpu": cpu, "value": value}
            for ts_ns, cpu, value in rows
        ]
    )


def make_cpuidle_timeline(rows: list[tuple[int, int, int]]) -> pd.DataFrame:
    """Factory for cpuidle timeline DataFrames.

    Args:
        rows: List of (ts_ns, cpu, value) tuples

    Returns:
        DataFrame with ts_ns, name, cpu, value columns
    """
    return pd.DataFrame(
        [
            {"ts_ns": ts_ns, "name": "cpuidle", "cpu": cpu, "value": value}
            for ts_ns, cpu, value in rows
        ]
    )


def make_thread_activity(rows: list[tuple[int, int]]) -> pd.DataFrame:
    """Factory for thread activity DataFrames.

    Args:
        rows: List of (upid, utid) tuples

    Returns:
        DataFrame with ts_ns, upid, utid columns
    """
    return pd.DataFrame(
        [
            {"ts_ns": i, "upid": upid, "utid": utid}
            for i, (upid, utid) in enumerate(rows)
        ]
    )


def make_freq_idle_breakdown(rows: list[tuple[str, int, float]]) -> pd.DataFrame:
    """Factory for frequency/idle breakdown DataFrames.

    Args:
        rows: List of (name, value, dur_ns) tuples
              e.g., [("cpufreq_khz", 1000, 500_000_000), ("cpuidle", 0, 300_000_000)]

    Returns:
        DataFrame with name, value, dur_ns columns
    """
    return pd.DataFrame(
        [
            {"name": name, "value": value, "dur_ns": dur_ns}
            for name, value, dur_ns in rows
        ]
    )
