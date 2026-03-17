# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Integration tests verifying CLI and Python API backends produce identical
DataFrames for every static query in the databank.

Requires ``--run-integration`` and a ``trace_processor_shell`` binary (either
via ``TRACE_PROCESSOR_SHELL`` env var or on ``PATH``).
"""

import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

import pyfetto.perfetto_parser.query_bank as qb
from pyfetto.perfetto_parser.query_runner import (
    get_trace_processor,
    run_query_using_cli_subprocess,
    run_query_using_tp_python_api,
)

_has_cli_binary = bool(
    os.environ.get("TRACE_PROCESSOR_SHELL") or shutil.which("trace_processor_shell")
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not _has_cli_binary,
        reason="trace_processor_shell binary not available; parity tests need both backends",
    ),
]

DIR_TRACE = Path(__file__).parent / "traces"
# Use a small but representative trace that has sched, cpufreq, cpuidle data.
TRACE_PATH = str(DIR_TRACE / "pixel9-youtube-sched-power.pftrace")

# Collect only queries without format placeholders (static queries).
_STATIC_QUERIES = {
    name: getattr(qb, name)
    for name in dir(qb)
    if not name.startswith("_") and isinstance(getattr(qb, name), str)
}


@pytest.fixture(scope="module")
def trace_processor():
    """Create a single TraceProcessor instance shared across all tests in this
    module to avoid repeatedly loading the trace."""
    tp = get_trace_processor(TRACE_PATH)
    yield tp


# Known deltas between CLI and Python API backends.
# These are documented here so the test suite serves as a living record
# of exactly where the two backends diverge.
#
# all_slices: CLI CSV parser double-escapes embedded quotes in string fields.
#   CLI:    pkgactive=10192:com.google.android.youtube""
#   API:    pkgactive=10192:"com.google.android.youtube"
#   Cause:  query_runner._quote_json / pd.read_csv quoting behaviour.
#   Impact: Only affects fields containing embedded double-quotes (rare).
_KNOWN_DELTAS = {
    "all_slices": "CLI CSV double-quote escaping differs from Python API for embedded quotes",
}


@pytest.mark.parametrize("query_name", sorted(_STATIC_QUERIES.keys()))
def test_backend_parity(query_name, trace_processor):
    """Both backends must return identical DataFrames for static queries."""
    if query_name in _KNOWN_DELTAS:
        pytest.xfail(_KNOWN_DELTAS[query_name])
    query_sql = _STATIC_QUERIES[query_name]

    # Python API backend
    df_python = run_query_using_tp_python_api(TRACE_PATH, query_sql, trace_processor)

    # CLI subprocess backend -- raises RuntimeError when stdout is empty
    try:
        df_cli = run_query_using_cli_subprocess(TRACE_PATH, query_sql)
    except RuntimeError:
        # CLI backend returns no output for queries with zero rows.
        # The Python API returns an empty DataFrame in that case.
        assert df_python.empty, (
            f"CLI backend returned no output but Python API returned "
            f"{len(df_python)} rows for query '{query_name}'"
        )
        return

    # Normalise differences between backends:
    # 1. CLI returns "[NULL]" as a string; Python API returns None/NaN.
    # 2. CLI reads CSV so columns with NULLs become object dtype (mixed
    #    strings and numeric), while Python API returns native types.
    # Replace "[NULL]" with pd.NA, then coerce columns to numeric where
    # possible so both frames are comparable.
    for df in (df_cli, df_python):
        df.replace({"[NULL]": pd.NA, "None": pd.NA}, inplace=True)
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.isna().sum() == df[col].isna().sum():
                df[col] = converted

    # Sort rows and reset index so ordering differences do not cause
    # false negatives.
    df_cli = df_cli.sort_values(
        by=list(df_cli.columns), na_position="last"
    ).reset_index(drop=True)
    df_python = df_python.sort_values(
        by=list(df_python.columns), na_position="last"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        df_cli,
        df_python,
        check_dtype=False,
        obj=f"CLI vs Python API for query '{query_name}'",
    )
