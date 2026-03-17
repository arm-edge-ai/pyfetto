# Copyright 2022-2024 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

from typing import Tuple, List, Dict
import logging
import math

import pandas as pd
from perfetto.trace_processor import TraceProcessor

from pyfetto.perfetto_parser.query_runner import run_query
import pyfetto.perfetto_parser.query_bank as qb


def _valid(series: pd.Series) -> bool:
    """Check if a pandas.Series contains any missing values."""
    return not series.isna().any()


def _same(series: pd.Series) -> bool:
    """[INTERNAL] Check if a `pandas.Series` has all same values.

    :series: Pandas Series to check.
    """

    return bool(series.apply(lambda v: v == series.iloc[0]).all())


def get_device_build(trace: str, trace_processor: TraceProcessor | None = None) -> str:
    """Obtain device fingerprint from perfetto trace using `machine` table.
    Can be used to provide meaningful cluster names in the future.

    :trace: Path to perfetto trace on filesystem.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace)).
    """

    df = run_query(trace, qb.machine_build_fingerprint, trace_processor=trace_processor)
    if df.empty or (not _valid(df.android_build_fingerprint)):
        raise ValueError(
            "get_device_fingerprint: provided trace does not have "
            "android_build_fingerprint"
        )
    return str(df.iloc[0].android_build_fingerprint).split(":")[0]


def get_cluster_map(
    trace: str, trace_processor: TraceProcessor | None = None
) -> Dict[str, List[int]]:
    """Obtain `cluster_map` from perfetto trace using `cpu` table. Requires
    \"linux.system_info\" in perfetto config file.

    :trace: Path to perfetto trace on filesystem.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace)).
    """

    df = run_query(trace, qb.cpu_cluster_info, trace_processor=trace_processor)
    if df.empty or not _valid(df.processor):
        raise ValueError(
            "get_cluster_map: provided trace has missing values in cpu table,"
            ' make sure config contains "linux.system_info"'
        )
    elif df.cluster_id.apply(lambda v: v == df.cluster_id.iloc[0]).all():
        logging.warning(
            "get_cluster_map: provided trace has same cluster_id for "
            "every core, generated cluster_map may not be correct"
        )

    logging.warning(
        "get_cluster_map: cluster_map obtained from trace "
        "will not have meaningful cluster names"
    )
    cluster_map: Dict[str, List[int]] = {}
    cluster_ids = df.cluster_id.unique().tolist()
    cluster_ids.sort()
    for cluster_id in cluster_ids:
        cluster_cpus = pd.Series(df.loc[(df.cluster_id == cluster_id), "cpu"])
        cluster_cpus = cluster_cpus.apply(int).to_list()
        cluster_cpus.sort()
        cluster_map[str(cluster_id)] = cluster_cpus

    return cluster_map


def get_freq_ranges(
    trace: str, trace_processor: TraceProcessor | None = None
) -> List[Tuple[int, int]]:
    """Obtain `freq_ranges` from perfetto trace using
    `cpu_available_frequencies` table. Requires \"linux.system_info\"
    in perfetto config file.

    Returns a list of (min, max) tuples in MHz, one per cluster.

    :trace: Path to perfetto trace on filesystem.
    :trace_processor: Optional TraceProcessor instance (from query_runner.get_trace_processor(trace)).
    """

    df = run_query(
        trace, qb.cpu_available_freq_by_cluster, trace_processor=trace_processor
    )
    if df.empty or (not _valid(df.cluster_id)) or (not _valid(df.freq)):
        raise ValueError(
            "get_freq_ranges: provided trace has missing values in "
            'cpu_available_frequencies table, make sure config contains "linux'
            '.system_info"'
        )
    if _same(df.cluster_id):
        logging.warning(
            "get_cluster_map: provided trace has same cluster_id for "
            "every core, generated freq_ranges may not be correct"
        )

    freq_ranges = []
    cluster_ids = df.cluster_id.unique().tolist()
    cluster_ids.sort()
    for cluster_id in cluster_ids:
        freq_scaling = pd.Series(df.loc[(df.cluster_id == cluster_id), "freq"])
        freq_max = int(freq_scaling.max())
        freq_min = int(freq_scaling.min())
        # Perfetto stores frequencies in kHz; convert to MHz to match
        # the units expected by all graph functions.
        # Use floor for min and ceil for max so the range fully covers
        # non-round OPPs (e.g. 3897600 kHz -> max 3898 MHz, not 3897).
        freq_ranges.append((math.floor(freq_min / 1000), math.ceil(freq_max / 1000)))

    return freq_ranges
