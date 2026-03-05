# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Tests for update_cluster_map function."""

import pytest

import pyfetto.perfetto_parser.complex as complex_module


@pytest.mark.parametrize(
    ("test_name", "cluster_map", "present_cpus", "present_clusters", "expected"),
    (
        (
            "filter_by_cpus_subset",
            {"little": [0, 1, 2, 3], "big": [4, 5]},
            [0, 1, 4],
            [],
            {"little": [0, 1], "big": [4]},
        ),
        (
            "filter_by_cpus_all_in_one_cluster",
            {"little": [0, 1, 2, 3], "big": [4, 5]},
            [0, 1, 2, 3],
            [],
            {"little": [0, 1, 2, 3]},
        ),
        (
            "filter_by_clusters",
            {"little": [0, 1], "mid": [2, 3], "big": [4, 5]},
            [],
            ["little", "big"],
            {"little": [0, 1], "big": [4, 5]},
        ),
        (
            "filter_by_single_cluster",
            {"little": [0, 1], "mid": [2, 3], "big": [4, 5]},
            [],
            ["mid"],
            {"mid": [2, 3]},
        ),
        (
            "empty_cpus_returns_empty",
            {"little": [0, 1]},
            [],
            [],
            {},
        ),
        (
            "no_matching_cpus_returns_empty",
            {"little": [0, 1], "big": [2, 3]},
            [10, 11],
            [],
            {},
        ),
        (
            "no_matching_clusters_returns_empty",
            {"little": [0, 1], "big": [2, 3]},
            [],
            ["nonexistent"],
            {},
        ),
    ),
)
def test_update_cluster_map(
    test_name: str,
    cluster_map: dict,
    present_cpus: list,
    present_clusters: list,
    expected: dict,
):
    result = complex_module.update_cluster_map(
        cluster_map,
        present_cpus=present_cpus,
        present_clusters=present_clusters,
    )
    assert dict(result) == expected
