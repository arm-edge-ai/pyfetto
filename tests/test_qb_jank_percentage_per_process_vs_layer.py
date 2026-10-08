# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""Check process and layer query contracts without device-specific trace data."""

import pytest

from pyfetto.perfetto_parser import query_bank


@pytest.mark.parametrize("pattern", ["%com.example.app%", "RenderThread_%"])
def test_process_query_filters_by_owning_process(pattern: str) -> None:
    query = query_bank.jank_frames_percentage(pattern)

    assert "JOIN process AS p ON p.upid=f.upid" in query
    assert f"WHERE p.name LIKE '{pattern}'" in query
    assert "WHERE layer_name LIKE" not in query


@pytest.mark.parametrize("pattern", ["%com.example.app%", "RenderThread_%"])
def test_layer_query_filters_by_layer_name(pattern: str) -> None:
    query = query_bank.jank_frames_percentage_by_layer(pattern)

    assert "JOIN process AS p" not in query
    assert f"WHERE layer_name LIKE '{pattern}'" in query
    assert "WHERE p.name LIKE" not in query
