# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""CLI unit tests using typer.testing.CliRunner.

These tests exercise the CLI layer only -- no trace files are needed.
"""

from typer.testing import CliRunner
from pyfetto.cli import app

runner = CliRunner()


class TestHelp:
    def test_help_shows_app_name(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert (
            "pyfetto" in result.output.lower() or "performance" in result.output.lower()
        )

    def test_help_shows_commands(self):
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "query" in result.output
        assert "list" in result.output
        assert "graph" in result.output


class TestQueryCommand:
    def test_query_help_shows_options(self):
        result = runner.invoke(app, ["query", "--help"])
        assert result.exit_code == 0
        assert "--input" in result.output
        assert "--query" in result.output
        assert "--args" in result.output
        assert "--backend" in result.output
        assert "--output" in result.output
        assert "--confluence-table" in result.output

    def test_query_without_required_args_exits_with_error(self):
        result = runner.invoke(app, ["query"])
        assert result.exit_code != 0


class TestListCommand:
    def test_list_runs_without_error(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0

    def test_list_shows_queries(self):
        result = runner.invoke(app, ["list"])
        assert "query:" in result.output


class TestGraphCommand:
    def test_graph_runs_without_error(self):
        result = runner.invoke(app, ["graph"])
        assert result.exit_code == 0
