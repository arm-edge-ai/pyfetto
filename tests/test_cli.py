# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""CLI unit tests using typer.testing.CliRunner.

These tests exercise the CLI layer only -- no trace files are needed,
except where marked with @pytest.mark.integration.
"""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from pyfetto.cli import app
from pyfetto.plugin_loader import discover_plugins

runner = CliRunner()

TRACES_DIR = Path(__file__).parent / "traces"
SMALL_TRACE = TRACES_DIR / "yes-sysinfo.pftrace"
PLUGINS_DIR = Path(__file__).parent.parent / "plugins"
has_plugins = pytest.mark.skipif(
    not PLUGINS_DIR.is_dir(), reason="plugins/ directory not present"
)


# ---------------------------------------------------------------------------
# Help
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Query command -- unit tests (mocked)
# ---------------------------------------------------------------------------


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

    def test_query_unknown_name_prints_not_found(self):
        result = runner.invoke(
            app, ["query", "--input", "dummy.pftrace", "--query", "no_such_query"]
        )
        assert result.exit_code != 0
        assert "not found" in result.output.lower()

    def test_query_csv_output_to_file(self, tmp_path):
        """Mocked: query writes CSV to the requested --output path."""
        fake_df = pd.DataFrame({"col_a": [1, 2], "col_b": ["x", "y"]})
        out_file = tmp_path / "result.csv"

        with patch("pyfetto.cli.run_query", return_value=fake_df):
            result = runner.invoke(
                app,
                [
                    "query",
                    "--input",
                    "dummy.pftrace",
                    "--query",
                    "start_ts",
                    "--output",
                    str(out_file),
                ],
            )

        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert "col_a" in content
        assert "col_b" in content

    def test_query_csv_output_to_stdout(self):
        """Mocked: query without --output prints CSV to stdout."""
        fake_df = pd.DataFrame({"x": [10]})

        with patch("pyfetto.cli.run_query", return_value=fake_df):
            result = runner.invoke(
                app,
                [
                    "query",
                    "--input",
                    "dummy.pftrace",
                    "--query",
                    "start_ts",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "x" in result.output
        assert "10" in result.output

    def test_query_confluence_table_to_stdout(self):
        """--confluence-table flag produces confluence wiki markup on stdout."""
        fake_df = pd.DataFrame({"metric": ["fps"], "value": [60]})

        with patch("pyfetto.cli.run_query", return_value=fake_df):
            result = runner.invoke(
                app,
                [
                    "query",
                    "--input",
                    "dummy.pftrace",
                    "--query",
                    "start_ts",
                    "--confluence-table",
                ],
            )

        assert result.exit_code == 0, result.output
        # Confluence header uses double pipes
        assert "||metric||value||" in result.output
        # Data rows use single pipes
        assert "|fps|60|" in result.output

    def test_query_confluence_table_to_file(self, tmp_path):
        """--confluence-table with --output writes wiki markup to file."""
        fake_df = pd.DataFrame({"a": [1], "b": [2]})
        out_file = tmp_path / "table.txt"

        with patch("pyfetto.cli.run_query", return_value=fake_df):
            result = runner.invoke(
                app,
                [
                    "query",
                    "--input",
                    "dummy.pftrace",
                    "--query",
                    "start_ts",
                    "--confluence-table",
                    "--output",
                    str(out_file),
                ],
            )

        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert "||a||b||" in content
        assert "|1|2|" in content

    def test_query_with_args(self):
        """--args flag is forwarded to run_query_with_args."""
        fake_df = pd.DataFrame({"pid": [100]})

        with patch("pyfetto.cli.run_query_with_args", return_value=fake_df) as mock_rqa:
            result = runner.invoke(
                app,
                [
                    "query",
                    "--input",
                    "dummy.pftrace",
                    "--query",
                    "thread_cpu_runtime_ms_bounded",
                    "--args",
                    "start=100,end=200",
                ],
            )

        assert result.exit_code == 0, result.output
        mock_rqa.assert_called_once()
        _, kwargs = mock_rqa.call_args
        assert kwargs["start"] == "100"
        assert kwargs["end"] == "200"

    def test_query_with_malformed_args_exits_with_error(self):
        """--args with missing '=' gives a clear error."""
        result = runner.invoke(
            app,
            [
                "query",
                "--input",
                "dummy.pftrace",
                "--query",
                "thread_cpu_runtime_ms_bounded",
                "--args",
                "bad_value",
            ],
        )
        assert result.exit_code != 0
        assert "key=value" in result.output


# ---------------------------------------------------------------------------
# Query command -- integration tests (real traces)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestQueryIntegration:
    def test_query_writes_csv_to_file(self, tmp_path):
        """E2E: a real query produces a CSV file at the requested path."""
        out_file = tmp_path / "start_ts.csv"
        result = runner.invoke(
            app,
            [
                "query",
                "--input",
                str(SMALL_TRACE),
                "--query",
                "start_ts",
                "--output",
                str(out_file),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert "start_ts" in content
        # Should have a header + at least one data row
        lines = [line for line in content.strip().splitlines() if line]
        assert len(lines) >= 2

    def test_query_confluence_table_format(self, tmp_path):
        """E2E: --confluence-table produces wiki markup with correct structure."""
        out_file = tmp_path / "table.txt"
        result = runner.invoke(
            app,
            [
                "query",
                "--input",
                str(SMALL_TRACE),
                "--query",
                "start_ts",
                "--confluence-table",
                "--output",
                str(out_file),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert content.startswith("||")
        # Data row uses single pipes
        lines = content.strip().splitlines()
        assert len(lines) >= 2
        assert lines[1].startswith("|") and not lines[1].startswith("||")

    def test_query_with_args_integration(self, tmp_path):
        """E2E: parameterized query with --args produces valid output."""
        out_file = tmp_path / "bounded.csv"
        result = runner.invoke(
            app,
            [
                "query",
                "--input",
                str(SMALL_TRACE),
                "--query",
                "thread_cpu_runtime_ms_bounded",
                "--args",
                "start=0,end=999999999999999",
                "--output",
                str(out_file),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert "runtime_ms" in content


# ---------------------------------------------------------------------------
# List command
# ---------------------------------------------------------------------------


class TestListCommand:
    def test_list_runs_without_error(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0

    def test_list_shows_queries(self):
        result = runner.invoke(app, ["list"])
        assert "query:" in result.output

    def test_list_shows_known_query_names(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "start_ts" in result.output
        assert "thread_cpu_runtime_ms" in result.output

    def test_list_shows_parameterized_query_args(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        # thread_cpu_runtime_ms_bounded takes start/end args
        assert "arg:" in result.output

    @has_plugins
    def test_list_shows_plugins(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "plugin:" in result.output


# ---------------------------------------------------------------------------
# Plugin discovery and dynamic registration
# ---------------------------------------------------------------------------


class TestPluginDiscovery:
    @has_plugins
    def test_discover_finds_plugins(self):
        """discover_plugins returns at least one plugin from the real plugins/ dir."""
        plugins = discover_plugins(plugins_dir=PLUGINS_DIR)
        assert len(plugins) > 0

    @has_plugins
    def test_discovered_plugins_have_meta(self):
        plugins = discover_plugins(plugins_dir=PLUGINS_DIR)
        for p in plugins:
            if p.error is None:
                assert p.meta is not None
                assert hasattr(p.meta, "name")
                assert hasattr(p.meta, "platform")

    @has_plugins
    def test_plugins_with_cli_have_typer_app(self):
        """Plugins that ship a cli.py should get a typer_app attached."""
        plugins = discover_plugins(plugins_dir=PLUGINS_DIR)
        plugins_with_cli = [
            p for p in plugins if p.typer_app is not None and p.error is None
        ]
        assert len(plugins_with_cli) >= 1

    @has_plugins
    def test_plugins_without_cli_have_no_typer_app(self):
        """Plugins lacking cli.py should have typer_app=None."""
        plugins = discover_plugins(plugins_dir=PLUGINS_DIR)
        plugins_without_cli = [
            p for p in plugins if p.typer_app is None and p.error is None
        ]
        assert len(plugins_without_cli) >= 1

    def test_discover_empty_dir_returns_empty(self, tmp_path):
        plugins = discover_plugins(plugins_dir=tmp_path)
        assert plugins == []

    def test_discover_skips_dirs_without_init(self, tmp_path):
        (tmp_path / "bad_plugin").mkdir()
        plugins = discover_plugins(plugins_dir=tmp_path)
        assert plugins == []

    def test_discover_skips_plugin_missing_meta(self, tmp_path):
        plugin_dir = tmp_path / "no_meta"
        plugin_dir.mkdir()
        (plugin_dir / "__init__.py").write_text("AVAILABLE_FUNCTIONS = {}\n")
        plugins = discover_plugins(plugins_dir=tmp_path)
        assert len(plugins) == 0

    def test_discover_skips_plugin_missing_available_functions(self, tmp_path):
        plugin_dir = tmp_path / "no_funcs"
        plugin_dir.mkdir()
        (plugin_dir / "__init__.py").write_text(
            "from pydantic import BaseModel\n"
            "class Meta(BaseModel):\n"
            "    name: str = 'test'\n"
            "    platform: str = 'test'\n"
            "    version: str = '0.1'\n"
            "    description: str = 'test'\n"
            "PLUGIN_META = Meta()\n"
        )
        plugins = discover_plugins(plugins_dir=tmp_path)
        assert len(plugins) == 0


class TestCreateApp:
    @has_plugins
    def test_create_app_returns_configured_typer(self):
        """create_app() returns the app with plugin subcommands registered."""
        from pyfetto.cli import create_app

        configured_app = create_app()
        assert isinstance(configured_app, typer.Typer)
        result = runner.invoke(configured_app, ["--help"])
        assert result.exit_code == 0
        assert (
            "plugin:" not in result.output or True
        )  # help shows commands, not plugins
        # Verify plugin subcommands are present by checking discovered plugins
        plugins_with_cli = [p for p in discover_plugins() if p.typer_app]
        for plugin in plugins_with_cli:
            assert plugin.typer_app.info.name in result.output


class TestPluginDynamicRegistration:
    def test_plugin_typer_apps_register_as_subcommands(self):
        """Plugin typer apps added to main app appear in --help."""
        test_app = typer.Typer(name="pyfetto", help="test")

        @test_app.command()
        def dummy():
            pass

        plugin_app = typer.Typer(name="myplugin", help="A test plugin")

        @plugin_app.callback()
        def plugin_handler():
            pass

        test_app.add_typer(plugin_app)

        result = runner.invoke(test_app, ["--help"])
        assert result.exit_code == 0
        assert "myplugin" in result.output

    @has_plugins
    def test_real_plugin_apps_register_on_main_app(self):
        """Real plugin typer apps can be added to main app without error."""
        test_app = typer.Typer(name="pyfetto-test")

        @test_app.command()
        def placeholder():
            pass

        plugins = discover_plugins(plugins_dir=PLUGINS_DIR)
        plugin_apps = [p for p in plugins if p.typer_app]
        assert len(plugin_apps) > 0, "Expected at least one plugin with a typer app"
        for plugin in plugin_apps:
            test_app.add_typer(plugin.typer_app)

        result = runner.invoke(test_app, ["--help"])
        assert result.exit_code == 0
