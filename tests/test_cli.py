# Copyright 2026 ARM Ltd. All rights reserved.
# Use of this source code is governed by the BSD-3-Clause license that can be
# found in the LICENSE file.

"""CLI unit tests using typer.testing.CliRunner.

These tests exercise the CLI layer only -- no trace files are needed,
except where marked with @pytest.mark.integration.
"""

from pathlib import Path
import sys
from unittest.mock import patch

import click
import pandas as pd
import pytest
import typer
from typer.testing import CliRunner

from pyfetto.cli import app
from pyfetto.plugin_loader import discover_plugins
from tests.plugin_stubs import write_plugin

runner = CliRunner()

TRACES_DIR = Path(__file__).parent / "traces"
SMALL_TRACE = TRACES_DIR / "yes-sysinfo.pftrace"


@pytest.fixture
def synthetic_plugins(tmp_path, monkeypatch):
    """Exercise real loading without importing an installed external package."""
    import pyfetto.cli as cli
    from pyfetto import plugin_loader

    monkeypatch.delenv("PYFETTO_PLUGINS_PATH", raising=False)
    monkeypatch.setattr(plugin_loader, "_cached_plugins", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "plugins.example", None)
    monkeypatch.setitem(sys.modules, "plugins.example.cli", None)
    monkeypatch.setitem(sys.modules, "plugins.without_cli", None)
    monkeypatch.setattr(app, "registered_groups", list(app.registered_groups))
    root = tmp_path / "synthetic"
    write_plugin(root, cli="example")
    write_plugin(root, name="without_cli")
    monkeypatch.setattr(cli, "discover_plugins", lambda: discover_plugins(root))
    return root


@pytest.fixture(autouse=True)
def isolated_loader_state(monkeypatch):
    from pyfetto import plugin_loader

    monkeypatch.delenv("PYFETTO_PLUGINS_PATH", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(plugin_loader, "_cached_plugins", None)
    for name in ("plugins.no_meta", "plugins.no_funcs"):
        monkeypatch.setitem(sys.modules, name, None)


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
        help_text = click.unstyle(result.output)
        assert "--input" in help_text
        assert "--query" in help_text
        assert "--args" in help_text
        assert "--backend" in help_text
        assert "--output" in help_text
        assert "--confluence-table" in help_text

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
        """--args flag builds parameterized SQL via query_bank and runs it."""
        fake_df = pd.DataFrame({"pid": [100]})

        with patch("pyfetto.cli.run_query", return_value=fake_df) as mock_rq:
            result = runner.invoke(
                app,
                [
                    "query",
                    "--input",
                    "dummy.pftrace",
                    "--query",
                    "thread_cpu_runtime_ns_bounded",
                    "--args",
                    "start_ns=100,end_ns=200",
                ],
            )

        assert result.exit_code == 0, result.output
        mock_rq.assert_called_once()
        call_args = mock_rq.call_args
        query_sql = call_args[0][1]
        assert "100" in query_sql
        assert "200" in query_sql

    def test_query_with_malformed_args_exits_with_error(self):
        """--args with missing '=' gives a clear error."""
        result = runner.invoke(
            app,
            [
                "query",
                "--input",
                "dummy.pftrace",
                "--query",
                "thread_cpu_runtime_ns_bounded",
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
                "thread_cpu_runtime_ns_bounded",
                "--args",
                "start_ns=0,end_ns=999999999999999",
                "--output",
                str(out_file),
            ],
        )
        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert "runtime_ns" in content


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
        assert "thread_cpu_runtime_ns" in result.output

    def test_list_shows_parameterized_query_args(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        # thread_cpu_runtime_ns_bounded takes start_ns/end_ns args
        assert "arg:" in result.output

    def test_list_shows_plugins(self, synthetic_plugins):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "plugin:" in result.output


# ---------------------------------------------------------------------------
# Plugin discovery and dynamic registration
# ---------------------------------------------------------------------------


class TestPluginDiscovery:
    def test_discover_finds_plugins(self, synthetic_plugins):
        plugins = discover_plugins(plugins_dir=synthetic_plugins)
        assert len(plugins) == 2
        assert all(plugin.error is None for plugin in plugins)

    def test_discovered_plugins_have_meta(self, synthetic_plugins):
        plugins = discover_plugins(plugins_dir=synthetic_plugins)
        for p in plugins:
            if p.error is None:
                assert p.meta is not None
                assert hasattr(p.meta, "name")
                assert hasattr(p.meta, "platform")

    def test_plugins_with_cli_have_typer_app(self, synthetic_plugins):
        """Plugins that ship a cli.py should get a typer_app attached."""
        plugins = discover_plugins(plugins_dir=synthetic_plugins)
        plugins_with_cli = [
            p for p in plugins if p.typer_app is not None and p.error is None
        ]
        assert len(plugins_with_cli) == 1
        assert isinstance(plugins_with_cli[0].typer_app, typer.Typer)

    def test_plugins_without_cli_have_no_typer_app(self, synthetic_plugins):
        """Plugins lacking cli.py should have typer_app=None."""
        plugins = discover_plugins(plugins_dir=synthetic_plugins)
        plugins_without_cli = [
            p for p in plugins if p.typer_app is None and p.error is None
        ]
        assert len(plugins_without_cli) == 1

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
    def test_create_app_returns_configured_typer(self, synthetic_plugins):
        """create_app() returns the app with plugin subcommands registered."""
        from pyfetto.cli import create_app

        configured_app = create_app()
        assert isinstance(configured_app, typer.Typer)
        result = runner.invoke(configured_app, ["--help"])
        assert result.exit_code == 0
        plugins_with_cli = [
            p for p in discover_plugins(synthetic_plugins) if p.typer_app
        ]
        assert len(plugins_with_cli) == 1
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

    def test_plugin_apps_register_on_main_app(self, synthetic_plugins):
        """Discovered plugin apps register without external installations."""
        test_app = typer.Typer(name="pyfetto-test")

        @test_app.command()
        def placeholder():
            pass

        plugins = discover_plugins(plugins_dir=synthetic_plugins)
        plugin_apps = [p for p in plugins if p.typer_app]
        assert len(plugin_apps) == 1
        for plugin in plugin_apps:
            test_app.add_typer(plugin.typer_app)

        result = runner.invoke(test_app, ["--help"])
        assert result.exit_code == 0
        assert "example" in result.output


# ---------------------------------------------------------------------------
# Analyze command -- unit tests (mocked)
# ---------------------------------------------------------------------------


class TestAnalyzeCommand:
    def test_analyze_help_shows_options(self):
        result = runner.invoke(app, ["analyze", "--help"])
        assert result.exit_code == 0
        help_text = click.unstyle(result.output)
        assert "--input" in help_text
        assert "--function" in help_text
        assert "--args" in help_text
        assert "--cluster-map-json" in help_text

    def test_analyze_unknown_function_exits_with_error(self):
        result = runner.invoke(
            app,
            ["analyze", "--input", "dummy.pftrace", "--function", "no_such_func"],
        )
        assert result.exit_code != 0
        assert "not found" in result.output.lower()

    def test_analyze_calls_function_and_outputs_csv(self):
        """Mocked: analyze invokes a registered function and outputs CSV."""
        fake_df = pd.DataFrame({"cpu": [0, 1], "freq_khz": [1800, 2400]})

        with patch(
            "pyfetto.cli._get_all_analysis_functions",
            return_value={
                "fake_analysis": lambda trace_filename, trace_processor=None: fake_df,
            },
        ):
            result = runner.invoke(
                app,
                [
                    "analyze",
                    "--input",
                    "dummy.pftrace",
                    "--function",
                    "fake_analysis",
                ],
            )

        assert result.exit_code == 0, result.output
        assert "cpu" in result.output
        assert "1800" in result.output

    def test_analyze_passes_args_to_function(self):
        """Mocked: --args are coerced and forwarded to the function."""
        captured = {}

        def fake_func(
            trace_filename,
            ts_start_ns: int = None,
            ts_end_ns: int = None,
            trace_processor=None,
        ):
            captured["ts_start_ns"] = ts_start_ns
            captured["ts_end_ns"] = ts_end_ns
            return pd.DataFrame({"x": [1]})

        with patch(
            "pyfetto.cli._get_all_analysis_functions",
            return_value={"fake_func": fake_func},
        ):
            result = runner.invoke(
                app,
                [
                    "analyze",
                    "--input",
                    "dummy.pftrace",
                    "--function",
                    "fake_func",
                    "--args",
                    "ts_start_ns=100,ts_end_ns=200",
                ],
            )

        assert result.exit_code == 0, result.output
        assert captured["ts_start_ns"] == 100
        assert captured["ts_end_ns"] == 200

    def test_analyze_auto_resolves_cluster_map(self):
        """Mocked: cluster_map is auto-resolved from the trace."""
        from pyfetto.perfetto_parser.cli_registry import cli_function

        fake_cluster_map = {"big": [4, 5, 6, 7], "little": [0, 1, 2, 3]}
        captured = {}

        @cli_function
        def fake_func(trace_filename, cluster_map: dict = None, trace_processor=None):
            captured["cluster_map"] = cluster_map
            return pd.DataFrame({"cluster": ["big"]})

        with (
            patch(
                "pyfetto.cli._get_all_analysis_functions",
                return_value={"fake_func": fake_func},
            ),
            patch(
                "pyfetto.perfetto_parser.device_config.get_cluster_map",
                return_value=fake_cluster_map,
            ),
        ):
            result = runner.invoke(
                app,
                [
                    "analyze",
                    "--input",
                    "dummy.pftrace",
                    "--function",
                    "fake_func",
                ],
            )

        assert result.exit_code == 0, result.output
        assert captured["cluster_map"] == fake_cluster_map

    def test_analyze_json_output_for_dict_return(self):
        """Mocked: dict results are output as JSON."""
        import json

        def fake_func(trace_filename, trace_processor=None):
            return {"rail_cpu_big": 1.5, "rail_cpu_mid": 0.8}

        with patch(
            "pyfetto.cli._get_all_analysis_functions",
            return_value={"fake_func": fake_func},
        ):
            result = runner.invoke(
                app,
                [
                    "analyze",
                    "--input",
                    "dummy.pftrace",
                    "--function",
                    "fake_func",
                ],
            )

        assert result.exit_code == 0, result.output
        parsed = json.loads(result.output)
        assert parsed["rail_cpu_big"] == 1.5

    def test_analyze_csv_output_to_file(self, tmp_path):
        """Mocked: analyze writes CSV to --output path."""
        fake_df = pd.DataFrame({"a": [1], "b": [2]})
        out_file = tmp_path / "result.csv"

        with patch(
            "pyfetto.cli._get_all_analysis_functions",
            return_value={
                "fake_func": lambda trace_filename, trace_processor=None: fake_df,
            },
        ):
            result = runner.invoke(
                app,
                [
                    "analyze",
                    "--input",
                    "dummy.pftrace",
                    "--function",
                    "fake_func",
                    "--output",
                    str(out_file),
                ],
            )

        assert result.exit_code == 0, result.output
        assert out_file.exists()
        content = out_file.read_text()
        assert "a" in content
        assert "b" in content


# ---------------------------------------------------------------------------
# Analyze command -- integration tests (real traces)
# ---------------------------------------------------------------------------


@pytest.mark.integration
class TestAnalyzeIntegration:
    def test_analyze_get_present_cpus(self):
        """E2E: get_present_cpus returns a JSON list of CPU ids."""
        result = runner.invoke(
            app,
            [
                "analyze",
                "--input",
                str(SMALL_TRACE),
                "--function",
                "get_present_cpus",
            ],
        )
        assert result.exit_code == 0, result.output
        import json

        cpus = json.loads(result.output)
        assert isinstance(cpus, list)
        assert len(cpus) > 0

    def test_analyze_get_offline_cpus(self):
        """E2E: get_offline_cpus returns a JSON list."""
        result = runner.invoke(
            app,
            [
                "analyze",
                "--input",
                str(SMALL_TRACE),
                "--function",
                "get_offline_cpus",
            ],
        )
        assert result.exit_code == 0, result.output
        import json

        cpus = json.loads(result.output)
        assert isinstance(cpus, list)


# ---------------------------------------------------------------------------
# List command -- analysis functions
# ---------------------------------------------------------------------------


class TestListAnalysisFunctions:
    def test_list_shows_analysis_functions(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "analysis:" in result.output
        assert "function:" in result.output

    def test_list_shows_known_analysis_function_names(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "get_energy_rails" in result.output
        assert "get_thread_activity_bounded" in result.output

    def test_list_shows_auto_resolved_cluster_map(self):
        result = runner.invoke(app, ["list"])
        assert result.exit_code == 0
        assert "[auto-resolved]" in result.output
