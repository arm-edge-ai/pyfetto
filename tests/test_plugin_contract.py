"""Public plugin contracts in fresh interpreters with synthetic packages only."""

import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

from tests.plugin_stubs import METADATA, write_plugin


@pytest.fixture
def probe(tmp_path):
    """Isolate module globals, CLI registration, caches, environment and cwd."""
    root = Path(__file__).parents[1]

    def run(source: str, *, plugins: Path | None = None) -> str:
        environment = {
            "PATH": os.defpath,
            "HOME": str(tmp_path),
            "PYTHONPATH": str(root),
            "PYTHON_DOTENV_DISABLED": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
            "PYFETTO_PLUGINS_PATH": str(plugins or tmp_path / "plugins"),
        }
        result = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(source)],
            cwd=tmp_path,
            env=environment,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    return run


@pytest.mark.parametrize("layout", ["absent", "empty", "readme"])
def test_core_import_and_cli_without_implementations(tmp_path, probe, layout):
    if layout != "absent":
        (tmp_path / "plugins").mkdir()
    if layout == "readme":
        (tmp_path / "plugins" / "README.md").write_text("Docs\n", encoding="utf-8")
    probe("""
        from typer.testing import CliRunner
        from pyfetto.plugin_loader import discover_plugins
        from pyfetto.cli import create_app
        import pyfetto.graphs
        import pyfetto.perfetto_parser
        assert discover_plugins() == []
        app = create_app()
        for args in (['--help'], ['list']):
            result = CliRunner().invoke(app, args)
            assert result.exit_code == 0, result.output
        assert 'plugin:' not in result.output
        assert 'start_ts' in result.output
    """)


@pytest.mark.parametrize("field", ["name", "platform", "version", "description"])
@pytest.mark.parametrize("value", ["None", "42", "''"])
def test_invalid_metadata_is_a_diagnostic_not_a_core_failure(
    tmp_path, probe, field, value
):
    package = write_plugin(tmp_path / "plugins")
    with (package / "__init__.py").open("a", encoding="utf-8") as stream:
        stream.write(f"PLUGIN_META.{field} = {value}\n")
    probe(f"""
        from pyfetto.plugin_loader import discover_plugins
        from pyfetto.cli import create_app
        from typer.testing import CliRunner
        plugin, = discover_plugins()
        assert 'PLUGIN_META.{field}' in plugin.error
        assert plugin.meta is None
        assert not plugin.available_functions and not plugin.parser_functions
        assert CliRunner().invoke(create_app(), ['list']).exit_code == 0
    """)


@pytest.mark.parametrize(
    "field", ["AVAILABLE_FUNCTIONS", "GRAPH_FUNCTIONS", "PARSER_FUNCTIONS"]
)
@pytest.mark.parametrize(
    "value", ["None", "[]", "{1: lambda: None}", "{'': lambda: None}", "{'value': 1}"]
)
def test_invalid_mapping_cannot_poison_consumers(tmp_path, probe, field, value):
    package = write_plugin(tmp_path / "plugins")
    with (package / "__init__.py").open("a", encoding="utf-8") as stream:
        stream.write(f"{field} = {value}\n")
    write_plugin(tmp_path / "plugins", name="other")
    probe(f"""
        from pyfetto.plugin_loader import discover_plugins
        from pyfetto.cli import _get_all_analysis_functions
        bad, good = discover_plugins()
        assert '{field}' in bad.error and good.error is None
        assert _get_all_analysis_functions()['example_value']() == 'synthetic'
        from pyfetto.graphs import example_graph
        from pyfetto.perfetto_parser import example_parser
        assert example_graph() == example_parser() == 'synthetic'
    """)


@pytest.mark.parametrize(
    "failure",
    [
        "raise ImportError('missing optional dependency')",
        "raise RuntimeError('broken initialisation')",
    ],
)
def test_import_failure_keeps_core_and_other_plugins_usable(tmp_path, probe, failure):
    package = write_plugin(tmp_path / "plugins")
    (package / "__init__.py").write_text(failure, encoding="utf-8")
    write_plugin(tmp_path / "plugins", name="other")
    probe("""
        from pyfetto.plugin_loader import discover_plugins
        from pyfetto.cli import create_app
        from typer.testing import CliRunner
        bad, good = discover_plugins()
        assert bad.error and not good.error
        result = CliRunner().invoke(create_app(), ['list'])
        assert result.exit_code == 0 and 'plugin: [error]' in result.output
        assert 'start_ts' in result.output
    """)


@pytest.mark.parametrize(
    "cli_source",
    ["plugin_app = object()", "raise ImportError('missing CLI dependency')"],
)
def test_bad_optional_cli_preserves_library_exports(tmp_path, probe, cli_source):
    package = write_plugin(tmp_path / "plugins")
    (package / "cli.py").write_text(cli_source, encoding="utf-8")
    probe(f"""
        import sys
        from pyfetto.plugin_loader import discover_plugins
        plugin, = discover_plugins()
        assert plugin.error is None and plugin.typer_app is None
        assert plugin.available_functions['example_value']() == 'synthetic'
        if {cli_source.startswith("raise")!r}:
            assert 'plugins.example.cli' not in sys.modules
            assert not hasattr(sys.modules['plugins.example'], 'cli')
    """)


def test_optional_exports_and_general_mapping_types(tmp_path, probe):
    package = write_plugin(tmp_path / "plugins")
    (package / "__init__.py").write_text(
        METADATA
        + "from types import MappingProxyType\nAVAILABLE_FUNCTIONS = MappingProxyType({})\n",
        encoding="utf-8",
    )
    probe("""
        from pyfetto.plugin_loader import discover_plugins
        plugin, = discover_plugins()
        assert plugin.error is None and plugin.typer_app is None
        assert plugin.available_functions == plugin.graph_functions == plugin.parser_functions == {}
    """)


def test_precedence_and_cache_lifecycle(tmp_path, probe):
    for name in ("first", "second", "third"):
        write_plugin(tmp_path / name, name=name)
    probe(
        """
        import os
        from pathlib import Path
        from pyfetto import plugin_loader as loader
        first = loader.discover_plugins()
        assert len(first) == 1
        os.environ['PYFETTO_PLUGINS_PATH'] = str(Path('second').resolve())
        assert loader.discover_plugins() is first
        # Even explicit calls honour the environment, but do not replace the cache.
        explicit = loader.discover_plugins(Path('third'))
        assert explicit is not first and len(explicit) == 1
        assert 'plugins.second' in __import__('sys').modules
        assert 'plugins.third' not in __import__('sys').modules
        assert loader.discover_plugins() is first
        del os.environ['PYFETTO_PLUGINS_PATH']
        assert len(loader.discover_plugins(Path('third'))) == 1
        assert 'plugins.third' in __import__('sys').modules
        loader.__file__ = str(Path('default/pyfetto/plugin_loader.py'))
        assert loader._resolve_plugins_dir() == Path('default/plugins')
        assert loader._resolve_plugins_dir(Path('explicit')) == Path('explicit')
    """,
        plugins=tmp_path / "first",
    )


def test_external_namespace_supports_imports_and_mock_targets(tmp_path, probe):
    directory = tmp_path / "external packages"
    package = write_plugin(directory, cli="native")
    (package / "helper.py").write_text("value = 'original'\n", encoding="utf-8")
    with (package / "__init__.py").open("a", encoding="utf-8") as stream:
        stream.write("from . import helper\n")
    probe(
        """
        import importlib.util
        from pathlib import Path
        import sys
        from unittest.mock import patch
        from pyfetto import plugin_loader as loader
        # Neither cwd nor the core checkout may supply an incidental parent.
        core = Path(loader.__file__).parents[1].resolve()
        sys.path[:] = [p for p in sys.path if p and Path(p).resolve() != core]
        assert 'plugins' not in sys.modules
        assert importlib.util.find_spec('plugins') is None
        plugin, = loader.discover_plugins()
        assert plugin.error is None and plugin.typer_app is not None
        import plugins.example.cli
        import plugins.example.helper
        assert plugins.example is sys.modules['plugins.example']
        assert plugins.example.cli is sys.modules['plugins.example.cli']
        assert plugins.example.cli.example_value is plugins.example.example_value
        assert plugins.__spec__.submodule_search_locations is plugins.__path__
        with patch('plugins.example.helper.value', 'changed'):
            assert plugins.example.helper.value == 'changed'
        assert plugins.example.helper.value == 'original'
        """,
        plugins=directory,
    )


def test_existing_namespace_preserves_children_and_paths(tmp_path, probe):
    directory = tmp_path / "external packages"
    write_plugin(directory)
    original = tmp_path / "original" / "plugins"
    original.mkdir(parents=True)
    (original / "existing.py").write_text("value = 1\n", encoding="utf-8")
    probe(
        """
        from pathlib import Path
        import sys
        sys.path.insert(0, str(Path('original').resolve()))
        import plugins.existing
        parent, child = plugins, plugins.existing
        original_paths = list(parent.__path__)
        from pyfetto.plugin_loader import discover_plugins
        for _ in range(2):
            plugin, = discover_plugins(Path('ignored'))
            assert plugin.error is None
        assert sys.modules['plugins'] is parent and parent.existing is child
        assert all(p in parent.__path__ for p in original_paths)
        assert list(parent.__path__).count(str(Path('external packages').resolve())) == 1
        assert parent.example is sys.modules['plugins.example']
        """,
        plugins=directory,
    )


@pytest.mark.parametrize("collision", ["module", "blocked", "unrelated_package"])
def test_incompatible_parent_is_preserved_and_reported(tmp_path, probe, collision):
    write_plugin(tmp_path / "external packages")
    probe(
        f"""
        import importlib.util
        from importlib.machinery import ModuleSpec
        import sys
        from types import ModuleType
        original = None if {collision!r} == 'blocked' else ModuleType('plugins')
        if {collision!r} == 'unrelated_package':
            original.__path__ = ['unrelated']
            original.__spec__ = ModuleSpec('plugins', loader=None, origin='unrelated/__init__.py', is_package=True)
        sys.modules['plugins'] = original
        from pyfetto.plugin_loader import discover_plugins
        plugin, = discover_plugins()
        assert plugin.error and 'plugins' in plugin.error
        assert sys.modules['plugins'] is original
        assert 'plugins.example' not in sys.modules
        from pyfetto.cli import create_app
        from typer.testing import CliRunner
        result = CliRunner().invoke(create_app(), ['list'])
        assert result.exit_code == 0 and 'start_ts' in result.output
        """,
        plugins=tmp_path / "external packages",
    )


def test_existing_package_for_selected_directory_is_reused(tmp_path, probe):
    directory = tmp_path / "plugins"
    write_plugin(directory)
    (directory / "__init__.py").write_text("value = 'keep'\n", encoding="utf-8")
    probe("""
        import plugins
        parent = plugins
        from pyfetto.plugin_loader import discover_plugins
        plugin, = discover_plugins()
        assert plugin.error is None
        assert plugins is parent and plugins.value == 'keep'
        assert plugins.example.example_value() == 'synthetic'
    """)


@pytest.mark.parametrize("previously_loaded", [False, True])
def test_failed_execution_restores_module_and_parent(
    tmp_path, probe, previously_loaded
):
    directory = tmp_path / "external packages"
    write_plugin(directory, cli="native")
    probe(
        f"""
        from pathlib import Path
        import sys
        from pyfetto.plugin_loader import discover_plugins
        directory = Path('external packages')
        if {previously_loaded!r}:
            assert discover_plugins(directory)[0].error is None
        previous = sys.modules.get('plugins.example')
        (directory / 'example/__init__.py').write_text(
            "import sys\\nsys.modules.pop(__name__, None)\\nraise RuntimeError('broken package')\\n"
        )
        failed, = discover_plugins(directory)
        assert failed.error == 'broken package'
        assert sys.modules.get('plugins.example') is previous
        assert getattr(sys.modules['plugins'], 'example', None) is previous
        if not {previously_loaded!r}:
            assert 'plugins.example' not in sys.modules
        """,
        plugins=directory,
    )


def test_library_exports_and_cli_collisions_are_stable(tmp_path, probe):
    for name in ("a_first", "z_last"):
        package = write_plugin(tmp_path / "plugins", name=name, cli="native")
        with (package / "__init__.py").open("a", encoding="utf-8") as stream:
            stream.write(
                f"def example_value():\n    return {name!r}\n"
                "AVAILABLE_FUNCTIONS = {'example_value': example_value, 'get_present_cpus': example_value}\n"
                "GRAPH_FUNCTIONS = {'example_graph': example_value, 'create_thread_summary_graph': example_value}\n"
                "PARSER_FUNCTIONS = {'example_parser': example_value, 'run_query': example_value}\n"
            )
    write_plugin(tmp_path / "plugins", name="core_collision", cli="query")
    probe("""
        from pyfetto.cli import create_app, _get_all_analysis_functions, REGISTRY
        from pyfetto import graphs, perfetto_parser
        from typer.testing import CliRunner
        funcs = _get_all_analysis_functions()
        assert funcs['example_value']() == 'a_first'
        assert funcs['get_present_cpus'] is REGISTRY['get_present_cpus'].func
        assert graphs.example_graph() == perfetto_parser.example_parser() == 'a_first'
        assert graphs.create_thread_summary_graph.__module__ == 'pyfetto.graphs.graphs'
        assert perfetto_parser.run_query.__module__ == 'pyfetto.perfetto_parser.query_runner'
        assert 'example_graph' in graphs.__all__ and 'example_parser' in perfetto_parser.__all__
        app = create_app()
        assert create_app() is app
        assert [group.name for group in app.registered_groups] == ['native']
        result = CliRunner().invoke(app, ['query', '--help'])
        assert result.exit_code == 0 and '--input' in result.output
        result = CliRunner().invoke(app, ['native', 'inspect-native', 'sample.native'])
        assert result.exit_code == 0 and 'sample.native:a_first' in result.output
    """)


def test_native_adapter_route_never_initialises_perfetto(tmp_path, probe):
    write_plugin(tmp_path / "plugins", cli="native")
    probe("""
        from unittest.mock import patch
        from typer.testing import CliRunner
        from pyfetto.cli import create_app
        from pyfetto import perfetto_parser
        with patch('pyfetto.cli.get_trace_processor', side_effect=AssertionError('Perfetto invoked')), \
             patch('pyfetto.perfetto_parser.query_runner.get_trace_processor_shell_binary_command', side_effect=AssertionError('Perfetto invoked')), \
             patch('pyfetto.perfetto_parser.query_runner.run_query', side_effect=AssertionError('Perfetto invoked')):
            assert perfetto_parser.example_parser() == 'synthetic'
            result = CliRunner().invoke(create_app(), ['native', 'inspect-native', 'sample.native'])
            assert result.exit_code == 0, result.output
            assert result.output.strip() == 'sample.native:synthetic'
    """)


def test_documented_schema_adapter_renders_without_perfetto(tmp_path, probe):
    probe("""
        from pathlib import Path
        from unittest.mock import patch
        import pandas as pd
        from pyfetto.graphs.schemas import ClusterParallelismSchema
        from pyfetto.graphs import create_cluster_parallelism_graph
        frame = ClusterParallelismSchema.validate(pd.DataFrame({
            'cluster': ['compute', 'compute'], 'parallelism': [0, 1],
            'duration_ms': [20.0, 80.0],
        }))
        adapted = frame.rename(columns={'parallelism': 'active_cores'})
        adapted['dur_ns'] = adapted.pop('duration_ms') * 1_000_000
        with patch('pyfetto.perfetto_parser.query_runner.run_query', side_effect=AssertionError('Perfetto invoked')):
            result = create_cluster_parallelism_graph(
                adapted, {'compute': [0]}, savepath='.', filename='adapted', hide_plot=True,
            )
        assert result is None and Path('parallelism-adapted.png').is_file()
        assert not frame.empty and 'duration_ms' in frame.columns
        empty = frame.iloc[:0]
        assert ClusterParallelismSchema.validate(empty).empty
        assert create_cluster_parallelism_graph(empty, {'compute': [0]}, savepath='.', filename='empty', hide_plot=True) is None
        assert not Path('parallelism-empty.png').exists()
    """)
