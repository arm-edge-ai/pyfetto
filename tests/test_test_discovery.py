"""Keep optional test discovery independent of local checkouts."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from tests import test_backend_benchmark as benchmark_tests
from tests import test_backend_parity as parity_tests


@pytest.fixture
def discovery(tmp_path, monkeypatch):
    monkeypatch.delenv("PYFETTO_PLUGINS_PATH", raising=False)
    spec = importlib.util.spec_from_file_location(
        "test_root_hooks", Path(__file__).parents[1] / "conftest.py"
    )
    hooks = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hooks)
    monkeypatch.setattr(hooks, "__file__", str(tmp_path / "conftest.py"))
    monkeypatch.setattr(hooks, "CI_TESTS_DIR", tmp_path / ".ci" / "tests")
    monkeypatch.setattr(hooks, "PLUGINS_DIR", tmp_path / "plugins")
    monkeypatch.chdir(tmp_path)
    return hooks


def _config(
    args,
    *,
    no_plugins=False,
    core_only=False,
    run_integration=False,
    run_benchmark=False,
):
    return SimpleNamespace(
        args=list(args),
        option=SimpleNamespace(run_visual=False),
        addinivalue_line=lambda *_args: None,
        getoption=lambda name, default=False: {
            "--no-plugins": no_plugins,
            "--core-only": core_only,
            "--run-integration": run_integration,
            "--run-benchmark": run_benchmark,
        }.get(name, default),
    )


@pytest.mark.parametrize(
    ("run_integration", "run_benchmark"),
    [(False, False), (True, False), (False, True), (True, True)],
)
def test_benchmark_requires_integration_and_explicit_opt_in(
    discovery, run_integration: bool, run_benchmark: bool
) -> None:
    benchmark_markers = {marker.name: marker for marker in benchmark_tests.pytestmark}
    parity_markers = {marker.name: marker for marker in parity_tests.pytestmark}
    assert {"integration", "benchmark"} <= benchmark_markers.keys()
    assert "integration" in parity_markers and "benchmark" not in parity_markers
    benchmark_skips = []
    parity_skips = []
    items = [
        SimpleNamespace(
            get_closest_marker=benchmark_markers.get, add_marker=benchmark_skips.append
        ),
        SimpleNamespace(
            get_closest_marker=parity_markers.get, add_marker=parity_skips.append
        ),
    ]
    config = _config([], run_integration=run_integration, run_benchmark=run_benchmark)

    discovery.pytest_collection_modifyitems(config, items)

    expected = set()
    if not run_integration:
        expected.add("need --run-integration to run")
    if not run_benchmark:
        expected.add("need --run-benchmark to run")
    assert {marker.kwargs["reason"] for marker in benchmark_skips} == expected
    assert {marker.kwargs["reason"] for marker in parity_skips} == (
        set() if run_integration else {"need --run-integration to run"}
    )


def test_absent_overlays_leave_requested_tests_unchanged(discovery):
    config = _config(["tests/test_example.py::test_case"])
    discovery.pytest_configure(config)
    assert config.args == ["tests/test_example.py::test_case"]


@pytest.mark.parametrize("requested_path", [".ci/tests", ".ci/tests/"])
def test_explicit_overlay_is_not_added_twice(discovery, requested_path):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    config = _config(["tests", requested_path])
    discovery.pytest_configure(config)
    assert config.args == ["tests", requested_path]


@pytest.mark.parametrize(
    "requested_path",
    [
        "tests/test_example.py",
        "tests/test_example.py::test_case",
        ".ci/tests/test_example.py",
        ".ci/tests",
        "plugins/example/tests",
        "plugins/example/tests/test_example.py::test_case",
    ],
)
def test_focused_selection_does_not_expand_to_optional_tests(discovery, requested_path):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    for name in ("example", "other"):
        (discovery.PLUGINS_DIR / name / "tests").mkdir(parents=True)
    config = _config([requested_path])
    discovery.pytest_configure(config)
    assert config.args == [requested_path]


@pytest.mark.parametrize("requested_path", [".", "tests", "tests/"])
def test_full_suite_includes_optional_overlay(discovery, requested_path):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    plugin_tests = discovery.PLUGINS_DIR / "example" / "tests"
    plugin_tests.mkdir(parents=True)
    config = _config([requested_path])
    discovery.pytest_configure(config)
    assert config.args == [
        requested_path,
        str(discovery.CI_TESTS_DIR),
        str(plugin_tests),
    ]


def test_external_plugin_root_is_used_for_full_suite(discovery, tmp_path, monkeypatch):
    external = tmp_path / "separate-checkout"
    tests = external / "example" / "tests"
    tests.mkdir(parents=True)
    (discovery.PLUGINS_DIR / "ignored" / "tests").mkdir(parents=True)
    monkeypatch.setenv("PYFETTO_PLUGINS_PATH", str(external))
    config = _config(["tests"])
    discovery.pytest_configure(config)
    assert config.args == ["tests", str(tests)]
    with pytest.raises(pytest.UsageError, match="cannot select optional"):
        discovery.pytest_configure(_config([str(tests)], core_only=True))


def test_readme_only_plugin_root_adds_no_tests(discovery):
    discovery.PLUGINS_DIR.mkdir()
    (discovery.PLUGINS_DIR / "README.md").write_text("Contract\n", encoding="utf-8")
    config = _config(["tests"])
    discovery.pytest_configure(config)
    assert config.args == ["tests"]


@pytest.mark.parametrize("no_plugins", [False, True])
def test_overlay_and_plugin_switch_remain_independent(discovery, no_plugins):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    plugin_tests = discovery.PLUGINS_DIR / "example_plugin" / "tests"
    plugin_tests.mkdir(parents=True)
    config = _config(["tests"], no_plugins=no_plugins)
    discovery.pytest_configure(config)
    expected = ["tests", str(discovery.CI_TESTS_DIR)]
    if not no_plugins:
        expected.append(str(plugin_tests))
    assert config.args == expected


@pytest.mark.parametrize(
    "requested", [".", "tests", "tests/test_example.py::test_case"]
)
def test_core_only_does_not_append_any_optional_tests(
    discovery, monkeypatch, requested
):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    (discovery.PLUGINS_DIR / "example" / "tests").mkdir(parents=True)
    configured = []
    monkeypatch.setattr(
        discovery, "_configure_core_only", lambda config: configured.append(True)
    )
    config = _config([requested], core_only=True)
    discovery.pytest_configure(config)
    assert configured == [True] and config.args == [requested]


@pytest.mark.parametrize(
    "requested",
    ["plugins", ".ci/tests", "plugins/example/tests/test_one.py::test_case"],
)
def test_core_only_rejects_explicit_optional_paths(discovery, requested):
    with pytest.raises(pytest.UsageError, match="cannot select optional"):
        discovery.pytest_configure(_config([requested], core_only=True))


def test_core_only_rejects_a_symlink_alias_to_optional_tests(discovery):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    alias = Path("alias")
    alias.symlink_to(discovery.CI_TESTS_DIR, target_is_directory=True)
    with pytest.raises(pytest.UsageError, match="cannot select optional"):
        discovery.pytest_configure(_config([str(alias)], core_only=True))


@pytest.mark.parametrize("core_only", [False, True])
def test_recursive_collection_excludes_extensions_only_when_selected(
    discovery, core_only
):
    config = _config(["."], core_only=core_only)
    expected = True if core_only else None
    assert (
        discovery.pytest_ignore_collect(discovery.PLUGINS_DIR / "example", config)
        is expected
    )
    assert discovery.pytest_ignore_collect(discovery.CI_TESTS_DIR, config) is expected
    assert discovery.pytest_ignore_collect(Path("tests/test_core.py"), config) is None


def test_core_mode_restores_environment_and_discovery(discovery, monkeypatch, tmp_path):
    from pyfetto import plugin_loader

    original = plugin_loader.discover_plugins
    cleanups = []
    monkeypatch.setenv("PYFETTO_PLUGINS_PATH", "original-plugin-path")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "0")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setitem(sys.modules, "plugins.example", None)
    discovery._configure_core_only(SimpleNamespace(add_cleanup=cleanups.append))
    try:
        assert os.environ["PYTHON_DOTENV_DISABLED"] == "1"
        assert "PYFETTO_PLUGINS_PATH" not in os.environ
        assert plugin_loader.discover_plugins() == []
        assert plugin_loader.discover_plugins(discovery.PLUGINS_DIR) == []
        synthetic = tmp_path / "synthetic" / "example"
        synthetic.mkdir(parents=True)
        (synthetic / "__init__.py").write_text(
            "PLUGIN_META = object()\nAVAILABLE_FUNCTIONS = {}\n", encoding="utf-8"
        )
        assert len(plugin_loader.discover_plugins(synthetic.parent)) == 1
    finally:
        for cleanup in reversed(cleanups):
            cleanup()
    assert plugin_loader.discover_plugins is original
    assert os.environ["PYFETTO_PLUGINS_PATH"] == "original-plugin-path"
    assert os.environ["PYTHON_DOTENV_DISABLED"] == "0"


@pytest.fixture
def isolated_suite(tmp_path):
    source = Path(__file__).parents[1]
    root = tmp_path / "suite"
    root.mkdir()
    shutil.copy2(source / "conftest.py", root / "conftest.py")
    tests = root / "tests"
    tests.mkdir()
    shutil.copy2(source / "tests" / "fixtures.py", tests / "fixtures.py")
    (tests / "__init__.py").touch()
    (root / "pytest.ini").write_text(
        "[pytest]\npythonpath = .\ntestpaths = tests\n", encoding="utf-8"
    )
    for path in (root / "plugins" / "example" / "tests", root / ".ci" / "tests"):
        path.mkdir(parents=True)
        (path / "conftest.py").write_text(
            "raise RuntimeError('optional conftest must not be imported')\n",
            encoding="utf-8",
        )
        (path / "test_extension.py").write_text(
            "raise RuntimeError('optional tests must not be imported')\n",
            encoding="utf-8",
        )
    marker = root / "plugin-executed"
    (root / "plugins" / "example" / "__init__.py").write_text(
        f"from pathlib import Path\nPath({str(marker)!r}).touch()\n"
        "PLUGIN_META = object()\nAVAILABLE_FUNCTIONS = {}\n",
        encoding="utf-8",
    )
    (root / ".env").write_text(
        "PYFETTO_TEST_DOTENV_CANARY=must-not-load\n", encoding="utf-8"
    )
    (tests / "test_core.py").write_text(
        "import os\nimport pytest\n"
        "from pyfetto.cli import create_app\n"
        "from pyfetto.plugin_loader import discover_plugins\n"
        "from typer.testing import CliRunner\n"
        "@pytest.mark.parametrize('args', [['--help'], ['query', '--help'], ['list']])\n"
        "def test_core(args):\n"
        "    result = CliRunner().invoke(create_app(), args)\n"
        "    assert result.exit_code == 0, result.output\n"
        "    assert discover_plugins() == []\n"
        "    assert 'PYFETTO_TEST_DOTENV_CANARY' not in os.environ\n"
        "@pytest.mark.requires_plugins\n"
        "def test_installed_plugins():\n"
        "    pytest.fail('installed plugin case must be skipped')\n",
        encoding="utf-8",
    )
    return root


@pytest.mark.parametrize(
    ("selection", "flags"),
    [("tests", []), (".", []), ("tests", ["--run-integration", "--run-benchmark"])],
)
def test_subprocess_core_mode_isolates_collection_and_cli(
    isolated_suite, selection, flags
):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--core-only", *flags, selection, "-q"],
        cwd=isolated_suite,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(__file__).parents[1]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYFETTO_PLUGINS_PATH": str(isolated_suite / "plugins"),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "3 passed, 1 skipped" in result.stdout
    assert not (isolated_suite / "plugin-executed").exists()


@pytest.mark.parametrize(
    ("selection", "expected_count"),
    [
        ("tests/test_core.py", 4),
        ("tests/test_core.py::test_core", 3),
        ("plugins/example/tests/test_extension.py", 2),
        ("plugins/example/tests/test_extension.py::test_extension[1]", 1),
    ],
)
def test_subprocess_focused_selection_preserves_requested_cases(
    isolated_suite: Path, selection: str, expected_count: int
) -> None:
    plugin_tests = isolated_suite / "plugins" / "example" / "tests"
    (plugin_tests / "conftest.py").write_text("", encoding="utf-8")
    (plugin_tests / "test_extension.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('value', [1, 2])\n"
        "def test_extension(value):\n"
        "    assert value in (1, 2)\n",
        encoding="utf-8",
    )
    other_plugin = isolated_suite / "plugins" / "other" / "tests"
    other_plugin.mkdir(parents=True)
    (other_plugin / "conftest.py").write_text(
        "raise RuntimeError('unselected plugin must not be imported')\n",
        encoding="utf-8",
    )
    result = subprocess.run(
        [sys.executable, "-m", "pytest", selection, "--collect-only", "-q"],
        cwd=isolated_suite,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(__file__).parents[1]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHON_DOTENV_DISABLED": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    collected = [line for line in result.stdout.splitlines() if "::" in line]
    assert len(collected) == expected_count
    assert all(node.startswith(selection) for node in collected)


def test_fixture_plugin_runs_without_core_selection(isolated_suite):
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from pyfetto.cli import create_app; assert create_app() is not None",
        ],
        cwd=isolated_suite,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(__file__).parents[1]),
            "PYFETTO_PLUGINS_PATH": str(isolated_suite / "plugins"),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (isolated_suite / "plugin-executed").is_file()


@pytest.mark.parametrize("enabled", [False, True])
def test_subprocess_opt_in_uses_markers_not_keywords(
    isolated_suite: Path, enabled: bool
) -> None:
    selection = isolated_suite / "tests" / "selection"
    selection.mkdir()
    names = ("requires_plugins", "integration", "benchmark", "visual", "diff")
    (selection / "test_parameters.py").write_text(
        "import pytest\n"
        f"@pytest.mark.parametrize('value', {names!r}, ids={names!r})\n"
        "def test_unmarked_parameter(value):\n"
        "    assert value\n",
        encoding="utf-8",
    )
    for name in names:
        directory = selection / name
        directory.mkdir()
        (directory / "test_markers.py").write_text(
            "import pytest\n"
            "def test_unmarked_parent():\n"
            "    pass\n"
            f"@pytest.mark.{name}\n"
            "class TestMarkedClass:\n"
            "    def test_inherited(self):\n"
            "        pass\n"
            f"@pytest.mark.{name}\n"
            "def test_marked_function():\n"
            "    pass\n"
            f"@pytest.mark.parametrize('value', [pytest.param(1, marks=pytest.mark.{name})])\n"
            "def test_marked_parameter(value):\n"
            "    assert value == 1\n",
            encoding="utf-8",
        )
        (directory / "test_module.py").write_text(
            f"import pytest\npytestmark = pytest.mark.{name}\n"
            "def test_inherited_module():\n"
            "    pass\n",
            encoding="utf-8",
        )
    flags = (
        ["--run-integration", "--run-benchmark", "--run-visual", "--run-diff"]
        if enabled
        else ["--no-plugins"]
    )
    report = isolated_suite / "selection.xml"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--import-mode=importlib",
            *flags,
            str(selection),
            "-q",
            f"--junitxml={report}",
        ],
        cwd=isolated_suite,
        env={
            "PATH": os.defpath,
            "PYTHONPATH": str(Path(__file__).parents[1]),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHON_DOTENV_DISABLED": "1",
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    expected = "30 passed" if enabled else "10 passed, 20 skipped"
    assert expected in result.stdout
    cases = ET.parse(report).getroot().findall(".//testcase")
    assert len(cases) == 30
    for case in cases:
        should_skip = not enabled and not case.get("name").startswith("test_unmarked")
        assert (case.find("skipped") is not None) == should_skip, case.attrib
