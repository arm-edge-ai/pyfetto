"""Keep optional test discovery independent of local checkouts."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def discovery(tmp_path, monkeypatch):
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


def _config(args, *, no_plugins=False):
    return SimpleNamespace(
        args=list(args),
        option=SimpleNamespace(run_visual=False),
        addinivalue_line=lambda *_args: None,
        getoption=lambda name, default=False: (
            no_plugins if name == "--no-plugins" else default
        ),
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
    ["tests/test_example.py::test_case", ".ci/tests/test_example.py", ".ci/tests"],
)
def test_focused_selection_does_not_expand_to_the_whole_overlay(
    discovery, requested_path
):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    config = _config([requested_path], no_plugins=True)
    discovery.pytest_configure(config)
    assert config.args == [requested_path]


@pytest.mark.parametrize("requested_path", [".", "tests", "tests/"])
def test_full_suite_includes_optional_overlay(discovery, requested_path):
    discovery.CI_TESTS_DIR.mkdir(parents=True)
    config = _config([requested_path], no_plugins=True)
    discovery.pytest_configure(config)
    assert config.args == [requested_path, str(discovery.CI_TESTS_DIR)]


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
