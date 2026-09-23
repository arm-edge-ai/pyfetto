"""Exercise backend selection without trace files or a processor subprocess."""

from collections.abc import Generator, Iterator
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pandas as pd
import pytest

from pyfetto.perfetto_parser import power, query_runner
from pyfetto.perfetto_parser import run_query as package_query


def _load_root_hooks() -> ModuleType:
    """Avoid optional overlays shadowing the root conftest module."""
    spec = importlib.util.spec_from_file_location(
        "backend_selection_root_hooks", Path(__file__).parents[1] / "conftest.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hooks = _load_root_hooks()


@pytest.fixture
def backends(monkeypatch: pytest.MonkeyPatch) -> tuple[Mock, Mock, Mock]:
    processor = Mock(spec=query_runner.TraceProcessor)
    get_processor = Mock(return_value=processor)
    api = Mock(side_effect=lambda *args, **kwargs: pd.DataFrame({"backend": ["api"]}))
    cli = Mock(side_effect=lambda *args, **kwargs: pd.DataFrame({"backend": ["cli"]}))
    monkeypatch.setattr(query_runner, "get_trace_processor", get_processor)
    monkeypatch.setattr(query_runner, "run_query_using_tp_python_api", api)
    monkeypatch.setattr(query_runner, "run_query_using_cli_subprocess", cli)
    return get_processor, api, cli


def _selection(backend: str) -> Generator[None, None, None]:
    request = SimpleNamespace(config=SimpleNamespace(getoption=lambda option: backend))
    return hooks._backend_override.__wrapped__(request)


@contextmanager
def _selected_backend(backend: str) -> Iterator[None]:
    selection = _selection(backend)
    next(selection)
    try:
        yield
    finally:
        next(selection, None)


def _load_plugin(path: Path) -> ModuleType:
    path.write_text(
        "from pyfetto.perfetto_parser.query_runner import run_query as query\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_api_selection_reaches_existing_and_late_aliases(
    backends: tuple[Mock, Mock, Mock], tmp_path: Path
) -> None:
    get_processor, api, cli = backends
    early_plugin = _load_plugin(tmp_path / "early_plugin.py")
    saved_query = query_runner.run_query

    with _selected_backend("api"):
        late_plugin = _load_plugin(tmp_path / "late_plugin.py")
        for query in (
            query_runner.run_query,
            package_query,
            power.run_query,
            saved_query,
            early_plugin.query,
            late_plugin.query,
        ):
            result = query("synthetic.trace", "SELECT 1")
            assert result["backend"].tolist() == ["api"]

    assert get_processor.call_count == api.call_count == 6
    cli.assert_not_called()


def test_explicit_processor_is_preserved(backends: tuple[Mock, Mock, Mock]) -> None:
    get_processor, api, cli = backends
    explicit = Mock(spec=query_runner.TraceProcessor)

    with _selected_backend("api"):
        result = power.run_query(
            "synthetic.trace", "SELECT 1", trace_processor=explicit
        )

    assert result["backend"].tolist() == ["api"]
    api.assert_called_once_with("synthetic.trace", "SELECT 1", trace_processor=explicit)
    get_processor.assert_not_called()
    cli.assert_not_called()


def test_cli_selection_does_not_replace_dispatch(
    backends: tuple[Mock, Mock, Mock], tmp_path: Path
) -> None:
    get_processor, api, cli = backends
    plugin = _load_plugin(tmp_path / "plugin.py")
    original = query_runner.run_query

    with _selected_backend("cli"):
        assert query_runner.run_query is original
        assert query_runner.run_query_using_cli_subprocess is cli
        for query in (query_runner.run_query, power.run_query, plugin.query):
            assert query("synthetic.trace", "SELECT 1")["backend"].tolist() == ["cli"]

    assert cli.call_count == 3
    api.assert_not_called()
    get_processor.assert_not_called()


def test_captured_parity_cli_stays_explicit_but_module_fallback_switches(
    backends: tuple[Mock, Mock, Mock],
) -> None:
    get_processor, api, cli = backends
    captured_cli = query_runner.run_query_using_cli_subprocess
    captured_api = query_runner.run_query_using_tp_python_api

    with _selected_backend("api"):
        assert captured_cli("synthetic.trace", "SELECT 1")["backend"].tolist() == [
            "cli"
        ]
        assert captured_api(
            "synthetic.trace", "SELECT 1", trace_processor=get_processor.return_value
        )["backend"].tolist() == ["api"]
        result = query_runner.run_query_using_cli_subprocess(
            "synthetic.trace", "SELECT 1"
        )
        assert result["backend"].tolist() == ["api"]

    assert cli.call_count == 1 and api.call_count == 2


@pytest.mark.parametrize("finish", ["normal", "close"])
def test_backend_fixture_restores_dispatch(
    backends: tuple[Mock, Mock, Mock], finish: str
) -> None:
    original = query_runner.run_query
    fallback = query_runner.run_query_using_cli_subprocess
    selection = _selection("api")
    try:
        next(selection)
        if finish == "close":
            selection.close()
        else:
            next(selection, None)
        assert query_runner.run_query is original
        assert query_runner.run_query_using_cli_subprocess is fallback
    finally:
        selection.close()
        query_runner.run_query = original
        query_runner.run_query_using_cli_subprocess = fallback
