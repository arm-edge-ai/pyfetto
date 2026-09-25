"""Check cache ownership using the SDK's real processor cleanup methods."""

from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
import gc
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import weakref

from perfetto.trace_processor import TraceProcessor, TraceProcessorConfig
import pytest

from pyfetto.perfetto_parser import query_runner


@dataclass(frozen=True)
class ProcessorResources:
    process: Mock
    connection: Mock


@pytest.fixture
def resources(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[ProcessorResources]]:
    created: list[ProcessorResources] = []

    def initialise(
        processor: TraceProcessor, *, trace: str, config: TraceProcessorConfig
    ) -> None:
        resource = ProcessorResources(
            process=Mock(spec=["kill", "wait", "send_signal"]),
            connection=Mock(spec=["close"]),
        )
        processor.subprocess = resource.process
        processor.http = SimpleNamespace(conn=resource.connection)
        created.append(resource)

    # Avoid real processes whilst retaining the SDK's __del__ and close methods.
    monkeypatch.setattr(TraceProcessor, "__init__", initialise)
    monkeypatch.setenv("TRACE_PROCESSOR_SHELL", "synthetic-processor")
    existing_cache = query_runner._get_trace_processor
    cache = lru_cache(**existing_cache.cache_parameters())(existing_cache.__wrapped__)
    monkeypatch.setattr(query_runner, "_get_trace_processor", cache)
    try:
        yield created
    finally:
        cache.cache_clear()
        gc.collect()


def load_trace(tmp_path: Path, index: int) -> TraceProcessor:
    trace = tmp_path / f"trace-{index}.pftrace"
    trace.write_text("synthetic trace", encoding="utf-8")
    return query_runner.get_trace_processor(str(trace))


def assert_released(resource: ProcessorResources) -> None:
    resource.process.wait.assert_called_once_with()
    resource.connection.close.assert_called_once_with()


def test_eviction_releases_unreferenced_processors(
    resources: list[ProcessorResources], tmp_path: Path
) -> None:
    references = [weakref.ref(load_trace(tmp_path, index)) for index in range(6)]
    gc.collect()

    assert query_runner._get_trace_processor.cache_info().currsize == 4
    assert [reference() is not None for reference in references] == [
        False,
        False,
        True,
        True,
        True,
        True,
    ]
    for resource in resources[:2]:
        assert_released(resource)
    for resource in resources[2:]:
        resource.process.wait.assert_not_called()


def test_cache_clear_releases_unreferenced_processors(
    resources: list[ProcessorResources], tmp_path: Path
) -> None:
    references = [weakref.ref(load_trace(tmp_path, index)) for index in range(2)]
    query_runner._get_trace_processor.cache_clear()
    gc.collect()

    assert all(reference() is None for reference in references)
    for resource in resources:
        assert_released(resource)


@pytest.mark.parametrize("release", ["evict", "clear"])
def test_caller_keeps_processor_after_cache_release(
    resources: list[ProcessorResources], tmp_path: Path, release: str
) -> None:
    processor = load_trace(tmp_path, 0)
    reference = weakref.ref(processor)
    if release == "evict":
        for index in range(1, 5):
            load_trace(tmp_path, index)
    else:
        query_runner._get_trace_processor.cache_clear()
    gc.collect()

    assert reference() is processor
    resources[0].process.wait.assert_not_called()
    resources[0].connection.close.assert_not_called()

    del processor
    gc.collect()
    assert reference() is None
    assert_released(resources[0])


def test_unchanged_trace_is_reused_and_changed_trace_is_reloaded(
    resources: list[ProcessorResources], tmp_path: Path
) -> None:
    processor = load_trace(tmp_path, 0)
    trace = tmp_path / "trace-0.pftrace"
    assert query_runner.get_trace_processor(str(trace)) is processor
    assert len(resources) == 1

    # A different size avoids depending on filesystem timestamp resolution.
    trace.write_text("changed synthetic trace content", encoding="utf-8")
    replacement = query_runner.get_trace_processor(str(trace))
    assert replacement is not processor
    assert query_runner.get_trace_processor(str(trace)) is replacement
    assert len(resources) == 2
    resources[0].process.wait.assert_not_called()
    resources[1].process.wait.assert_not_called()
