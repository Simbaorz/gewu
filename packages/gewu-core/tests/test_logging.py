"""Tests for bounded process logging isolation."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Iterator

import pytest
from pydantic import ValidationError

from gewu_core.logging import (
    LoggingSettings,
    configure_logging,
    init_logging,
    logging_queue_stats,
    shutdown_logging,
)


def test_logging_settings_only_accept_runtime_consumed_values() -> None:
    assert LoggingSettings(level="DEBUG", queue_capacity=128).model_dump() == {
        "level": "DEBUG",
        "queue_capacity": 128,
    }
    with pytest.raises(ValidationError, match="json_format"):
        LoggingSettings.model_validate({"json_format": True})


class _BlockingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()
        self.thread_ids: list[int] = []
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.thread_ids.append(threading.get_ident())
        self.started.set()
        self.release.wait(timeout=5)
        self.messages.append(self.format(record))


class _RecordingHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        self.messages.append(self.format(record))


@pytest.fixture
def isolated_root_logger() -> Iterator[logging.Logger]:
    shutdown_logging()
    root = logging.getLogger()
    old_handlers = list(root.handlers)
    old_level = root.level
    try:
        root.handlers[:] = []
        root.setLevel(logging.INFO)
        yield root
    finally:
        shutdown_logging()
        root.handlers[:] = old_handlers
        root.setLevel(old_level)


async def test_slow_sink_never_runs_on_event_loop_thread(
    isolated_root_logger: logging.Logger,
) -> None:
    sink = _BlockingHandler()
    isolated_root_logger.addHandler(sink)
    configure_logging(LoggingSettings(queue_capacity=8))
    event_loop_thread = threading.get_ident()

    logging.getLogger("test.slow").info("message %s", "value")

    assert sink.started.wait(timeout=1)
    assert sink.thread_ids[0] != event_loop_thread
    await asyncio.sleep(0)
    sink.release.set()
    shutdown_logging()
    assert sink.messages == ["message value"]


def test_full_queue_drops_without_blocking_request_thread(
    isolated_root_logger: logging.Logger,
) -> None:
    sink = _BlockingHandler()
    isolated_root_logger.addHandler(sink)
    configure_logging(LoggingSettings(queue_capacity=1))
    logger = logging.getLogger("test.full")
    logger.info("in-flight")
    assert sink.started.wait(timeout=1)
    logger.info("queued")

    started = time.perf_counter()
    logger.info("must-drop")
    elapsed = time.perf_counter() - started

    stats = logging_queue_stats()
    assert elapsed < 0.1
    assert stats.capacity == 1
    assert stats.queued == 1
    assert stats.dropped_total == 1
    assert stats.dropped_pending_notice == 1
    sink.release.set()
    shutdown_logging()


def test_shutdown_restores_handlers_and_stops_listener(
    isolated_root_logger: logging.Logger,
) -> None:
    sink = logging.NullHandler()
    isolated_root_logger.addHandler(sink)
    configure_logging(LoggingSettings())

    assert logging_queue_stats().listener_alive is True
    assert isolated_root_logger.handlers != [sink]

    shutdown_logging()

    assert sink in isolated_root_logger.handlers
    assert all(
        handler.__class__.__name__ != "_DeferredQueueHandler"
        for handler in isolated_root_logger.handlers
    )
    assert logging_queue_stats().listener_alive is False


@pytest.mark.parametrize("named_arguments", [False, True])
def test_queue_preserves_third_party_exception_details(
    isolated_root_logger: logging.Logger,
    named_arguments: bool,
) -> None:
    sink = _RecordingHandler()
    isolated_root_logger.addHandler(sink)
    configure_logging(LoggingSettings(queue_capacity=8))
    logger = logging.getLogger("third.party")

    try:
        raise RuntimeError("upstream response was not JSON")
    except RuntimeError as exc:
        if named_arguments:
            logger.error(
                "Third-party request failed error=%(error)s",
                {"error": exc},
                exc_info=True,
                stack_info=True,
            )
        else:
            logger.error(
                "Third-party request failed error=%s",
                exc,
                exc_info=True,
                stack_info=True,
            )

    shutdown_logging()
    rendered = "\n".join(sink.messages)
    assert rendered.startswith("Third-party request failed error=upstream response was not JSON")
    assert "RuntimeError: upstream response was not JSON" in rendered
    assert "Traceback (most recent call last):" in rendered
    assert "Stack (most recent call last):" in rendered


def test_bootstrap_preserves_factory_and_late_third_party_exception_details(
    isolated_root_logger: logging.Logger,
) -> None:
    original_factory = logging.getLogRecordFactory()
    init_logging()
    assert logging.getLogRecordFactory() is original_factory
    sink = _RecordingHandler()
    logger = logging.getLogger("late.third.party")
    old_handlers = list(logger.handlers)
    old_propagate = logger.propagate
    logger.handlers[:] = [sink]
    logger.propagate = False
    try:
        try:
            raise OSError("configuration file is unavailable")
        except OSError:
            logger.exception("Startup failed")

        assert len(sink.messages) == 1
        assert sink.messages[0].startswith("Startup failed\nTraceback")
        assert "OSError: configuration file is unavailable" in sink.messages[0]
    finally:
        logger.handlers[:] = old_handlers
        logger.propagate = old_propagate


def test_queue_copies_records_for_each_output_target(
    isolated_root_logger: logging.Logger,
) -> None:
    root_sink = _RecordingHandler()
    child_sink = _RecordingHandler()
    isolated_root_logger.addHandler(root_sink)
    logger = logging.getLogger("test.multiple.outputs")
    old_handlers = list(logger.handlers)
    old_propagate = logger.propagate
    logger.handlers[:] = [child_sink]
    logger.propagate = True
    try:
        configure_logging(LoggingSettings(queue_capacity=8))
        record = logging.LogRecord(logger.name, logging.INFO, __file__, 0, "value=%s", (42,), None)

        logger.handle(record)
        shutdown_logging()

        assert root_sink.messages == ["value=42"]
        assert child_sink.messages == ["value=42"]
        assert root_sink.records[0] is not record
        assert child_sink.records[0] is not record
        assert root_sink.records[0] is not child_sink.records[0]
        assert not hasattr(record, "_gewu_log_sinks")
        assert not hasattr(record, "message")
    finally:
        shutdown_logging()
        logger.handlers[:] = old_handlers
        logger.propagate = old_propagate
