"""Monotonic per-run timing accumulator shared by engine, runtime, and subagents."""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import UTC, datetime

from gewu_agent_runtime.domain import RunTimingSummary


def _to_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


class RunTimingRecorder:
    """Track execution timing across a single run phase and merge prior Ask phases."""

    def __init__(
        self,
        *,
        base: RunTimingSummary | None = None,
        base_duration_ms: int | None = None,
        started_at: datetime | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._phase_started = clock()
        self._started_at = started_at
        self._base_duration_ms = (
            base.duration_ms if base is not None else max(0, base_duration_ms or 0)
        )
        self._prepare_ms = base.prepare_ms if base is not None else 0
        self._image_analysis_ms = base.image_analysis_ms if base is not None else 0
        self._compaction_ms = base.compaction_ms if base is not None else 0
        self._ttft_ms = base.ttft_ms if base is not None else None
        self._llm_ms = base.llm_ms if base is not None else 0
        self._llm_calls = base.llm_calls if base is not None else 0
        self._tool_ms = base.tool_ms if base is not None else 0
        self._tool_calls = base.tool_calls if base is not None else 0

    def now(self) -> float:
        return self._clock()

    def elapsed_ms(self, start: float) -> int:
        return max(0, round((self._clock() - start) * 1000))

    def set_started_at(self, started_at: datetime | None) -> None:
        if self._started_at is None and started_at is not None:
            self._started_at = started_at

    def add_prepare_ms(self, ms: int) -> None:
        if ms > 0:
            self._prepare_ms += ms

    def add_image_analysis_ms(self, ms: int) -> None:
        if ms > 0:
            self._image_analysis_ms += ms

    def add_compaction_ms(self, ms: int) -> None:
        if ms > 0:
            self._compaction_ms += ms

    def mark_first_output(self) -> None:
        if self._ttft_ms is None:
            self._ttft_ms = self._base_duration_ms + self.elapsed_ms(self._phase_started)

    def record_llm_call(self, elapsed_ms: int) -> None:
        self._llm_calls += 1
        if elapsed_ms > 0:
            self._llm_ms += elapsed_ms

    def record_tool_call(self, elapsed_ms: int) -> None:
        self._tool_calls += 1
        if elapsed_ms > 0:
            self._tool_ms += elapsed_ms

    def snapshot(self, *, finished_at: datetime | None = None) -> RunTimingSummary:
        duration_ms = self._base_duration_ms + self.elapsed_ms(self._phase_started)
        wall_ms: int | None = None
        if finished_at is not None and self._started_at is not None:
            raw_wall = round(
                (_to_utc(finished_at) - _to_utc(self._started_at)).total_seconds() * 1000
            )
            wall_ms = max(duration_ms, max(0, raw_wall))
        return RunTimingSummary(
            duration_ms=duration_ms,
            prepare_ms=self._prepare_ms,
            image_analysis_ms=self._image_analysis_ms,
            compaction_ms=self._compaction_ms,
            ttft_ms=self._ttft_ms,
            llm_ms=self._llm_ms,
            llm_calls=self._llm_calls,
            tool_ms=self._tool_ms,
            tool_calls=self._tool_calls,
            wall_ms=wall_ms,
        )
