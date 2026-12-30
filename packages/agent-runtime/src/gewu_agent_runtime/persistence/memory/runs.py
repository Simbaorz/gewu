"""Run and subagent execution persistence operations for InMemoryRuntimeStore."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any

from gewu_agent_runtime.domain import AgentRun, AgentRunStatus, Conversation, RunTimingSummary
from gewu_agent_runtime.persistence.errors import (
    ConcurrentWriteError,
    EntityNotFoundError,
    IdempotencyConflictError,
)
from gewu_agent_runtime.persistence.memory.base import InMemoryStoreBase
from gewu_agent_runtime.persistence.subagents import validate_child_run
from gewu_core.time import utc_now


class InMemoryRunStoreMixin(InMemoryStoreBase):
    """In-memory run lifecycle, idempotency, and subagent reconciliation."""

    async def get_subagent_run(
        self, parent_run_id: str, parent_tool_message_id: str
    ) -> AgentRun | None:
        async with self._lock:
            value = next(
                (
                    run
                    for run in self._runs.values()
                    if run.parent_run_id == parent_run_id
                    and run.parent_tool_message_id == parent_tool_message_id
                ),
                None,
            )
            return value.model_copy(deep=True) if value is not None else None

    async def reconcile_subagent_runs(self, parent_conversation_id: str) -> int:
        async with self._lock:
            conversation = self._conversations.get(parent_conversation_id)
            if conversation is None:
                return 0
            parents = {
                run.run_id: run
                for run in self._runs.values()
                if run.conversation_id == parent_conversation_id
            }
            count = 0
            now = utc_now()
            for child in tuple(self._runs.values()):
                parent = parents.get(child.parent_run_id or "")
                if parent is None or child.status not in {
                    AgentRunStatus.PENDING,
                    AgentRunStatus.RUNNING,
                }:
                    continue
                if (
                    parent.status is AgentRunStatus.RUNNING
                    and conversation.active_run_id == parent.run_id
                ):
                    continue
                self._runs[child.run_id] = child.model_copy(
                    update={
                        "status": AgentRunStatus.CANCELLED,
                        "error_code": "parent_run_ended",
                        "finished_at": now,
                        "updated_at": now,
                    }
                )
                child_conversation = self._require_conversation(child.conversation_id)
                if child_conversation.active_run_id == child.run_id:
                    self._conversations[child.conversation_id] = child_conversation.model_copy(
                        update={"active_run_id": None, "updated_at": now}
                    )
                count += 1
            return count

    async def create_subagent_run(self, conversation: Conversation, run: AgentRun) -> AgentRun:
        async with self._lock:
            parent = self._conversations.get(conversation.parent_conversation_id or "")
            parent_run = self._runs.get(run.parent_run_id or "")
            message = next(
                (
                    item
                    for item in self._messages.get(conversation.parent_conversation_id or "", [])
                    if item.message_id == run.parent_tool_message_id
                ),
                None,
            )
            validate_child_run(conversation, run, parent, parent_run, message)
            if (
                conversation.conversation_id in self._conversations
                or run.run_id in self._runs
                or any(
                    item.parent_tool_message_id == run.parent_tool_message_id
                    for item in self._runs.values()
                )
            ):
                raise ConcurrentWriteError("Child execution already exists.")
            now = utc_now()
            started = run.model_copy(
                update={"status": AgentRunStatus.RUNNING, "started_at": now, "updated_at": now},
                deep=True,
            )
            self._conversations[conversation.conversation_id] = conversation.model_copy(
                update={"active_run_id": run.run_id}, deep=True
            )
            self._messages[conversation.conversation_id] = []
            self._runs[run.run_id] = started
            return started.model_copy(deep=True)

    async def create_run(self, run: AgentRun) -> AgentRun:
        async with self._lock:
            self._require_conversation(run.conversation_id)
            if run.run_id in self._runs:
                raise ConcurrentWriteError("Run ID already exists.")
            if run.idempotency_key is not None:
                key = (run.invoker.subscriber_id, run.conversation_id, run.idempotency_key)
                existing_id = self._idempotency.get(key)
                if existing_id is not None:
                    existing = self._runs[existing_id]
                    if (
                        existing.request_id != run.request_id
                        or existing.input_snapshot != run.input_snapshot
                    ):
                        raise IdempotencyConflictError(
                            "Idempotency key belongs to a different request."
                        )
                    return existing.model_copy(deep=True)
                self._idempotency[key] = run.run_id
            self._runs[run.run_id] = run.model_copy(deep=True)
            return run.model_copy(deep=True)

    async def get_run(self, run_id: str) -> AgentRun | None:
        async with self._lock:
            value = self._runs.get(run_id)
            return value.model_copy(deep=True) if value is not None else None

    async def get_runs(self, run_ids: Sequence[str]) -> dict[str, AgentRun]:
        async with self._lock:
            return {
                run_id: self._runs[run_id].model_copy(deep=True)
                for run_id in dict.fromkeys(run_ids)
                if run_id in self._runs
            }

    async def get_latest_run(self, conversation_id: str) -> AgentRun | None:
        async with self._lock:
            values = [
                value for value in self._runs.values() if value.conversation_id == conversation_id
            ]
            if not values:
                return None
            latest = max(values, key=lambda value: (value.created_at, value.run_id))
            return latest.model_copy(deep=True)

    async def transition_run(
        self,
        run_id: str,
        *,
        expected: Sequence[AgentRunStatus],
        status: AgentRunStatus,
        error_code: str = "",
        error_message: str = "",
        expected_active_run_id: str | None = None,
        model_snapshot: dict[str, Any] | None = None,
        timing_summary: RunTimingSummary | None = None,
    ) -> AgentRun:
        async with self._lock:
            current = self._runs.get(run_id)
            if current is None:
                raise EntityNotFoundError("Run does not exist.")
            if current.status not in expected:
                raise ConcurrentWriteError(
                    f"Run is {current.status.value}; expected one of "
                    f"{', '.join(item.value for item in expected)}."
                )
            is_cancelled_timing_backfill = (
                current.status is AgentRunStatus.CANCELLED and status is AgentRunStatus.CANCELLED
            )
            if is_cancelled_timing_backfill and (
                timing_summary is None or current.timing_summary is not None
            ):
                raise ConcurrentWriteError("Run status changed.")
            conversation = self._require_conversation(current.conversation_id)
            conversation_changes: dict[str, object] = {}
            if status is AgentRunStatus.RUNNING:
                if conversation.active_run_id != expected_active_run_id:
                    raise ConcurrentWriteError("Run ownership changed before it was claimed.")
                conversation_changes["active_run_id"] = run_id
            elif current.status is AgentRunStatus.RUNNING:
                if conversation.active_run_id != run_id:
                    raise ConcurrentWriteError("Run ownership was lost before transition.")
                conversation_changes["active_run_id"] = None
            now = utc_now()
            if is_cancelled_timing_backfill:
                assert timing_summary is not None
                effective_finished_at = current.finished_at or now
                finalized = timing_summary.with_wall_ms(
                    started_at=current.started_at,
                    finished_at=effective_finished_at,
                )
                updated = current.model_copy(
                    update={
                        "finished_at": effective_finished_at,
                        "duration_ms": finalized.duration_ms,
                        "timing_summary": finalized,
                        "updated_at": now,
                    }
                )
                self._runs[run_id] = updated
                return updated.model_copy(deep=True)
            is_terminal = status in {
                AgentRunStatus.COMPLETED,
                AgentRunStatus.FAILED,
                AgentRunStatus.CANCELLED,
            }
            next_duration_ms = current.duration_ms
            next_timing = current.timing_summary
            if timing_summary is not None:
                next_duration_ms = timing_summary.duration_ms
                next_timing = timing_summary
            elif (
                current.status is AgentRunStatus.WAITING_INPUT and status is AgentRunStatus.RUNNING
            ):
                next_duration_ms = None
                next_timing = None
            elif (
                current.status is AgentRunStatus.WAITING_INPUT
                and is_terminal
                and current.timing_summary is not None
            ):
                next_timing = current.timing_summary.with_wall_ms(
                    started_at=current.started_at,
                    finished_at=now,
                )
                next_duration_ms = next_timing.duration_ms
            updated = current.model_copy(
                update={
                    "status": status,
                    "model_snapshot": (
                        copy.deepcopy(model_snapshot)
                        if model_snapshot is not None
                        else current.model_snapshot
                    ),
                    "error_code": error_code,
                    "error_message": error_message,
                    "started_at": current.started_at
                    or (now if status is AgentRunStatus.RUNNING else None),
                    "finished_at": now if is_terminal else None,
                    "duration_ms": next_duration_ms,
                    "timing_summary": next_timing,
                    "updated_at": now,
                }
            )
            self._runs[run_id] = updated
            if conversation_changes:
                conversation_changes["updated_at"] = now
                self._conversations[current.conversation_id] = conversation.model_copy(
                    update=conversation_changes
                )
            return updated.model_copy(deep=True)
