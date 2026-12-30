"""Conversation state and atomic Pending Ask persistence for InMemoryRuntimeStore."""

from __future__ import annotations

from datetime import datetime

from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    ConversationState,
    NewConversationMessage,
    RunTimingSummary,
)
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError, MessageWriteConflictError
from gewu_agent_runtime.persistence.memory.base import InMemoryStoreBase
from gewu_agent_runtime.persistence.protected import stored_message
from gewu_core.time import utc_now


class InMemoryStateStoreMixin(InMemoryStoreBase):
    """In-memory conversation state revisions and Pending Ask transitions."""

    async def get_state(
        self,
        conversation_id: str,
        kind: str,
        *,
        include_expired: bool = False,
    ) -> ConversationState | None:
        async with self._lock:
            value = self._states.get((conversation_id, kind))
            if (
                not include_expired
                and value is not None
                and value.expires_at is not None
                and value.expires_at <= utc_now()
            ):
                return None
            return value.model_copy(deep=True) if value is not None else None

    async def list_expired_states(
        self,
        kind: str,
        expires_before: datetime,
        *,
        after: ConversationState | None = None,
        limit: int = 100,
    ) -> tuple[ConversationState, ...]:
        if limit < 1:
            raise ValueError("Expired state page limit must be positive.")
        if after is not None and after.expires_at is None:
            raise ValueError("Expired state cursor must have expires_at.")
        async with self._lock:
            values = [
                value
                for value in self._states.values()
                if value.kind == kind
                and value.expires_at is not None
                and value.expires_at <= expires_before
                and (
                    after is None
                    or (value.expires_at, value.conversation_id)
                    > (after.expires_at, after.conversation_id)
                )
            ]
            values.sort(key=lambda value: (value.expires_at, value.conversation_id))
            return tuple(value.model_copy(deep=True) for value in values[:limit])

    async def save_state(
        self,
        state: ConversationState,
        *,
        expected_revision: int,
    ) -> ConversationState:
        async with self._lock:
            self._require_conversation(state.conversation_id)
            current = self._states.get((state.conversation_id, state.kind))
            actual_revision = current.revision if current is not None else 0
            if actual_revision != expected_revision or state.revision != expected_revision + 1:
                raise ConcurrentWriteError("Conversation state revision changed.")
            stored = state.model_copy(update={"updated_at": utc_now()}, deep=True)
            self._states[(state.conversation_id, state.kind)] = stored
            return stored.model_copy(deep=True)

    async def save_state_for_run(
        self,
        run_id: str,
        state: ConversationState,
        *,
        expected_revision: int,
    ) -> ConversationState | None:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.conversation_id != state.conversation_id:
                return None
            conversation = self._require_conversation(state.conversation_id)
            if run.status is not AgentRunStatus.RUNNING or conversation.active_run_id != run_id:
                return None
            current = self._states.get((state.conversation_id, state.kind))
            actual_revision = current.revision if current is not None else 0
            if actual_revision != expected_revision or state.revision != expected_revision + 1:
                raise ConcurrentWriteError("Conversation state revision changed.")
            stored = state.model_copy(update={"updated_at": utc_now()}, deep=True)
            self._states[(state.conversation_id, state.kind)] = stored
            return stored.model_copy(deep=True)

    async def delete_state(
        self,
        conversation_id: str,
        kind: str,
        *,
        expected_revision: int | None = None,
    ) -> None:
        async with self._lock:
            current = self._states.get((conversation_id, kind))
            if current is None:
                return
            if expected_revision is not None and current.revision != expected_revision:
                raise ConcurrentWriteError("Conversation state revision changed.")
            self._states.pop((conversation_id, kind), None)

    async def delete_state_for_run(
        self,
        run_id: str,
        conversation_id: str,
        kind: str,
        *,
        expected_revision: int | None = None,
    ) -> bool:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.conversation_id != conversation_id:
                return False
            conversation = self._require_conversation(conversation_id)
            if run.status is not AgentRunStatus.RUNNING or conversation.active_run_id != run_id:
                return False
            current = self._states.get((conversation_id, kind))
            if current is None:
                return True
            if expected_revision is not None and current.revision != expected_revision:
                raise ConcurrentWriteError("Conversation state revision changed.")
            self._states.pop((conversation_id, kind), None)
            return True

    async def commit_pending_ask(
        self,
        run_id: str,
        *,
        state: ConversationState,
        message: NewConversationMessage,
        timing_summary: RunTimingSummary | None = None,
    ) -> AgentRun | None:
        if (
            state.kind != "pending_ask"
            or state.revision != 1
            or state.payload.get("run_id") != run_id
            or message.run_id != run_id
        ):
            raise ValueError("Pending Ask commit must reference one new state for its active run.")
        async with self._lock:
            run = self._runs.get(run_id)
            if (
                run is None
                or run.status is not AgentRunStatus.RUNNING
                or run.conversation_id != state.conversation_id
                or (state.conversation_id, state.kind) in self._states
            ):
                return None
            conversation = self._require_conversation(run.conversation_id)
            if conversation.active_run_id != run_id:
                return None
            if message.message_id in self._existing_message_ids():
                raise MessageWriteConflictError("Message ID already exists.")
            now = utc_now()
            persisted = stored_message(
                message,
                conversation_id=run.conversation_id,
                sequence=conversation.next_sequence,
                cipher=self._protected_payload_cipher,
                encrypt=self._encrypt_protected_payloads,
            )
            self._messages[run.conversation_id].append(persisted)
            self._states[(state.conversation_id, state.kind)] = state.model_copy(
                update={"updated_at": now},
                deep=True,
            )
            self._conversations[run.conversation_id] = conversation.model_copy(
                update={
                    "next_sequence": conversation.next_sequence + 1,
                    "active_run_id": None,
                    "updated_at": now,
                }
            )
            waiting_updates: dict[str, object] = {
                "status": AgentRunStatus.WAITING_INPUT,
                "updated_at": now,
            }
            if timing_summary is not None:
                waiting_updates["duration_ms"] = timing_summary.duration_ms
                waiting_updates["timing_summary"] = timing_summary
            waiting = run.model_copy(update=waiting_updates)
            self._runs[run_id] = waiting
            return waiting.model_copy(deep=True)

    async def resolve_pending_ask(
        self,
        run_id: str,
        *,
        state_revision: int,
        message: NewConversationMessage,
        error_code: str,
        error_message: str,
        conversation_id: str | None = None,
    ) -> AgentRun | None:
        if message.run_id != run_id:
            raise ValueError("Pending Ask resolution message must reference its waiting run.")
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.status is not AgentRunStatus.WAITING_INPUT:
                return None
            state_key = (run.conversation_id, "pending_ask")
            state = self._states.get(state_key)
            if (
                state is None
                or state.revision != state_revision
                or state.payload.get("run_id") != run_id
            ):
                return None
            conversation = self._require_conversation(run.conversation_id)
            if message.message_id in self._existing_message_ids():
                raise MessageWriteConflictError("Message ID already exists.")
            now = utc_now()
            persisted = stored_message(
                message,
                conversation_id=run.conversation_id,
                sequence=conversation.next_sequence,
                cipher=self._protected_payload_cipher,
                encrypt=self._encrypt_protected_payloads,
            )
            self._messages[run.conversation_id].append(persisted)
            self._states.pop(state_key, None)
            self._conversations[run.conversation_id] = conversation.model_copy(
                update={"next_sequence": conversation.next_sequence + 1, "updated_at": now}
            )
            resolved_timing = (
                run.timing_summary.with_wall_ms(started_at=run.started_at, finished_at=now)
                if run.timing_summary is not None
                else None
            )
            resolved = run.model_copy(
                update={
                    "status": AgentRunStatus.CANCELLED,
                    "error_code": error_code,
                    "error_message": error_message,
                    "finished_at": now,
                    **(
                        {
                            "duration_ms": resolved_timing.duration_ms,
                            "timing_summary": resolved_timing,
                        }
                        if resolved_timing is not None
                        else {}
                    ),
                    "updated_at": now,
                }
            )
            self._runs[run_id] = resolved
            return resolved.model_copy(deep=True)

    async def commit_ask_answer(
        self,
        run_id: str,
        *,
        state_revision: int,
        message: NewConversationMessage,
    ) -> bool:
        if message.run_id != run_id:
            raise ValueError("Ask answer message must reference its active run.")
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None or run.status is not AgentRunStatus.RUNNING:
                return False
            state_key = (run.conversation_id, "pending_ask")
            state = self._states.get(state_key)
            if (
                state is None
                or state.revision != state_revision
                or state.payload.get("run_id") != run_id
            ):
                return False
            conversation = self._require_conversation(run.conversation_id)
            if conversation.active_run_id != run_id:
                return False
            if message.message_id in self._existing_message_ids():
                raise MessageWriteConflictError("Message ID already exists.")
            now = utc_now()
            persisted = stored_message(
                message,
                conversation_id=run.conversation_id,
                sequence=conversation.next_sequence,
                cipher=self._protected_payload_cipher,
                encrypt=self._encrypt_protected_payloads,
            )
            self._messages[run.conversation_id].append(persisted)
            self._states.pop(state_key, None)
            self._conversations[run.conversation_id] = conversation.model_copy(
                update={"next_sequence": conversation.next_sequence + 1, "updated_at": now}
            )
            return True
