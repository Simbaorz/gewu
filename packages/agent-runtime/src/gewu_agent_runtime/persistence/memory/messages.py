"""Message append and query operations for InMemoryRuntimeStore."""

from __future__ import annotations

from collections.abc import Sequence

from gewu_agent_runtime.domain import (
    AgentRunStatus,
    ConversationMessage,
    NewConversationMessage,
    RunTimingSummary,
)
from gewu_agent_runtime.persistence.errors import MessageWriteConflictError
from gewu_agent_runtime.persistence.memory.base import InMemoryStoreBase
from gewu_agent_runtime.persistence.protected import stored_message
from gewu_core.time import utc_now


class InMemoryMessageStoreMixin(InMemoryStoreBase):
    """In-memory message sequence allocation and history queries."""

    async def append_messages(
        self,
        conversation_id: str,
        messages: Sequence[NewConversationMessage],
    ) -> tuple[ConversationMessage, ...]:
        if not messages:
            return ()
        async with self._lock:
            conversation = self._require_conversation(conversation_id)
            existing_ids = self._existing_message_ids()
            message_ids = [item.message_id for item in messages]
            if len(message_ids) != len(set(message_ids)) or any(
                message_id in existing_ids for message_id in message_ids
            ):
                raise MessageWriteConflictError("Message ID already exists.")
            sequence = conversation.next_sequence
            persisted = tuple(
                stored_message(
                    message,
                    conversation_id=conversation_id,
                    sequence=sequence + index,
                    cipher=self._protected_payload_cipher,
                    encrypt=self._encrypt_protected_payloads,
                )
                for index, message in enumerate(messages)
            )
            self._messages[conversation_id].extend(persisted)
            self._conversations[conversation_id] = conversation.model_copy(
                update={"next_sequence": sequence + len(persisted), "updated_at": utc_now()}
            )
            return tuple(self._hydrate_message(item) for item in persisted)

    async def append_messages_for_run(
        self,
        run_id: str,
        messages: Sequence[NewConversationMessage],
        *,
        finish_status: AgentRunStatus | None = None,
        error_code: str = "",
        error_message: str = "",
        timing_summary: RunTimingSummary | None = None,
    ) -> tuple[ConversationMessage, ...] | None:
        if finish_status is not None and finish_status not in {
            AgentRunStatus.COMPLETED,
            AgentRunStatus.FAILED,
            AgentRunStatus.CANCELLED,
        }:
            raise ValueError("A run-fenced message commit can only finish in a terminal state.")
        if any(message.run_id != run_id for message in messages):
            raise ValueError("Every run-fenced message must reference its owning run.")
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return None
            conversation = self._require_conversation(run.conversation_id)
            if run.status is not AgentRunStatus.RUNNING or conversation.active_run_id != run_id:
                return None
            existing_ids = self._existing_message_ids()
            message_ids = [item.message_id for item in messages]
            if len(message_ids) != len(set(message_ids)) or any(
                message_id in existing_ids for message_id in message_ids
            ):
                raise MessageWriteConflictError("Message ID already exists.")
            now = utc_now()
            persisted = tuple(
                stored_message(
                    message,
                    conversation_id=run.conversation_id,
                    sequence=conversation.next_sequence + index,
                    cipher=self._protected_payload_cipher,
                    encrypt=self._encrypt_protected_payloads,
                )
                for index, message in enumerate(messages)
            )
            self._messages[run.conversation_id].extend(persisted)
            conversation_changes: dict[str, object] = {
                "next_sequence": conversation.next_sequence + len(persisted),
                "updated_at": now,
            }
            if finish_status is not None:
                conversation_changes["active_run_id"] = None
                run_updates: dict[str, object] = {
                    "status": finish_status,
                    "error_code": error_code,
                    "error_message": error_message,
                    "finished_at": now,
                    "updated_at": now,
                }
                if timing_summary is not None:
                    run_updates["duration_ms"] = timing_summary.duration_ms
                    run_updates["timing_summary"] = timing_summary
                self._runs[run_id] = run.model_copy(update=run_updates)
            self._conversations[run.conversation_id] = conversation.model_copy(
                update=conversation_changes
            )
            return tuple(self._hydrate_message(item) for item in persisted)

    async def list_messages(
        self,
        conversation_id: str,
        *,
        after_sequence: int = 0,
        through_sequence: int | None = None,
    ) -> tuple[ConversationMessage, ...]:
        async with self._lock:
            self._require_conversation(conversation_id)
            return tuple(
                self._hydrate_message(item)
                for item in self._messages[conversation_id]
                if item.sequence > after_sequence
                and (through_sequence is None or item.sequence <= through_sequence)
            )

    async def list_messages_for_run(
        self,
        run_id: str,
    ) -> tuple[ConversationMessage, ...]:
        async with self._lock:
            run = self._runs.get(run_id)
            if run is None:
                return ()
            return tuple(
                self._hydrate_message(item)
                for item in self._messages[run.conversation_id]
                if item.run_id == run_id
            )

    async def list_message_page(
        self,
        conversation_id: str,
        *,
        after_sequence: int = 0,
        before_sequence: int | None = None,
        limit: int = 100,
    ) -> tuple[ConversationMessage, ...]:
        if limit < 1:
            raise ValueError("Message page limit must be positive.")
        async with self._lock:
            self._require_conversation(conversation_id)
            values = (
                item
                for item in self._messages[conversation_id]
                if item.sequence > after_sequence
                and (before_sequence is None or item.sequence < before_sequence)
            )
            return tuple(self._hydrate_message(item) for item in list(values)[:limit])

    async def list_recent_messages(
        self,
        conversation_id: str,
        *,
        limit: int,
        before_sequence: int | None = None,
    ) -> tuple[ConversationMessage, ...]:
        if limit < 1:
            raise ValueError("Recent message limit must be positive.")
        async with self._lock:
            self._require_conversation(conversation_id)
            values = [
                item
                for item in self._messages[conversation_id]
                if before_sequence is None or item.sequence < before_sequence
            ][-limit:]
            return tuple(self._hydrate_message(item) for item in values)
