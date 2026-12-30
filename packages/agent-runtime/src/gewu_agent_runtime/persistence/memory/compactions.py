"""Conversation compaction persistence operations for InMemoryRuntimeStore."""

from __future__ import annotations

from gewu_agent_runtime.domain import (
    AgentRunStatus,
    ConversationCompaction,
    ConversationCompactionCommit,
    ConversationState,
)
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError, MessageWriteConflictError
from gewu_agent_runtime.persistence.memory.base import InMemoryStoreBase
from gewu_agent_runtime.persistence.protected import (
    hydrated_compaction,
    stored_compaction,
    stored_message,
)
from gewu_core.time import utc_now


class InMemoryCompactionStoreMixin(InMemoryStoreBase):
    """In-memory compaction lookup and run-fenced atomic commits."""

    async def get_latest_compaction(
        self,
        conversation_id: str,
    ) -> ConversationCompaction | None:
        async with self._lock:
            conversation = self._require_conversation(conversation_id)
            value = self._compactions.get(conversation.latest_compaction_id)
            return (
                hydrated_compaction(value, self._protected_payload_cipher)
                if value is not None
                else None
            )

    async def get_compaction(
        self,
        conversation_id: str,
        compaction_id: str,
    ) -> ConversationCompaction | None:
        async with self._lock:
            self._require_conversation(conversation_id)
            value = self._compactions.get(compaction_id)
            if value is None or value.conversation_id != conversation_id:
                return None
            return hydrated_compaction(value, self._protected_payload_cipher)

    async def save_compaction(
        self,
        compaction: ConversationCompaction,
        *,
        expected_previous_id: str,
    ) -> ConversationCompaction:
        async with self._lock:
            conversation = self._require_conversation(compaction.conversation_id)
            if conversation.latest_compaction_id != expected_previous_id:
                raise ConcurrentWriteError("Conversation compaction boundary changed.")
            if compaction.previous_compaction_id != expected_previous_id:
                raise ConcurrentWriteError("Compaction does not extend the current boundary.")
            self._compactions[compaction.compaction_id] = stored_compaction(
                compaction,
                self._protected_payload_cipher,
                encrypt=self._encrypt_compactions,
            )
            self._conversations[conversation.conversation_id] = conversation.model_copy(
                update={
                    "latest_compaction_id": compaction.compaction_id,
                    "updated_at": utc_now(),
                }
            )
            return compaction.model_copy(deep=True)

    async def commit_compaction_for_run(
        self,
        commit: ConversationCompactionCommit,
        run_id: str,
    ) -> bool:
        async with self._lock:
            compaction = commit.compaction
            conversation = self._require_conversation(compaction.conversation_id)
            run = self._runs.get(run_id)
            if (
                run is None
                or run.conversation_id != conversation.conversation_id
                or run.status is not AgentRunStatus.RUNNING
                or conversation.active_run_id != run_id
                or conversation.latest_compaction_id != commit.expected_previous_id
            ):
                return False
            changed_kinds = set(commit.state_payloads) | set(commit.delete_state_kinds)
            if len(changed_kinds) != len(commit.state_payloads) + len(commit.delete_state_kinds):
                raise ValueError("Compaction cannot save and delete the same state kind.")
            existing_ids = self._existing_message_ids()
            message_ids = [item.message_id for item in commit.messages]
            if len(message_ids) != len(set(message_ids)) or any(
                value in existing_ids for value in message_ids
            ):
                raise MessageWriteConflictError("Compaction lifecycle message ID already exists.")

            start = conversation.next_sequence
            persisted = tuple(
                stored_message(
                    message,
                    conversation_id=conversation.conversation_id,
                    sequence=start + index,
                    cipher=self._protected_payload_cipher,
                    encrypt=self._encrypt_protected_payloads,
                )
                for index, message in enumerate(commit.messages)
            )
            new_states: dict[str, ConversationState] = {}
            for kind, payload in commit.state_payloads.items():
                current = self._states.get((conversation.conversation_id, kind))
                new_states[kind] = ConversationState(
                    conversation_id=conversation.conversation_id,
                    kind=kind,
                    revision=(current.revision if current is not None else 0) + 1,
                    payload=payload,
                )

            self._messages[conversation.conversation_id].extend(persisted)
            for kind, state in new_states.items():
                self._states[(conversation.conversation_id, kind)] = state
            for kind in commit.delete_state_kinds:
                self._states.pop((conversation.conversation_id, kind), None)
            self._compactions[compaction.compaction_id] = stored_compaction(
                compaction,
                self._protected_payload_cipher,
                encrypt=self._encrypt_compactions,
            )
            self._conversations[conversation.conversation_id] = conversation.model_copy(
                update={
                    "next_sequence": start + len(persisted),
                    "latest_compaction_id": compaction.compaction_id,
                    "updated_at": utc_now(),
                }
            )
            return True
