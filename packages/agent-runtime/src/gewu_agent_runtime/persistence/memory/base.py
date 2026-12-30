"""Shared base state and helpers for InMemoryRuntimeStore."""

from __future__ import annotations

import asyncio

from gewu_agent_runtime.domain import (
    AgentRun,
    Conversation,
    ConversationCompaction,
    ConversationMessage,
    ConversationState,
    StoredAttachment,
)
from gewu_agent_runtime.persistence.errors import EntityNotFoundError
from gewu_agent_runtime.persistence.protected import ProtectedPayloadCipher, hydrated_message


class InMemoryStoreBase:
    """Shared in-memory tables, lock, and payload hydration helpers."""

    def __init__(
        self,
        *,
        protected_payload_cipher: ProtectedPayloadCipher | None = None,
        encrypt_protected_payloads: bool = False,
        encrypt_compactions: bool = False,
    ) -> None:
        if (encrypt_protected_payloads or encrypt_compactions) and protected_payload_cipher is None:
            raise ValueError("Enabled Runtime encryption requires a protected payload cipher.")
        self._conversations: dict[str, Conversation] = {}
        self._messages: dict[str, list[ConversationMessage]] = {}
        self._attachments: dict[str, StoredAttachment] = {}
        self._runs: dict[str, AgentRun] = {}
        self._idempotency: dict[tuple[str, str, str], str] = {}
        self._states: dict[tuple[str, str], ConversationState] = {}
        self._compactions: dict[str, ConversationCompaction] = {}
        self._protected_payload_cipher = protected_payload_cipher
        self._encrypt_protected_payloads = encrypt_protected_payloads
        self._encrypt_compactions = encrypt_compactions
        self._lock = asyncio.Lock()

    def _hydrate_message(self, message: ConversationMessage) -> ConversationMessage:
        return hydrated_message(message, self._protected_payload_cipher)

    def _existing_message_ids(self) -> set[str]:
        return {
            message.message_id
            for conversation_messages in self._messages.values()
            for message in conversation_messages
        }

    def _require_conversation(self, conversation_id: str) -> Conversation:
        try:
            return self._conversations[conversation_id]
        except KeyError as exc:
            raise EntityNotFoundError("Conversation does not exist.") from exc
