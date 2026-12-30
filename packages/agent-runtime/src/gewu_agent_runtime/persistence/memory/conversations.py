"""Conversation and attachment persistence operations for InMemoryRuntimeStore."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from gewu_agent_runtime.domain import (
    AttachmentStatus,
    Conversation,
    ConversationPage,
    ConversationStatus,
    MessageKind,
    StoredAttachment,
)
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError
from gewu_agent_runtime.persistence.memory.base import InMemoryStoreBase
from gewu_core.time import utc_now


class InMemoryConversationStoreMixin(InMemoryStoreBase):
    """In-memory conversation and attachment lifecycle operations."""

    async def create_conversation(self, conversation: Conversation) -> Conversation:
        async with self._lock:
            if conversation.conversation_id in self._conversations:
                raise ConcurrentWriteError("Conversation already exists.")
            stored = conversation.model_copy(deep=True)
            self._conversations[stored.conversation_id] = stored
            self._messages[stored.conversation_id] = []
            return stored.model_copy(deep=True)

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        async with self._lock:
            value = self._conversations.get(conversation_id)
            return value.model_copy(deep=True) if value is not None else None

    async def list_conversations(
        self,
        owner: PrincipalRef,
        *,
        include_archived: bool = False,
        status: ConversationStatus | None = None,
        actor_role: str | None = None,
        agent_key: str | None = None,
        org_level_1: str | None = None,
        org_level_2: str | None = None,
        org_level_3: str | None = None,
        updated_after: datetime | None = None,
        updated_before: datetime | None = None,
        before_updated_at: datetime | None = None,
        before_conversation_id: str = "",
        limit: int = 30,
    ) -> ConversationPage:
        if limit < 1:
            raise ValueError("Conversation page limit must be positive.")
        after_utc = _utc(updated_after) if updated_after is not None else None
        before_utc = _utc(updated_before) if updated_before is not None else None
        cursor_utc = _utc(before_updated_at) if before_updated_at is not None else None
        async with self._lock:
            values = [
                value
                for value in self._conversations.values()
                if value.owner == owner
                and value.conversation_type == "main"
                and (
                    value.status is status
                    if status is not None
                    else (include_archived or value.status is ConversationStatus.ACTIVE)
                )
                and (actor_role is None or value.actor_role == actor_role)
                and (agent_key is None or value.agent_key == agent_key)
                and (org_level_1 is None or value.org_level_1 == org_level_1)
                and (org_level_2 is None or value.org_level_2 == org_level_2)
                and (org_level_3 is None or value.org_level_3 == org_level_3)
                and (after_utc is None or _utc(value.updated_at) >= after_utc)
                and (before_utc is None or _utc(value.updated_at) <= before_utc)
            ]
            total = len(values)
            if cursor_utc is not None:
                values = [
                    value
                    for value in values
                    if _utc(value.updated_at) < cursor_utc
                    or (
                        _utc(value.updated_at) == cursor_utc
                        and value.conversation_id < before_conversation_id
                    )
                ]
            values.sort(
                key=lambda value: (_utc(value.updated_at), value.conversation_id),
                reverse=True,
            )
            return ConversationPage(
                items=tuple(value.model_copy(deep=True) for value in values[:limit]),
                total=total,
            )

    async def update_conversation(
        self,
        conversation_id: str,
        *,
        title: str | None = None,
        status: ConversationStatus | None = None,
        owner_display_name: str | None = None,
    ) -> Conversation | None:
        async with self._lock:
            current = self._conversations.get(conversation_id)
            if current is None:
                return None
            changes: dict[str, object] = {"updated_at": utc_now()}
            if title is not None:
                changes["title"] = title
            if status is not None:
                changes["status"] = status
            if owner_display_name is not None:
                changes["owner_display_name"] = owner_display_name
            updated = current.model_copy(update=changes, deep=True)
            self._conversations[conversation_id] = updated
            return updated.model_copy(deep=True)

    async def compare_and_patch_conversation_metadata(
        self,
        conversation_id: str,
        *,
        expected_values: Mapping[str, Any],
        set_values: Mapping[str, Any],
        remove_keys: Sequence[str] = (),
        title: str | None = None,
    ) -> Conversation | None:
        async with self._lock:
            current = self._conversations.get(conversation_id)
            if current is None or any(
                current.metadata.get(key) != expected for key, expected in expected_values.items()
            ):
                return None
            metadata = copy.deepcopy(current.metadata)
            metadata.update(copy.deepcopy(dict(set_values)))
            for key in remove_keys:
                metadata.pop(key, None)
            changes: dict[str, Any] = {"metadata": metadata, "updated_at": utc_now()}
            if title is not None:
                changes["title"] = title
            updated = current.model_copy(
                update=changes,
                deep=True,
            )
            self._conversations[conversation_id] = updated
            return updated.model_copy(deep=True)

    async def create_attachment(self, attachment: StoredAttachment) -> StoredAttachment:
        async with self._lock:
            conversation = self._require_conversation(attachment.conversation_id)
            if conversation.owner != attachment.owner:
                raise ValueError("Attachment owner must match its conversation owner.")
            if attachment.attachment_id in self._attachments:
                raise ConcurrentWriteError("Attachment already exists.")
            stored = attachment.model_copy(deep=True)
            self._attachments[stored.attachment_id] = stored
            return stored.model_copy(deep=True)

    async def get_active_attachment(
        self,
        attachment_id: str,
        owner: PrincipalRef,
    ) -> StoredAttachment | None:
        async with self._lock:
            value = self._attachments.get(attachment_id)
            if value is None or value.owner != owner or value.status is not AttachmentStatus.ACTIVE:
                return None
            return value.model_copy(deep=True)

    async def list_active_attachments(
        self,
        owner: PrincipalRef,
        *,
        conversation_id: str,
        request_id: str,
        attachment_ids: Sequence[str],
    ) -> tuple[StoredAttachment, ...]:
        async with self._lock:
            result: list[StoredAttachment] = []
            for attachment_id in dict.fromkeys(attachment_ids):
                value = self._attachments.get(attachment_id)
                if (
                    value is not None
                    and value.owner == owner
                    and value.conversation_id == conversation_id
                    and value.request_id == request_id
                    and value.status is AttachmentStatus.ACTIVE
                ):
                    result.append(value.model_copy(deep=True))
            return tuple(result)

    async def list_attachment_cleanup_candidates(
        self,
        *,
        pending_before: datetime,
        storage_backend: str,
        limit: int,
    ) -> tuple[StoredAttachment, ...]:
        if limit < 1:
            raise ValueError("Attachment cleanup limit must be positive.")
        async with self._lock:
            candidates = []
            for attachment in self._attachments.values():
                if (
                    attachment.status is not AttachmentStatus.ACTIVE
                    or attachment.storage_backend != storage_backend
                ):
                    continue
                submitted = any(
                    message.kind is MessageKind.INPUT
                    and message.request_id == attachment.request_id
                    for message in self._messages.get(attachment.conversation_id, ())
                )
                if attachment.created_at < pending_before and not submitted:
                    candidates.append(attachment)
            candidates.sort(key=lambda value: (value.created_at, value.attachment_id))
            return tuple(value.model_copy(deep=True) for value in candidates[:limit])

    async def mark_attachments_deleted(self, attachment_ids: Sequence[str]) -> None:
        async with self._lock:
            for attachment_id in dict.fromkeys(attachment_ids):
                value = self._attachments.get(attachment_id)
                if value is not None and value.status is AttachmentStatus.ACTIVE:
                    self._attachments[attachment_id] = value.model_copy(
                        update={"status": AttachmentStatus.DELETED},
                        deep=True,
                    )


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
