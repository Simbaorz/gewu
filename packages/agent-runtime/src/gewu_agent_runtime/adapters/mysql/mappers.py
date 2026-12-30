"""ORM row mappers and constraint helpers for the SQLAlchemy Runtime store."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any, overload

from pydantic import ValidationError
from sqlalchemy.exc import IntegrityError

from gewu_agent_runtime.adapters.mysql.schema import (
    AgentRunRow,
    AttachmentRow,
    ConversationCompactionRow,
    ConversationMessageRow,
    ConversationRow,
    ConversationStateRow,
)
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    AttachmentStatus,
    Conversation,
    ConversationCompaction,
    ConversationMessage,
    ConversationState,
    ConversationStatus,
    MessageKind,
    RunTimingSummary,
    StoredAttachment,
)
from gewu_agent_runtime.identity import PrincipalRef, PrincipalType
from gewu_agent_runtime.llm import MessageRole
from gewu_agent_runtime.persistence.errors import IdempotencyConflictError
from gewu_agent_runtime.persistence.protected import ProtectedPayloadCipher, hydrated_message

logger = logging.getLogger(__name__)


def parse_duration_ms(run_id: str, raw: int | None) -> int | None:
    """Validate persisted run duration_ms, degrading safely if negative."""

    if raw is None:
        return None
    if raw < 0:
        logger.warning("Ignoring negative duration_ms=%s for run_id=%s", raw, run_id)
        return None
    return raw


def parse_timing_summary(run_id: str, raw: Any) -> RunTimingSummary | None:
    """Validate persisted run timing JSON, degrading safely if malformed."""

    if not isinstance(raw, dict):
        return None
    try:
        return RunTimingSummary.model_validate(raw)
    except ValidationError:
        logger.warning("Ignoring malformed timing_summary JSON for run_id=%s", run_id)
        return None


def is_message_id_conflict(error: IntegrityError) -> bool:
    """Return whether an integrity failure is the message ID primary-key conflict."""

    original = error.orig
    if str(original).strip() == "UNIQUE constraint failed: agent_conversation_message.id":
        return True
    arguments = getattr(original, "args", None)
    if not isinstance(arguments, tuple) or len(arguments) < 2 or arguments[0] != 1062:
        return False
    detail = str(arguments[1])
    return any(
        marker in detail
        for marker in (
            "for key 'PRIMARY'",
            "for key `PRIMARY`",
            "for key 'agent_conversation_message.PRIMARY'",
            "for key `agent_conversation_message.PRIMARY`",
        )
    )


def validate_idempotent_run(existing: AgentRun, proposed: AgentRun) -> AgentRun:
    """Return an existing idempotent run or raise if the request snapshot differs."""

    if (
        existing.request_id != proposed.request_id
        or existing.input_snapshot != proposed.input_snapshot
    ):
        raise IdempotencyConflictError("Idempotency key belongs to a different request.")
    return existing


def conversation_row(value: Conversation) -> ConversationRow:
    return ConversationRow(
        id=value.conversation_id,
        subscriber_id=value.owner.subscriber_id,
        owner_principal_id=value.owner.principal_id,
        owner_principal_type=value.owner.principal_type.value,
        outer_conversation_id=value.outer_conversation_id,
        owner_display_name=value.owner_display_name,
        actor_role=value.actor_role,
        agent_key=value.agent_key,
        org_level_1=value.org_level_1,
        org_level_2=value.org_level_2,
        org_level_3=value.org_level_3,
        title=value.title,
        conversation_type=value.conversation_type,
        parent_conversation_id=value.parent_conversation_id,
        status=value.status.value,
        extra=value.metadata,
        next_sequence=value.next_sequence,
        latest_compaction_id=value.latest_compaction_id,
        active_run_id=value.active_run_id,
        created_at=utc(value.created_at),
        updated_at=utc(value.updated_at),
    )


def conversation_from_row(value: ConversationRow) -> Conversation:
    return Conversation(
        conversation_id=value.id,
        owner=PrincipalRef(
            subscriber_id=value.subscriber_id,
            principal_id=value.owner_principal_id,
            principal_type=PrincipalType(value.owner_principal_type),
        ),
        outer_conversation_id=value.outer_conversation_id,
        owner_display_name=value.owner_display_name,
        actor_role=value.actor_role,
        agent_key=value.agent_key,
        org_level_1=value.org_level_1,
        org_level_2=value.org_level_2,
        org_level_3=value.org_level_3,
        title=value.title,
        conversation_type=value.conversation_type,
        parent_conversation_id=value.parent_conversation_id,
        status=ConversationStatus(value.status),
        metadata=value.extra,
        next_sequence=value.next_sequence,
        latest_compaction_id=value.latest_compaction_id,
        active_run_id=value.active_run_id,
        created_at=utc(value.created_at),  # noqa
        updated_at=utc(value.updated_at),  # noqa
    )


def message_row(value: ConversationMessage) -> ConversationMessageRow:
    return ConversationMessageRow(
        id=value.message_id,
        conversation_id=value.conversation_id,
        sequence_number=value.sequence,
        role=value.role.value,
        message_kind=value.kind.value,
        content=value.content,
        payload=value.payload,
        body_encryption_version=value.body_encryption_version,
        run_id=value.run_id,
        request_id=value.request_id,
        created_at=utc(value.created_at),
    )


def attachment_row(value: StoredAttachment) -> AttachmentRow:
    return AttachmentRow(
        id=value.attachment_id,
        subscriber_id=value.owner.subscriber_id,
        owner_principal_id=value.owner.principal_id,
        owner_principal_type=value.owner.principal_type.value,
        conversation_id=value.conversation_id,
        request_id=value.request_id,
        storage_backend=value.storage_backend,
        resource_key=value.resource_key,
        original_name=value.original_name,
        mime_type=value.mime_type,
        size_bytes=value.size_bytes,
        status=value.status.value,
        created_at=utc(value.created_at),
    )


def attachment_from_row(value: AttachmentRow) -> StoredAttachment:
    return StoredAttachment(
        attachment_id=value.id,
        owner=PrincipalRef(
            subscriber_id=value.subscriber_id,
            principal_id=value.owner_principal_id,
            principal_type=PrincipalType(value.owner_principal_type),
        ),
        conversation_id=value.conversation_id,
        request_id=value.request_id,
        storage_backend=value.storage_backend,
        resource_key=value.resource_key,
        original_name=value.original_name,
        mime_type=value.mime_type,
        size_bytes=value.size_bytes,
        status=AttachmentStatus(value.status),
        created_at=utc(value.created_at),  # noqa
    )


def message_from_row(
    value: ConversationMessageRow,
    cipher: ProtectedPayloadCipher | None,
) -> ConversationMessage:
    stored = ConversationMessage(
        message_id=value.id,
        conversation_id=value.conversation_id,
        sequence=value.sequence_number,
        role=MessageRole(value.role),
        kind=MessageKind(value.message_kind),
        content=value.content,
        payload=value.payload,
        body_encryption_version=value.body_encryption_version,
        run_id=value.run_id,
        request_id=value.request_id,
        created_at=value.created_at,
    )
    return hydrated_message(stored, cipher)


def run_row(value: AgentRun) -> AgentRunRow:
    return AgentRunRow(
        id=value.run_id,
        parent_run_id=value.parent_run_id,
        parent_tool_message_id=value.parent_tool_message_id,
        conversation_id=value.conversation_id,
        subscriber_id=value.invoker.subscriber_id,
        invoker_principal_id=value.invoker.principal_id,
        invoker_principal_type=value.invoker.principal_type.value,
        status=value.status.value,
        request_id=value.request_id,
        idempotency_key=value.idempotency_key,
        input_snapshot=value.input_snapshot,
        model_snapshot=value.model_snapshot,
        error_code=value.error_code,
        error_message=value.error_message,
        started_at=utc(value.started_at),  # noqa
        finished_at=utc(value.finished_at),  # noqa
        duration_ms=value.duration_ms,
        timing_summary=(
            value.timing_summary.model_dump(mode="json")
            if value.timing_summary is not None
            else None
        ),
        created_at=utc(value.created_at),
        updated_at=utc(value.updated_at),
    )


def run_from_row(value: AgentRunRow) -> AgentRun:
    return AgentRun(
        run_id=value.id,
        parent_run_id=value.parent_run_id,
        parent_tool_message_id=value.parent_tool_message_id,
        conversation_id=value.conversation_id,
        invoker=PrincipalRef(
            subscriber_id=value.subscriber_id,
            principal_id=value.invoker_principal_id,
            principal_type=PrincipalType(value.invoker_principal_type),
        ),
        status=AgentRunStatus(value.status),
        request_id=value.request_id,
        idempotency_key=value.idempotency_key,
        input_snapshot=value.input_snapshot,
        model_snapshot=value.model_snapshot,
        error_code=value.error_code,
        error_message=value.error_message,
        started_at=utc(value.started_at),
        finished_at=utc(value.finished_at),
        duration_ms=parse_duration_ms(value.id, value.duration_ms),
        timing_summary=parse_timing_summary(value.id, value.timing_summary),
        created_at=utc(value.created_at),  # noqa
        updated_at=utc(value.updated_at),  # noqa
    )


def state_row(value: ConversationState) -> ConversationStateRow:
    return ConversationStateRow(
        conversation_id=value.conversation_id,
        state_kind=value.kind,
        revision=value.revision,
        payload=value.payload,
        expires_at=utc(value.expires_at),  # noqa
        updated_at=utc(value.updated_at),  # noqa
    )


def state_from_row(value: ConversationStateRow) -> ConversationState:
    return ConversationState(
        conversation_id=value.conversation_id,
        kind=value.state_kind,
        revision=value.revision,
        payload=value.payload,
        expires_at=utc(value.expires_at),
        updated_at=utc(value.updated_at),  # noqa
    )


def compaction_row(value: ConversationCompaction) -> ConversationCompactionRow:
    return ConversationCompactionRow(
        id=value.compaction_id,
        conversation_id=value.conversation_id,
        generation=value.generation,
        previous_compaction_id=value.previous_compaction_id,
        source_from_sequence=value.source_from_sequence,
        through_sequence=value.through_sequence,
        summary=value.summary,
        summary_encryption_version=value.summary_encryption_version,
        model_ref=value.model_ref,
        model_name=value.model_name,
        context_window=value.context_window,
        pre_compaction_tokens=value.pre_compaction_tokens,
        post_compaction_tokens=value.post_compaction_tokens,
        created_at=utc(value.created_at),
    )


@overload
def utc(value: datetime) -> datetime: ...


@overload
def utc(value: None) -> None: ...


def utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def compaction_from_row(value: ConversationCompactionRow) -> ConversationCompaction:
    return ConversationCompaction(
        compaction_id=value.id,
        conversation_id=value.conversation_id,
        generation=value.generation,
        previous_compaction_id=value.previous_compaction_id,
        source_from_sequence=value.source_from_sequence,
        through_sequence=value.through_sequence,
        summary=value.summary,
        summary_encryption_version=value.summary_encryption_version,
        model_ref=value.model_ref,
        model_name=value.model_name,
        context_window=value.context_window,
        pre_compaction_tokens=value.pre_compaction_tokens,
        post_compaction_tokens=value.post_compaction_tokens,
        created_at=utc(value.created_at),  # noqa
    )
