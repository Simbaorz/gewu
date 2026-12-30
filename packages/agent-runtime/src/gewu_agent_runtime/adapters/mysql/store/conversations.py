"""Conversation and attachment persistence operations for SqlAlchemyRuntimeStore."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import and_, func, or_, select
from sqlalchemy.exc import IntegrityError

from gewu_agent_runtime.adapters.mysql.mappers import (
    attachment_from_row,
    attachment_row,
    conversation_from_row,
    conversation_row,
    utc,
)
from gewu_agent_runtime.adapters.mysql.schema import (
    AttachmentRow,
    ConversationMessageRow,
    ConversationRow,
)
from gewu_agent_runtime.adapters.mysql.store.base import SqlAlchemyStoreBase
from gewu_agent_runtime.adapters.mysql.transactions import committed_session
from gewu_agent_runtime.domain import (
    AttachmentStatus,
    Conversation,
    ConversationPage,
    ConversationStatus,
    MessageKind,
    StoredAttachment,
)
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError, EntityNotFoundError
from gewu_core.time import utc_now


class SqlAlchemyConversationStoreMixin(SqlAlchemyStoreBase):
    """Conversation and attachment lifecycle queries and mutations."""

    async def create_conversation(self, conversation: Conversation) -> Conversation:
        async with self._sessions() as session:
            try:
                async with session.begin():
                    session.add(conversation_row(conversation))
            except IntegrityError as exc:
                raise ConcurrentWriteError("Conversation already exists.") from exc
        return conversation

    async def get_conversation(self, conversation_id: str) -> Conversation | None:
        async with self._sessions() as session:
            row = await session.get(ConversationRow, conversation_id)
            return conversation_from_row(row) if row is not None else None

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
        filters = [
            ConversationRow.conversation_type == "main",
            ConversationRow.subscriber_id == owner.subscriber_id,
            ConversationRow.owner_principal_id == owner.principal_id,
            ConversationRow.owner_principal_type == owner.principal_type.value,
        ]
        if status is not None:
            filters.append(ConversationRow.status == status.value)
        elif not include_archived:
            filters.append(ConversationRow.status == ConversationStatus.ACTIVE.value)
        if actor_role is not None:
            filters.append(ConversationRow.actor_role == actor_role)
        if agent_key is not None:
            filters.append(ConversationRow.agent_key == agent_key)
        if org_level_1 is not None:
            filters.append(ConversationRow.org_level_1 == org_level_1)
        if org_level_2 is not None:
            filters.append(ConversationRow.org_level_2 == org_level_2)
        if org_level_3 is not None:
            filters.append(ConversationRow.org_level_3 == org_level_3)
        if updated_after is not None:
            filters.append(ConversationRow.updated_at >= utc(updated_after))
        if updated_before is not None:
            filters.append(ConversationRow.updated_at <= utc(updated_before))
        async with self._sessions() as session:
            total = int(
                await session.scalar(select(func.count(ConversationRow.id)).where(*filters)) or 0
            )
            statement = select(ConversationRow).where(*filters)
            if before_updated_at is not None:
                cursor_time = utc(before_updated_at)
                statement = statement.where(
                    or_(
                        ConversationRow.updated_at < cursor_time,
                        and_(
                            ConversationRow.updated_at == cursor_time,
                            ConversationRow.id < before_conversation_id,
                        ),
                    )
                )
            rows = (
                await session.scalars(
                    statement.order_by(
                        ConversationRow.updated_at.desc(),
                        ConversationRow.id.desc(),
                    ).limit(limit)
                )
            ).all()
            return ConversationPage(
                items=tuple(conversation_from_row(row) for row in rows),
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
        async with self._sessions() as session, session.begin():
            row = await session.scalar(
                select(ConversationRow)
                .where(ConversationRow.id == conversation_id)
                .with_for_update()
            )
            if row is None:
                return None
            if title is not None:
                row.title = title
            if status is not None:
                row.status = status.value
            if owner_display_name is not None:
                row.owner_display_name = owner_display_name
            row.updated_at = utc_now()
            await session.flush()
            return conversation_from_row(row)

    async def compare_and_patch_conversation_metadata(
        self,
        conversation_id: str,
        *,
        expected_values: Mapping[str, Any],
        set_values: Mapping[str, Any],
        remove_keys: Sequence[str] = (),
        title: str | None = None,
    ) -> Conversation | None:
        async with self._sessions() as session, session.begin():
            row = await session.scalar(
                select(ConversationRow)
                .where(ConversationRow.id == conversation_id)
                .with_for_update()
            )
            if row is None:
                return None
            metadata = dict(row.extra)  # noqa
            if any(metadata.get(key) != expected for key, expected in expected_values.items()):
                return None
            metadata.update(dict(set_values))
            for key in remove_keys:
                metadata.pop(key, None)
            row.extra = metadata
            if title is not None:
                row.title = title
            row.updated_at = utc_now()
            await session.flush()
            return conversation_from_row(row)

    async def create_attachment(self, attachment: StoredAttachment) -> StoredAttachment:
        try:
            async with committed_session(
                self._sessions,
                operation="create Agent attachment",
            ) as session:
                conversation = await session.get(ConversationRow, attachment.conversation_id)
                if conversation is None:
                    raise EntityNotFoundError("Conversation does not exist.")
                if conversation_from_row(conversation).owner != attachment.owner:
                    raise ValueError("Attachment owner must match its conversation owner.")
                session.add(attachment_row(attachment))
        except IntegrityError as exc:
            raise ConcurrentWriteError("Attachment already exists.") from exc
        return attachment

    async def get_active_attachment(
        self,
        attachment_id: str,
        owner: PrincipalRef,
    ) -> StoredAttachment | None:
        async with self._sessions() as session:
            row = await session.scalar(
                select(AttachmentRow).where(
                    AttachmentRow.id == attachment_id,
                    AttachmentRow.subscriber_id == owner.subscriber_id,
                    AttachmentRow.owner_principal_id == owner.principal_id,
                    AttachmentRow.owner_principal_type == owner.principal_type.value,
                    AttachmentRow.status == AttachmentStatus.ACTIVE.value,
                )
            )
            return attachment_from_row(row) if row is not None else None

    async def list_active_attachments(
        self,
        owner: PrincipalRef,
        *,
        conversation_id: str,
        request_id: str,
        attachment_ids: Sequence[str],
    ) -> tuple[StoredAttachment, ...]:
        unique_ids = tuple(dict.fromkeys(attachment_ids))
        if not unique_ids:
            return ()
        async with self._sessions() as session:
            rows = (
                await session.scalars(
                    select(AttachmentRow).where(
                        AttachmentRow.id.in_(unique_ids),
                        AttachmentRow.subscriber_id == owner.subscriber_id,
                        AttachmentRow.owner_principal_id == owner.principal_id,
                        AttachmentRow.owner_principal_type == owner.principal_type.value,
                        AttachmentRow.conversation_id == conversation_id,
                        AttachmentRow.request_id == request_id,
                        AttachmentRow.status == AttachmentStatus.ACTIVE.value,
                    )
                )
            ).all()
            by_id = {row.id: row for row in rows}
            return tuple(
                attachment_from_row(by_id[value]) for value in unique_ids if value in by_id
            )

    async def list_attachment_cleanup_candidates(
        self,
        *,
        pending_before: datetime,
        storage_backend: str,
        limit: int,
    ) -> tuple[StoredAttachment, ...]:
        if limit < 1:
            raise ValueError("Attachment cleanup limit must be positive.")
        submitted_message_exists = (
            select(ConversationMessageRow.id)
            .where(
                ConversationMessageRow.conversation_id == AttachmentRow.conversation_id,
                ConversationMessageRow.request_id == AttachmentRow.request_id,
                ConversationMessageRow.message_kind == MessageKind.INPUT.value,
            )
            .correlate(AttachmentRow)
            .exists()
        )
        statement = (
            select(AttachmentRow)
            .where(
                AttachmentRow.status == AttachmentStatus.ACTIVE.value,
                AttachmentRow.storage_backend == storage_backend,
                AttachmentRow.created_at < pending_before,
                ~submitted_message_exists,
            )
            .order_by(AttachmentRow.created_at, AttachmentRow.id)
            .limit(limit)
        )
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return tuple(attachment_from_row(row) for row in rows)

    async def mark_attachments_deleted(self, attachment_ids: Sequence[str]) -> None:
        unique_ids = tuple(dict.fromkeys(attachment_ids))
        if not unique_ids:
            return
        async with self._sessions() as session, session.begin():
            rows = (
                await session.scalars(
                    select(AttachmentRow)
                    .where(
                        AttachmentRow.id.in_(unique_ids),
                        AttachmentRow.status == AttachmentStatus.ACTIVE.value,
                    )
                    .with_for_update()
                )
            ).all()
            for row in rows:
                row.status = AttachmentStatus.DELETED.value
