"""Message append and query operations for SqlAlchemyRuntimeStore."""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import Select, select
from sqlalchemy.exc import IntegrityError

from gewu_agent_runtime.adapters.mysql.mappers import (
    is_message_id_conflict,
    message_from_row,
    message_row,
)
from gewu_agent_runtime.adapters.mysql.schema import (
    AgentRunRow,
    ConversationMessageRow,
    ConversationRow,
)
from gewu_agent_runtime.adapters.mysql.store.base import SqlAlchemyStoreBase
from gewu_agent_runtime.domain import (
    AgentRunStatus,
    ConversationMessage,
    NewConversationMessage,
    RunTimingSummary,
)
from gewu_agent_runtime.persistence.errors import EntityNotFoundError, MessageWriteConflictError
from gewu_agent_runtime.persistence.protected import stored_message
from gewu_core.time import utc_now


class SqlAlchemyMessageStoreMixin(SqlAlchemyStoreBase):
    """Sequence-allocated message appends and history range queries."""

    async def append_messages(
        self,
        conversation_id: str,
        messages: Sequence[NewConversationMessage],
    ) -> tuple[ConversationMessage, ...]:
        if not messages:
            return ()
        async with self._sessions() as session:
            try:
                async with session.begin():
                    conversation = await session.scalar(
                        self._conversation_append_lock_stmt(conversation_id)
                    )
                    if conversation is None:
                        raise EntityNotFoundError("Conversation does not exist.")
                    start = conversation.next_sequence
                    persisted = tuple(
                        stored_message(
                            message,
                            conversation_id=conversation_id,
                            sequence=start + index,
                            cipher=self._protected_payload_cipher,
                            encrypt=self._encrypt_protected_payloads,
                        )
                        for index, message in enumerate(messages)
                    )
                    session.add_all(message_row(message) for message in persisted)
                    conversation.next_sequence = start + len(persisted)
                    conversation.updated_at = utc_now()
            except IntegrityError as exc:
                if is_message_id_conflict(exc):
                    raise MessageWriteConflictError("Message append conflicted.") from exc
                raise
        return tuple(self._hydrate_message(message) for message in persisted)

    @staticmethod
    def _conversation_append_lock_stmt(
        conversation_id: str,
    ) -> Select[tuple[ConversationRow]]:
        """Lock sequence allocation on the owning conversation row."""

        return (
            select(ConversationRow).where(ConversationRow.id == conversation_id).with_for_update()
        )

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
        async with self._sessions() as session:
            try:
                async with session.begin():
                    conversation_id = await session.scalar(
                        select(AgentRunRow.conversation_id).where(AgentRunRow.id == run_id)
                    )
                    if conversation_id is None:
                        return None
                    conversation = await session.scalar(
                        select(ConversationRow)
                        .where(ConversationRow.id == conversation_id)
                        .with_for_update()
                    )
                    run = await session.scalar(
                        select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
                    )
                    if (
                        conversation is None
                        or run is None
                        or run.status != AgentRunStatus.RUNNING.value
                        or conversation.active_run_id != run_id
                    ):
                        return None
                    start = conversation.next_sequence
                    persisted = tuple(
                        stored_message(
                            message,
                            conversation_id=conversation.id,
                            sequence=start + index,
                            cipher=self._protected_payload_cipher,
                            encrypt=self._encrypt_protected_payloads,
                        )
                        for index, message in enumerate(messages)
                    )
                    now = utc_now()
                    session.add_all(message_row(message) for message in persisted)
                    conversation.next_sequence = start + len(persisted)
                    conversation.updated_at = now
                    if finish_status is not None:
                        conversation.active_run_id = None
                        run.status = finish_status.value
                        run.error_code = error_code
                        run.error_message = error_message
                        run.finished_at = now
                        if timing_summary is not None:
                            run.duration_ms = timing_summary.duration_ms
                            run.timing_summary = timing_summary.model_dump(mode="json")
                        run.updated_at = now
            except IntegrityError as exc:
                if is_message_id_conflict(exc):
                    raise MessageWriteConflictError(
                        "Run-fenced message append conflicted."
                    ) from exc
                raise
        return tuple(self._hydrate_message(message) for message in persisted)

    async def list_messages(
        self,
        conversation_id: str,
        *,
        after_sequence: int = 0,
        through_sequence: int | None = None,
    ) -> tuple[ConversationMessage, ...]:
        statement = select(ConversationMessageRow).where(
            ConversationMessageRow.conversation_id == conversation_id,
            ConversationMessageRow.sequence_number > after_sequence,
        )
        if through_sequence is not None:
            statement = statement.where(ConversationMessageRow.sequence_number <= through_sequence)
        statement = statement.order_by(ConversationMessageRow.sequence_number)
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return tuple(message_from_row(row, self._protected_payload_cipher) for row in rows)

    async def list_messages_for_run(
        self,
        run_id: str,
    ) -> tuple[ConversationMessage, ...]:
        statement = (
            select(ConversationMessageRow)
            .where(ConversationMessageRow.run_id == run_id)
            .order_by(ConversationMessageRow.sequence_number)
        )
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return tuple(message_from_row(row, self._protected_payload_cipher) for row in rows)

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
        statement = select(ConversationMessageRow).where(
            ConversationMessageRow.conversation_id == conversation_id,
            ConversationMessageRow.sequence_number > after_sequence,
        )
        if before_sequence is not None:
            statement = statement.where(ConversationMessageRow.sequence_number < before_sequence)
        statement = statement.order_by(ConversationMessageRow.sequence_number).limit(limit)
        async with self._sessions() as session:
            rows = (await session.scalars(statement)).all()
            return tuple(message_from_row(row, self._protected_payload_cipher) for row in rows)

    async def list_recent_messages(
        self,
        conversation_id: str,
        *,
        limit: int,
        before_sequence: int | None = None,
    ) -> tuple[ConversationMessage, ...]:
        if limit < 1:
            raise ValueError("Recent message limit must be positive.")
        statement = select(ConversationMessageRow).where(
            ConversationMessageRow.conversation_id == conversation_id
        )
        if before_sequence is not None:
            statement = statement.where(ConversationMessageRow.sequence_number < before_sequence)
        statement = statement.order_by(ConversationMessageRow.sequence_number.desc()).limit(limit)
        async with self._sessions() as session:
            rows = list((await session.scalars(statement)).all())
            rows.reverse()
            return tuple(message_from_row(row, self._protected_payload_cipher) for row in rows)
