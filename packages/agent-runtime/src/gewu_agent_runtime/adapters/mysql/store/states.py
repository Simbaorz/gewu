"""Conversation state and atomic Pending Ask persistence for SqlAlchemyRuntimeStore."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import and_, or_, select
from sqlalchemy.exc import IntegrityError

from gewu_agent_runtime.adapters.mysql.mappers import (
    message_row,
    parse_timing_summary,
    run_from_row,
    state_from_row,
    state_row,
    utc,
)
from gewu_agent_runtime.adapters.mysql.schema import (
    AgentRunRow,
    ConversationRow,
    ConversationStateRow,
)
from gewu_agent_runtime.adapters.mysql.store.base import SqlAlchemyStoreBase
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    ConversationState,
    NewConversationMessage,
    RunTimingSummary,
)
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError
from gewu_agent_runtime.persistence.protected import stored_message
from gewu_core.time import utc_now


class SqlAlchemyStateStoreMixin(SqlAlchemyStoreBase):
    """Optimistic-revision state storage and atomic Pending Ask transitions."""

    async def get_state(
        self,
        conversation_id: str,
        kind: str,
        *,
        include_expired: bool = False,
    ) -> ConversationState | None:
        async with self._sessions() as session:
            row = await session.get(ConversationStateRow, (conversation_id, kind))
            if row is None:
                return None
            state = state_from_row(row)
            if (
                not include_expired
                and state.expires_at is not None
                and state.expires_at <= utc_now()
            ):
                return None
            return state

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
        filters = [
            ConversationStateRow.state_kind == kind,
            ConversationStateRow.expires_at.is_not(None),
            ConversationStateRow.expires_at <= expires_before,
        ]
        if after is not None:
            if after.expires_at is None:
                raise ValueError("Expired state cursor must have expires_at.")
            filters.append(
                or_(
                    ConversationStateRow.expires_at > after.expires_at,
                    and_(
                        ConversationStateRow.expires_at == after.expires_at,
                        ConversationStateRow.conversation_id > after.conversation_id,
                    ),
                )
            )
        async with self._sessions() as session:
            rows = (
                await session.scalars(
                    select(ConversationStateRow)
                    .where(*filters)
                    .order_by(
                        ConversationStateRow.expires_at.asc(),
                        ConversationStateRow.conversation_id.asc(),
                    )
                    .limit(limit)
                )
            ).all()
            return tuple(state_from_row(row) for row in rows)

    async def save_state(
        self,
        state: ConversationState,
        *,
        expected_revision: int,
    ) -> ConversationState:
        async with self._sessions() as session:
            try:
                async with session.begin():
                    row = await session.scalar(  # noqa
                        select(ConversationStateRow)
                        .where(
                            ConversationStateRow.conversation_id == state.conversation_id,
                            ConversationStateRow.state_kind == state.kind,
                        )
                        .with_for_update()
                    )
                    actual = row.revision if row is not None else 0
                    if actual != expected_revision or state.revision != expected_revision + 1:
                        raise ConcurrentWriteError("Conversation state revision changed.")
                    if row is None:
                        row = state_row(state)
                        session.add(row)
                    else:
                        row.revision = state.revision
                        row.payload = state.payload
                        row.expires_at = state.expires_at
                        row.updated_at = state.updated_at
            except IntegrityError as exc:
                raise ConcurrentWriteError("Conversation state revision changed.") from exc
        return state

    async def save_state_for_run(
        self,
        run_id: str,
        state: ConversationState,
        *,
        expected_revision: int,
    ) -> ConversationState | None:
        async with self._sessions() as session:
            try:
                async with session.begin():
                    conversation = await session.scalar(
                        select(ConversationRow)
                        .where(ConversationRow.id == state.conversation_id)
                        .with_for_update()
                    )
                    run = await session.scalar(
                        select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
                    )
                    if (
                        conversation is None
                        or run is None
                        or run.conversation_id != state.conversation_id
                        or run.status != AgentRunStatus.RUNNING.value
                        or conversation.active_run_id != run_id
                    ):
                        return None
                    row = await session.scalar(  # noqa
                        select(ConversationStateRow)
                        .where(
                            ConversationStateRow.conversation_id == state.conversation_id,
                            ConversationStateRow.state_kind == state.kind,
                        )
                        .with_for_update()
                    )
                    actual = row.revision if row is not None else 0
                    if actual != expected_revision or state.revision != expected_revision + 1:
                        raise ConcurrentWriteError("Conversation state revision changed.")
                    stored = state.model_copy(update={"updated_at": utc_now()})
                    if row is None:
                        session.add(state_row(stored))
                    else:
                        row.revision = stored.revision
                        row.payload = stored.payload
                        row.expires_at = stored.expires_at
                        row.updated_at = stored.updated_at
                    return stored
            except IntegrityError as exc:
                raise ConcurrentWriteError("Conversation state revision changed.") from exc

    async def delete_state(
        self,
        conversation_id: str,
        kind: str,
        *,
        expected_revision: int | None = None,
    ) -> None:
        async with self._sessions() as session, session.begin():
            row = await session.scalar(
                select(ConversationStateRow)
                .where(
                    ConversationStateRow.conversation_id == conversation_id,
                    ConversationStateRow.state_kind == kind,
                )
                .with_for_update()
            )
            if row is None:
                return
            if expected_revision is not None and row.revision != expected_revision:
                raise ConcurrentWriteError("Conversation state revision changed.")
            await session.delete(row)

    async def delete_state_for_run(
        self,
        run_id: str,
        conversation_id: str,
        kind: str,
        *,
        expected_revision: int | None = None,
    ) -> bool:
        async with self._sessions() as session, session.begin():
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
                or run.conversation_id != conversation_id
                or run.status != AgentRunStatus.RUNNING.value
                or conversation.active_run_id != run_id
            ):
                return False
            row = await session.scalar(
                select(ConversationStateRow)
                .where(
                    ConversationStateRow.conversation_id == conversation_id,
                    ConversationStateRow.state_kind == kind,
                )
                .with_for_update()
            )
            if row is None:
                return True
            if expected_revision is not None and row.revision != expected_revision:
                raise ConcurrentWriteError("Conversation state revision changed.")
            await session.delete(row)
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
        async with self._sessions() as session:
            try:
                async with session.begin():
                    run_snapshot = await session.get(AgentRunRow, run_id)
                    if (
                        run_snapshot is None
                        or run_snapshot.conversation_id != state.conversation_id
                    ):
                        return None
                    conversation = await session.scalar(
                        select(ConversationRow)
                        .where(ConversationRow.id == state.conversation_id)
                        .with_for_update()
                    )
                    run = await session.scalar(
                        select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
                    )
                    current_state = await session.scalar(
                        select(ConversationStateRow)
                        .where(
                            ConversationStateRow.conversation_id == state.conversation_id,
                            ConversationStateRow.state_kind == state.kind,
                        )
                        .with_for_update()
                    )
                    if (
                        conversation is None
                        or run is None
                        or run.status != AgentRunStatus.RUNNING.value
                        or conversation.active_run_id != run_id
                        or current_state is not None
                    ):
                        return None
                    now = utc_now()
                    persisted = stored_message(
                        message,
                        conversation_id=conversation.id,
                        sequence=conversation.next_sequence,
                        cipher=self._protected_payload_cipher,
                        encrypt=self._encrypt_protected_payloads,
                    )
                    session.add(message_row(persisted))
                    session.add(state_row(state.model_copy(update={"updated_at": now})))
                    conversation.next_sequence += 1
                    conversation.active_run_id = None
                    conversation.updated_at = now
                    run.status = AgentRunStatus.WAITING_INPUT.value
                    if timing_summary is not None:
                        run.duration_ms = timing_summary.duration_ms
                        run.timing_summary = timing_summary.model_dump(mode="json")
                    run.updated_at = now
                    await session.flush()
                    return run_from_row(run)
            except IntegrityError:
                return None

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
        async with self._sessions() as session:
            try:
                async with session.begin():
                    target_conversation_id = conversation_id
                    if target_conversation_id is None:
                        run_snapshot = await session.get(AgentRunRow, run_id)
                        if run_snapshot is None:
                            return None
                        target_conversation_id = run_snapshot.conversation_id
                    conversation = await session.scalar(
                        select(ConversationRow)
                        .where(ConversationRow.id == target_conversation_id)
                        .with_for_update()
                    )
                    if conversation is None:
                        return None
                    run = await session.scalar(
                        select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
                    )
                    state = await session.scalar(
                        select(ConversationStateRow)
                        .where(
                            ConversationStateRow.conversation_id == conversation.id,
                            ConversationStateRow.state_kind == "pending_ask",
                        )
                        .with_for_update()
                    )
                    if (
                        run is None
                        or run.conversation_id != conversation.id
                        or run.status != AgentRunStatus.WAITING_INPUT.value
                        or state is None
                        or state.revision != state_revision
                        or state.payload.get("run_id") != run_id
                    ):
                        return None
                    persisted = stored_message(
                        message,
                        conversation_id=conversation.id,
                        sequence=conversation.next_sequence,
                        cipher=self._protected_payload_cipher,
                        encrypt=self._encrypt_protected_payloads,
                    )
                    session.add(message_row(persisted))
                    await session.delete(state)
                    now = utc_now()
                    conversation.next_sequence += 1
                    conversation.updated_at = now
                    run.status = AgentRunStatus.CANCELLED.value
                    run.error_code = error_code
                    run.error_message = error_message
                    run.finished_at = now
                    existing_timing = parse_timing_summary(run.id, run.timing_summary)
                    if existing_timing is not None:
                        finalized = existing_timing.with_wall_ms(
                            started_at=utc(run.started_at),
                            finished_at=now,
                        )
                        run.duration_ms = finalized.duration_ms
                        run.timing_summary = finalized.model_dump(mode="json")
                    run.updated_at = now
                    await session.flush()
                    return run_from_row(run)
            except IntegrityError as exc:
                raise ConcurrentWriteError("Pending Ask resolution conflicted.") from exc

    async def commit_ask_answer(
        self,
        run_id: str,
        *,
        state_revision: int,
        message: NewConversationMessage,
    ) -> bool:
        if message.run_id != run_id:
            raise ValueError("Ask answer message must reference its active run.")
        async with self._sessions() as session:
            try:
                async with session.begin():
                    run_snapshot = await session.get(AgentRunRow, run_id)
                    if run_snapshot is None:
                        return False
                    conversation = await session.scalar(  # noqa
                        select(ConversationRow)
                        .where(ConversationRow.id == run_snapshot.conversation_id)
                        .with_for_update()
                    )
                    run = await session.scalar(
                        select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
                    )
                    state = await session.scalar(
                        select(ConversationStateRow)
                        .where(
                            ConversationStateRow.conversation_id == run_snapshot.conversation_id,
                            ConversationStateRow.state_kind == "pending_ask",
                        )
                        .with_for_update()
                    )
                    if (
                        conversation is None
                        or run is None
                        or run.status != AgentRunStatus.RUNNING.value
                        or conversation.active_run_id != run_id
                        or state is None
                        or state.revision != state_revision
                        or state.payload.get("run_id") != run_id
                    ):
                        return False
                    persisted = stored_message(
                        message,
                        conversation_id=conversation.id,
                        sequence=conversation.next_sequence,
                        cipher=self._protected_payload_cipher,
                        encrypt=self._encrypt_protected_payloads,
                    )
                    session.add(message_row(persisted))
                    await session.delete(state)
                    conversation.next_sequence += 1
                    conversation.updated_at = utc_now()
                    await session.flush()
                    return True
            except IntegrityError as exc:
                raise ConcurrentWriteError("Ask answer commit conflicted.") from exc
