"""Run and subagent execution persistence operations for SqlAlchemyRuntimeStore."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import aliased

from gewu_agent_runtime.adapters.mysql.mappers import (
    conversation_from_row,
    conversation_row,
    message_from_row,
    parse_timing_summary,
    run_from_row,
    run_row,
    utc,
    validate_idempotent_run,
)
from gewu_agent_runtime.adapters.mysql.schema import (
    AgentRunRow,
    ConversationMessageRow,
    ConversationRow,
)
from gewu_agent_runtime.adapters.mysql.store.base import SqlAlchemyStoreBase
from gewu_agent_runtime.adapters.mysql.transactions import committed_session
from gewu_agent_runtime.domain import AgentRun, AgentRunStatus, Conversation, RunTimingSummary
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError, EntityNotFoundError
from gewu_agent_runtime.persistence.subagents import validate_child_run
from gewu_core.errors import CommitOutcomeUnknownError
from gewu_core.time import utc_now


class SqlAlchemyRunStoreMixin(SqlAlchemyStoreBase):
    """Run lifecycle, idempotency, and subagent reconciliation operations."""

    async def get_subagent_run(
        self, parent_run_id: str, parent_tool_message_id: str
    ) -> AgentRun | None:
        async with self._sessions() as session:
            row = await session.scalar(
                select(AgentRunRow).where(
                    AgentRunRow.parent_run_id == parent_run_id,
                    AgentRunRow.parent_tool_message_id == parent_tool_message_id,
                )
            )
            return run_from_row(row) if row is not None else None

    async def reconcile_subagent_runs(self, parent_conversation_id: str) -> int:
        unfinished = (AgentRunStatus.PENDING.value, AgentRunStatus.RUNNING.value)
        parent = aliased(AgentRunRow)
        # Keep the no-child path cheap, without starting the cleanup transaction's
        # repeatable-read snapshot before its conversation ownership lock.
        async with self._sessions() as session:
            candidate = await session.scalar(
                select(AgentRunRow.id)
                .join(parent, AgentRunRow.parent_run_id == parent.id)
                .where(
                    parent.conversation_id == parent_conversation_id,
                    AgentRunRow.status.in_(unfinished),
                )
                .limit(1)
            )
            if candidate is None:
                return 0
        async with self._sessions() as session, session.begin():
            conversation = await session.scalar(
                select(ConversationRow)
                .where(ConversationRow.id == parent_conversation_id)
                .with_for_update()
            )
            if conversation is None:
                return 0
            children = (
                await session.execute(
                    select(AgentRunRow.id, AgentRunRow.conversation_id)
                    .join(parent, AgentRunRow.parent_run_id == parent.id)
                    .where(
                        parent.conversation_id == parent_conversation_id,
                        AgentRunRow.status.in_(unfinished),
                        or_(
                            parent.status != AgentRunStatus.RUNNING.value,
                            parent.id != conversation.active_run_id,
                        ),
                    )
                    .order_by(AgentRunRow.conversation_id, AgentRunRow.id)
                )
            ).all()
            if not children:
                return 0
            child_conversation_ids = {conversation_id for _, conversation_id in children}
            child_run_ids = [child_id for child_id, _ in children]
            child_conversations = {
                row.id: row
                for row in await session.scalars(
                    select(ConversationRow)
                    .where(ConversationRow.id.in_(child_conversation_ids))
                    .order_by(ConversationRow.id)
                    .with_for_update()
                )
            }
            child_runs = {
                row.id: row
                for row in await session.scalars(
                    select(AgentRunRow)
                    .where(AgentRunRow.id.in_(child_run_ids))
                    .order_by(AgentRunRow.conversation_id, AgentRunRow.id)
                    .with_for_update()
                )
            }
            count = 0
            now = utc_now()
            for child_id, child_conversation_id in children:
                child_conversation = child_conversations.get(child_conversation_id)
                child = child_runs.get(child_id)
                if child is None or child_conversation is None or child.status not in unfinished:
                    continue
                child.status = AgentRunStatus.CANCELLED.value
                child.error_code = "parent_run_ended"
                child.finished_at = child.updated_at = now
                if child_conversation.active_run_id == child.id:
                    child_conversation.active_run_id = None
                    child_conversation.updated_at = now
                count += 1
            return count

    async def create_subagent_run(self, conversation: Conversation, run: AgentRun) -> AgentRun:
        try:
            async with committed_session(
                self._sessions, operation="create subagent run"
            ) as session:
                parent = await session.scalar(
                    select(ConversationRow)
                    .where(ConversationRow.id == conversation.parent_conversation_id)
                    .with_for_update()
                )
                parent_run = await session.scalar(
                    select(AgentRunRow).where(AgentRunRow.id == run.parent_run_id).with_for_update()
                )
                message = await session.get(ConversationMessageRow, run.parent_tool_message_id)
                validate_child_run(
                    conversation,
                    run,
                    conversation_from_row(parent) if parent is not None else None,
                    run_from_row(parent_run) if parent_run is not None else None,
                    (
                        message_from_row(message, self._protected_payload_cipher)
                        if message is not None
                        else None
                    ),
                )
                now = utc_now()
                started = run.model_copy(
                    update={
                        "status": AgentRunStatus.RUNNING,
                        "started_at": now,
                        "updated_at": now,
                    }
                )
                session.add(
                    conversation_row(conversation.model_copy(update={"active_run_id": run.run_id}))
                )
                await session.flush()
                session.add(run_row(started))
        except IntegrityError as exc:
            raise ConcurrentWriteError("Child execution already exists.") from exc
        except CommitOutcomeUnknownError:
            existing = await self.get_subagent_run(
                run.parent_run_id or "", run.parent_tool_message_id or ""
            )
            if (
                existing is not None
                and existing.run_id == run.run_id
                and existing.conversation_id == conversation.conversation_id
                and existing.status is AgentRunStatus.RUNNING
            ):
                return existing
            raise
        return started

    async def create_run(self, run: AgentRun) -> AgentRun:
        if run.idempotency_key is not None:
            existing = await self._get_idempotent_run(run)
            if existing is not None:
                return validate_idempotent_run(existing, run)
        async with self._sessions() as session:
            try:
                async with session.begin():
                    session.add(run_row(run))
            except IntegrityError as exc:
                if run.idempotency_key is not None:
                    existing = await self._get_idempotent_run(run)
                    if existing is not None:
                        return validate_idempotent_run(existing, run)
                raise ConcurrentWriteError("Run already exists.") from exc
        return run

    async def get_run(self, run_id: str) -> AgentRun | None:
        async with self._sessions() as session:
            row = await session.get(AgentRunRow, run_id)
            return run_from_row(row) if row is not None else None

    async def get_runs(self, run_ids: Sequence[str]) -> dict[str, AgentRun]:
        unique_ids = tuple(dict.fromkeys(run_id for run_id in run_ids if run_id))
        if not unique_ids:
            return {}
        async with self._sessions() as session:
            rows = await session.scalars(select(AgentRunRow).where(AgentRunRow.id.in_(unique_ids)))
            return {row.id: run_from_row(row) for row in rows}

    async def get_latest_run(self, conversation_id: str) -> AgentRun | None:
        async with self._sessions() as session:
            row = await session.scalar(
                select(AgentRunRow)
                .where(AgentRunRow.conversation_id == conversation_id)
                .order_by(AgentRunRow.created_at.desc(), AgentRunRow.id.desc())
                .limit(1)
            )
            return run_from_row(row) if row is not None else None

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
        async with self._sessions() as session, session.begin():
            conversation_id = await session.scalar(
                select(AgentRunRow.conversation_id).where(AgentRunRow.id == run_id)
            )
            if conversation_id is None:
                raise EntityNotFoundError("Run does not exist.")
            conversation = await session.scalar(
                select(ConversationRow)
                .where(ConversationRow.id == conversation_id)
                .with_for_update()
            )
            row = await session.scalar(
                select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
            )
            if row is None or conversation is None:
                raise EntityNotFoundError("Run does not exist.")
            current_status = AgentRunStatus(row.status)
            if current_status not in expected:
                raise ConcurrentWriteError("Run status changed.")
            is_cancelled_timing_backfill = (
                current_status is AgentRunStatus.CANCELLED and status is AgentRunStatus.CANCELLED
            )
            if is_cancelled_timing_backfill and (
                timing_summary is None or row.timing_summary is not None
            ):
                raise ConcurrentWriteError("Run status changed.")
            conversation_changed = False
            if status is AgentRunStatus.RUNNING:
                if conversation.active_run_id != expected_active_run_id:
                    raise ConcurrentWriteError("Run ownership changed before it was claimed.")
                conversation.active_run_id = run_id
                conversation_changed = True
            elif current_status is AgentRunStatus.RUNNING:
                if conversation.active_run_id != run_id:
                    raise ConcurrentWriteError("Run ownership was lost before transition.")
                conversation.active_run_id = None
                conversation_changed = True
            now = utc_now()
            if is_cancelled_timing_backfill:
                assert timing_summary is not None
                effective_finished_at = utc(row.finished_at) or now
                finalized = timing_summary.with_wall_ms(
                    started_at=utc(row.started_at),
                    finished_at=effective_finished_at,
                )
                row.finished_at = effective_finished_at
                row.duration_ms = finalized.duration_ms
                row.timing_summary = finalized.model_dump(mode="json")
                row.updated_at = now
                await session.flush()
                return run_from_row(row)
            row.status = status.value
            if model_snapshot is not None:
                row.model_snapshot = model_snapshot
            row.error_code = error_code
            row.error_message = error_message
            if row.started_at is None and status is AgentRunStatus.RUNNING:
                row.started_at = now
            is_terminal = status in {
                AgentRunStatus.COMPLETED,
                AgentRunStatus.FAILED,
                AgentRunStatus.CANCELLED,
            }
            row.finished_at = now if is_terminal else None
            if timing_summary is not None:
                row.duration_ms = timing_summary.duration_ms
                row.timing_summary = timing_summary.model_dump(mode="json")
            elif (
                current_status is AgentRunStatus.WAITING_INPUT and status is AgentRunStatus.RUNNING
            ):
                row.duration_ms = None
                row.timing_summary = None
            elif current_status is AgentRunStatus.WAITING_INPUT and is_terminal:
                existing_timing = parse_timing_summary(row.id, row.timing_summary)
                if existing_timing is not None:
                    finalized = existing_timing.with_wall_ms(
                        started_at=utc(row.started_at),
                        finished_at=now,
                    )
                    row.duration_ms = finalized.duration_ms
                    row.timing_summary = finalized.model_dump(mode="json")
            row.updated_at = now
            if conversation_changed:
                conversation.updated_at = now
            await session.flush()
            return run_from_row(row)

    async def _get_idempotent_run(self, run: AgentRun) -> AgentRun | None:
        assert run.idempotency_key is not None
        async with self._sessions() as session:
            row = await session.scalar(
                select(AgentRunRow).where(
                    AgentRunRow.subscriber_id == run.invoker.subscriber_id,
                    AgentRunRow.conversation_id == run.conversation_id,
                    AgentRunRow.idempotency_key == run.idempotency_key,
                )
            )
            return run_from_row(row) if row is not None else None
