"""Conversation compaction persistence operations for SqlAlchemyRuntimeStore."""

from __future__ import annotations

from itertools import batched

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from gewu_agent_runtime.adapters.mysql.mappers import (
    compaction_from_row,
    compaction_row,
    message_row,
    state_row,
)
from gewu_agent_runtime.adapters.mysql.schema import (
    AgentRunRow,
    ConversationCompactionRow,
    ConversationRow,
    ConversationStateRow,
)
from gewu_agent_runtime.adapters.mysql.store.base import SqlAlchemyStoreBase
from gewu_agent_runtime.domain import (
    AgentRunStatus,
    ConversationCompaction,
    ConversationCompactionCommit,
    ConversationState,
)
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError, EntityNotFoundError
from gewu_agent_runtime.persistence.protected import (
    hydrated_compaction,
    stored_compaction,
    stored_message,
)
from gewu_core.time import utc_now


class SqlAlchemyCompactionStoreMixin(SqlAlchemyStoreBase):
    """Compaction lookup, boundary updates, and run-fenced atomic commits."""

    async def get_latest_compaction(
        self,
        conversation_id: str,
    ) -> ConversationCompaction | None:
        async with self._sessions() as session:
            conversation = await session.get(ConversationRow, conversation_id)
            if conversation is None or not conversation.latest_compaction_id:
                return None
            row = await session.get(
                ConversationCompactionRow,
                conversation.latest_compaction_id,
            )
            return (
                hydrated_compaction(compaction_from_row(row), self._protected_payload_cipher)
                if row is not None
                else None
            )

    async def get_compaction(
        self,
        conversation_id: str,
        compaction_id: str,
    ) -> ConversationCompaction | None:
        async with self._sessions() as session:
            row = await session.get(ConversationCompactionRow, compaction_id)
            if row is None or row.conversation_id != conversation_id:
                return None
            return hydrated_compaction(compaction_from_row(row), self._protected_payload_cipher)

    async def save_compaction(
        self,
        compaction: ConversationCompaction,
        *,
        expected_previous_id: str,
    ) -> ConversationCompaction:
        async with self._sessions() as session:
            try:
                async with session.begin():
                    conversation = await session.scalar(
                        select(ConversationRow)
                        .where(ConversationRow.id == compaction.conversation_id)
                        .with_for_update()
                    )
                    if conversation is None:
                        raise EntityNotFoundError("Conversation does not exist.")
                    if (
                        conversation.latest_compaction_id != expected_previous_id
                        or compaction.previous_compaction_id != expected_previous_id
                    ):
                        raise ConcurrentWriteError("Conversation compaction boundary changed.")
                    session.add(
                        compaction_row(
                            stored_compaction(
                                compaction,
                                self._protected_payload_cipher,
                                encrypt=self._encrypt_compactions,
                            )
                        )
                    )
                    conversation.latest_compaction_id = compaction.compaction_id
                    conversation.updated_at = utc_now()
            except IntegrityError as exc:
                raise ConcurrentWriteError("Conversation compaction conflicted.") from exc
        return compaction

    async def commit_compaction_for_run(
        self,
        commit: ConversationCompactionCommit,
        run_id: str,
    ) -> bool:
        compaction = commit.compaction
        changed_kinds = set(commit.state_payloads) | set(commit.delete_state_kinds)
        if len(changed_kinds) != len(commit.state_payloads) + len(commit.delete_state_kinds):
            raise ValueError("Compaction cannot save and delete the same state kind.")
        async with self._sessions() as session:
            try:
                async with session.begin():
                    conversation = await session.scalar(
                        select(ConversationRow)
                        .where(ConversationRow.id == compaction.conversation_id)
                        .with_for_update()
                    )
                    run = await session.scalar(
                        select(AgentRunRow).where(AgentRunRow.id == run_id).with_for_update()
                    )
                    if (
                        conversation is None
                        or run is None
                        or run.conversation_id != compaction.conversation_id
                        or run.status != AgentRunStatus.RUNNING.value
                        or conversation.active_run_id != run_id
                        or conversation.latest_compaction_id != commit.expected_previous_id
                    ):
                        return False

                    start = conversation.next_sequence
                    persisted = tuple(
                        stored_message(
                            message,
                            conversation_id=compaction.conversation_id,
                            sequence=start + index,
                            cipher=self._protected_payload_cipher,
                            encrypt=self._encrypt_protected_payloads,
                        )
                        for index, message in enumerate(commit.messages)
                    )
                    state_rows: dict[str, ConversationStateRow] = {}
                    state_model = ConversationStateRow
                    for kinds in batched(sorted(changed_kinds), 256):
                        # Compare in SQL so aliases follow the column's collation.
                        matches = [state_model.state_kind == kind for kind in kinds]
                        rows = await session.execute(
                            select(state_model, *matches)
                            .where(
                                state_model.conversation_id == compaction.conversation_id,
                                state_model.state_kind.in_(kinds),
                            )
                            .order_by(state_model.state_kind)
                            .with_for_update()
                        )
                        for row, *matched in rows:
                            for kind, is_match in zip(kinds, matched, strict=True):
                                if is_match:
                                    state_rows[kind] = row

                    session.add(
                        compaction_row(
                            stored_compaction(
                                compaction,
                                self._protected_payload_cipher,
                                encrypt=self._encrypt_compactions,
                            )
                        )
                    )
                    session.add_all(message_row(message) for message in persisted)
                    for kind, payload in commit.state_payloads.items():
                        row = state_rows.get(kind)
                        if row is None:
                            session.add(
                                state_row(
                                    ConversationState(
                                        conversation_id=compaction.conversation_id,
                                        kind=kind,
                                        revision=1,
                                        payload=payload,
                                    )
                                )
                            )
                        else:
                            row.revision += 1
                            row.payload = payload
                            row.expires_at = None
                            row.updated_at = utc_now()
                    for kind in commit.delete_state_kinds:
                        row = state_rows.get(kind)
                        if row is not None:
                            await session.delete(row)
                    conversation.next_sequence = start + len(persisted)
                    conversation.latest_compaction_id = compaction.compaction_id
                    conversation.updated_at = utc_now()
            except IntegrityError:
                return False
        return True
