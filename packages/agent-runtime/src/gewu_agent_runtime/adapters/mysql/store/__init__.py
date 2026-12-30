"""SQLAlchemy implementation of the Runtime fact store."""

from __future__ import annotations

from gewu_agent_runtime.adapters.mysql.mappers import (
    is_message_id_conflict as _is_message_id_conflict,
)
from gewu_agent_runtime.adapters.mysql.store.compactions import SqlAlchemyCompactionStoreMixin
from gewu_agent_runtime.adapters.mysql.store.conversations import SqlAlchemyConversationStoreMixin
from gewu_agent_runtime.adapters.mysql.store.messages import SqlAlchemyMessageStoreMixin
from gewu_agent_runtime.adapters.mysql.store.runs import SqlAlchemyRunStoreMixin
from gewu_agent_runtime.adapters.mysql.store.states import SqlAlchemyStateStoreMixin


class SqlAlchemyRuntimeStore(
    SqlAlchemyConversationStoreMixin,
    SqlAlchemyMessageStoreMixin,
    SqlAlchemyRunStoreMixin,
    SqlAlchemyStateStoreMixin,
    SqlAlchemyCompactionStoreMixin,
):
    """Transactional Runtime store suitable for MySQL async engines."""


__all__ = ["SqlAlchemyRuntimeStore", "_is_message_id_conflict"]
