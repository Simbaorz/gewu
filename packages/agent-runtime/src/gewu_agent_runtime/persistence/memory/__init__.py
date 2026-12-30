"""Concurrency-safe in-memory fact store."""

from __future__ import annotations

from gewu_agent_runtime.persistence.cache import InMemoryStateCache
from gewu_agent_runtime.persistence.memory.compactions import InMemoryCompactionStoreMixin
from gewu_agent_runtime.persistence.memory.conversations import InMemoryConversationStoreMixin
from gewu_agent_runtime.persistence.memory.messages import InMemoryMessageStoreMixin
from gewu_agent_runtime.persistence.memory.runs import InMemoryRunStoreMixin
from gewu_agent_runtime.persistence.memory.states import InMemoryStateStoreMixin


class InMemoryRuntimeStore(
    InMemoryConversationStoreMixin,
    InMemoryMessageStoreMixin,
    InMemoryRunStoreMixin,
    InMemoryStateStoreMixin,
    InMemoryCompactionStoreMixin,
):
    """Process-local Runtime store for tests and ephemeral deployments."""


__all__ = ["InMemoryRuntimeStore", "InMemoryStateCache"]
