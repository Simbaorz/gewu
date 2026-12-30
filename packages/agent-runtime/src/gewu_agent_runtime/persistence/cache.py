"""Bounded process-local LRU state cache with expiry handling."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict

from gewu_agent_runtime.domain import ConversationState
from gewu_core.time import utc_now


class InMemoryStateCache:
    """Bounded disposable LRU state cache with expiry handling."""

    def __init__(self, *, max_entries: int = 10_000, ttl_seconds: int = 86_400) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be positive.")
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be positive.")
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._values: OrderedDict[
            tuple[str, str],
            tuple[ConversationState, float],
        ] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, conversation_id: str, kind: str) -> ConversationState | None:
        async with self._lock:
            key = (conversation_id, kind)
            cached = self._values.get(key)
            if cached is None:
                return None
            value, deadline = cached
            if deadline <= time.monotonic() or (
                value.expires_at is not None and value.expires_at <= utc_now()
            ):
                self._values.pop(key, None)
                return None
            self._values.move_to_end(key)
            return value.model_copy(deep=True)

    async def set(self, state: ConversationState) -> None:
        async with self._lock:
            key = (state.conversation_id, state.kind)
            self._values[key] = (
                state.model_copy(deep=True),
                time.monotonic() + self._ttl_seconds,
            )
            self._values.move_to_end(key)
            while len(self._values) > self._max_entries:
                self._values.popitem(last=False)

    async def delete(self, conversation_id: str, kind: str) -> None:
        async with self._lock:
            self._values.pop((conversation_id, kind), None)
