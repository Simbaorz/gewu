"""Runtime-owned message and state commits over the persistence protocols."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from datetime import timedelta
from typing import Any

from pydantic_core import to_jsonable_python

from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    ConversationMessage,
    ConversationState,
    FileStateCache,
    MessageKind,
    NewConversationMessage,
    ProtectedMessageBody,
    RunTimingSummary,
)
from gewu_agent_runtime.engine import (
    AgentEvent,
    AskRequested,
    AssistantDelta,
    AssistantFinal,
    AssistantIntermediate,
    ExecutionError,
    ToolResultEvent,
    ToolUse,
)
from gewu_agent_runtime.llm import MessageRole, ToolCall
from gewu_agent_runtime.persistence import ConcurrentWriteError, RuntimeStore, StateCache
from gewu_agent_runtime.tools import PersistencePolicy, ToolResult, ToolSet
from gewu_core.time import utc_now

PENDING_ASK_STATE = "pending_ask"
FILE_STATE = "file"
SKILL_STATE = "skill"


class RuntimeEventWriter:
    """Keep event transactions and optional state-cache updates in one place."""

    def __init__(self, store: RuntimeStore, state_cache: StateCache | None) -> None:
        self._store = store
        self._state_cache = state_cache

    async def persist(
        self,
        run: AgentRun,
        event: AgentEvent,
        registry: ToolSet,
        *,
        finish_status: AgentRunStatus | None = None,
        error_code: str = "",
        error_message: str = "",
        ask_scene_asset_key: str = "",
        timing_summary: RunTimingSummary | None = None,
    ) -> ConversationMessage | None:
        message: NewConversationMessage | None = None
        additional_messages: tuple[NewConversationMessage, ...] = ()
        if isinstance(event, AssistantDelta):
            return None
        if isinstance(event, AssistantIntermediate):
            if not event.content.strip():
                return None
            message = NewConversationMessage(
                message_id=event.message_id,
                role=MessageRole.ASSISTANT,
                kind=MessageKind.ASSISTANT,
                content=event.content,
                payload={"final": True, "llm_ignore": True},
            )
        elif isinstance(event, AssistantFinal):
            message = NewConversationMessage(
                message_id=event.message_id,
                role=MessageRole.ASSISTANT,
                kind=MessageKind.ASSISTANT,
                content=event.content,
                payload={"final": True},
            )
        elif isinstance(event, ToolUse):
            message = NewConversationMessage(
                message_id=event.message_id,
                role=MessageRole.ASSISTANT,
                kind=MessageKind.TOOL_USE,
                content=event.assistant_text,
                payload={
                    "assistant_message_id": event.assistant_message_id,
                    "tool_call_id": event.call.tool_call_id,
                    "tool_name": event.call.name,
                    "arguments": event.call.arguments,
                },
            )
        elif isinstance(event, ToolResultEvent):
            persisted = _persisted_tool_result(event.call, event.result, registry)
            selected_tool = registry.get(event.call.name)
            content = str(persisted.get("error") or "") if event.result.is_error else ""
            payload = {
                "tool_call_id": event.call.tool_call_id,
                "tool_name": event.call.name,
                "result": persisted,
                "is_error": event.result.is_error,
                "extra": event.result.extra,
                "trace_result": (selected_tool.trace_result if selected_tool is not None else True),
            }
            protected = (
                selected_tool is not None
                and selected_tool.persistence_policy is PersistencePolicy.PROTECTED
            )
            message = NewConversationMessage(
                message_id=event.message_id,
                role=MessageRole.TOOL,
                kind=MessageKind.TOOL_RESULT,
                content="" if protected else content,
                payload={} if protected else payload,
                protected_body=(
                    ProtectedMessageBody(content=content, payload=payload) if protected else None
                ),
            )
            additional_messages = tuple(
                _new_meta_message(value) for value in event.result.new_messages
            )
        elif isinstance(event, AskRequested):
            expires_at = utc_now() + timedelta(seconds=event.timeout_seconds)
            ask_payload = {
                "run_id": run.run_id,
                "ask_id": event.ask_id,
                "request_id": run.request_id,
                "tool_call_id": event.call.tool_call_id,
                "tool_name": event.call.name,
                "questions": event.questions,
                "timeout_seconds": event.timeout_seconds,
            }
            state = ConversationState(
                conversation_id=run.conversation_id,
                kind=PENDING_ASK_STATE,
                revision=1,
                payload={**ask_payload, "scene_asset_key": ask_scene_asset_key},
                expires_at=expires_at,
            )
            message = NewConversationMessage(
                message_id=event.message_id,
                role=MessageRole.ASSISTANT,
                kind=MessageKind.ASK,
                payload={**ask_payload, "expires_at": expires_at.isoformat(), "llm_ignore": True},
                run_id=run.run_id,
                request_id=run.request_id,
            )
            committed = await self._store.commit_pending_ask(
                run.run_id,
                state=state,
                message=message,
                timing_summary=timing_summary,
            )
            if committed is None:
                raise ConcurrentWriteError("Run or Pending Ask state changed before suspension.")
            if self._state_cache is not None:
                with suppress(Exception):
                    await self._state_cache.set(state)
            return None
        elif isinstance(event, ExecutionError):
            payload = {"error": event.message, "code": event.code}
            if event.error_id:
                payload["error_id"] = event.error_id
            message = NewConversationMessage(
                message_id=event.message_id,
                role=MessageRole.ASSISTANT,
                kind=MessageKind.ERROR,
                content=event.message,
                payload=payload,
            )
        if message is not None:
            persisted_messages = await self._store.append_messages_for_run(
                run.run_id,
                tuple(
                    item.model_copy(update={"run_id": run.run_id, "request_id": run.request_id})
                    for item in (message, *additional_messages)
                ),
                finish_status=finish_status,
                error_code=error_code,
                error_message=error_message,
                timing_summary=timing_summary,
            )
            if persisted_messages is None:
                raise ConcurrentWriteError("Run ownership was lost before message persistence.")
            return persisted_messages[0]
        return None

    async def get_state(
        self,
        conversation_id: str,
        kind: str,
        *,
        include_expired: bool = False,
    ) -> ConversationState | None:
        if self._state_cache is not None and not include_expired:
            try:
                cached = await self._state_cache.get(conversation_id, kind)
            except Exception:  # noqa: BLE001
                cached = None
            if cached is not None:
                return cached
        state = await self._store.get_state(
            conversation_id,
            kind,
            include_expired=include_expired,
        )
        if state is not None and self._state_cache is not None and not include_expired:
            with suppress(Exception):
                await self._state_cache.set(state)
        return state

    async def save_state(
        self,
        run_id: str,
        state: ConversationState,
        *,
        expected_revision: int,
    ) -> ConversationState:
        stored = await self._store.save_state_for_run(
            run_id,
            state,
            expected_revision=expected_revision,
        )
        if stored is None:
            raise ConcurrentWriteError("Run ownership was lost before state persistence.")
        if self._state_cache is not None:
            with suppress(Exception):
                await self._state_cache.set(stored)
        return stored

    async def delete_state_for_run(
        self,
        run_id: str,
        conversation_id: str,
        kind: str,
        *,
        expected_revision: int | None = None,
    ) -> None:
        deleted = await self._store.delete_state_for_run(
            run_id,
            conversation_id,
            kind,
            expected_revision=expected_revision,
        )
        if not deleted:
            raise ConcurrentWriteError("Run ownership was lost before state deletion.")
        if self._state_cache is not None:
            with suppress(Exception):
                await self._state_cache.delete(conversation_id, kind)

    async def delete_state(
        self,
        conversation_id: str,
        kind: str,
        *,
        expected_revision: int | None = None,
    ) -> None:
        await self._store.delete_state(
            conversation_id,
            kind,
            expected_revision=expected_revision,
        )
        if self._state_cache is not None:
            with suppress(Exception):
                await self._state_cache.delete(conversation_id, kind)

    async def invalidate_cached_states(
        self,
        conversation_id: str,
        kinds: Sequence[str],
    ) -> None:
        if self._state_cache is None:
            return
        for kind in kinds:
            with suppress(Exception):
                await self._state_cache.delete(conversation_id, kind)

    async def persist_file_state(
        self,
        run: AgentRun,
        cache: FileStateCache,
        current: ConversationState | None,
    ) -> ConversationState | None:
        """Persist one dirty FileState working copy under the active run lease."""

        if not cache.dirty:
            return current
        if cache.items():
            revision = current.revision if current is not None else 0
            saved = await self.save_state(
                run.run_id,
                ConversationState(
                    conversation_id=run.conversation_id,
                    kind=FILE_STATE,
                    revision=revision + 1,
                    payload=cache.to_payload(),
                ),
                expected_revision=revision,
            )
            cache.mark_clean()
            return saved
        if current is not None:
            await self.delete_state_for_run(
                run.run_id,
                run.conversation_id,
                FILE_STATE,
                expected_revision=current.revision,
            )
        cache.mark_clean()
        return None

    async def persist_skill_state(
        self,
        run: AgentRun,
        payload: dict[str, Any],
        current: ConversationState | None,
    ) -> ConversationState:
        """Persist compact Skill markers under the active run lease."""

        revision = current.revision if current is not None else 0
        return await self.save_state(
            run.run_id,
            ConversationState(
                conversation_id=run.conversation_id,
                kind=SKILL_STATE,
                revision=revision + 1,
                payload=payload,
            ),
            expected_revision=revision,
        )


def _new_meta_message(value: dict[str, Any]) -> NewConversationMessage:
    raw_role = str(value.get("role") or MessageRole.USER.value)
    try:
        role = MessageRole(raw_role)
    except ValueError:
        role = MessageRole.USER
    payload = {key: item for key, item in value.items() if key not in {"role", "content"}}
    return NewConversationMessage(
        role=role,
        kind=MessageKind.META,
        content=str(value.get("content") or ""),
        payload=payload,
    )


def _persisted_tool_result(
    call: ToolCall,
    result: ToolResult,
    registry: ToolSet,
) -> dict[str, Any]:
    tool = registry.get(call.name)
    policy = tool.persistence_policy if tool is not None else PersistencePolicy.NONE
    explicit = result.persistence_payload
    if policy in {PersistencePolicy.FULL, PersistencePolicy.PROTECTED}:
        return _dict(to_jsonable_python(result.raw_output_payload()))
    if explicit is not None:
        return _dict(to_jsonable_python(explicit))
    if policy is PersistencePolicy.SUMMARY:
        return {"omitted": True, "reason": "summary_not_provided"}
    if policy is PersistencePolicy.REFERENCE:
        return {"omitted": True, "reason": "reference_not_provided"}
    return {"omitted": True}


def _dict(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
