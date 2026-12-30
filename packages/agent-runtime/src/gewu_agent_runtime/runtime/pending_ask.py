"""Pending Ask validation, resolution, answer application, and expiration helpers."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Literal

from gewu_agent_runtime.coordination import RunLease
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    ConversationState,
    MessageKind,
    NewConversationMessage,
)
from gewu_agent_runtime.engine import ToolResultEvent
from gewu_agent_runtime.llm import MessageRole, ToolCall
from gewu_agent_runtime.persistence import ConcurrentWriteError, RuntimeStore
from gewu_agent_runtime.runtime.contracts import AskAnswer
from gewu_agent_runtime.runtime.diagnostics import serialize_json
from gewu_agent_runtime.runtime.errors import AskExpiredError, AskNotPendingError
from gewu_agent_runtime.runtime.event_writer import PENDING_ASK_STATE, RuntimeEventWriter
from gewu_agent_runtime.runtime.leases import waiting_run_is_unowned
from gewu_agent_runtime.tools import ToolResult
from gewu_core.time import utc_now

PENDING_ASK_CLEANUP_BATCH_SIZE = 100

logger = logging.getLogger(__name__)


def pending_ask_resolution_payload(
    reason: Literal["expired", "new_user_input"],
) -> dict[str, Any]:
    """Build the synthetic tool-result payload for a cancelled or expired Ask."""

    error = (
        "Pending ask_user request expired before it was answered."
        if reason == "expired"
        else "Pending ask_user request cancelled by new user input."
    )
    return {
        "answers": {},
        "annotations": {},
        "metadata": {
            "status": "skipped",
            "skipped": True,
            "reason": reason,
        },
        "error": error,
    }


def valid_pending_ask_state(
    state: ConversationState | None,
    run_id: str,
) -> bool:
    """Return whether a persisted pending_ask state matches one waiting run."""

    if state is None or state.payload.get("run_id") != run_id:
        return False
    expires_at = state.expires_at
    return bool(
        state.payload.get("ask_id")
        and state.payload.get("tool_call_id")
        and expires_at is not None
        and expires_at.utcoffset() is not None
    )


async def resolve_pending_ask(
    store: RuntimeStore,
    events: RuntimeEventWriter,
    run: AgentRun,
    state: ConversationState,
    *,
    reason: Literal["expired", "new_user_input"],
) -> AgentRun | None:
    """Atomically resolve one waiting Ask with a synthetic tool result."""

    payload = pending_ask_resolution_payload(reason)
    resolved = await store.resolve_pending_ask(
        run.run_id,
        conversation_id=run.conversation_id,
        state_revision=state.revision,
        message=NewConversationMessage(
            role=MessageRole.TOOL,
            kind=MessageKind.TOOL_RESULT,
            payload={
                "tool_call_id": str(state.payload.get("tool_call_id") or ""),
                "tool_name": str(state.payload.get("tool_name") or "ask_user"),
                "result": payload,
                "is_error": False,
            },
            run_id=run.run_id,
            request_id=run.request_id,
        ),
        error_code="ask_expired" if reason == "expired" else "ask_cancelled",
        error_message=payload["error"],
    )
    if resolved is not None:
        await events.invalidate_cached_states(run.conversation_id, (PENDING_ASK_STATE,))
    return resolved


async def validate_ask_answer(
    store: RuntimeStore,
    events: RuntimeEventWriter,
    run: AgentRun,
    answer: AskAnswer,
) -> ConversationState:
    """Validate that an incoming answer matches a live, unexpired pending Ask."""

    state = await events.get_state(
        run.conversation_id,
        PENDING_ASK_STATE,
        include_expired=True,
    )
    if state is None or state.payload.get("run_id") != run.run_id:
        raise AskNotPendingError("Pending Ask state does not exist.")
    if state.expires_at is not None and state.expires_at <= utc_now():
        resolved = await resolve_pending_ask(
            store,
            events,
            run,
            state,
            reason="expired",
        )
        if resolved is None:
            raise AskNotPendingError("Pending Ask state changed before expiration.")
        raise AskExpiredError("The pending Ask request has expired.")
    if state.payload.get("ask_id") != answer.ask_id:
        raise AskNotPendingError("ask_id does not match the pending request.")
    return state


async def resolve_pending_ask_before_new_input(
    store: RuntimeStore,
    events: RuntimeEventWriter,
    run: AgentRun,
) -> None:
    """Clear or resolve any leftover pending Ask before starting new user input."""

    state = await events.get_state(
        run.conversation_id,
        PENDING_ASK_STATE,
        include_expired=True,
    )
    if state is None:
        return
    pending_run_id = str(state.payload.get("run_id") or "")
    if not pending_run_id or pending_run_id == run.run_id:
        await events.delete_state_for_run(
            run.run_id,
            run.conversation_id,
            PENDING_ASK_STATE,
            expected_revision=state.revision,
        )
        return
    pending_run = await store.get_run(pending_run_id)
    reason: Literal["expired", "new_user_input"] = (
        "expired"
        if state.expires_at is not None and state.expires_at <= utc_now()
        else "new_user_input"
    )
    if pending_run is not None and pending_run.status is AgentRunStatus.WAITING_INPUT:
        await resolve_pending_ask(
            store,
            events,
            pending_run,
            state,
            reason=reason,
        )
        return
    await events.delete_state_for_run(
        run.run_id,
        run.conversation_id,
        PENDING_ASK_STATE,
        expected_revision=state.revision,
    )


async def apply_ask_answer(
    store: RuntimeStore,
    events: RuntimeEventWriter,
    run: AgentRun,
    answer: AskAnswer,
    state: ConversationState,
) -> ToolResultEvent:
    """Commit the user's answer to a pending Ask and emit its ToolResultEvent."""

    skipped = answer.status == "skipped"
    payload = {
        "answers": answer.answers,
        "annotations": {},
        "metadata": {"status": answer.status, "skipped": skipped},
        "error": "",
    }
    call = ToolCall(
        tool_call_id=str(state.payload.get("tool_call_id") or ""),
        name=str(state.payload.get("tool_name") or "ask_user"),
    )
    result = ToolResult(output=payload)
    committed = await store.commit_ask_answer(
        run.run_id,
        state_revision=state.revision,
        message=NewConversationMessage(
            role=MessageRole.TOOL,
            kind=MessageKind.TOOL_RESULT,
            content=serialize_json(result.output_payload()),
            payload={
                "tool_call_id": call.tool_call_id,
                "tool_name": call.name,
                "result": result.output_payload(),
                "is_error": False,
            },
            run_id=run.run_id,
            request_id=run.request_id,
        ),
    )
    if not committed:
        raise ConcurrentWriteError("Pending Ask state changed before answer was committed.")
    await events.invalidate_cached_states(run.conversation_id, (PENDING_ASK_STATE,))
    return ToolResultEvent(call=call, result=result)


async def cleanup_expired_pending_asks(
    store: RuntimeStore,
    events: RuntimeEventWriter,
    run_lease: RunLease,
    *,
    log: logging.Logger = logger,
) -> int:
    """Resolve one cutoff's expired Ask states in stable keyset pages."""

    expires_before = utc_now()
    after: ConversationState | None = None
    resolved_count = 0
    get_runs: Callable[[Sequence[str]], Awaitable[dict[str, AgentRun]]] | None = getattr(
        store, "get_runs", None
    )
    while True:
        states = await store.list_expired_states(
            PENDING_ASK_STATE,
            expires_before,
            after=after,
            limit=PENDING_ASK_CLEANUP_BATCH_SIZE,
        )
        if not states:
            return resolved_count
        run_ids = [str(state.payload.get("run_id") or "") for state in states]
        runs = (
            await get_runs(tuple(dict.fromkeys(filter(None, run_ids))))
            if get_runs is not None
            else None
        )
        for state, run_id in zip(states, run_ids, strict=True):
            if not run_id:
                continue
            run = runs.get(run_id) if runs is not None else await store.get_run(run_id)
            if run is None or run.status is not AgentRunStatus.WAITING_INPUT:
                continue
            if not await waiting_run_is_unowned(run_lease, run, log=log):
                continue
            if await resolve_pending_ask(store, events, run, state, reason="expired") is not None:
                resolved_count += 1
        after = states[-1]
        if len(states) < PENDING_ASK_CLEANUP_BATCH_SIZE:
            return resolved_count
