"""Durable events precede delivery; terminal delivery follows resource release."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import pytest

from gewu_agent_runtime.builtins import ask_user_tool
from gewu_agent_runtime.coordination import InMemoryRunLease, RunLeaseStatus
from gewu_agent_runtime.domain import AgentRunStatus, MessageKind
from gewu_agent_runtime.engine import (
    AskRequested,
    AssistantDelta,
    AssistantFinal,
    AssistantIntermediate,
    ExecutionError,
    ToolResultEvent,
    ToolUse,
)
from gewu_agent_runtime.llm import (
    Message,
    ModelStreamChunk,
    ModelTool,
    PreparedModelRequest,
    ScriptedChatModel,
    ToolCall,
)
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.runtime import AgentRuntime, TurnBindings, TurnRequest
from gewu_agent_runtime.tools import ToolResult, ToolSet, tool


class RequestResources:
    closed = False

    @asynccontextmanager
    async def prepare(
        self, messages: Sequence[Message], tools: Sequence[ModelTool]
    ) -> AsyncIterator[PreparedModelRequest]:
        yield PreparedModelRequest(messages=messages)

    async def aclose(self) -> None:
        self.closed = True


@pytest.mark.parametrize("outcome", ["completed", "waiting_input", "failed"])
async def test_events_are_committed_before_delivery_and_terminal_follows_cleanup(
    principal, outcome: str
) -> None:
    resources = RequestResources()

    @tool(description="Read external evidence.")
    def lookup() -> ToolResult:
        assert not resources.closed
        return ToolResult(
            output={"evidence": "ready"},
            new_messages=({"role": "user", "content": "Attached evidence.", "is_meta": True},),
        )

    follow_up = (
        ModelStreamChunk(
            tool_calls=(
                ToolCall(
                    tool_call_id="ask",
                    name="ask_user",
                    arguments={
                        "questions": [
                            {
                                "header": "Continue",
                                "question": "Continue?",
                                "options": [{"label": "Yes"}, {"label": "No"}],
                            }
                        ]
                    },
                ),
            )
        )
        if outcome == "waiting_input"
        else ModelStreamChunk(content_delta="Done.")
    )
    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(content_delta="Checking."),
                ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup", name="lookup"),)),
            ],
            [follow_up],
        ]
    )
    store = InMemoryRuntimeStore()
    lease = InMemoryRunLease()
    runtime = AgentRuntime(store=store, run_lease=lease)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="Check the evidence."),
            TurnBindings(
                model=model,
                tool_set=ToolSet((lookup, ask_user_tool())),
                model_request_context=resources,
                max_iterations=1 if outcome == "failed" else 3,
            ),
        )
        observed = []
        async for event in session.stream():
            observed.append(event)
            messages = await store.list_messages_for_run(session.run_id)
            if isinstance(event, (ToolUse, ToolResultEvent)) or (
                isinstance(event, AssistantIntermediate) and event.content.strip()
            ):
                assert any(m.message_id == event.message_id for m in messages), event
                assert not resources.closed
            if isinstance(event, ToolResultEvent):
                assert any(
                    m.kind is MessageKind.META and m.content == "Attached evidence."
                    for m in messages
                )
            if isinstance(event, (AssistantFinal, AskRequested, ExecutionError)):
                assert any(m.message_id == event.message_id for m in messages)
                saved = await store.get_run(session.run_id)
                assert saved.status is AgentRunStatus(outcome)
                assert resources.closed
                assert (
                    await lease.status(session.conversation_id, session.run_id)
                    is RunLeaseStatus.LOST
                )
                if isinstance(event, AskRequested):
                    pending = await store.get_state(session.conversation_id, "pending_ask")
                    assert pending.payload["ask_id"] == event.ask_id
        assert any(isinstance(e, AssistantIntermediate) for e in observed)
        assert any(isinstance(e, ToolResultEvent) for e in observed)
        assert any(isinstance(e, AssistantDelta) for e in observed)
        assert isinstance(observed[-1], (AssistantFinal, AskRequested, ExecutionError))
    finally:
        await runtime.stop()
