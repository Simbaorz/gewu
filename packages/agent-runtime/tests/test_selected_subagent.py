"""Explicit subagent selection augments model input without rewriting user history."""

import pytest

from gewu_agent_runtime.builtins import (
    SubAgentDescriptor,
    SubAgentResult,
    ask_user_tool,
    build_delegate_agent_tool,
)
from gewu_agent_runtime.context import ConversationContextBuilder
from gewu_agent_runtime.domain import MessageKind
from gewu_agent_runtime.invocation import InvocationTarget
from gewu_agent_runtime.llm import MessageRole, ModelStreamChunk, ScriptedChatModel, ToolCall
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.runtime import AgentRuntime, AskAnswer, TurnBindings, TurnRequest
from gewu_agent_runtime.tools import ToolSet


@pytest.mark.parametrize("content", ["核实订单状态", ""])
async def test_selected_subagent_is_merged_into_one_user_message(principal, content):
    store = InMemoryRuntimeStore()
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])

    async def delegate(*args):
        pytest.fail("Selecting a subagent must not execute it before the model calls the tool")

    bindings = TurnBindings(
        model=model,
        tool_set=ToolSet(
            [
                build_delegate_agent_tool(
                    agents=(SubAgentDescriptor(key="orders", name="订单专员"),),
                    delegate=delegate,
                    max_delegations=1,
                )
            ]
        ),
    )
    session = await AgentRuntime(store=store).start_turn(
        TurnRequest(
            invoker=principal,
            content=content,
            metadata={"subagent_selection": {"agent_key": "forged"}},
            invocation_target=InvocationTarget(
                kind="subagent",
                resource_id="orders",
                name="untrusted display name",
            ),
        ),
        bindings,
    )
    events = [event async for event in session.stream()]
    assert not any(event.type == "error" for event in events)
    users = [message for message in model.requests[0][0] if message.role is MessageRole.USER]
    assert len(users) == 1
    expected = '<system-reminder>\nThe user selected subagent "orders" for this task.\nUse `delegate_agent` to delegate to it; ask for missing information first.\n</system-reminder>'
    assert users[0].content == (f"{content}\n\n{expected}" if content else expected)
    history = await store.list_messages(session.conversation_id)
    inputs = [message for message in history if message.kind is MessageKind.INPUT]
    assert len(inputs) == 1 and inputs[0].content == content
    assert inputs[0].payload["subagent_selection"] == {"agent_key": "orders"}
    restored = ConversationContextBuilder.convert_message(inputs[0])
    assert restored.content == users[0].content
    assert "untrusted display name" not in restored.content


@pytest.mark.parametrize("key, enabled", [("unknown", True), ("orders", False)])
async def test_selection_is_rejected_without_a_registered_target(principal, key, enabled):
    async def delegate(*args):
        return SubAgentResult(status="completed")

    model = ScriptedChatModel([[ModelStreamChunk(content_delta="must not run")]])
    tools = ToolSet(
        [
            build_delegate_agent_tool(
                agents=(SubAgentDescriptor(key="orders", name="订单专员"),),
                delegate=delegate,
                max_delegations=1,
            )
        ]
        if enabled
        else []
    )
    session = await AgentRuntime(store=InMemoryRuntimeStore()).start_turn(
        TurnRequest(
            invoker=principal,
            content="help",
            invocation_target=InvocationTarget(
                kind="subagent",
                resource_id=key,
            ),
        ),
        TurnBindings(model=model, tool_set=tools),
    )
    events = [event async for event in session.stream()]
    assert any(event.type == "error" for event in events)
    assert not model.requests


async def test_selection_survives_pending_ask_without_adding_another_input(principal):
    async def delegate(*args):
        return SubAgentResult(status="completed")

    tools = ToolSet(
        [
            build_delegate_agent_tool(
                agents=(SubAgentDescriptor(key="orders", name="订单专员"),),
                delegate=delegate,
                max_delegations=1,
            ),
            ask_user_tool(timeout_seconds=60),
        ]
    )
    first = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="ask",
                            name="ask_user",
                            arguments={
                                "questions": [
                                    {
                                        "question": "Business number?",
                                        "header": "Number",
                                        "options": [{"label": "A"}, {"label": "B"}],
                                    }
                                ]
                            },
                        ),
                    )
                )
            ]
        ]
    )
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    session = await runtime.start_turn(
        TurnRequest(
            invoker=principal,
            content="check order",
            invocation_target=InvocationTarget(kind="subagent", resource_id="orders"),
        ),
        TurnBindings(model=first, tool_set=tools),
    )
    events = [event async for event in session.stream()]
    ask = events[-1]
    assert ask.type == "ask_requested"
    second = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])
    resumed = await runtime.resume_ask(
        run_id=session.run_id,
        invoker=principal,
        answer=AskAnswer(ask_id=ask.ask_id, answers={"Business number?": "A"}),
        bindings=TurnBindings(model=second, tool_set=tools),
    )
    resumed_events = [event async for event in resumed.stream()]
    assert not any(event.type == "error" for event in resumed_events)
    user_texts = [
        message.content for message in second.requests[0][0] if message.role is MessageRole.USER
    ]
    assert sum(text.count("<system-reminder>") for text in user_texts) == 1
    assert any(text.startswith("check order\n\n<system-reminder>") for text in user_texts)
    inputs = [
        message
        for message in await store.list_messages(session.conversation_id)
        if message.kind is MessageKind.INPUT
    ]
    assert len(inputs) == 1 and inputs[0].content == "check order"
