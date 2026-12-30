"""The builtin owns the delegation contract; the host supplies authorized execution."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from gewu_agent_runtime.builtins import (
    SubAgentDescriptor,
    SubAgentResult,
    build_delegate_agent_tool,
)
from gewu_agent_runtime.tools import ToolContext


def bind(handler, *, limit=2, agents=None):
    return build_delegate_agent_tool(
        agents=(
            agents
            if agents is not None
            else (SubAgentDescriptor(key="orders", name="订单专员", description="核实订单状态"),)
        ),
        delegate=handler,
        max_delegations=limit,
    )


def test_description_and_schema_follow_builtin_format_and_list_only_host_supplied_agents():
    tool = bind(AsyncMock())
    assert tool.name == "delegate_agent"
    assert tool.category == "execution"
    for heading in ("Usage:", "Args:", "Returns:", "Available subagents:"):
        assert heading in tool.description
    assert "orders (订单专员): 核实订单状态" in tool.description
    schema = tool.input_schema
    assert set(schema["properties"]) == {"agent_key", "task"}
    assert set(schema["required"]) == {"agent_key", "task"}
    assert schema["properties"]["agent_key"]["enum"] == ["orders"]
    assert "agent_id" not in schema["properties"]
    assert schema["additionalProperties"] is False
    assert schema["properties"]["task"]["minLength"] == 1
    assert schema["properties"]["task"]["maxLength"] == 16000
    assert "timeout_seconds" not in schema["properties"]


async def test_builtin_delegates_with_original_parent_context_and_preserves_output_contract():
    handler = AsyncMock(
        return_value=SubAgentResult(status="completed", content="已核实", truncated=True)
    )
    tool = bind(handler)
    parent = ToolContext(conversation_id="c", run_id="parent")
    result = await tool.execute({"agent_key": "orders", "task": "核实当前订单"}, parent)
    handler.assert_awaited_once_with("orders", "核实当前订单", parent)
    assert not result.is_error
    assert result.output == {
        "status": "completed",
        "content": "已核实",
        "error": "",
        "truncated": True,
    }


@pytest.mark.parametrize(
    "arguments",
    [
        {"agent_key": "unknown", "task": "核实"},
        {"agent_key": "orders", "task": ""},
        {"agent_key": "orders", "task": "x" * 16001},
        {"agent_key": "orders", "task": "核实", "tenant_id": "forged"},
        {"task": "核实"},
    ],
)
async def test_invalid_input_neither_calls_host_nor_spends_valid_delegation_budget(arguments):
    handler = AsyncMock(return_value=SubAgentResult(status="completed"))
    tool = bind(handler, limit=1)
    context = ToolContext(conversation_id="c", run_id="p")
    assert (await tool.execute(arguments, context)).is_error
    handler.assert_not_awaited()
    assert not (await tool.execute({"agent_key": "orders", "task": "核实"}, context)).is_error
    assert (await tool.execute({"agent_key": "orders", "task": "再次核实"}, context)).is_error
    handler.assert_awaited_once()


@pytest.mark.parametrize(
    "status,is_error", [("completed", False), ("needs_input", False), ("failed", True)]
)
async def test_delegation_status_controls_tool_error_flag(status, is_error):
    tool = bind(AsyncMock(return_value=SubAgentResult(status=status, error="details")))
    result = await tool.execute(
        {"agent_key": "orders", "task": "核实"}, ToolContext(conversation_id="c", run_id="p")
    )
    assert result.is_error is is_error
    assert result.output["status"] == status


async def test_failed_attempts_spend_budget_but_separate_bound_tools_have_separate_budgets():
    handler = AsyncMock(side_effect=ValueError("Host denied access"))
    first, second = bind(handler, limit=1), bind(handler, limit=1)
    context = ToolContext(conversation_id="c", run_id="p")
    arguments = {"agent_key": "orders", "task": "核实"}
    assert (await first.execute(arguments, context)).is_error
    assert (await first.execute(arguments, context)).is_error
    assert handler.await_count == 1
    assert (await second.execute(arguments, context)).is_error
    assert handler.await_count == 2


async def test_concurrent_calls_cannot_exceed_budget_and_cancellation_propagates():
    entered = asyncio.Event()

    async def delegate(*args):
        entered.set()
        await asyncio.Event().wait()

    tool = bind(delegate, limit=1)
    context = ToolContext(conversation_id="c", run_id="p")
    arguments = {"agent_key": "orders", "task": "核实"}
    first = asyncio.create_task(tool.execute(arguments, context))
    await entered.wait()
    assert (await tool.execute(arguments, context)).is_error
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first


def test_duplicate_agent_keys_and_negative_budget_are_rejected():
    with pytest.raises(ValueError):
        bind(AsyncMock(), limit=-1)
    agent = SubAgentDescriptor(key="same", name="Agent")
    with pytest.raises(ValueError):
        bind(AsyncMock(), agents=(agent, agent))


async def test_zero_budget_never_calls_host():
    handler = AsyncMock()
    assert (
        await bind(handler, limit=0).execute(
            {"agent_key": "orders", "task": "核实"}, ToolContext(conversation_id="c", run_id="p")
        )
    ).is_error
    handler.assert_not_awaited()
