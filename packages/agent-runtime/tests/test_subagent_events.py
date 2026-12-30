import asyncio

import pytest

from gewu_agent_runtime.domain import AgentRunStatus, SubagentEvent
from gewu_agent_runtime.engine import AssistantFinal
from gewu_agent_runtime.runtime.subagent_events import SubagentEventChannel


def child_event():
    return SubagentEvent(
        phase="started",
        parent_run_id="parent",
        parent_tool_message_id="call",
        child_conversation_id="child",
        child_run_id="run",
        agent_key="child",
        agent_name="Child",
        status=AgentRunStatus.RUNNING,
    )


async def test_parent_events_are_acknowledged_before_engine_continues_and_keep_task_scope():
    channel = SubagentEventChannel()
    advanced = asyncio.Event()

    async def source():
        owner = asyncio.current_task()
        async with asyncio.timeout(1):
            yield AssistantFinal(message_id="one", content="one")
            assert asyncio.current_task() is owner
            advanced.set()
            yield AssistantFinal(message_id="two", content="two")

    stream = channel.stream(source())
    assert (await anext(stream)).content == "one"
    assert not advanced.is_set()
    assert (await anext(stream)).content == "two"
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert advanced.is_set()


async def test_closing_slow_stream_unblocks_child_publish_and_completes_driver_cleanup():
    channel = SubagentEventChannel()
    filled, cleaned = asyncio.Event(), asyncio.Event()

    async def source():
        try:
            yield AssistantFinal(message_id="one", content="one")
            await channel.publish(child_event())
            await channel.publish(child_event())
            filled.set()
            await channel.publish(child_event())
        finally:
            # Real child settlement also emits its final status during cleanup.
            await channel.publish(child_event())
            cleaned.set()

    stream = channel.stream(source())
    await anext(stream)
    assert (await anext(stream)).phase == "started"
    await asyncio.wait_for(filled.wait(), 1)
    await asyncio.wait_for(stream.aclose(), 1)
    assert cleaned.is_set()
    await asyncio.wait_for(channel.publish(child_event()), 1)


@pytest.mark.parametrize("failure", [RuntimeError("failed"), asyncio.CancelledError()])
async def test_source_failure_propagates_without_hanging(failure):
    channel = SubagentEventChannel()

    async def source():
        yield AssistantFinal(message_id="one", content="one")
        raise failure

    stream = channel.stream(source())
    await anext(stream)
    with pytest.raises(type(failure)):
        await asyncio.wait_for(anext(stream), 1)


@pytest.mark.parametrize("failure", [RuntimeError("cleanup failed"), asyncio.CancelledError()])
async def test_close_preserves_source_cleanup_failures(failure):
    channel = SubagentEventChannel()

    async def source():
        try:
            yield AssistantFinal(message_id="one", content="one")
        finally:
            raise failure

    stream = channel.stream(source())
    await anext(stream)
    with pytest.raises(type(failure)):
        await asyncio.wait_for(stream.aclose(), 1)
