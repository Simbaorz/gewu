"""Long tool loops compact and continue under the same active run."""

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from gewu_agent_runtime.builtins import SkillDocument, ask_user_tool, read
from gewu_agent_runtime.compaction import (
    CompactionPolicy,
    FullCompactProgress,
    ScriptedCompactionModel,
)
from gewu_agent_runtime.context import CLEARED_TOOL_RESULT_PAYLOAD
from gewu_agent_runtime.context_tokens import ContextTokenEstimator
from gewu_agent_runtime.domain import AgentRunStatus, MessageKind
from gewu_agent_runtime.engine import AskRequested, AssistantFinal, ExecutionError
from gewu_agent_runtime.llm import (
    ContentPart,
    Message,
    ModelStreamChunk,
    PreparedModelRequest,
    ScriptedChatModel,
    ToolCall,
)
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.prompts import SystemPrompt
from gewu_agent_runtime.runtime import AgentRuntime, AskAnswer, TurnBindings, TurnRequest
from gewu_agent_runtime.tools import Tool, ToolResult, ToolSet


def long_result_tool(calls: list[str]) -> Tool:
    async def execute(arguments, context):
        calls.append(context.run_id)
        return ToolResult(output={"content": "业务事实与查询结果。" * 8000})

    return Tool(
        name="lookup",
        description="Read business evidence",
        input_schema={"type": "object"},
        function=execute,
    )


@pytest.mark.parametrize(
    "percent,enabled,occupancy,allowed",
    [
        (None, False, 92, False),
        (95, False, 92, True),
        (95, True, 92, True),
        (80, False, 85, False),
        (80, True, 85, False),
    ],
)
async def test_runtime_passes_context_limit_even_without_compaction_model(
    principal, percent: int | None, enabled: bool, occupancy: int, allowed: bool
) -> None:
    content = "external evidence " * 100
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])
    tokens = await ContextTokenEstimator(model.model_name).estimate_async((Message.user(content),))
    model.context_window = tokens * 100 // occupancy
    policy = (
        CompactionPolicy(enabled=enabled, hard_limit_percent=percent)
        if percent is not None
        else None
    )
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content=content),
            TurnBindings(model=model, prompt=SystemPrompt(), compaction_policy=policy),
        )
        events = [event async for event in session.stream()]
        assert bool(model.requests) is allowed
        assert isinstance(events[-1], AssistantFinal if allowed else ExecutionError)
        if not allowed:
            assert events[-1].code == "context_limit_exceeded"
        assert not any(isinstance(event, FullCompactProgress) for event in events)
    finally:
        await runtime.stop()


async def test_large_tool_result_compacts_and_continues_the_same_run(principal, workspace) -> None:
    calls = []
    model = ScriptedChatModel(
        [
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup-1", name="lookup"),))],
            [ModelStreamChunk(content_delta="已确认业务状态。")],
        ]
    )
    model.context_window = 12_000
    summary = ScriptedCompactionModel(
        ["用户需要退订；查询已完成，下一步解释业务状态。"] * 30,
        context_window=12_000,
        max_output_tokens=1000,
    )
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="请排查退订问题"),
            TurnBindings(
                model=model,
                workspace=workspace,
                tool_set=ToolSet((long_result_tool(calls),)),
                required_skill=SkillDocument(
                    name="workflow",
                    description="Required workflow",
                    content="Use confirmed business facts and continue the current procedure.",
                    base_path="/workspace/system/.skills/workflow",
                ),
                compaction_policy=CompactionPolicy(),
                compaction_model=summary,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert calls == [session.run_id]
        assert len(model.requests) == 2
        assert summary.requests
        assert [event.phase for event in events if isinstance(event, FullCompactProgress)] == [
            "started",
            "completed",
        ]
        final_context = "\n".join(message.content for message in model.requests[-1][0])
        assert "用户需要退订" in final_context
        assert "Use confirmed business facts" in final_context
        compaction = await store.get_latest_compaction(session.conversation_id)
        assert compaction is not None
        persisted = await store.list_messages(session.conversation_id)
        assert any(
            message.payload.get("attachment_type") == "skill_content"
            and message.sequence > compaction.through_sequence
            for message in persisted
        )
        assert (await store.get_run(session.run_id)).status is AgentRunStatus.COMPLETED
    finally:
        await runtime.stop()


async def test_multiple_batches_can_compact_without_repeating_calls_or_resetting_iterations(
    principal, workspace
) -> None:
    calls = []
    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=tuple(
                        ToolCall(tool_call_id=f"call-{batch}-{index}", name="lookup")
                        for index in range(2)
                    )
                )
            ]
            for batch in range(3)
        ]
        + [[ModelStreamChunk(content_delta="finished")]]
    )
    model.context_window = 12_000
    summary = ScriptedCompactionModel(
        ["前面的查询已完成，继续当前步骤。"] * 200, context_window=12_000, max_output_tokens=1000
    )
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="check"),
            TurnBindings(
                model=model,
                workspace=workspace,
                max_iterations=4,
                tool_set=ToolSet((long_result_tool(calls),)),
                compaction_policy=CompactionPolicy(),
                compaction_model=summary,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert calls == [session.run_id] * 6
        assert len(model.requests) == 4
        assert [event.phase for event in events if isinstance(event, FullCompactProgress)] == [
            "started",
            "completed",
            "started",
            "completed",
            "started",
            "completed",
        ]
        assert (await store.get_latest_compaction(session.conversation_id)).generation == 3
        for request, _ in model.requests:
            pending = set()
            for message in request:
                pending.update(call.tool_call_id for call in message.tool_calls)
                if message.role == "tool":
                    assert message.tool_call_id in pending
                    pending.remove(message.tool_call_id)
            assert not pending
    finally:
        await runtime.stop()


async def test_active_model_window_controls_compaction_after_model_switch(
    principal, workspace
) -> None:
    calls = []
    model = ScriptedChatModel(
        [
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup-1", name="lookup"),))],
            [ModelStreamChunk(content_delta="done")],
        ]
    )

    class Provider:
        resolutions = 0

        async def resolve(self, messages, tools):
            self.resolutions += 1
            model.context_window = 24_000 if self.resolutions == 1 else 6_000
            return model

    summary = ScriptedCompactionModel(
        ["查询完成，继续回复用户。"] * 40, context_window=24_000, max_output_tokens=1000
    )
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    try:
        provider = Provider()
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="check"),
            TurnBindings(
                model_provider=provider,
                workspace=workspace,
                tool_set=ToolSet((long_result_tool(calls),)),
                compaction_policy=CompactionPolicy(),
                compaction_model=summary,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert provider.resolutions == 2
        assert (await store.get_latest_compaction(session.conversation_id)).context_window == 6000
    finally:
        await runtime.stop()


async def test_ask_resume_can_compact_during_execution(principal, workspace) -> None:
    calls = []
    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="ask-1",
                            name="ask_user",
                            arguments={
                                "questions": [
                                    {
                                        "question": "业务号码？",
                                        "header": "号码",
                                        "options": [{"label": "提供"}, {"label": "跳过"}],
                                    }
                                ]
                            },
                        ),
                    )
                )
            ],
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup-1", name="lookup"),))],
            [ModelStreamChunk(content_delta="done")],
        ]
    )
    model.context_window = 12_000
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    bindings = TurnBindings(
        model=model,
        workspace=workspace,
        tool_set=ToolSet((ask_user_tool(), long_result_tool(calls))),
        compaction_policy=CompactionPolicy(),
        compaction_model=ScriptedCompactionModel(
            ["用户已提供号码，查询完成。"] * 30, context_window=12_000, max_output_tokens=1000
        ),
    )
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="check"), bindings
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AskRequested)
        resumed = await runtime.resume_ask(
            run_id=session.run_id,
            invoker=principal,
            answer=AskAnswer(ask_id=events[-1].ask_id, answers={"业务号码？": "12345"}),
            bindings=bindings,
        )
        events = [event async for event in resumed.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert calls == [session.run_id]
        assert len(model.requests) == 3
        assert any(isinstance(event, FullCompactProgress) for event in events)
    finally:
        await runtime.stop()


async def test_prepared_images_survive_compaction_and_are_consumed_once(
    principal, workspace
) -> None:
    class Images:
        pending = False
        released = False
        closed = False

        @asynccontextmanager
        async def prepare(self, messages, tools):
            included = self.pending
            prepared = PreparedModelRequest(
                messages=tuple(messages)
                + (
                    (
                        Message.user_parts(
                            [
                                ContentPart.encoded_image(
                                    mime_type="image/png", base64_data="YWJj", resource_id="image"
                                )
                            ]
                        ),
                    )
                    if included
                    else ()
                )
            )
            try:
                yield prepared
            finally:
                if included:
                    self.pending = False
                    self.released = prepared.completed
                    prepared.messages = tuple(messages)

        async def aclose(self):
            self.closed = True

    images = Images()

    async def lookup(arguments, context):
        images.pending = True
        return ToolResult(output={"content": "查询结果。" * 8000})

    async def next_step(arguments, context):
        assert images.released
        return ToolResult(output={"done": True})

    tools = ToolSet(
        (
            Tool(
                name="lookup", description="read", input_schema={"type": "object"}, function=lookup
            ),
            Tool(
                name="next", description="next", input_schema={"type": "object"}, function=next_step
            ),
        )
    )
    model = ScriptedChatModel(
        [
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="read-1", name="lookup"),))],
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="next-1", name="next"),))],
            [ModelStreamChunk(content_delta="done")],
        ]
    )
    model.context_window = 12_000
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="inspect"),
            TurnBindings(
                model=model,
                workspace=workspace,
                tool_set=tools,
                model_request_context=images,
                compaction_policy=CompactionPolicy(),
                compaction_model=ScriptedCompactionModel(
                    ["文字证据已确认，继续查看图片。"] * 30,
                    context_window=12_000,
                    max_output_tokens=1000,
                ),
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert images.released and images.closed
        assert [
            any(part.base64_data for message in request for part in message.content_parts)
            for request, _ in model.requests
        ] == [False, True, False]
        assert "YWJj" not in (await store.get_latest_compaction(session.conversation_id)).summary
    finally:
        await runtime.stop()


@pytest.mark.parametrize("cancel", [False, True])
async def test_failure_or_cancel_during_compaction_does_not_call_the_main_model_again(
    principal, workspace, cancel
) -> None:
    entered = asyncio.Event()

    class Summary:
        model_ref = model_name = "summary"
        context_window = 12_000
        max_output_tokens = 1000

        async def stream_chat(self, messages, tools):
            entered.set()
            if cancel:
                await asyncio.Event().wait()
            raise RuntimeError("summary unavailable")
            yield

    calls = []
    model = ScriptedChatModel(
        [
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup-1", name="lookup"),))],
        ]
    )
    model.context_window = 12_000
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    task = None
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="check"),
            TurnBindings(
                model=model,
                workspace=workspace,
                tool_set=ToolSet((long_result_tool(calls),)),
                compaction_policy=CompactionPolicy(),
                compaction_model=Summary(),
            ),
        )

        async def consume():
            return [event async for event in session.stream()]

        task = asyncio.create_task(consume())
        await asyncio.wait_for(entered.wait(), 2)
        if cancel:
            assert await runtime.interrupt_conversation(session.conversation_id, principal)
        events = await asyncio.wait_for(task, 2)
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == ("cancelled" if cancel else "context_compaction_failed")
        assert len(model.requests) == 1
        assert await store.get_latest_compaction(session.conversation_id) is None
        assert (await store.get_run(session.run_id)).status is (
            AgentRunStatus.CANCELLED if cancel else AgentRunStatus.FAILED
        )
    finally:
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await runtime.stop()


async def test_disabled_compaction_keeps_the_safe_limit_guard(principal, workspace) -> None:
    calls = []
    model = ScriptedChatModel(
        [[ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup-1", name="lookup"),))]]
    )
    model.context_window = 12_000
    summary = ScriptedCompactionModel([])
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="check"),
            TurnBindings(
                model=model,
                workspace=workspace,
                tool_set=ToolSet((long_result_tool(calls),)),
                compaction_policy=CompactionPolicy(enabled=False),
                compaction_model=summary,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "context_limit_exceeded"
        assert len(model.requests) == 1
        assert not summary.requests
        assert not any(isinstance(event, FullCompactProgress) for event in events)
    finally:
        await runtime.stop()


@pytest.mark.parametrize("read_only", [False, True])
async def test_reference_read_body_reaches_compaction_before_it_is_removed(
    principal, workspace, read_only
) -> None:
    fact = "EXACT_NEXT_ACTION=contact_specialist_7319"
    body = ("需核实的业务背景。" * 600 + fact + "当前订单的业务说明。" * 600) if read_only else fact
    await workspace.write_text("/instructions.txt", body)

    async def lookup(arguments, context):
        return ToolResult(output={"content": "业务核实事实。" * 1350})

    calls = [
        ToolCall(tool_call_id="read-1", name="read", arguments={"file_path": "/instructions.txt"})
    ]
    if not read_only:
        calls.append(ToolCall(tool_call_id="lookup-1", name="lookup"))
    model = ScriptedChatModel(
        [
            [ModelStreamChunk(tool_calls=tuple(calls))],
            [ModelStreamChunk(content_delta="继续当前处理。")],
        ]
    )
    model.context_window = 24_000
    summary = ScriptedCompactionModel([fact] * 30, context_window=24_000, max_output_tokens=1000)
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="请阅读后按要求处理"),
            TurnBindings(
                model=model,
                workspace=workspace,
                tool_set=ToolSet(
                    (
                        read,
                        Tool(
                            name="lookup",
                            description="lookup",
                            input_schema={"type": "object"},
                            function=lookup,
                        ),
                    )
                ),
                compaction_policy=CompactionPolicy(),
                compaction_model=summary,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert len(model.requests) == 2
        assert summary.requests
        assert any(fact in message.content for request in summary.requests for message in request)
        assert any(fact in message.content for message in model.requests[-1][0])
        assert (await store.get_latest_compaction(session.conversation_id)) is not None
        persisted = await store.list_messages(session.conversation_id)
        result = next(
            message
            for message in persisted
            if message.kind is MessageKind.TOOL_RESULT
            and message.payload.get("tool_call_id") == "read-1"
        )
        assert result.payload["result"]["content_omitted"] is True
        assert "content" not in result.payload["result"]
    finally:
        await runtime.stop()


@pytest.mark.parametrize(
    ("full_compact", "later_batch"), [(False, False), (True, False), (True, True)]
)
async def test_micro_compact_does_not_restore_old_live_read_bodies(
    principal, workspace, full_compact, later_batch
) -> None:
    old_fact = "DO_NOT_RESTORE_OLD_BODY_7319"
    await workspace.write_text("/read-0.txt", old_fact + "旧资料。" * 4000)
    recent_facts = [f"RETAINED_READ_BODY_{index}_7319" for index in range(1, 6)]
    for index, fact in enumerate(recent_facts, 1):
        await workspace.write_text(f"/read-{index}.txt", fact)

    async def lookup(arguments, context):
        return ToolResult(output={"content": "业务核实事实。" * 1350})

    calls = [
        ToolCall(
            tool_call_id=f"read-{index}", name="read", arguments={"file_path": f"/read-{index}.txt"}
        )
        for index in range(6)
    ]
    if full_compact and not later_batch:
        calls.append(ToolCall(tool_call_id="lookup-1", name="lookup"))
    responses = [[ModelStreamChunk(tool_calls=tuple(calls))]]
    if later_batch:
        responses.append(
            [ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="lookup-1", name="lookup"),))]
        )
    responses.append([ModelStreamChunk(content_delta="done")])
    model = ScriptedChatModel(responses)
    model.context_window = 24_000
    summary = ScriptedCompactionModel(
        ["\n".join(recent_facts)] * 30, context_window=24_000, max_output_tokens=1000
    )
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="核实当前业务"),
            TurnBindings(
                model=model,
                workspace=workspace,
                tool_set=ToolSet(
                    (
                        read,
                        Tool(
                            name="lookup",
                            description="lookup",
                            input_schema={"type": "object"},
                            function=lookup,
                        ),
                    )
                ),
                compaction_policy=CompactionPolicy(history_page_size=3),
                compaction_model=summary,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        if later_batch:
            cleared = next(
                message for message in model.requests[1][0] if message.tool_call_id == "read-0"
            )
            assert json.loads(cleared.content) == CLEARED_TOOL_RESULT_PAYLOAD
        request = model.requests[-1][0]
        assert not any(old_fact in message.content for message in request)
        for fact in recent_facts:
            assert any(fact in message.content for message in request)
        if full_compact:
            assert summary.requests
            summary_inputs = "\n".join(
                message.content for request in summary.requests for message in request
            )
            assert old_fact not in summary_inputs
            for fact in recent_facts:
                assert fact in summary_inputs
        else:
            assert not summary.requests
            cleared = next(message for message in request if message.tool_call_id == "read-0")
            assert json.loads(cleared.content) == CLEARED_TOOL_RESULT_PAYLOAD
    finally:
        await runtime.stop()
