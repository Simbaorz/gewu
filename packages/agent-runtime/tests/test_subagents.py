import asyncio
from contextlib import asynccontextmanager

import pytest

from gewu_agent_runtime.builtins import SubAgentDescriptor, build_delegate_agent_tool
from gewu_agent_runtime.context_tokens import ContextTokenEstimator
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    Conversation,
    MessageKind,
    NewConversationMessage,
)
from gewu_agent_runtime.engine import AssistantFinal, ExecutionError, ToolUse
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.llm import (
    Message,
    MessageRole,
    ModelStreamChunk,
    ScriptedChatModel,
    ToolCall,
)
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.runtime import AgentRuntime, SafeExecutionError, TurnBindings, TurnRequest
from gewu_agent_runtime.subagents import SubAgentBindings, SubAgentExecutor
from gewu_agent_runtime.tools import ToolContext, ToolResult, ToolSet, tool


async def test_closing_parent_live_stream_finishes_child_cleanup_even_when_cancelled_twice(
    principal,
):
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store, max_concurrent_turns=1, queue_capacity=0)
    executor = SubAgentExecutor(store)
    entered, cleaning, release, closed = (asyncio.Event() for _ in range(4))

    @asynccontextmanager
    async def prepare(run):
        try:
            entered.set()
            yield SubAgentBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="child")]]),
                tools=ToolSet(),
                context=ToolContext(conversation_id=run.conversation_id, run_id=run.run_id),
                messages=(Message.user("task"),),
            )
        finally:
            cleaning.set()
            await release.wait()
            closed.set()

    async def delegate(agent_key, task, parent):
        return await executor.execute(
            prepare,
            parent=parent,
            agent=SubAgentDescriptor(key="child", name="Child"),
            task=task,
            timeout_seconds=10,
        )

    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="parent"),
        TurnBindings(
            model=ScriptedChatModel(
                [
                    [
                        ModelStreamChunk(
                            tool_calls=(
                                ToolCall(
                                    tool_call_id="call",
                                    name="delegate_agent",
                                    arguments={"agent_key": "child", "task": "task"},
                                ),
                            )
                        )
                    ]
                ]
            ),
            tool_set=ToolSet(
                [
                    build_delegate_agent_tool(
                        agents=(SubAgentDescriptor(key="child", name="Child"),),
                        delegate=delegate,
                        max_delegations=1,
                    )
                ]
            ),
        ),
    )
    stream = session.stream()
    closing = None
    try:
        async for event in stream:
            if str(getattr(event, "type", "")) == "subagent_event" and event.phase == "started":
                child_run_id = event.child_run_id
                break
        await asyncio.wait_for(entered.wait(), 1)
        closing = asyncio.create_task(stream.aclose())
        await asyncio.wait_for(cleaning.wait(), 1)
        closing.cancel()
        await asyncio.sleep(0)
        closing.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(closing, 1)
        assert closed.is_set()
        child = await store.get_run(child_run_id)
        assert child.status in {AgentRunStatus.CANCELLED, AgentRunStatus.COMPLETED}
        assert (await store.get_conversation(child.conversation_id)).active_run_id is None
        assert (await runtime.admission_stats()).active == 0
    finally:
        release.set()
        if closing is not None:
            await asyncio.gather(closing, return_exceptions=True)
        await stream.aclose()
        await runtime.stop()


async def test_child_events_stream_before_completion_without_entering_parent_history(principal):
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    executor = SubAgentExecutor(store)
    release, observed = asyncio.Event(), asyncio.Event()

    @tool(description="Check a child fact.")
    async def check() -> ToolResult:
        await release.wait()
        return ToolResult(output={"fact": "child-only-fact"})

    @asynccontextmanager
    async def prepare(run):
        yield SubAgentBindings(
            model=ScriptedChatModel(
                [
                    [
                        ModelStreamChunk(
                            content_delta="child-only-note",
                            tool_calls=(
                                ToolCall(tool_call_id="check", name="check", arguments={}),
                            ),
                        )
                    ],
                    [ModelStreamChunk(content_delta="child final")],
                ]
            ),
            tools=ToolSet([check]),
            context=ToolContext(conversation_id=run.conversation_id, run_id=run.run_id),
            messages=(Message.system("private system"), Message.user("child task")),
        )

    async def delegate(agent_key, task, parent):
        return await executor.execute(
            prepare,
            parent=parent,
            agent=SubAgentDescriptor(key=agent_key, name="Child"),
            task=task,
            timeout_seconds=10,
        )

    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="delegate",
                            name="delegate_agent",
                            arguments={"agent_key": "child", "task": "child task"},
                        ),
                    )
                )
            ],
            [ModelStreamChunk(content_delta="parent final")],
        ]
    )
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="parent task"),
        TurnBindings(
            model=model,
            tool_set=ToolSet(
                [
                    build_delegate_agent_tool(
                        agents=(SubAgentDescriptor(key="child", name="Child"),),
                        delegate=delegate,
                        max_delegations=1,
                    )
                ]
            ),
        ),
    )
    events = []

    async def consume():
        async for event in session.stream():
            events.append(event)
            if (
                str(getattr(event, "type", "")) == "subagent_event"
                and event.message is not None
                and event.message.kind is MessageKind.TOOL_USE
            ):
                observed.set()

    execution = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(observed.wait(), 1)
        assert not execution.done()
        release.set()
        await execution
        children = [
            event for event in events if str(getattr(event, "type", "")) == "subagent_event"
        ]
        assert children[0].phase == "started" and children[-1].phase == "finished"
        assert children[-1].status is AgentRunStatus.COMPLETED
        parent_call = next(event for event in events if isinstance(event, ToolUse))
        assert all(event.parent_tool_message_id == parent_call.message_id for event in children)
        assert all(event.parent_run_id == session.run_id for event in children)
        assert "private system" not in str(children)
        stored = await store.list_messages(children[0].child_conversation_id)
        assert all(event.message in stored for event in children if event.message is not None)
        assert "child-only" not in str(await store.list_messages(session.conversation_id))
        assert "child-only" not in str(model.requests)
    finally:
        release.set()
        execution.cancel()
        await asyncio.gather(execution, return_exceptions=True)
        await runtime.stop()


@pytest.mark.parametrize("failure", ["cleanup_error", "crash_after_claim"])
async def test_takeover_recovery_retries_older_children_after_another_interruption(
    principal, failure
):
    class Store(InMemoryRuntimeStore):
        fail_once = failure == "cleanup_error"

        async def reconcile_subagent_runs(self, *args, **kwargs):
            if self.fail_once:
                self.fail_once = False
                raise RuntimeError("injected cleanup database failure")
            return await super().reconcile_subagent_runs(*args, **kwargs)

    store = Store()
    parent = await store.create_conversation(Conversation(owner=principal))
    old = await store.create_run(
        AgentRun(conversation_id=parent.conversation_id, invoker=principal)
    )
    await store.transition_run(
        old.run_id, expected=[AgentRunStatus.PENDING], status=AgentRunStatus.RUNNING
    )
    (message,) = await store.append_messages(
        parent.conversation_id,
        [
            NewConversationMessage(
                role=MessageRole.ASSISTANT,
                kind=MessageKind.TOOL_USE,
                run_id=old.run_id,
                payload={"tool_call_id": "d", "tool_name": "delegate_agent", "arguments": {}},
            )
        ],
    )
    child = Conversation(
        owner=principal, conversation_type="subagent", parent_conversation_id=parent.conversation_id
    )
    child_run = await store.create_subagent_run(
        child,
        AgentRun(
            conversation_id=child.conversation_id,
            invoker=principal,
            parent_run_id=old.run_id,
            parent_tool_message_id=message.message_id,
        ),
    )
    runtime = AgentRuntime(store=store)
    try:
        if failure == "cleanup_error":
            session = await runtime.start_turn(
                TurnRequest(
                    invoker=principal, conversation_id=parent.conversation_id, content="resume"
                ),
                TurnBindings(model=ScriptedChatModel(())),
            )
            _ = [event async for event in session.stream()]
            assert (await store.get_run(session.run_id)).status is AgentRunStatus.FAILED
        else:
            # The next process committed the claim but died before child cleanup.
            replacement = await store.create_run(
                AgentRun(conversation_id=parent.conversation_id, invoker=principal)
            )
            await store.transition_run(
                replacement.run_id,
                expected=[AgentRunStatus.PENDING],
                status=AgentRunStatus.RUNNING,
                expected_active_run_id=old.run_id,
            )
        await runtime.inspect_conversation(parent.conversation_id, principal)
        assert (await store.get_run(child_run.run_id)).status is AgentRunStatus.CANCELLED
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, conversation_id=parent.conversation_id, content="retry"),
            TurnBindings(model=ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])),
        )
        _ = [event async for event in session.stream()]
        assert (await store.get_run(session.run_id)).status is AgentRunStatus.COMPLETED
        assert (await store.get_conversation(child.conversation_id)).active_run_id is None
    finally:
        await runtime.stop()


@pytest.mark.parametrize("takeover", [False, True])
async def test_restart_reconciles_child_when_parent_is_lost_or_replaced(principal, takeover):
    store = InMemoryRuntimeStore()
    parent = await store.create_conversation(Conversation(owner=principal))
    run = await store.create_run(
        AgentRun(conversation_id=parent.conversation_id, invoker=principal)
    )
    await store.transition_run(
        run.run_id, expected=[AgentRunStatus.PENDING], status=AgentRunStatus.RUNNING
    )
    (message,) = await store.append_messages(
        parent.conversation_id,
        [
            NewConversationMessage(
                role=MessageRole.ASSISTANT,
                kind=MessageKind.TOOL_USE,
                run_id=run.run_id,
                payload={
                    "tool_call_id": "delegation",
                    "tool_name": "delegate_agent",
                    "arguments": {},
                },
            )
        ],
    )
    child = Conversation(
        owner=principal, conversation_type="subagent", parent_conversation_id=parent.conversation_id
    )
    child_run = await store.create_subagent_run(
        child,
        AgentRun(
            conversation_id=child.conversation_id,
            invoker=principal,
            parent_run_id=run.run_id,
            parent_tool_message_id=message.message_id,
        ),
    )
    runtime = AgentRuntime(store=store)
    try:
        if takeover:
            session = await runtime.start_turn(
                TurnRequest(
                    invoker=principal, conversation_id=parent.conversation_id, content="new task"
                ),
                TurnBindings(model=ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])),
            )
            _ = [event async for event in session.stream()]
        else:
            snapshot = await runtime.inspect_conversation(parent.conversation_id, principal)
            assert snapshot.run.status is AgentRunStatus.FAILED
        stored = await store.get_run(child_run.run_id)
        assert stored.status is AgentRunStatus.CANCELLED
        assert stored.error_code == "parent_run_ended"
        assert (await store.get_conversation(child.conversation_id)).active_run_id is None
    finally:
        await runtime.stop()


async def test_durable_child_trace_never_enters_parent_context(principal):
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    executor = SubAgentExecutor(store)

    @tool(description="Look up a child-only detail.")
    def lookup() -> ToolResult:
        return ToolResult(output={"detail": "child-only-raw-detail"})

    child_model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    content_delta="child-only-intermediate",
                    tool_calls=(ToolCall(tool_call_id="lookup", name="lookup", arguments={}),),
                )
            ],
            [ModelStreamChunk(content_delta="child final")],
        ]
    )

    @asynccontextmanager
    async def prepare(run):
        yield SubAgentBindings(
            model=child_model,
            tools=ToolSet([lookup]),
            context=ToolContext(conversation_id=run.conversation_id, run_id=run.run_id),
            messages=(Message.system("child-only-system"), Message.user("child task")),
        )

    async def delegate(agent_key, task, parent):
        return await executor.execute(
            prepare,
            parent=parent,
            agent=SubAgentDescriptor(key=agent_key, name="Child"),
            task=task,
            timeout_seconds=1,
        )

    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="delegate",
                            name="delegate_agent",
                            arguments={"agent_key": "child", "task": "child task"},
                        ),
                    )
                )
            ],
            [ModelStreamChunk(content_delta="parent final")],
        ]
    )
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="parent task"),
        TurnBindings(
            model=model,
            tool_set=ToolSet(
                [
                    build_delegate_agent_tool(
                        agents=(SubAgentDescriptor(key="child", name="Child"),),
                        delegate=delegate,
                        max_delegations=1,
                    )
                ]
            ),
        ),
    )
    try:
        events = [event async for event in session.stream()]
        call = next(event for event in events if isinstance(event, ToolUse))
        child_run = await store.get_subagent_run(session.run_id, call.message_id)
        assert child_run.status is AgentRunStatus.COMPLETED
        assert child_run.finished_at is not None
        assert child_run.model_snapshot["model_ref"] == "scripted:test"
        assert child_run.input_snapshot["agent"] == {"agent_key": "child", "name": "Child"}
        messages = await store.list_messages(child_run.conversation_id)
        assert {
            MessageKind.INPUT,
            MessageKind.SYSTEM,
            MessageKind.TOOL_USE,
            MessageKind.TOOL_RESULT,
            MessageKind.ASSISTANT,
        } <= {item.kind for item in messages}
        assert any(item.content == "child-only-intermediate" for item in messages)
        assert any(item.content == "child final" for item in messages)
        assert "child-only-raw-detail" in str([item.payload for item in messages])
        parent_messages = await store.list_messages(session.conversation_id)
        assert all(item.run_id == session.run_id for item in parent_messages)
        assert "child final" in str([item.payload for item in parent_messages])
        assert "child-only" not in str(parent_messages)
        assert "child-only" not in str(model.requests)
        assert "parent task" not in str(child_model.requests)
        assert (await store.get_conversation(child_run.conversation_id)).active_run_id is None
        assert (await store.list_conversations(principal)).total == 1
        with pytest.raises(SafeExecutionError, match="cannot be continued"):
            await runtime.start_turn(
                TurnRequest(
                    invoker=principal, conversation_id=child_run.conversation_id, content="continue"
                ),
                TurnBindings(model=model),
            )
    finally:
        await runtime.stop()


@pytest.mark.parametrize("cancel", [False, True])
async def test_child_terminal_status_survives_timeout_and_repeated_cancellation(cancel):
    store = InMemoryRuntimeStore()
    executor = SubAgentExecutor(store)
    entered, release, cleaning = asyncio.Event(), asyncio.Event(), asyncio.Event()
    runs = []

    @asynccontextmanager
    async def prepare(run):
        runs.append(run)
        try:
            entered.set()
            await asyncio.Event().wait()
            yield
        finally:
            cleaning.set()
            await release.wait()

    task = asyncio.create_task(
        execute_child(executor, prepare, timeout_seconds=60 if cancel else 0.02)
    )
    await asyncio.wait_for(entered.wait(), 1)
    if cancel:
        task.cancel()
    await asyncio.wait_for(cleaning.wait(), 1)
    if cancel:
        task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    if cancel:
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert (await task).error == "subagent_timeout"
    stored = await store.get_run(runs[0].run_id)
    assert stored.status is (AgentRunStatus.CANCELLED if cancel else AgentRunStatus.FAILED)
    assert stored.error_code == ("subagent_cancelled" if cancel else "subagent_timeout")
    assert stored.finished_at is not None
    assert (await store.get_conversation(stored.conversation_id)).active_run_id is None


async def test_failed_preparation_is_durable_without_exposing_exception_details():
    store = InMemoryRuntimeStore()
    runs = []

    @asynccontextmanager
    async def prepare(run):
        runs.append(run)
        raise RuntimeError("private host error")
        yield

    with pytest.raises(RuntimeError, match="private host error"):
        await execute_child(SubAgentExecutor(store), prepare, timeout_seconds=1)
    stored = await store.get_run(runs[0].run_id)
    assert stored.status is AgentRunStatus.FAILED
    assert stored.error_code == "subagent_execution_failed"
    assert "private host error" not in str(stored)
    assert (await store.get_conversation(stored.conversation_id)).active_run_id is None


async def test_child_cleanup_tolerates_parent_reconciliation_during_cancellation():
    store = InMemoryRuntimeStore()
    entered, closed = asyncio.Event(), asyncio.Event()
    runs = []

    @asynccontextmanager
    async def prepare(run):
        runs.append(run)
        try:
            entered.set()
            await asyncio.Event().wait()
            yield
        finally:
            closed.set()

    task = asyncio.create_task(execute_child(SubAgentExecutor(store), prepare, timeout_seconds=60))
    await asyncio.wait_for(entered.wait(), 1)
    await store.transition_run(
        runs[0].parent_run_id, expected=[AgentRunStatus.RUNNING], status=AgentRunStatus.CANCELLED
    )
    parent_conversation_id = (
        await store.get_conversation(runs[0].conversation_id)
    ).parent_conversation_id
    assert await store.reconcile_subagent_runs(parent_conversation_id) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    stored = await store.get_run(runs[0].run_id)
    assert stored.status is AgentRunStatus.CANCELLED and stored.error_code == "parent_run_ended"


async def execute_child(executor, prepare, **kwargs):
    store = executor._store
    owner = PrincipalRef(subscriber_id="test", principal_id="user", principal_type="user")
    conversation = await store.create_conversation(Conversation(owner=owner))
    run = await store.create_run(
        AgentRun(conversation_id=conversation.conversation_id, invoker=owner)
    )
    await store.transition_run(
        run.run_id, expected=[AgentRunStatus.PENDING], status=AgentRunStatus.RUNNING
    )
    (call,) = await store.append_messages(
        conversation.conversation_id,
        [
            NewConversationMessage(
                role=MessageRole.ASSISTANT, kind=MessageKind.TOOL_USE, run_id=run.run_id
            )
        ],
    )
    return await executor.execute(
        prepare,
        parent=ToolContext(
            conversation_id=conversation.conversation_id,
            run_id=run.run_id,
            tool_message_id=call.message_id,
        ),
        agent=SubAgentDescriptor(key="child", name="Child"),
        task="task",
        **kwargs,
    )


@pytest.mark.parametrize("limit,expected", [(60, "failed"), (85, "completed")])
async def test_child_enforces_host_context_limit_before_sending(monkeypatch, limit, expected):
    async def estimate(*args):
        return 150

    monkeypatch.setattr(ContextTokenEstimator, "estimate_async", estimate)
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="answer")]])
    model.context_window = 200
    closed = []

    @asynccontextmanager
    async def prepare(child_run):
        try:
            yield SubAgentBindings(
                model=model,
                tools=ToolSet(),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
                context_hard_limit_percent=limit,
            )
        finally:
            closed.append(True)

    result = await execute_child(
        SubAgentExecutor(InMemoryRuntimeStore()), prepare, timeout_seconds=1
    )
    assert result.status == expected
    assert len(model.requests) == (1 if expected == "completed" else 0)
    if expected == "failed":
        assert result.error == "context_limit_exceeded"
    assert closed == [True]


async def test_subagent_isolated_output_and_cleanup():
    closed = []

    @asynccontextmanager
    async def prepare(child_run):
        try:
            yield SubAgentBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="answer")]]),
                tools=ToolSet(),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
            )
        finally:
            closed.append(True)

    result = await execute_child(
        SubAgentExecutor(InMemoryRuntimeStore()), prepare, timeout_seconds=1
    )
    assert result.status == "completed" and result.content == "answer"
    assert closed == [True]


async def test_subagent_cancellation_waits_for_resource_cleanup():
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def prepare(child_run):
        try:
            entered.set()
            await asyncio.Event().wait()
            yield
        finally:
            await release.wait()
            closed.set()

    task = asyncio.create_task(
        execute_child(SubAgentExecutor(InMemoryRuntimeStore()), prepare, timeout_seconds=60)
    )
    await entered.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()


async def test_children_have_no_separate_concurrency_queue():
    executor = SubAgentExecutor(InMemoryRuntimeStore())
    entered, release = asyncio.Event(), asyncio.Event()
    prepared, closed = [], []

    @asynccontextmanager
    async def prepare(child_run):
        try:
            prepared.append(True)
            if len(prepared) == 6:
                entered.set()
            await release.wait()
            yield SubAgentBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="done")]]),
                tools=ToolSet(),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
            )
        finally:
            closed.append(True)

    tasks = [
        asyncio.create_task(execute_child(executor, prepare, timeout_seconds=60)) for _ in range(6)
    ]
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        release.set()
        results = await asyncio.gather(*tasks)
        assert all(result.status == "completed" for result in results)
        assert len(closed) == 6
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def test_child_timeout_still_finishes_resource_cleanup():
    closed = asyncio.Event()

    @asynccontextmanager
    async def prepare(child_run):
        try:
            await asyncio.Event().wait()
            yield
        finally:
            await asyncio.sleep(0)
            closed.set()

    result = await execute_child(
        SubAgentExecutor(InMemoryRuntimeStore()), prepare, timeout_seconds=0.01
    )
    assert result.status == "failed" and result.error == "subagent_timeout"
    assert closed.is_set()


async def test_subagent_bounds_returned_result_and_cleans_each_execution():
    executor = SubAgentExecutor(InMemoryRuntimeStore())
    closed = []

    @asynccontextmanager
    async def prepare(child_run):
        try:
            yield SubAgentBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="abcdef")]]),
                tools=ToolSet(),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
            )
        finally:
            closed.append(True)

    for _ in range(2):
        result = await execute_child(executor, prepare, timeout_seconds=1, max_output_chars=3)
        assert result.content == "abc"
    assert len(closed) == 2


async def test_child_keeps_its_iteration_limit():
    closed = asyncio.Event()

    @tool(description="Complete one tool call.")
    def noop() -> ToolResult:
        return ToolResult(output={"ok": True})

    model = ScriptedChatModel(
        [[ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="n", name="noop", arguments={}),))]]
    )

    @asynccontextmanager
    async def prepare(child_run):
        try:
            yield SubAgentBindings(
                model=model,
                tools=ToolSet([noop]),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
                max_iterations=1,
            )
        finally:
            closed.set()

    result = await execute_child(
        SubAgentExecutor(InMemoryRuntimeStore()), prepare, timeout_seconds=1
    )
    assert result.status == "failed" and result.error == "iteration_limit"
    assert len(model.requests) == 1
    assert closed.is_set()


async def test_delegation_uses_parent_admission_and_other_turns_remain_limited(principal):
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store, max_concurrent_turns=1, queue_capacity=0)
    executor = SubAgentExecutor(store)
    entered, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def prepare(child_run):
        try:
            entered.set()
            await release.wait()
            yield SubAgentBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="child result")]]),
                tools=ToolSet(),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
            )
        finally:
            closed.set()

    async def delegate(agent_key, task, parent):
        return await executor.execute(
            prepare,
            parent=parent,
            agent=SubAgentDescriptor(key=agent_key, name="Child"),
            task=task,
            timeout_seconds=60,
        )

    delegate_tool = build_delegate_agent_tool(
        agents=(SubAgentDescriptor(key="child", name="Child"),),
        delegate=delegate,
        max_delegations=1,
    )
    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="d",
                            name="delegate_agent",
                            arguments={"agent_key": "child", "task": "task"},
                        ),
                    )
                )
            ],
            [ModelStreamChunk(content_delta="parent result")],
        ]
    )
    parent = await runtime.start_turn(
        TurnRequest(invoker=principal, content="work"),
        TurnBindings(model=model, tool_set=ToolSet([delegate_tool])),
    )

    async def collect(turn):
        return [event async for event in turn.stream()]

    task = asyncio.create_task(collect(parent))
    try:
        await asyncio.wait_for(entered.wait(), timeout=1)
        assert (await runtime.admission_stats()).active == 1
        other = await runtime.start_turn(
            TurnRequest(invoker=principal, content="other"),
            TurnBindings(model=ScriptedChatModel([[ModelStreamChunk(content_delta="unused")]])),
        )
        rejected = await collect(other)
        assert len(rejected) == 1 and isinstance(rejected[0], ExecutionError)
        assert rejected[0].code == "runtime_capacity"
        release.set()
        events = await asyncio.wait_for(task, timeout=1)
        assert any(isinstance(event, AssistantFinal) for event in events)
        stats = await runtime.admission_stats()
        assert stats.active == 0 and stats.admitted_total == 1 and stats.rejected_total == 1
        assert closed.is_set()
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.stop()


async def test_cancellation_after_model_return_still_finishes_context_exit():
    cleaning, release, closed = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def prepare(child_run):
        try:
            yield SubAgentBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="done")]]),
                tools=ToolSet(),
                context=ToolContext(
                    conversation_id=child_run.conversation_id, run_id=child_run.run_id
                ),
                messages=(Message.user("task"),),
            )
        finally:
            cleaning.set()
            await release.wait()
            closed.set()

    task = asyncio.create_task(
        execute_child(SubAgentExecutor(InMemoryRuntimeStore()), prepare, timeout_seconds=60)
    )
    await cleaning.wait()
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
