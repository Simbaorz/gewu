"""Regression tests for per-run execution timing collection and persistence."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta

from sqlalchemy import update
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from gewu_agent_runtime import (
    AgentRuntime,
    AskAnswer,
    PrincipalRef,
    PrincipalType,
    RunTimingSummary,
    TurnBindings,
    TurnRequest,
)
from gewu_agent_runtime.adapters.mysql import AgentRuntimeBase, SqlAlchemyRuntimeStore
from gewu_agent_runtime.adapters.mysql.schema import AgentRunRow
from gewu_agent_runtime.builtins import ask_user_tool
from gewu_agent_runtime.builtins.subagent import SubAgentDescriptor
from gewu_agent_runtime.coordination import InMemoryRunLease
from gewu_agent_runtime.domain import AgentRun, AgentRunStatus, MessageKind, NewConversationMessage
from gewu_agent_runtime.engine import (
    AskRequested,
    AssistantFinal,
    ExecutionError,
    RunTimingRecorder,
)
from gewu_agent_runtime.llm import (
    Message,
    MessageRole,
    ModelStreamChunk,
    ModelTool,
    ScriptedChatModel,
    ToolCall,
)
from gewu_agent_runtime.persistence import ConcurrentWriteError, InMemoryRuntimeStore
from gewu_agent_runtime.subagents import SubAgentBindings, SubAgentExecutor
from gewu_agent_runtime.tools import ToolContext, ToolResult, ToolSet, tool

INVOKER = PrincipalRef(
    subscriber_id="sub-1",
    principal_id="user-1",
    principal_type=PrincipalType.USER,
)


class _DelayedScriptedModel:
    model_ref = "test:delayed"
    model_name = "delayed-model"
    provider = "test"
    context_window = 32768
    support_vision = False

    def __init__(self, turns: Sequence[tuple[float, Sequence[ModelStreamChunk]]]) -> None:
        self._turns = list(turns)
        self._index = 0

    async def stream_chat(
        self,
        messages: Sequence[Message],
        tools: Sequence[ModelTool],
    ) -> AsyncIterator[ModelStreamChunk]:
        del messages, tools
        delay, chunks = self._turns[self._index]
        self._index += 1
        if delay > 0:
            await asyncio.sleep(delay)
        for chunk in chunks:
            yield chunk


async def test_turn_timing_tracks_llm_and_tools_and_exposes_on_session_and_store() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)

    @tool(
        name="slow_lookup",
        description="Simulate a slow lookup tool.",
    )
    async def slow_lookup(query: str) -> ToolResult:
        await asyncio.sleep(0.03)
        return ToolResult(output={"found": query})

    model = _DelayedScriptedModel(
        [
            (
                0.02,
                [
                    ModelStreamChunk(
                        tool_calls=(
                            ToolCall(
                                tool_call_id="tc-1",
                                name="slow_lookup",
                                arguments={"query": "order-1"},
                            ),
                        )
                    )
                ],
            ),
            (0.02, [ModelStreamChunk(content_delta="Done!")]),
        ]
    )

    session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="check order", idempotency_key="idem-timing-1"),
        bindings=TurnBindings(model=model, tool_set=ToolSet([slow_lookup])),
    )
    events = [event async for event in session.stream()]
    assert any(isinstance(event, AssistantFinal) for event in events)

    summary = session.timing_summary
    assert summary is not None
    assert summary.duration_ms >= 50
    assert summary.llm_calls == 2
    assert summary.llm_ms >= 30
    assert summary.tool_calls == 1
    assert summary.tool_ms >= 20
    assert summary.ttft_ms is not None
    assert summary.ttft_ms <= summary.duration_ms
    assert summary.wall_ms is not None
    assert summary.wall_ms >= summary.duration_ms

    stored = await store.get_run(session.run_id)
    assert stored is not None
    assert stored.status is AgentRunStatus.COMPLETED
    assert stored.duration_ms == summary.duration_ms
    assert stored.timing_summary == summary

    batch = await store.get_runs([session.run_id])
    assert batch[session.run_id].timing_summary == summary

    replayed_session = await runtime.start_turn(
        TurnRequest(
            invoker=INVOKER,
            conversation_id=session.conversation_id,
            content="check order",
            request_id=session.run.request_id,
            idempotency_key="idem-timing-1",
        ),
        bindings=TurnBindings(model=ScriptedChatModel([]), tool_set=ToolSet([slow_lookup])),
    )
    assert replayed_session.replayed is True
    assert replayed_session.timing_summary == summary


async def test_ask_user_accumulates_active_duration_excluding_human_wait() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    tools = ToolSet([ask_user_tool()])

    phase1_model = _DelayedScriptedModel(
        [
            (
                0.025,
                [
                    ModelStreamChunk(
                        tool_calls=(
                            ToolCall(
                                tool_call_id="tc-ask",
                                name="ask_user",
                                arguments={
                                    "questions": [
                                        {
                                            "question": "Which city?",
                                            "header": "City",
                                            "options": [
                                                {"label": "A", "description": "City A"},
                                                {"label": "B", "description": "City B"},
                                            ],
                                            "multiSelect": False,
                                        }
                                    ]
                                },
                            ),
                        )
                    )
                ],
            )
        ]
    )
    session1 = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="help"),
        bindings=TurnBindings(model=phase1_model, tool_set=tools),
    )
    events1 = [event async for event in session1.stream()]
    ask_event = next(event for event in events1 if isinstance(event, AskRequested))
    assert session1.timing_summary is not None
    phase1_duration = session1.timing_summary.duration_ms
    assert phase1_duration >= 20
    assert session1.timing_summary.llm_calls == 1
    assert session1.timing_summary.tool_calls == 0
    assert session1.timing_summary.wall_ms is None

    waiting_run = await store.get_run(session1.run_id)
    assert waiting_run is not None
    assert waiting_run.status is AgentRunStatus.WAITING_INPUT
    assert waiting_run.duration_ms == phase1_duration

    # Simulate human wait time that must NOT be counted into active duration_ms.
    await asyncio.sleep(0.25)

    phase2_model = _DelayedScriptedModel([(0.025, [ModelStreamChunk(content_delta="Resolved")])])
    session2 = await runtime.resume_ask(
        run_id=session1.run_id,
        invoker=INVOKER,
        answer=AskAnswer(ask_id=ask_event.ask_id, answers={"Which city?": "A"}),
        bindings=TurnBindings(model=phase2_model, tool_set=tools),
    )
    # Non-replayed resumed session must not expose stale Phase 1 summary before Phase 2 commits.
    assert session2.timing_summary is None
    events2 = [event async for event in session2.stream()]
    assert any(isinstance(event, AssistantFinal) for event in events2)

    final_summary = session2.timing_summary
    assert final_summary is not None
    assert final_summary.llm_calls == 2
    assert final_summary.duration_ms >= phase1_duration + 20
    assert final_summary.wall_ms is not None
    # Wall clock includes the 250ms human wait whereas active duration_ms excludes it.
    assert final_summary.wall_ms - final_summary.duration_ms >= 150

    completed_run = await store.get_run(session1.run_id)
    assert completed_run is not None
    assert completed_run.duration_ms == final_summary.duration_ms
    assert completed_run.timing_summary == final_summary


async def test_failed_and_cancelled_runs_persist_timing() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)

    # Failed turn (empty model response)
    failed_session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="fail"),
        bindings=TurnBindings(model=_DelayedScriptedModel([(0.02, [])])),
    )
    failed_events = [event async for event in failed_session.stream()]
    assert any(isinstance(event, ExecutionError) for event in failed_events)
    assert failed_session.timing_summary is not None
    assert failed_session.timing_summary.duration_ms >= 15
    failed_run = await store.get_run(failed_session.run_id)
    assert failed_run is not None
    assert failed_run.status is AgentRunStatus.FAILED
    assert failed_run.duration_ms == failed_session.timing_summary.duration_ms

    # Cancelled turn via interrupt_conversation
    started = asyncio.Event()

    class _BlockingModel:
        model_ref = "test:blocking"
        model_name = "blocking"
        provider = "test"
        context_window = 32768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[ModelTool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            started.set()
            await asyncio.sleep(5)
            yield ModelStreamChunk(content_delta="never")

    cancel_session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="cancel me"),
        bindings=TurnBindings(model=_BlockingModel()),
    )

    async def _drain() -> list[object]:
        return [event async for event in cancel_session.stream()]

    task = asyncio.create_task(_drain())
    await started.wait()
    await asyncio.sleep(0.02)
    interrupted = await runtime.interrupt_conversation(
        cancel_session.conversation_id,
        INVOKER,
        expected_run_id=cancel_session.run_id,
    )
    assert interrupted is True
    await task

    cancelled_run = await store.get_run(cancel_session.run_id)
    assert cancelled_run is not None
    assert cancelled_run.status is AgentRunStatus.CANCELLED
    assert cancelled_run.duration_ms is not None
    assert cancelled_run.duration_ms >= 15
    assert cancelled_run.timing_summary is not None
    assert cancelled_run.timing_summary.llm_calls == 1
    assert cancelled_run.timing_summary.llm_ms >= 15
    assert cancel_session.timing_summary == cancelled_run.timing_summary


async def test_cross_pod_interrupt_backfills_exact_timing_on_cancelled_run() -> None:
    class _MonitoredLease(InMemoryRunLease):
        @property
        def monitor_interval_seconds(self) -> float | None:
            return 0.01

    store = InMemoryRuntimeStore()
    lease = _MonitoredLease()
    pod_a = AgentRuntime(store=store, run_lease=lease)
    pod_b = AgentRuntime(store=store, run_lease=lease)
    started = asyncio.Event()

    class _BlockingModel:
        model_ref = "test:blocking-cross-pod"
        model_name = "blocking"
        provider = "test"
        context_window = 32768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[ModelTool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            started.set()
            await asyncio.sleep(5)
            yield ModelStreamChunk(content_delta="never")

    session = await pod_a.start_turn(
        TurnRequest(invoker=INVOKER, content="cross-pod cancel"),
        bindings=TurnBindings(model=_BlockingModel()),
    )

    async def _drain() -> list[object]:
        return [event async for event in session.stream()]

    task = asyncio.create_task(_drain())
    await started.wait()
    await asyncio.sleep(0.025)

    # Pod B interrupts first and marks DB CANCELLED with timing_summary=None.
    assert (
        await pod_b.interrupt_conversation(
            session.conversation_id,
            INVOKER,
            expected_run_id=session.run_id,
        )
        is True
    )
    events = await task
    assert any(isinstance(event, ExecutionError) and event.code == "cancelled" for event in events)

    # Pod A unwinds AgentEngine's finally block and atomically backfills exact timing.
    stored = await store.get_run(session.run_id)
    assert stored is not None
    assert stored.status is AgentRunStatus.CANCELLED
    assert stored.duration_ms is not None and stored.duration_ms >= 20
    assert stored.timing_summary is not None
    assert stored.timing_summary.llm_calls == 1
    assert stored.timing_summary.llm_ms >= 20
    assert session.timing_summary == stored.timing_summary


async def test_mid_delta_cancellation_closes_engine_before_snapshotting_llm_timing() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    delta_received = asyncio.Event()

    class _StreamingThenBlockingModel:
        model_ref = "test:delta-cancel"
        model_name = "delta-cancel"
        provider = "test"
        context_window = 32768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[ModelTool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            await asyncio.sleep(0.025)
            yield ModelStreamChunk(content_delta="partial")
            await asyncio.sleep(5)

    session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="cancel mid delta"),
        bindings=TurnBindings(model=_StreamingThenBlockingModel()),
    )
    assert session.run.status is AgentRunStatus.PENDING

    async def _drain() -> list[object]:
        collected: list[object] = []
        async for event in session.stream():
            collected.append(event)
            if getattr(event, "type", None) == "assistant_delta":
                delta_received.set()
        return collected

    task = asyncio.create_task(_drain())
    await delta_received.wait()
    assert session.run.status is AgentRunStatus.RUNNING
    assert (
        await runtime.interrupt_conversation(
            session.conversation_id,
            INVOKER,
            expected_run_id=session.run_id,
        )
        is True
    )
    events = await task
    assert any(isinstance(event, ExecutionError) and event.code == "cancelled" for event in events)
    stored = await store.get_run(session.run_id)
    assert stored is not None
    assert stored.timing_summary is not None
    assert stored.timing_summary.llm_calls == 1
    assert stored.timing_summary.llm_ms >= 20
    assert stored.timing_summary.ttft_ms is not None
    assert session.timing_summary == stored.timing_summary


async def test_cancellation_still_persists_cancelled_timing_when_engine_teardown_raises() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    delta_received = asyncio.Event()

    class _TeardownFailingModel:
        model_ref = "test:teardown-error"
        model_name = "teardown-error"
        provider = "test"
        context_window = 32768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[ModelTool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            await asyncio.sleep(0.02)
            try:
                yield ModelStreamChunk(content_delta="partial")
                await asyncio.sleep(5)
            finally:
                raise RuntimeError("teardown failed")

    session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="cancel with teardown error"),
        bindings=TurnBindings(model=_TeardownFailingModel()),
    )

    async def _drain() -> list[object]:
        collected: list[object] = []
        async for event in session.stream():
            collected.append(event)
            if getattr(event, "type", None) == "assistant_delta":
                delta_received.set()
        return collected

    task = asyncio.create_task(_drain())
    await delta_received.wait()
    assert (
        await runtime.interrupt_conversation(
            session.conversation_id,
            INVOKER,
            expected_run_id=session.run_id,
        )
        is True
    )
    events = await task
    assert any(isinstance(event, ExecutionError) and event.code == "cancelled" for event in events)
    stored = await store.get_run(session.run_id)
    assert stored is not None
    assert stored.status is AgentRunStatus.CANCELLED
    assert stored.timing_summary is not None
    assert stored.timing_summary.llm_calls == 1
    assert stored.timing_summary.llm_ms >= 15
    assert session.timing_summary == stored.timing_summary


async def test_waiting_input_transitions_clear_on_resume_and_finalize_wall_ms_on_cancel() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    tools = ToolSet([ask_user_tool()])
    ask_model = _DelayedScriptedModel(
        [
            (
                0.02,
                [
                    ModelStreamChunk(
                        tool_calls=(
                            ToolCall(
                                tool_call_id="tc-ask-cancel",
                                name="ask_user",
                                arguments={
                                    "questions": [
                                        {
                                            "question": "Continue?",
                                            "header": "Confirm",
                                            "options": [
                                                {"label": "Yes", "description": "Proceed"},
                                                {"label": "No", "description": "Stop"},
                                            ],
                                            "multiSelect": False,
                                        }
                                    ]
                                },
                            ),
                        )
                    )
                ],
            )
        ]
    )
    session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="ask then cancel"),
        bindings=TurnBindings(model=ask_model, tool_set=tools),
    )
    _ = [event async for event in session.stream()]
    waiting = await store.get_run(session.run_id)
    assert waiting is not None
    assert waiting.status is AgentRunStatus.WAITING_INPUT
    assert waiting.timing_summary is not None
    assert waiting.timing_summary.wall_ms is None

    await asyncio.sleep(0.03)
    interrupted = await runtime.interrupt_conversation(
        session.conversation_id,
        INVOKER,
    )
    assert interrupted is True
    cancelled = await store.get_run(session.run_id)
    assert cancelled is not None
    assert cancelled.status is AgentRunStatus.CANCELLED
    assert cancelled.timing_summary is not None
    assert cancelled.timing_summary.wall_ms is not None
    assert cancelled.timing_summary.wall_ms >= cancelled.timing_summary.duration_ms

    # Transitioning WAITING_INPUT -> RUNNING clears Phase 1 DB timing until Phase 2 commits.
    session2 = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="ask then crash"),
        bindings=TurnBindings(
            model=_DelayedScriptedModel(
                [
                    (
                        0.02,
                        [
                            ModelStreamChunk(
                                tool_calls=(
                                    ToolCall(
                                        tool_call_id="tc-ask-2",
                                        name="ask_user",
                                        arguments={
                                            "questions": [
                                                {
                                                    "question": "Pick?",
                                                    "header": "Pick",
                                                    "options": [
                                                        {"label": "1", "description": "One"},
                                                        {"label": "2", "description": "Two"},
                                                    ],
                                                    "multiSelect": False,
                                                }
                                            ]
                                        },
                                    ),
                                )
                            )
                        ],
                    )
                ]
            ),
            tool_set=tools,
        ),
    )
    _ = [event async for event in session2.stream()]
    resumed = await store.transition_run(
        session2.run_id,
        expected=(AgentRunStatus.WAITING_INPUT,),
        status=AgentRunStatus.RUNNING,
        expected_active_run_id=None,
    )
    assert resumed.duration_ms is None
    assert resumed.timing_summary is None


def test_run_timing_recorder_deterministic_clock_accumulation() -> None:
    now = 100.0

    def clock() -> float:
        return now

    started = datetime(2026, 12, 29, 8, 0, 0, tzinfo=UTC)
    phase1 = RunTimingRecorder(started_at=started, clock=clock)
    now += 0.1
    phase1.add_prepare_ms(100)
    now += 0.4
    phase1.mark_first_output()
    phase1.record_llm_call(400)
    snap1 = phase1.snapshot(finished_at=None)
    assert snap1.duration_ms == 500
    assert snap1.ttft_ms == 500
    assert snap1.wall_ms is None

    # Phase 2 resumes after a 30s human wait.
    now = 130.5
    phase2 = RunTimingRecorder(base=snap1, started_at=started, clock=clock)
    now += 0.25
    phase2.record_llm_call(200)
    phase2.record_tool_call(50)
    snap2 = phase2.snapshot(finished_at=started + timedelta(seconds=31))
    assert snap2.duration_ms == 750
    assert snap2.ttft_ms == 500
    assert snap2.llm_calls == 2
    assert snap2.llm_ms == 600
    assert snap2.tool_calls == 1
    assert snap2.tool_ms == 50
    assert snap2.wall_ms == 31_000


async def test_subagent_executor_persists_timing_and_prepare_ms() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    parent_session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="parent"),
        bindings=TurnBindings(
            model=_DelayedScriptedModel([(0.01, [ModelStreamChunk(content_delta="ok")])])
        ),
    )
    _ = [event async for event in parent_session.stream()]
    parent_run = await store.get_run(parent_session.run_id)
    assert parent_run is not None
    # Re-open parent as running with a persisted tool_use message for subagent execution.
    await store.transition_run(
        parent_run.run_id,
        expected=(AgentRunStatus.COMPLETED,),
        status=AgentRunStatus.RUNNING,
        expected_active_run_id=None,
    )
    tool_msgs = await store.append_messages_for_run(
        parent_run.run_id,
        [
            NewConversationMessage(
                role=MessageRole.ASSISTANT,
                kind=MessageKind.TOOL_USE,
                payload={"tool_call_id": "tc-sub", "tool_name": "delegate_agent"},
                run_id=parent_run.run_id,
                request_id=parent_run.request_id,
            )
        ],
    )
    assert tool_msgs is not None
    tool_msg = tool_msgs[0]

    executor = SubAgentExecutor(store)

    @asynccontextmanager
    async def prepare_child(child: AgentRun) -> AsyncIterator[SubAgentBindings]:
        await asyncio.sleep(0.015)
        yield SubAgentBindings(
            model=_DelayedScriptedModel([(0.02, [ModelStreamChunk(content_delta="child done")])]),
            tools=ToolSet(),
            context=ToolContext(
                conversation_id=child.conversation_id,
                run_id=child.run_id,
                tool_call_id="tc-sub",
                tool_message_id=tool_msg.message_id,
            ),
            messages=(Message.user("do work"),),
        )

    result = await executor.execute(
        prepare_child,
        parent=ToolContext(
            conversation_id=parent_session.conversation_id,
            run_id=parent_run.run_id,
            tool_call_id="tc-sub",
            tool_message_id=tool_msg.message_id,
        ),
        agent=SubAgentDescriptor(key="helper", name="Helper", description="Help"),
        task="do work",
        timeout_seconds=5.0,
    )
    assert result.status == "completed"
    child_run = await store.get_subagent_run(parent_run.run_id, tool_msg.message_id)
    assert child_run is not None
    assert child_run.duration_ms is not None and child_run.duration_ms >= 30
    assert child_run.timing_summary is not None
    assert child_run.timing_summary.prepare_ms >= 10
    assert child_run.timing_summary.llm_calls == 1


async def test_sqlalchemy_store_round_trips_run_timing_and_handles_malformed_json() -> None:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as conn:
        await conn.run_sync(AgentRuntimeBase.metadata.create_all)
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    store = SqlAlchemyRuntimeStore(session_factory)
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=INVOKER, content="sqlite round trip"),
            bindings=TurnBindings(
                model=_DelayedScriptedModel([(0.02, [ModelStreamChunk(content_delta="ok")])])
            ),
        )
        events = [event async for event in session.stream()]
        assert any(isinstance(event, AssistantFinal) for event in events)
        assert isinstance(session.timing_summary, RunTimingSummary)

        fetched = await store.get_run(session.run_id)
        assert fetched is not None
        assert fetched.duration_ms == session.timing_summary.duration_ms
        assert fetched.timing_summary == session.timing_summary

        batch = await store.get_runs([session.run_id, session.run_id, ""])
        assert batch[session.run_id].timing_summary == session.timing_summary

        # Corrupt timing_summary JSON and negative duration_ms must degrade gracefully.
        async with session_factory() as db_session, db_session.begin():
            await db_session.execute(
                update(AgentRunRow)
                .where(AgentRunRow.id == session.run_id)
                .values(duration_ms=-5, timing_summary={"duration_ms": -99})
            )
        corrupted = await store.get_run(session.run_id)
        assert corrupted is not None
        assert corrupted.duration_ms is None
        assert corrupted.timing_summary is None

        # Verify SQLAlchemy CANCELLED -> CANCELLED one-shot timing backfill and duplicate rejection.
        cancel_run = await store.create_run(
            AgentRun(
                run_id="run-sql-cancel-backfill",
                conversation_id=session.conversation_id,
                invoker=INVOKER,
                request_id="req-sql-cancel",
            )
        )
        await store.transition_run(
            cancel_run.run_id,
            expected=(AgentRunStatus.PENDING,),
            status=AgentRunStatus.RUNNING,
            expected_active_run_id=None,
        )
        await store.transition_run(
            cancel_run.run_id,
            expected=(AgentRunStatus.RUNNING,),
            status=AgentRunStatus.CANCELLED,
        )
        backfill = RunTimingSummary(duration_ms=320, llm_ms=300, llm_calls=1)
        backfilled = await store.transition_run(
            cancel_run.run_id,
            expected=(AgentRunStatus.RUNNING, AgentRunStatus.CANCELLED),
            status=AgentRunStatus.CANCELLED,
            timing_summary=backfill,
        )
        assert backfilled.duration_ms == 320
        assert backfilled.timing_summary is not None
        assert backfilled.timing_summary.llm_calls == 1
        assert backfilled.timing_summary.wall_ms is not None

        try:
            await store.transition_run(
                cancel_run.run_id,
                expected=(AgentRunStatus.CANCELLED,),
                status=AgentRunStatus.CANCELLED,
                timing_summary=RunTimingSummary(duration_ms=999, llm_ms=999, llm_calls=2),
            )
        except ConcurrentWriteError:
            pass
        else:
            raise AssertionError("Duplicate CANCELLED timing backfill must be rejected")

        # Verify resolve_pending_ask finalizes wall_ms on SQLAlchemy store when superseded.
        ask_tools = ToolSet([ask_user_tool()])
        ask_model = _DelayedScriptedModel(
            [
                (
                    0.02,
                    [
                        ModelStreamChunk(
                            tool_calls=(
                                ToolCall(
                                    tool_call_id="tc-sql-expire",
                                    name="ask_user",
                                    arguments={
                                        "questions": [
                                            {
                                                "question": "Option?",
                                                "header": "Opt",
                                                "options": [
                                                    {"label": "A", "description": "A"},
                                                    {"label": "B", "description": "B"},
                                                ],
                                                "multiSelect": False,
                                            }
                                        ]
                                    },
                                ),
                            )
                        )
                    ],
                )
            ]
        )
        ask_session = await runtime.start_turn(
            TurnRequest(
                invoker=INVOKER,
                conversation_id=session.conversation_id,
                content="ask then supersede",
            ),
            bindings=TurnBindings(model=ask_model, tool_set=ask_tools),
        )
        _ = [event async for event in ask_session.stream()]
        await asyncio.sleep(0.03)
        followup = await runtime.start_turn(
            TurnRequest(
                invoker=INVOKER,
                conversation_id=session.conversation_id,
                content="new question supersedes ask",
            ),
            bindings=TurnBindings(
                model=_DelayedScriptedModel([(0.01, [ModelStreamChunk(content_delta="fresh")])])
            ),
        )
        _ = [event async for event in followup.stream()]
        superseded = await store.get_run(ask_session.run_id)
        assert superseded is not None
        assert superseded.status is AgentRunStatus.CANCELLED
        assert superseded.timing_summary is not None
        assert superseded.timing_summary.wall_ms is not None
        assert superseded.timing_summary.wall_ms >= superseded.timing_summary.duration_ms
    finally:
        await engine.dispose()
