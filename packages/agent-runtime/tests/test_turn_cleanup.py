"""Runtime ownership and background tasks are released even if transient cleanup is cancelled."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import pytest

from gewu_agent_runtime.builtins import ask_user_tool
from gewu_agent_runtime.coordination import InMemoryRunLease, RunLeaseStatus
from gewu_agent_runtime.domain import AgentRunStatus
from gewu_agent_runtime.engine import AssistantFinal
from gewu_agent_runtime.identity import PrincipalRef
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
from gewu_agent_runtime.tools import ToolSet
from gewu_agent_runtime.workspace import WorkspaceSession


class RenewableLease(InMemoryRunLease):
    @property
    def monitor_interval_seconds(self) -> float:
        return 3600

    @property
    def renewal_interval_seconds(self) -> float:
        return 3600


class RecordingRuntime(AgentRuntime):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.background_tasks: list[asyncio.Task[None]] = []

    def _start_renewal(self, *args: Any, **kwargs: Any) -> asyncio.Task[None] | None:
        task = super()._start_renewal(*args, **kwargs)
        if task is not None:
            self.background_tasks.append(task)
        return task

    def _start_lease_monitor(self, *args: Any, **kwargs: Any) -> asyncio.Task[None] | None:
        task = super()._start_lease_monitor(*args, **kwargs)
        if task is not None:
            self.background_tasks.append(task)
        return task


class DelayedCleanup:
    def __init__(self, failure: str) -> None:
        self.failure = failure
        self.started = asyncio.Event()
        self.proceed = asyncio.Event()
        self.closed = False
        self.close_calls = 0

    @asynccontextmanager
    async def prepare(
        self, messages: Sequence[Message], tools: Sequence[ModelTool]
    ) -> AsyncIterator[PreparedModelRequest]:
        yield PreparedModelRequest(messages=messages)

    async def aclose(self) -> None:
        self.close_calls += 1
        if self.close_calls > 1:
            return
        self.started.set()
        await self.proceed.wait()
        self.closed = True
        if self.failure == "callback_cancel":
            raise asyncio.CancelledError
        if self.failure == "callback_error":
            raise RuntimeError("cleanup failed")


@pytest.mark.parametrize("lease_loss", ["deadline", "status"])
@pytest.mark.parametrize("external_cancel", [False, True])
async def test_lease_loss_during_cleanup_preserves_completed_result(
    principal: PrincipalRef, lease_loss: str, external_cancel: bool
) -> None:
    class CleanupLease(RenewableLease):
        @property
        def ttl_seconds(self) -> float | None:
            return 0.12 if lease_loss == "deadline" else None

        @property
        def renewal_interval_seconds(self) -> float:
            return 0.01

        @property
        def monitor_interval_seconds(self) -> float:
            return 0.01

        async def renew(self, conversation_id: str, run_id: str) -> bool:
            raise ConnectionError("synthetic renewal failure")

    lease = CleanupLease()
    store = InMemoryRuntimeStore()
    runtime = RecordingRuntime(store=store, run_lease=lease)
    context = DelayedCleanup("")
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"),
        TurnBindings(
            model=ScriptedChatModel([[ModelStreamChunk(content_delta="done")]]),
            model_request_context=context,
        ),
    )

    async def consume() -> list:
        return [event async for event in session.stream()]

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(context.started.wait(), 1)
        run = await store.get_run(session.run_id)
        assert run is not None and run.status is AgentRunStatus.COMPLETED
        if lease_loss == "status":
            await lease.release(session.conversation_id, session.run_id)
        await asyncio.sleep(0.18)
        assert not task.done()
        if external_cancel:
            task.cancel()
        context.proceed.set()
        if external_cancel:
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            events = await asyncio.wait_for(asyncio.shield(task), 1)
            assert isinstance(events[-1], AssistantFinal)
            assert events[-1].content == "done"
        assert context.closed
        assert not runtime._active_turns
        assert all(value.done() for value in runtime.background_tasks)
        run = await store.get_run(session.run_id)
        assert run is not None and run.status is AgentRunStatus.COMPLETED
    finally:
        context.proceed.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("failure", ["interrupt", "callback_cancel", "callback_error"])
async def test_cleanup_always_releases_ownership_and_stops_background_tasks(
    failure: str, principal: PrincipalRef, workspace: WorkspaceSession
) -> None:
    lease = RenewableLease()
    runtime = RecordingRuntime(store=InMemoryRuntimeStore(), run_lease=lease)
    context = DelayedCleanup(failure)
    model = ScriptedChatModel(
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
                                        "header": "Target",
                                        "question": "Which?",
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
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"),
        TurnBindings(
            model=model,
            workspace=workspace,
            tool_set=ToolSet((ask_user_tool(),)),
            model_request_context=context,
        ),
    )

    async def consume() -> None:
        _ = [event async for event in session.stream()]

    task = asyncio.create_task(consume())
    try:
        await asyncio.wait_for(context.started.wait(), 1)
        assert len(runtime.background_tasks) == 2
        assert all(not value.done() for value in runtime.background_tasks)
        if failure == "interrupt":
            assert await runtime.interrupt_conversation(
                session.conversation_id, principal, expected_run_id=session.run_id
            )
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
        context.proceed.set()
        expected = RuntimeError if failure == "callback_error" else asyncio.CancelledError
        with pytest.raises(expected):
            await task
        assert not runtime._active_turns
        assert await lease.status(session.conversation_id, session.run_id) is RunLeaseStatus.LOST
        assert all(value.done() for value in runtime.background_tasks)
        if failure == "interrupt":
            assert context.closed
        following = await runtime.start_turn(
            TurnRequest(invoker=principal, conversation_id=session.conversation_id, content="next"),
            TurnBindings(
                model=ScriptedChatModel([[ModelStreamChunk(content_delta="done")]]),
                workspace=workspace,
            ),
        )
        events = [event async for event in following.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert not runtime._active_turns
        assert all(value.done() for value in runtime.background_tasks)
    finally:
        context.proceed.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        for background in runtime.background_tasks:
            background.cancel()
        await asyncio.gather(*runtime.background_tasks, return_exceptions=True)
