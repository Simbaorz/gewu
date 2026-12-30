"""Bounded child execution without reacquiring a parent's turn admission lease."""

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, aclosing, suppress
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from gewu_agent_runtime.builtins.subagent import SubAgentDescriptor, SubAgentResult
from gewu_agent_runtime.compaction import FullCompactProgress
from gewu_agent_runtime.context_tokens import DEFAULT_CONTEXT_HARD_LIMIT_PERCENT
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    Conversation,
    ConversationMessage,
    MessageKind,
    NewConversationMessage,
    SubagentEvent,
)
from gewu_agent_runtime.engine import (
    AgentEngine,
    AskRequested,
    AssistantFinal,
    ExecutionError,
    ExecutionRequest,
    RunTimingRecorder,
)
from gewu_agent_runtime.llm import ChatModel, Message, MessageRole, ModelRequestContext
from gewu_agent_runtime.persistence import ConcurrentWriteError, RuntimeStore
from gewu_agent_runtime.runtime.event_writer import RuntimeEventWriter
from gewu_agent_runtime.tools import ToolContext, ToolExecutor, ToolSet
from gewu_core.concurrency import finish_before_cancelling
from gewu_core.time import utc_now


class SubAgentBindings(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    model: SkipValidation[ChatModel]
    tools: SkipValidation[ToolSet]
    context: ToolContext
    messages: tuple[Message, ...]
    model_request_context: SkipValidation[ModelRequestContext | None] = None
    max_iterations: int = 20
    context_hard_limit_percent: int = Field(
        default=DEFAULT_CONTEXT_HARD_LIMIT_PERCENT, ge=1, le=100
    )


class SubAgentExecutor:
    """Host supplies authorized bindings; children have no recursive delegation here."""

    def __init__(self, store: RuntimeStore) -> None:
        self._store = store

    async def execute(
        self,
        prepare: Callable[[AgentRun], AbstractAsyncContextManager[SubAgentBindings]],
        *,
        parent: ToolContext,
        agent: SubAgentDescriptor,
        task: str,
        timeout_seconds: float,
        max_output_chars: int = 16384,
    ) -> SubAgentResult:
        if timeout_seconds <= 0 or max_output_chars < 1:
            raise ValueError("SubAgent timeout and output limit must be positive.")

        parent_run = await self._store.get_run(parent.run_id)
        parent_conversation = await self._store.get_conversation(parent.conversation_id)
        if (
            parent_run is None
            or parent_conversation is None
            or parent_run.conversation_id != parent.conversation_id
        ):
            raise ConcurrentWriteError("Parent execution does not exist.")
        conversation = Conversation(
            owner=parent_conversation.owner,
            title=agent.name[:256],
            conversation_type="subagent",
            parent_conversation_id=parent.conversation_id,
        )
        proposed = AgentRun(
            conversation_id=conversation.conversation_id,
            invoker=parent_run.invoker,
            parent_run_id=parent.run_id,
            parent_tool_message_id=parent.tool_message_id,
            request_id=parent_run.request_id,
            input_snapshot={"agent": {"agent_key": agent.key, "name": agent.name}, "task": task},
        )
        child_run: AgentRun | None = None
        outcome: SubAgentResult | None = None
        error_code = "subagent_cancelled"
        writer = RuntimeEventWriter(self._store, None)
        timing = RunTimingRecorder()

        async def publish(
            phase: Literal["started", "message", "finished"],
            run: AgentRun,
            message: ConversationMessage | None = None,
        ) -> None:
            if parent.subagent_event_sink is not None:
                await parent.subagent_event_sink(
                    SubagentEvent(
                        phase=phase,
                        parent_run_id=parent.run_id,
                        parent_tool_message_id=parent.tool_message_id,
                        child_conversation_id=run.conversation_id,
                        child_run_id=run.run_id,
                        agent_key=agent.key,
                        agent_name=agent.name,
                        task=task if phase == "started" else "",
                        status=run.status,
                        error_code=run.error_code,
                        started_at=run.started_at,
                        finished_at=run.finished_at,
                        message=message,
                    )
                )

        async def start() -> None:
            nonlocal child_run
            child_run = await self._store.create_subagent_run(conversation, proposed)
            timing.set_started_at(child_run.started_at)
            if (
                await self._store.append_messages_for_run(
                    child_run.run_id,
                    [
                        NewConversationMessage(
                            role=MessageRole.USER,
                            kind=MessageKind.INPUT,
                            content=task,
                            run_id=child_run.run_id,
                            request_id=child_run.request_id,
                        )
                    ],
                )
                is None
            ):
                raise ConcurrentWriteError("Child run ownership was lost.")

        async def run() -> SubAgentResult:
            await finish_before_cancelling(start())
            assert child_run is not None
            await publish("started", child_run)
            async with AsyncExitStack() as stack:  # noqa
                prepare_start = timing.now()
                try:
                    manager = prepare(child_run)
                    bindings = await manager.__aenter__()
                    stack.push_async_exit(
                        lambda *error: finish_before_cancelling(manager.__aexit__(*error))
                    )
                finally:
                    timing.add_prepare_ms(timing.elapsed_ms(prepare_start))
                if bindings.model_request_context is not None:
                    request_context = bindings.model_request_context
                    stack.push_async_callback(
                        lambda: finish_before_cancelling(request_context.aclose())
                    )
                if (
                    bindings.context.conversation_id != child_run.conversation_id
                    or bindings.context.run_id != child_run.run_id
                ):
                    raise ValueError(
                        "Child tool context must use its persisted conversation and run."
                    )
                await self._store.transition_run(
                    child_run.run_id,
                    expected=[AgentRunStatus.RUNNING],
                    status=AgentRunStatus.RUNNING,
                    expected_active_run_id=child_run.run_id,
                    model_snapshot={
                        "model_ref": bindings.model.model_ref,
                        "model_name": bindings.model.model_name,
                        "provider": bindings.model.provider,
                        "context_window": bindings.model.context_window,
                        "support_vision": bindings.model.support_vision,
                    },
                )
                # Initial system/Skill context is a child-only trace, never parent history.
                initial = tuple(
                    NewConversationMessage(
                        role=item.role,
                        kind=(
                            MessageKind.SYSTEM
                            if item.role is MessageRole.SYSTEM
                            else MessageKind.META
                        ),
                        content=item.content,
                        payload=item.model_dump(mode="json", exclude={"role", "content"}),
                        run_id=child_run.run_id,
                        request_id=child_run.request_id,
                    )
                    for item in bindings.messages[:-1]
                )
                if (
                    initial
                    and await self._store.append_messages_for_run(child_run.run_id, initial) is None
                ):
                    raise ConcurrentWriteError("Child run ownership was lost.")
                engine = AgentEngine(
                    model=bindings.model,
                    tool_executor=ToolExecutor(bindings.tools, bindings.context),
                    model_request_context=bindings.model_request_context,
                    context_hard_limit_percent=bindings.context_hard_limit_percent,
                    timing_recorder=timing,
                )
                request = ExecutionRequest(
                    messages=bindings.messages,
                    tools=bindings.tools.all(),
                    max_iterations=bindings.max_iterations,
                )
                async with aclosing(engine.execute(request)) as events:
                    async for event in events:
                        if not isinstance(event, (AskRequested, FullCompactProgress)):
                            message = await writer.persist(child_run, event, bindings.tools)
                            if message is not None:
                                await publish("message", child_run, message)
                        if isinstance(event, AssistantFinal):
                            return SubAgentResult(
                                status="completed",
                                content=event.content[:max_output_chars],
                                truncated=len(event.content) > max_output_chars,
                            )
                        if isinstance(event, AskRequested):
                            return SubAgentResult(
                                status="needs_input",
                                error="Ask the parent agent to collect the missing information.",
                            )
                        if isinstance(event, ExecutionError):
                            return SubAgentResult(status="failed", error=event.code)
                return SubAgentResult(status="failed", error="empty_response")

        execution = asyncio.create_task(run())
        try:
            async with asyncio.timeout(timeout_seconds):
                outcome = await asyncio.shield(execution)
                error_code = (
                    outcome.error
                    if outcome.status == "failed"
                    else ("subagent_needs_input" if outcome.status == "needs_input" else "")
                )
                return outcome
        except TimeoutError:
            error_code = "subagent_timeout"
            return SubAgentResult(status="failed", error="subagent_timeout")
        except Exception:
            error_code = "subagent_execution_failed"
            raise
        finally:
            if not execution.done():
                execution.cancel()

            settled: AgentRun | None = None

            async def settle() -> None:
                nonlocal settled
                try:
                    with suppress(asyncio.CancelledError, Exception):
                        await execution
                finally:
                    if child_run is not None:
                        status = (
                            AgentRunStatus.COMPLETED
                            if outcome is not None and outcome.status == "completed"
                            else (
                                AgentRunStatus.CANCELLED
                                if error_code == "subagent_cancelled"
                                else AgentRunStatus.FAILED
                            )
                        )
                        child_timing = timing.snapshot(finished_at=utc_now())
                        try:
                            settled = await self._store.transition_run(
                                child_run.run_id,
                                expected=[AgentRunStatus.RUNNING],
                                status=status,
                                error_code=error_code,
                                timing_summary=child_timing,
                            )
                        except ConcurrentWriteError:
                            # A parent recovery may already have fenced this child.
                            stored = await self._store.get_run(child_run.run_id)
                            if (
                                stored is None
                                or stored.status is not AgentRunStatus.CANCELLED
                                or stored.error_code != "parent_run_ended"
                            ):
                                raise
                            if stored.timing_summary is None:
                                with suppress(ConcurrentWriteError):
                                    stored = await self._store.transition_run(
                                        child_run.run_id,
                                        expected=[AgentRunStatus.CANCELLED],
                                        status=AgentRunStatus.CANCELLED,
                                        error_code=stored.error_code,
                                        timing_summary=child_timing,
                                    )
                            settled = stored

            await finish_before_cancelling(settle())
            if settled is not None:
                await publish("finished", settled)
