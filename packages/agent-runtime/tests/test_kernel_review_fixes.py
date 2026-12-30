"""Regression tests for kernel alignment code review fixes in gewu."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest

from gewu_agent_runtime.adapters.redis.lease import RedisRunLease
from gewu_agent_runtime.adapters.redis.state_cache import RedisStateCache
from gewu_agent_runtime.builtins.subagent import SubAgentDescriptor
from gewu_agent_runtime.compaction.contracts import CompactionBudget, CompactionPolicy
from gewu_agent_runtime.compaction.summarizer import invoke_summary
from gewu_agent_runtime.context import MicroCompactPolicy
from gewu_agent_runtime.coordination import RunLeaseStatus
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    Conversation,
    ConversationState,
    MessageKind,
    NewConversationMessage,
)
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.llm import Message, MessageRole, ModelStreamChunk
from gewu_agent_runtime.persistence import ConcurrentWriteError, InMemoryRuntimeStore
from gewu_agent_runtime.runtime.contracts import TurnBindings
from gewu_agent_runtime.runtime.leases import start_renewal
from gewu_agent_runtime.runtime.runtime import AgentRuntime
from gewu_agent_runtime.runtime.turn_context import TurnContext
from gewu_agent_runtime.subagents import SubAgentBindings, SubAgentExecutor
from gewu_agent_runtime.tools import Tool, ToolContext, ToolSet
from gewu_core.time import utc_now

INVOKER = PrincipalRef(subscriber_id="sub-review", principal_type="user", principal_id="u-1")


async def test_pending_ask_cleanup_provider_error_and_bool_fallback() -> None:
    store = InMemoryRuntimeStore()

    def _boom() -> int:
        raise RuntimeError("config unavailable")

    runtime_err = AgentRuntime(
        store=store,
        pending_ask_cleanup_interval_seconds=120,
        pending_ask_cleanup_interval_seconds_provider=_boom,
    )
    assert runtime_err.pending_ask_cleanup_interval_seconds == 120

    runtime_bool = AgentRuntime(
        store=store,
        pending_ask_cleanup_interval_seconds=90,
        pending_ask_cleanup_interval_seconds_provider=lambda: True,  # type: ignore[arg-type,return-value]
    )
    assert runtime_bool.pending_ask_cleanup_interval_seconds == 90


async def test_redis_run_lease_provider_fallback_and_dynamic_shrink() -> None:
    eval_calls: list[tuple[str, int, tuple[object, ...]]] = []

    class _FakeRedis:
        async def eval(self, script: str, numkeys: int, *keys_and_args: object) -> object:
            eval_calls.append((script, numkeys, keys_and_args))
            return 1

    ttl_box = {"value": 300}
    lease = RedisRunLease(
        _FakeRedis(),
        ttl_seconds=120,
        renewal_interval_seconds=30.0,
        ttl_seconds_provider=lambda: ttl_box["value"],
    )
    assert lease.ttl_seconds == 300.0
    assert lease.renewal_interval_seconds == 30.0

    # Shrinking TTL dynamically clamps renewal_interval_seconds to ttl / 3
    ttl_box["value"] = 30
    assert lease.ttl_seconds == 30.0
    assert lease.renewal_interval_seconds == 10.0

    # Provider exception falls back to constructor default (120s)
    def _broken() -> int:
        raise ValueError("broken provider")

    broken_lease = RedisRunLease(
        _FakeRedis(),
        ttl_seconds=120,
        ttl_seconds_provider=_broken,
    )
    assert broken_lease.ttl_seconds == 120.0
    assert broken_lease.renewal_interval_seconds == 30.0


async def test_start_renewal_adapts_to_shrinking_ttl() -> None:
    renew_count = 0
    ttl_value = 0.24

    class _ShrinkingLease:
        @property
        def ttl_seconds(self) -> float:
            return ttl_value

        @property
        def renewal_interval_seconds(self) -> float:
            return ttl_value / 3

        @property
        def monitor_interval_seconds(self) -> float | None:
            return None

        async def acquire(self, conversation_id: str, run_id: str) -> bool:
            del conversation_id, run_id
            return True

        async def renew(self, conversation_id: str, run_id: str) -> bool:
            nonlocal renew_count, ttl_value
            del conversation_id, run_id
            renew_count += 1
            if renew_count == 1:
                ttl_value = 0.09
            return True

        async def release(self, conversation_id: str, run_id: str) -> None:
            del conversation_id, run_id

        async def request_cancel(
            self, conversation_id: str, *, expected_run_id: str | None = None
        ) -> str | None:
            del conversation_id, expected_run_id
            return None

        async def status(self, conversation_id: str, run_id: str) -> RunLeaseStatus:
            del conversation_id, run_id
            return RunLeaseStatus.ACTIVE

    run = AgentRun(run_id="r-1", conversation_id="c-1", invoker=INVOKER)
    lost = asyncio.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    owner_task = asyncio.current_task()
    assert owner_task is not None

    task = start_renewal(
        _ShrinkingLease(),
        run,
        lost,
        owner_task,
        acquired_at=loop.time(),
        execution_finished=finished,
    )
    assert task is not None
    try:
        # Run past the original 0.08s + several shrunk 0.03s cycles without losing the lease.
        await asyncio.sleep(0.22)
        assert not lost.is_set()
        assert renew_count >= 3
    finally:
        finished.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


async def test_redis_state_cache_provider_fallback_and_skip_when_expires_at_set() -> None:
    calls: list[tuple[str, int]] = []
    provider_calls = 0

    class _FakeStateRedis:
        async def get(self, key: str) -> object:
            del key
            return None

        async def set(self, key: str, value: str, *, ex: int) -> object:
            del value
            calls.append((key, ex))
            return True

        async def delete(self, *keys: str) -> object:
            del keys
            return 1

    def _raising_provider() -> int:
        nonlocal provider_calls
        provider_calls += 1
        raise RuntimeError("boom")

    cache = RedisStateCache(
        _FakeStateRedis(),
        default_ttl_seconds=600,
        default_ttl_seconds_provider=_raising_provider,
    )

    # When expires_at is set, provider must not be invoked.
    expiring_state = ConversationState(
        conversation_id="c-1",
        kind="pending_ask",
        revision=1,
        payload={},
        expires_at=utc_now() + timedelta(seconds=45),
    )
    await cache.set(expiring_state)
    assert provider_calls == 0
    assert calls[-1][1] >= 44

    # When expires_at is None and provider raises, fallback to default_ttl_seconds=600.
    default_state = ConversationState(
        conversation_id="c-1",
        kind="file_state",
        revision=1,
        payload={},
        expires_at=None,
    )
    await cache.set(default_state)
    assert provider_calls == 1
    assert calls[-1][1] == 600


async def test_invoke_summary_recovers_anthropic_max_tokens_truncation() -> None:
    class _AnthropicTruncatedModel:
        model_ref = "anthropic:claude"
        model_name = "claude"
        context_window = 32_768
        max_output_tokens = 2_048

        async def stream_chat(
            self,
            messages: Sequence[Message],
            tools: Sequence[Tool],
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            yield ModelStreamChunk(
                content_delta="<Summary>\n## Goals\nKeep shipping safely</sum",
                finish_reason="max_tokens",
            )

    summary = await invoke_summary(
        _AnthropicTruncatedModel(),
        (Message.user("summarize"),),
        budget=CompactionBudget(max_messages=100, max_pages=10, wall_time_seconds=10.0),
    )
    assert summary == "## Goals\nKeep shipping safely"


def test_micro_compact_policy_normalizes_whitespace() -> None:
    policy = MicroCompactPolicy(
        tool_mode="selected",
        tool_names=frozenset({" read ", "", "  ", "grep\t"}),
        excluded_tool_names=frozenset({" ask_user ", "  "}),
    )
    assert policy.tool_names == frozenset({"read", "grep"})
    assert policy.excluded_tool_names == frozenset({"ask_user"})
    assert policy.is_compactable_tool("read") is True
    assert policy.is_compactable_tool("grep") is True


def test_turn_context_bindings_micro_compact_overrides_compaction_policy() -> None:
    store = InMemoryRuntimeStore()
    override_micro = MicroCompactPolicy(
        keep_recent_tool_results=2,
        tool_mode="selected",
        tool_names=frozenset({"read"}),
    )
    base_micro = MicroCompactPolicy(keep_recent_tool_results=5, tool_mode="all")
    policy = CompactionPolicy(enabled=True, micro_compact=base_micro)

    class _DummyModel:
        model_ref = "test:dummy"
        model_name = "dummy"
        provider = "test"
        context_window = 32_768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[Tool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            yield ModelStreamChunk(content_delta="ok")

    turn_ctx = TurnContext(
        run=AgentRun(run_id="r-1", conversation_id="c-1", invoker=INVOKER),
        bindings=TurnBindings(
            model=_DummyModel(),
            compaction_policy=policy,
            micro_compact_policy=override_micro,
        ),
        store=store,
        events=None,  # type: ignore[arg-type]
        history=None,  # type: ignore[arg-type]
        compaction=None,  # type: ignore[arg-type]
        image_payload_manager=None,  # type: ignore[arg-type]
    )
    effective = turn_ctx._effective_compaction_policy()
    assert effective is not None
    assert effective.micro_compact == override_micro


async def test_subagent_settle_backfills_timing_when_parent_already_cancelled_child() -> None:
    store = InMemoryRuntimeStore()
    executor = SubAgentExecutor(store)

    parent_conv = await store.create_conversation(
        Conversation(
            conversation_id="conv-parent",
            owner=INVOKER,
        )
    )
    parent_run = await store.create_run(
        AgentRun(
            run_id="run-parent",
            conversation_id=parent_conv.conversation_id,
            invoker=INVOKER,
        )
    )
    await store.transition_run(
        parent_run.run_id,
        expected=[AgentRunStatus.PENDING],
        status=AgentRunStatus.RUNNING,
    )
    tool_messages = await store.append_messages_for_run(
        parent_run.run_id,
        (
            NewConversationMessage(
                message_id="msg-tool-1",
                role=MessageRole.ASSISTANT,
                kind=MessageKind.TOOL_USE,
                content="",
                run_id=parent_run.run_id,
                payload={"tool_call_id": "tc-1", "tool_name": "delegate_agent"},
            ),
        ),
    )
    assert tool_messages is not None

    child_started = asyncio.Event()
    release_child = asyncio.Event()

    class _DelayedChildModel:
        model_ref = "test:child"
        model_name = "child"
        provider = "test"
        context_window = 32_768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[Tool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            child_started.set()
            await release_child.wait()
            yield ModelStreamChunk(content_delta="done")

    captured_child_run_id = ""

    @asynccontextmanager
    async def _prepare(child_run: AgentRun) -> AsyncIterator[SubAgentBindings]:
        nonlocal captured_child_run_id
        captured_child_run_id = child_run.run_id
        yield SubAgentBindings(
            model=_DelayedChildModel(),
            messages=(Message.user("work"),),
            tools=ToolSet(),
            context=ToolContext(
                conversation_id=child_run.conversation_id,
                run_id=child_run.run_id,
            ),
        )

    parent_context = ToolContext(
        conversation_id=parent_conv.conversation_id,
        run_id=parent_run.run_id,
        tool_message_id="msg-tool-1",
    )
    agent = SubAgentDescriptor(
        key="researcher",
        name="Researcher",
        description="Research helper",
    )

    task = asyncio.create_task(
        executor.execute(
            _prepare,
            parent=parent_context,
            agent=agent,
            task="check timing backfill",
            timeout_seconds=5.0,
        )
    )
    try:
        await asyncio.wait_for(child_started.wait(), timeout=2.0)
    except TimeoutError:
        if task.done():
            task.result()
        raise
    await asyncio.sleep(0.02)

    # Simulate parent run ending and reconciling child runs -> marks child CANCELLED
    # with error_code="parent_run_ended" and timing_summary=None.
    await store.transition_run(
        parent_run.run_id,
        expected=[AgentRunStatus.RUNNING],
        status=AgentRunStatus.FAILED,
        error_code="parent_failed",
    )
    reconciled = await store.reconcile_subagent_runs(parent_conv.conversation_id)
    assert reconciled == 1

    release_child.set()
    with pytest.raises(ConcurrentWriteError):
        await task

    assert captured_child_run_id
    child_run = await store.get_run(captured_child_run_id)
    assert child_run is not None
    assert child_run.status is AgentRunStatus.CANCELLED
    assert child_run.error_code == "parent_run_ended"
    assert child_run.timing_summary is not None
    assert child_run.duration_ms is not None and child_run.duration_ms >= 15


def test_parse_truncated_summary_strips_dangling_close_tag_prefix() -> None:
    from gewu_agent_runtime.compaction.summarizer import parse_truncated_summary

    assert parse_truncated_summary("<Summary>\n## Goals\nKeep shipping</") == (
        "## Goals\nKeep shipping"
    )
    assert parse_truncated_summary("<Summary>\n## Goals\nKeep shipping<") == (
        "## Goals\nKeep shipping"
    )


async def test_lease_monitor_does_not_cancel_owner_after_execution_finished() -> None:
    from gewu_agent_runtime.runtime.leases import start_lease_monitor

    class _CancelLease:
        @property
        def ttl_seconds(self) -> float | None:
            return None

        @property
        def renewal_interval_seconds(self) -> float | None:
            return None

        @property
        def monitor_interval_seconds(self) -> float:
            return 0.01

        async def acquire(self, conversation_id: str, run_id: str) -> bool:
            del conversation_id, run_id
            return True

        async def renew(self, conversation_id: str, run_id: str) -> bool:
            del conversation_id, run_id
            return True

        async def release(self, conversation_id: str, run_id: str) -> None:
            del conversation_id, run_id

        async def request_cancel(
            self, conversation_id: str, *, expected_run_id: str | None = None
        ) -> str | None:
            del conversation_id, expected_run_id
            return None

        async def status(self, conversation_id: str, run_id: str) -> RunLeaseStatus:
            del conversation_id, run_id
            return RunLeaseStatus.CANCEL_REQUESTED

    run = AgentRun(run_id="r-fin", conversation_id="c-fin", invoker=INVOKER)
    cancel_requested = asyncio.Event()
    lost = asyncio.Event()
    execution_finished = asyncio.Event()
    execution_finished.set()
    owner_task = asyncio.current_task()
    assert owner_task is not None

    monitor = start_lease_monitor(
        _CancelLease(),
        run,
        cancel_requested,
        lost,
        owner_task,
        execution_finished=execution_finished,
    )
    assert monitor is not None
    await monitor
    assert cancel_requested.is_set()
    assert owner_task.cancelling() == 0


async def test_start_renewal_caps_sleep_against_previous_ttl_when_ttl_increases() -> None:
    renew_count = 0
    ttl_value = 0.12

    class _GrowingLease:
        @property
        def ttl_seconds(self) -> float:
            return ttl_value

        @property
        def renewal_interval_seconds(self) -> float:
            return ttl_value / 3

        @property
        def monitor_interval_seconds(self) -> float | None:
            return None

        async def acquire(self, conversation_id: str, run_id: str) -> bool:
            del conversation_id, run_id
            return True

        async def renew(self, conversation_id: str, run_id: str) -> bool:
            nonlocal renew_count
            del conversation_id, run_id
            renew_count += 1
            return True

        async def release(self, conversation_id: str, run_id: str) -> None:
            del conversation_id, run_id

        async def request_cancel(
            self, conversation_id: str, *, expected_run_id: str | None = None
        ) -> str | None:
            del conversation_id, expected_run_id
            return None

        async def status(self, conversation_id: str, run_id: str) -> RunLeaseStatus:
            del conversation_id, run_id
            return RunLeaseStatus.ACTIVE

    run = AgentRun(run_id="r-grow", conversation_id="c-grow", invoker=INVOKER)
    lost = asyncio.Event()
    finished = asyncio.Event()
    loop = asyncio.get_running_loop()
    owner_task = asyncio.current_task()
    assert owner_task is not None

    # Acquire with 0.12s TTL, then immediately raise TTL to 1.0s before first sleep.
    # Renewal must still sleep <= 0.12/3 = 0.04s so the old 0.12s Redis key never expires!
    task = start_renewal(
        _GrowingLease(),
        run,
        lost,
        owner_task,
        acquired_at=loop.time(),
        execution_finished=finished,
        initial_ttl=0.12,
    )
    ttl_value = 1.0
    assert task is not None
    try:
        await asyncio.sleep(0.15)
        assert not lost.is_set()
        assert renew_count >= 1
    finally:
        finished.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_lease_loss_with_teardown_exception_still_reports_run_lease_lost() -> None:
    from gewu_agent_runtime.engine import ExecutionError
    from gewu_agent_runtime.runtime.contracts import TurnRequest

    class _ExpiringLease:
        @property
        def ttl_seconds(self) -> float:
            return 0.05

        @property
        def renewal_interval_seconds(self) -> float:
            return 0.02

        @property
        def monitor_interval_seconds(self) -> float | None:
            return None

        async def acquire(self, conversation_id: str, run_id: str) -> bool:
            del conversation_id, run_id
            return True

        async def renew(self, conversation_id: str, run_id: str) -> bool:
            del conversation_id, run_id
            return False

        async def release(self, conversation_id: str, run_id: str) -> None:
            del conversation_id, run_id

        async def request_cancel(
            self, conversation_id: str, *, expected_run_id: str | None = None
        ) -> str | None:
            del conversation_id, expected_run_id
            return None

        async def status(self, conversation_id: str, run_id: str) -> RunLeaseStatus:
            del conversation_id, run_id
            return RunLeaseStatus.ACTIVE

    class _ExplodingTeardownModel:
        model_ref = "test:explode-teardown"
        model_name = "explode-teardown"
        provider = "test"
        context_window = 32_768
        support_vision = False

        async def stream_chat(
            self, messages: Sequence[Message], tools: Sequence[Tool]
        ) -> AsyncIterator[ModelStreamChunk]:
            del messages, tools
            try:
                yield ModelStreamChunk(content_delta="partial")
                await asyncio.sleep(5)
            finally:
                raise RuntimeError("teardown boom")

    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store, run_lease=_ExpiringLease())
    session = await runtime.start_turn(
        TurnRequest(invoker=INVOKER, content="lease loss teardown"),
        bindings=TurnBindings(model=_ExplodingTeardownModel()),
    )
    events = [event async for event in session.stream()]
    err_events = [e for e in events if isinstance(e, ExecutionError)]
    assert len(err_events) == 1
    assert err_events[0].code == "run_lease_lost"
    stored = await store.get_run(session.run_id)
    assert stored is not None
    assert stored.status is AgentRunStatus.FAILED
    assert stored.error_code == "run_lease_lost"
