"""A lost Redis connection cannot extend locally confirmed execution ownership."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from typing import Literal

import pytest

from gewu_agent_runtime.coordination import InMemoryRunLease, RunLeaseStatus
from gewu_agent_runtime.domain import AgentRunStatus
from gewu_agent_runtime.engine import ExecutionError
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.llm import Message, ModelStreamChunk, ModelTool
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.runtime import AgentRuntime, TurnBindings, TurnRequest, TurnSession


class ExpiringLease(InMemoryRunLease):
    """Short lease with controllable RPC failures and no external services."""

    def __init__(self) -> None:
        super().__init__()
        self.renew_mode: Literal["error", "hang", "success", "late"] = "error"
        self.status_unavailable = True
        self.release_unavailable = False
        self.acquire_delay = 0.0
        self.closing = False
        self.renew_started: asyncio.Queue[float] = asyncio.Queue()
        self.renew_succeeded: asyncio.Queue[float] = asyncio.Queue()
        self.renew_exited = asyncio.Event()
        self.status_exited = asyncio.Event()
        self.release_calls = 0

    @property
    def ttl_seconds(self) -> float:
        return 0.12

    @property
    def renewal_interval_seconds(self) -> float:
        return 0.01

    @property
    def monitor_interval_seconds(self) -> float:
        return 0.01

    async def acquire(self, conversation_id: str, run_id: str) -> bool:
        acquired = await super().acquire(conversation_id, run_id)
        await asyncio.sleep(self.acquire_delay)
        return acquired

    async def renew(self, conversation_id: str, run_id: str) -> bool:
        self.renew_started.put_nowait(asyncio.get_running_loop().time())
        try:
            if self.renew_mode == "error":
                raise ConnectionError("synthetic renewal failure")
            if self.renew_mode == "hang":
                await asyncio.Event().wait()
            if self.renew_mode == "late":
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if self.closing:
                        raise
                    return True
            renewed = await super().renew(conversation_id, run_id)
            self.renew_succeeded.put_nowait(asyncio.get_running_loop().time())
            return renewed
        finally:
            self.renew_exited.set()

    async def status(self, conversation_id: str, run_id: str) -> RunLeaseStatus:
        try:
            if self.status_unavailable:
                if self.renew_mode == "hang":
                    await asyncio.Event().wait()
                raise ConnectionError("synthetic status failure")
            return await super().status(conversation_id, run_id)
        finally:
            self.status_exited.set()

    async def release(self, conversation_id: str, run_id: str) -> None:
        self.release_calls += 1
        if self.release_unavailable:
            raise ConnectionError("synthetic release failure")
        await super().release(conversation_id, run_id)


class WaitingModel:
    model_ref = "waiting:test"
    provider = "waiting"
    model_name = "waiting"
    support_vision = True
    context_window = 1_000_000

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.finished = asyncio.Event()

    async def stream_chat(
        self, messages: Sequence[Message], tools: Sequence[ModelTool]
    ) -> AsyncIterator[ModelStreamChunk]:
        self.started.set()
        try:
            await asyncio.Event().wait()
            yield ModelStreamChunk(content_delta="unreachable")
        finally:
            self.finished.set()


async def consume(session: TurnSession) -> list:
    return [event async for event in session.stream()]


@pytest.mark.parametrize("mode", ["error", "hang", "late"])
async def test_expired_ownership_stops_a_blocked_model_and_cleans_up(
    principal: PrincipalRef, mode: Literal["error", "hang", "late"]
) -> None:
    lease = ExpiringLease()
    lease.renew_mode = mode
    lease.release_unavailable = mode == "error"
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store, run_lease=lease)
    model = WaitingModel()
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=model)
    )
    task = asyncio.create_task(consume(session))
    try:
        await asyncio.wait_for(model.started.wait(), 1)
        events = await asyncio.wait_for(asyncio.shield(task), 1)
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
        assert model.finished.is_set()
        assert not runtime._active_turns
        assert lease.renew_exited.is_set()
        assert lease.status_exited.is_set()
        assert lease.release_calls == 1
        run = await store.get_run(session.run_id)
        assert run is not None and run.status is AgentRunStatus.FAILED
    finally:
        lease.closing = True
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_active_status_does_not_extend_an_unrenewed_lease(principal: PrincipalRef) -> None:
    lease = ExpiringLease()
    lease.status_unavailable = False
    runtime = AgentRuntime(store=InMemoryRuntimeStore(), run_lease=lease)
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=WaitingModel())
    )
    task = asyncio.create_task(consume(session))
    try:
        events = await asyncio.wait_for(asyncio.shield(task), 1)
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_successful_renewal_extends_deadline_but_failed_retries_do_not(
    principal: PrincipalRef,
) -> None:
    lease = ExpiringLease()
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store, run_lease=lease)
    model = WaitingModel()
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=model)
    )
    task = asyncio.create_task(consume(session))
    try:
        await asyncio.wait_for(lease.renew_started.get(), 1)
        lease.renew_mode = "success"
        await asyncio.wait_for(lease.renew_succeeded.get(), 1)
        # Stay alive beyond the initial acquisition's expiry through successful renewal.
        await asyncio.sleep(lease.ttl_seconds * 1.5)
        assert not task.done()
        lease.renew_mode = "error"
        events = await asyncio.wait_for(asyncio.shield(task), 1)
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_acquire_reply_after_its_local_expiry_never_starts_model(
    principal: PrincipalRef,
) -> None:
    lease = ExpiringLease()
    lease.acquire_delay = lease.ttl_seconds * 1.5
    runtime = AgentRuntime(store=InMemoryRuntimeStore(), run_lease=lease)
    model = WaitingModel()
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=model)
    )
    task = asyncio.create_task(consume(session))
    try:
        events = await asyncio.wait_for(asyncio.shield(task), 1)
        assert not model.started.is_set()
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_one_expired_run_does_not_cancel_another_run(principal: PrincipalRef) -> None:
    class IndependentLease(ExpiringLease):
        async def renew(self, conversation_id: str, run_id: str) -> bool:
            if run_id == expired.run_id:
                raise ConnectionError("synthetic renewal failure")
            return await InMemoryRunLease.renew(self, conversation_id, run_id)

    lease = IndependentLease()
    lease.status_unavailable = False
    runtime = AgentRuntime(store=InMemoryRuntimeStore(), run_lease=lease)
    expired_model, healthy_model = WaitingModel(), WaitingModel()
    expired = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=expired_model)
    )
    healthy = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=healthy_model)
    )
    expired_task = asyncio.create_task(consume(expired))
    healthy_task = asyncio.create_task(consume(healthy))
    try:
        await asyncio.wait_for(healthy_model.started.wait(), 1)
        events = await asyncio.wait_for(asyncio.shield(expired_task), 1)
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
        assert expired_model.finished.is_set()
        assert not healthy_task.done()
        assert not healthy_model.finished.is_set()
    finally:
        expired_task.cancel()
        healthy_task.cancel()
        await asyncio.gather(expired_task, healthy_task, return_exceptions=True)


async def test_deadline_also_bounds_pre_execution_database_lookup(
    principal: PrincipalRef,
) -> None:
    class SlowLookup(InMemoryRuntimeStore):
        async def get_conversation(self, conversation_id: str):
            await asyncio.Event().wait()

    lease = ExpiringLease()
    runtime = AgentRuntime(store=SlowLookup(), run_lease=lease)
    model = WaitingModel()
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=model)
    )
    task = asyncio.create_task(consume(session))
    try:
        events = await asyncio.wait_for(asyncio.shield(task), 1)
        assert not model.started.is_set()
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
        assert lease.release_calls == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_renewal_latency_is_not_added_to_confirmed_ownership(
    principal: PrincipalRef,
) -> None:
    class SlowRenewal(ExpiringLease):
        @property
        def ttl_seconds(self) -> float:
            return 0.4

        async def renew(self, conversation_id: str, run_id: str) -> bool:
            started = asyncio.get_running_loop().time()
            self.renew_started.put_nowait(started)
            if self.renew_mode == "success":
                await asyncio.sleep(0.2)
                self.renew_mode = "hang"
                return True
            await asyncio.Event().wait()
            return False

    lease = SlowRenewal()
    lease.renew_mode = "success"
    runtime = AgentRuntime(store=InMemoryRuntimeStore(), run_lease=lease)
    session = await runtime.start_turn(
        TurnRequest(invoker=principal, content="inspect"), TurnBindings(model=WaitingModel())
    )
    task = asyncio.create_task(consume(session))
    try:
        started = await asyncio.wait_for(lease.renew_started.get(), 1)
        events = await asyncio.wait_for(asyncio.shield(task), 1)
        elapsed = asyncio.get_running_loop().time() - started
        assert elapsed < lease.ttl_seconds + 0.12
        assert isinstance(events[-1], ExecutionError)
        assert events[-1].code == "run_lease_lost"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
