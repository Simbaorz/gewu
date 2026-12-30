"""Persistent turn orchestration over the pure Agent Engine."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from contextlib import AsyncExitStack, aclosing, suppress
from typing import Any, Literal

from gewu_agent_runtime.builtins.skills import (
    SceneUnavailableError,
    SkillCapacityExceededError,
    SkillUnavailableError,
)
from gewu_agent_runtime.compaction import (
    CompactionService,
    ContextCompactionFailedError,
    ContextLimitExceededError,
)
from gewu_agent_runtime.context import ConversationContextBuilder
from gewu_agent_runtime.context_tokens import DEFAULT_CONTEXT_HARD_LIMIT_PERCENT
from gewu_agent_runtime.coordination import InMemoryRunLease, RunLease, RunLeaseStatus
from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    Conversation,
    ConversationState,
    ConversationStatus,
    MessageKind,
    RunTimingSummary,
    SubagentEvent,
)
from gewu_agent_runtime.engine import (
    AgentEngine,
    AgentEvent,
    AskRequested,
    AssistantDelta,
    AssistantFinal,
    ExecutionError,
    ExecutionRequest,
    FullCompactProgress,
    RunTimingRecorder,
    ToolResultEvent,
    ToolUse,
)
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.llm import (
    ModelAuthenticationError,
    ModelInvocationError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelTimeoutError,
    ModelUnavailableError,
    ToolCall,
)
from gewu_agent_runtime.media import AttachmentRef, ImageCapacityExceededError, ImagePayloadManager
from gewu_agent_runtime.persistence import (
    ConcurrentWriteError,
    EntityNotFoundError,
    MessageWriteConflictError,
    RuntimeStore,
    StateCache,
)
from gewu_agent_runtime.runtime.contracts import (
    AskAnswer,
    ImageAnalysisProgress,
    PreparedAgentTurn,
    RuntimeCompactionBoundary,
    RuntimeConversationSnapshot,
    RuntimeEvent,
    TurnBindings,
    TurnBindingsFactory,
    TurnRequest,
    TurnSession,
)
from gewu_agent_runtime.runtime.diagnostics import (
    INTERNAL_AGENT_ERROR_CODE,
    INTERNAL_AGENT_ERROR_MESSAGE,
    internal_error,
    known_execution_error,
    model_failure_http_status,
    model_snapshot,
    safe_exception_chain,
    stop_background_task,
)
from gewu_agent_runtime.runtime.errors import (
    AskExpiredError,
    AskNotPendingError,
    ConcurrentRunError,
    PrincipalMismatchError,
    SafeExecutionError,
    SubscriberMismatchError,
)
from gewu_agent_runtime.runtime.event_writer import (
    PENDING_ASK_STATE,
    RuntimeEventWriter,
    _dict,
)
from gewu_agent_runtime.runtime.leases import (
    release_run_lease,
    start_lease_monitor,
    start_renewal,
    waiting_run_is_unowned,
)
from gewu_agent_runtime.runtime.pending_ask import (
    PENDING_ASK_CLEANUP_BATCH_SIZE,
    apply_ask_answer,
    cleanup_expired_pending_asks,
    resolve_pending_ask,
    resolve_pending_ask_before_new_input,
    valid_pending_ask_state,
    validate_ask_answer,
)
from gewu_agent_runtime.runtime.subagent_events import SubagentEventChannel
from gewu_agent_runtime.runtime.turn_context import TurnContext
from gewu_agent_runtime.tools import ToolExecutor, ToolSet
from gewu_core.concurrency import (
    AsyncAdmissionCapacityExceededError,
    AsyncAdmissionStats,
    FairAsyncCapacityLimiter,
    finish_before_cancelling,
)
from gewu_core.ids import new_id
from gewu_core.time import utc_now

logger = logging.getLogger(__name__)


class AgentRuntime:
    """Own conversation persistence and execute host-bound Agent turns."""

    def __init__(
        self,
        *,
        store: RuntimeStore,
        run_lease: RunLease | None = None,
        state_cache: StateCache | None = None,
        image_payload_manager: ImagePayloadManager | None = None,
        micro_compact_keep_recent_tool_results: int = 5,
        max_concurrent_turns: int = 32,
        queue_capacity: int = 128,
        admission_timeout_seconds: float = 5.0,
        pending_ask_cleanup_interval_seconds: int = 60,
        pending_ask_cleanup_interval_seconds_provider: Callable[[], int] | None = None,
    ) -> None:
        self._store = store
        self._run_lease = run_lease or InMemoryRunLease()
        self._events = RuntimeEventWriter(store, state_cache)
        self._context = ConversationContextBuilder(
            store,
            keep_recent_tool_results=micro_compact_keep_recent_tool_results,
        )
        self._compaction = CompactionService(
            store,
            keep_recent_tool_results=micro_compact_keep_recent_tool_results,
        )
        self._image_payload_manager = image_payload_manager or ImagePayloadManager()
        self._admission = FairAsyncCapacityLimiter(
            capacity_name="Agent turn",
            max_active=max_concurrent_turns,
            queue_capacity=queue_capacity,
            admission_timeout_seconds=admission_timeout_seconds,
        )
        self._pending_ask_cleanup_interval_seconds = max(
            pending_ask_cleanup_interval_seconds,
            60,
        )
        self._pending_ask_cleanup_interval_seconds_provider = (
            pending_ask_cleanup_interval_seconds_provider
        )
        self._pending_ask_cleanup_task: asyncio.Task[None] | None = None
        self._active_turns: dict[
            tuple[str, str],
            tuple[asyncio.Task[Any], asyncio.Event, asyncio.Event, asyncio.Event],
        ] = {}

    @property
    def pending_ask_cleanup_interval_seconds(self) -> int:
        """Return the maintenance interval with its minimum supported floor."""

        if self._pending_ask_cleanup_interval_seconds_provider is not None:
            try:
                raw = self._pending_ask_cleanup_interval_seconds_provider()
                if isinstance(raw, bool):
                    raise TypeError("pending_ask_cleanup_interval_seconds cannot be bool")
                return max(int(raw), 60)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Pending Ask cleanup interval provider failed; using default "
                    "exception_type=%s",
                    type(exc).__name__,
                )
        return self._pending_ask_cleanup_interval_seconds

    def start(self) -> None:
        """Start process-local Runtime maintenance."""

        if self._pending_ask_cleanup_task is not None:
            return
        self._pending_ask_cleanup_task = asyncio.create_task(self._run_pending_ask_cleanup())

    async def stop(self) -> None:
        """Stop process-local Runtime maintenance."""

        task = self._pending_ask_cleanup_task
        self._pending_ask_cleanup_task = None
        if task is None:
            return
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task

    async def admission_stats(self) -> AsyncAdmissionStats:
        """Return process-local Agent execution capacity state."""

        return await self._admission.snapshot()

    async def run_lease_status(
        self,
        conversation_id: str,
        run_id: str,
    ) -> RunLeaseStatus:
        """Return the shared coordination status for one observed run identity."""

        return await self._run_lease.status(conversation_id, run_id)

    async def cleanup_expired_pending_asks(self) -> int:
        """Resolve one cutoff's expired Ask states in stable keyset pages."""

        return await cleanup_expired_pending_asks(
            self._store,
            self._events,
            self._run_lease,
            log=logger,
        )

    async def _run_pending_ask_cleanup(self) -> None:
        while True:
            try:
                interval = self.pending_ask_cleanup_interval_seconds
                await asyncio.sleep(interval)
                await self.cleanup_expired_pending_asks()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Pending Ask cleanup failed exception_type=%s",
                    type(exc).__name__,
                )
                await asyncio.sleep(self._pending_ask_cleanup_interval_seconds)

    async def start_prepared_turn(self, prepared: PreparedAgentTurn) -> TurnSession:
        """Start one host-authorized turn without interpreting subscriber policy."""

        return await self.start_turn(
            prepared.request,
            prepared.bindings,
            bindings_factory=prepared.bindings_factory,
        )

    async def start_turn(
        self,
        request: TurnRequest,
        bindings: TurnBindings | None = None,
        *,
        bindings_factory: TurnBindingsFactory | None = None,
    ) -> TurnSession:
        """Persist an input and return a handle for its model/tool execution."""

        if (bindings is None) == (bindings_factory is None):
            raise ValueError("Exactly one of bindings or bindings_factory is required.")

        conversation = await self._resolve_conversation(request)
        expected_owner = request.owner or request.invoker
        self._require_subscriber(request.invoker, expected_owner)
        self._require_principal(expected_owner, conversation.owner)
        if conversation.conversation_type != "main":
            raise SafeExecutionError(
                code="subagent_conversation_read_only",
                message="Subagent history cannot be continued as a main conversation.",
            )
        proposed = AgentRun(
            run_id=request.run_id or new_id(),
            conversation_id=conversation.conversation_id,
            invoker=request.invoker,
            request_id=request.request_id,
            idempotency_key=request.idempotency_key,
            input_snapshot={
                "content": request.content,
                "input_message_id": request.input_message_id,
                "metadata": request.metadata,
                "invocation_target": (
                    request.invocation_target.model_dump(mode="json")
                    if request.invocation_target is not None
                    else None
                ),
                "attachments": [value.to_message_payload() for value in request.attachments],
            },
            model_snapshot=(
                model_snapshot(bindings.model)
                if bindings is not None and bindings.model is not None
                else {}
            ),
        )
        run = await self._store.create_run(proposed)
        replayed = run.run_id != proposed.run_id and run.status is not AgentRunStatus.PENDING

        session: TurnSession | None = None

        def record_run(updated_run: AgentRun) -> None:
            if session is not None:
                session.record_run(updated_run)

        def record_timing(summary: RunTimingSummary) -> None:
            if session is not None:
                session.record_timing_summary(summary)

        def factory() -> AsyncGenerator[RuntimeEvent, None]:
            if replayed:
                return self._replay(run)
            return self._execute(
                run,
                bindings,
                bindings_factory=bindings_factory,
                expected=(AgentRunStatus.PENDING,),
                append_input=True,
                attachments=request.attachments,
                on_run_updated=record_run,
                on_timing=record_timing,
            )

        session = TurnSession(run=run, replayed=replayed, stream_factory=factory)
        return session

    async def resume_ask(
        self,
        *,
        run_id: str,
        invoker: PrincipalRef,
        answer: AskAnswer,
        bindings: TurnBindings | None = None,
        bindings_factory: TurnBindingsFactory | None = None,
        request_id: str | None = None,
    ) -> TurnSession:
        """Return a handle that atomically resumes one pending Ask."""

        if (bindings is None) == (bindings_factory is None):
            raise ValueError("Exactly one of bindings or bindings_factory is required.")

        run = await self._store.get_run(run_id)
        if run is None:
            raise EntityNotFoundError("Run does not exist.")
        self._require_principal(invoker, run.invoker)
        if run.status is not AgentRunStatus.WAITING_INPUT:
            raise AskNotPendingError("Run is not waiting for Ask input.")
        if request_id is not None:
            run = run.model_copy(update={"request_id": request_id})

        session: TurnSession | None = None

        def record_run(updated_run: AgentRun) -> None:
            if session is not None:
                session.record_run(updated_run)

        def record_timing(summary: RunTimingSummary) -> None:
            if session is not None:
                session.record_timing_summary(summary)

        async def stream() -> AsyncGenerator[RuntimeEvent, None]:
            async with aclosing(
                self._execute(
                    run,
                    bindings,
                    bindings_factory=bindings_factory,
                    expected=(AgentRunStatus.WAITING_INPUT,),
                    answer=answer,
                    on_run_updated=record_run,
                    on_timing=record_timing,
                )
            ) as events:
                async for event in events:
                    yield event

        session = TurnSession(run=run, replayed=False, stream_factory=stream)
        return session

    async def inspect_conversation(
        self,
        conversation_id: str,
        invoker: PrincipalRef,
        *,
        owner: PrincipalRef | None = None,
        resolve_expired_ask: bool = True,
    ) -> RuntimeConversationSnapshot:
        """Reconcile an owned conversation, allowing explicit same-subscriber delegation."""

        expected_owner = owner or invoker
        self._require_subscriber(invoker, expected_owner)
        conversation = await self._store.get_conversation(conversation_id)
        if conversation is None:
            return RuntimeConversationSnapshot()
        self._require_principal(expected_owner, conversation.owner)
        latest_compaction = await self._store.get_latest_compaction(conversation_id)
        compaction_boundary = (
            RuntimeCompactionBoundary(
                compaction_id=latest_compaction.compaction_id,
                generation=latest_compaction.generation,
                through_sequence=latest_compaction.through_sequence,
            )
            if latest_compaction is not None
            else None
        )

        run = None
        if conversation.active_run_id is not None:
            active_run = await self._store.get_run(conversation.active_run_id)
            if (
                active_run is not None
                and active_run.conversation_id == conversation_id
                and active_run.status is AgentRunStatus.RUNNING
            ):
                run = active_run
        if run is None:
            run = await self._store.get_latest_run(conversation_id)
        if run is not None and run.status is AgentRunStatus.RUNNING:
            try:
                lease_status = await self._run_lease.status(conversation_id, run.run_id)
            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Unable to reconcile Agent run coordination state exception_type=%s",
                    type(exc).__name__,
                )
            else:
                if lease_status is RunLeaseStatus.LOST:
                    try:
                        run = await self._store.transition_run(
                            run.run_id,
                            expected=(AgentRunStatus.RUNNING,),
                            status=AgentRunStatus.FAILED,
                            error_code="run_lease_lost",
                            error_message="Agent run coordination was lost.",
                        )
                    except ConcurrentWriteError:
                        run = await self._store.get_latest_run(conversation_id) or run
        await self._store.reconcile_subagent_runs(conversation_id)
        state = await self._events.get_state(
            conversation_id,
            PENDING_ASK_STATE,
            include_expired=True,
        )
        if (
            run is not None
            and run.status is AgentRunStatus.WAITING_INPUT
            and not valid_pending_ask_state(state, run.run_id)
        ):
            repaired = False
            try:
                run = await self._store.transition_run(
                    run.run_id,
                    expected=(AgentRunStatus.WAITING_INPUT,),
                    status=AgentRunStatus.CANCELLED,
                    error_code="ask_state_missing",
                    error_message="Pending Ask state does not exist for the waiting run.",
                )
                repaired = True
            except ConcurrentWriteError:
                run = await self._store.get_latest_run(conversation_id) or run
            if repaired and state is not None:
                try:
                    await self._events.delete_state(
                        conversation_id,
                        PENDING_ASK_STATE,
                        expected_revision=state.revision,
                    )
                except ConcurrentWriteError:
                    logger.warning(
                        "Pending Ask state changed while repairing an invalid waiting run."
                    )
            return RuntimeConversationSnapshot(
                run=run,
                compaction_boundary=compaction_boundary,
            )
        if (
            resolve_expired_ask
            and state is not None
            and state.expires_at is not None
            and state.expires_at <= utc_now()
        ):
            pending_run_id = str(state.payload.get("run_id") or "")
            pending_run = await self._store.get_run(pending_run_id) if pending_run_id else None
            if (
                pending_run is not None
                and pending_run.status is AgentRunStatus.WAITING_INPUT
                and await self._waiting_run_is_unowned(pending_run)
            ):
                resolved = await self._resolve_pending_ask(
                    pending_run,
                    state,
                    reason="expired",
                )
                if resolved is not None:
                    return RuntimeConversationSnapshot(
                        run=await self._store.get_latest_run(conversation_id),
                        compaction_boundary=compaction_boundary,
                    )
            run = await self._store.get_latest_run(conversation_id)
            state = await self._events.get_state(
                conversation_id,
                PENDING_ASK_STATE,
                include_expired=True,
            )
        pending_ask = None
        if (
            state is not None
            and run is not None
            and run.status is AgentRunStatus.WAITING_INPUT
            and state.payload.get("run_id") == run.run_id
        ):
            pending_ask = {
                key: value
                for key, value in state.payload.items()
                if key not in {"run_id", "scene_asset_key"}
            }
            if state.expires_at is not None:
                pending_ask["expires_at"] = state.expires_at.isoformat()
        return RuntimeConversationSnapshot(
            run=run,
            pending_ask=pending_ask,
            compaction_boundary=compaction_boundary,
        )

    async def _waiting_run_is_unowned(self, run: AgentRun) -> bool:
        return await waiting_run_is_unowned(self._run_lease, run, log=logger)

    async def interrupt_conversation(
        self,
        conversation_id: str,
        invoker: PrincipalRef,
        *,
        owner: PrincipalRef | None = None,
        expected_run_id: str | None = None,
        record_idle_interrupt: bool = True,
    ) -> bool:
        """Interrupt an owned run, allowing only explicit same-subscriber delegation."""

        conversation = await self._store.get_conversation(conversation_id)
        if conversation is None:
            return False
        expected_owner = owner or invoker
        self._require_subscriber(invoker, expected_owner)
        self._require_principal(expected_owner, conversation.owner)
        cancelled_run_id = await self._request_run_cancel(
            conversation_id,
            expected_run_id=expected_run_id,
        )
        if cancelled_run_id is not None:
            cancelled_run = await self._store.get_run(cancelled_run_id)
            if cancelled_run is not None and cancelled_run.status in {
                AgentRunStatus.PENDING,
                AgentRunStatus.RUNNING,
            }:
                with suppress(ConcurrentWriteError):
                    await self._store.transition_run(
                        cancelled_run_id,
                        expected=(cancelled_run.status,),
                        status=AgentRunStatus.CANCELLED,
                    )
            elif cancelled_run is not None and cancelled_run.status is AgentRunStatus.WAITING_INPUT:
                await self._cancel_run(cancelled_run_id)
            return True
        if expected_run_id is not None:
            return True
        run = await self._store.get_latest_run(conversation_id)
        if run is not None and run.status in {
            AgentRunStatus.PENDING,
            AgentRunStatus.RUNNING,
            AgentRunStatus.WAITING_INPUT,
        }:
            if await self._cancel_run(run.run_id):
                return True
            with suppress(ConcurrentWriteError):
                await self._store.transition_run(
                    run.run_id,
                    expected=(run.status,),
                    status=AgentRunStatus.CANCELLED,
                )
            return True
        if not record_idle_interrupt:
            return True
        marker = await self._store.create_run(
            AgentRun(
                conversation_id=conversation_id,
                invoker=invoker,
                input_snapshot={"interrupted_without_active_run": True},
            )
        )
        await self._store.transition_run(
            marker.run_id,
            expected=(AgentRunStatus.PENDING,),
            status=AgentRunStatus.CANCELLED,
        )
        return True

    async def _cancel_run(self, run_id: str) -> bool:
        """Cancel a run after its owning conversation has been authorized."""

        run = await self._store.get_run(run_id)
        if run is None:
            return False
        if run.status is AgentRunStatus.WAITING_INPUT:
            await self._store.transition_run(
                run_id,
                expected=(AgentRunStatus.WAITING_INPUT,),
                status=AgentRunStatus.CANCELLED,
            )
            state = await self._events.get_state(run.conversation_id, PENDING_ASK_STATE)
            if state is not None:
                await self._events.delete_state(
                    run.conversation_id,
                    PENDING_ASK_STATE,
                    expected_revision=state.revision,
                )
            return True
        owner = await self._request_run_cancel(
            run.conversation_id,
            expected_run_id=run_id,
        )
        return owner is not None

    async def _request_run_cancel(
        self,
        conversation_id: str,
        *,
        expected_run_id: str | None,
    ) -> str | None:
        owner = await self._run_lease.request_cancel(
            conversation_id,
            expected_run_id=expected_run_id,
        )
        if owner is None:
            return None
        active = self._active_turns.get((conversation_id, owner))
        if active is not None:
            task, cancel_requested, _, execution_finished = active
            cancel_requested.set()
            if not execution_finished.is_set():
                task.cancel()
        return owner

    async def _resolve_conversation(self, request: TurnRequest) -> Conversation:
        if request.conversation_id is not None:
            existing = await self._store.get_conversation(request.conversation_id)
            if existing is not None:
                return existing
        owner = request.owner or request.invoker
        self._require_subscriber(request.invoker, owner)
        conversation = Conversation(
            conversation_id=request.conversation_id or new_id(),
            owner=owner,
            title=request.conversation_title,
        )
        return await self._store.create_conversation(conversation)

    async def _execute(
        self,
        run: AgentRun,
        bindings: TurnBindings | None,
        *,
        bindings_factory: TurnBindingsFactory | None = None,
        expected: Sequence[AgentRunStatus],
        answer: AskAnswer | None = None,
        append_input: bool = False,
        attachments: Sequence[AttachmentRef] = (),
        on_run_updated: Callable[[AgentRun], None] | None = None,
        on_timing: Callable[[RunTimingSummary], None] | None = None,
    ) -> AsyncGenerator[RuntimeEvent, None]:
        timing = RunTimingRecorder(
            base=run.timing_summary,
            base_duration_ms=run.duration_ms,
            started_at=run.started_at,
        )
        try:
            lease = await self._admission.acquire()
        except AsyncAdmissionCapacityExceededError:
            error = ExecutionError(
                code="runtime_capacity",
                message="Agent runtime is temporarily unavailable.",
            )
            if answer is None:
                timing_summary = timing.snapshot(finished_at=utc_now())
                with suppress(ConcurrentWriteError):
                    await self._store.transition_run(
                        run.run_id,
                        expected=expected,
                        status=AgentRunStatus.FAILED,
                        error_code=error.code,
                        error_message=error.message,
                        timing_summary=timing_summary,
                    )
                    if on_timing is not None:
                        on_timing(timing_summary)
            yield error
            return
        terminal_event: RuntimeEvent | None = None
        async with lease:
            async with aclosing(
                self._execute_admitted(
                    run,
                    bindings,
                    bindings_factory=bindings_factory,
                    expected=expected,
                    answer=answer,
                    append_input=append_input,
                    attachments=attachments,
                    timing=timing,
                    on_run_updated=on_run_updated,
                    on_timing=on_timing,
                )
            ) as events:
                async for event in events:
                    if isinstance(event, (AskRequested, AssistantFinal, ExecutionError)):
                        if terminal_event is not None:
                            raise RuntimeError(
                                "Agent Runtime emitted more than one terminal event."
                            )
                        terminal_event = event
                    else:
                        yield event
        if terminal_event is not None:
            yield terminal_event

    async def _execute_admitted(
        self,
        run: AgentRun,
        bindings: TurnBindings | None,
        *,
        bindings_factory: TurnBindingsFactory | None = None,
        expected: Sequence[AgentRunStatus],
        answer: AskAnswer | None = None,
        append_input: bool = False,
        attachments: Sequence[AttachmentRef] = (),
        timing: RunTimingRecorder | None = None,
        on_run_updated: Callable[[AgentRun], None] | None = None,
        on_timing: Callable[[RunTimingSummary], None] | None = None,
    ) -> AsyncGenerator[RuntimeEvent, None]:
        timing_recorder = timing or RunTimingRecorder(
            base=run.timing_summary,
            base_duration_ms=run.duration_ms,
            started_at=run.started_at,
        )
        engine_events: AsyncGenerator[RuntimeEvent, None] | None = None

        def snapshot_timing(*, terminal_state: bool = True) -> RunTimingSummary:
            return timing_recorder.snapshot(finished_at=utc_now() if terminal_state else None)

        def commit_timing(summary: RunTimingSummary | None) -> None:
            if on_timing is not None and summary is not None:
                on_timing(summary)

        async def close_engine_events() -> None:
            nonlocal engine_events
            if engine_events is not None:
                active_stream = engine_events
                engine_events = None
                try:
                    await finish_before_cancelling(active_stream.aclose())
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "Failed to close agent engine event stream cleanly "
                        "run_id=%s exception_type=%s",
                        run.run_id,
                        type(exc).__name__,
                    )

        execution_finished = asyncio.Event()

        async def persist_cancelled(expected_statuses: Sequence[AgentRunStatus]) -> None:
            # Mark execution finished before terminal persistence so a concurrent
            # lease-loss renewal cannot cancel timing backfill or drop the terminal event.
            execution_finished.set()
            # Close engine_events before snapshotting so AgentEngine's finally blocks
            # finish recording any in-flight LLM or tool call durations first.
            await close_engine_events()
            cancel_timing = snapshot_timing(terminal_state=True)
            try:
                updated = await finish_before_cancelling(
                    self._store.transition_run(
                        run.run_id,
                        expected=(*expected_statuses, AgentRunStatus.CANCELLED),
                        status=AgentRunStatus.CANCELLED,
                        timing_summary=cancel_timing,
                    )
                )
            except ConcurrentWriteError:
                stored = await finish_before_cancelling(self._store.get_run(run.run_id))
                if stored is not None and stored.status is AgentRunStatus.CANCELLED:
                    commit_timing(stored.timing_summary)
                else:
                    raise
            else:
                commit_timing(updated.timing_summary or cancel_timing)

        async def persist_lease_lost() -> ExecutionError:
            execution_finished.set()
            await close_engine_events()
            lost_error = ExecutionError(
                code="run_lease_lost",
                message="Agent run coordination was lost.",
            )
            lost_timing = snapshot_timing(terminal_state=True)
            with suppress(ConcurrentWriteError):
                await finish_before_cancelling(
                    self._events.persist(
                        run,
                        lost_error,
                        ToolSet(),
                        finish_status=AgentRunStatus.FAILED,
                        error_code=lost_error.code,
                        error_message=lost_error.message,
                        timing_summary=lost_timing,
                    )
                )
                commit_timing(lost_timing)
            return lost_error

        ttl_before = self._run_lease.ttl_seconds
        acquired_at = asyncio.get_running_loop().time()
        if not await self._run_lease.acquire(run.conversation_id, run.run_id):
            error = ExecutionError(
                code="concurrent_run",
                message="Conversation already has an active turn.",
            )
            if answer is None:
                timing_summary = snapshot_timing(terminal_state=True)
                with suppress(ConcurrentWriteError):
                    await self._store.transition_run(
                        run.run_id,
                        expected=expected,
                        status=AgentRunStatus.FAILED,
                        error_code=error.code,
                        error_message=error.message,
                        timing_summary=timing_summary,
                    )
                    commit_timing(timing_summary)
            yield error
            return
        renewal_lost = asyncio.Event()
        try:
            ttl_after = self._run_lease.ttl_seconds
            ttl = (
                min(ttl_before, ttl_after)
                if ttl_before is not None and ttl_after is not None
                else (ttl_after if ttl_after is not None else ttl_before)
            )
            valid_until = acquired_at + ttl if ttl is not None else None
            conversation = None
            if valid_until is None or asyncio.get_running_loop().time() < valid_until:
                deadline = asyncio.timeout_at(valid_until)
                try:
                    async with deadline:
                        conversation = await self._store.get_conversation(run.conversation_id)
                except TimeoutError:
                    if not deadline.expired():
                        raise
            if valid_until is not None and asyncio.get_running_loop().time() >= valid_until:
                renewal_lost.set()
            if (
                renewal_lost.is_set()
                or conversation is None
                or conversation.status is not ConversationStatus.ACTIVE
            ):
                error = ExecutionError(
                    code="run_lease_lost" if renewal_lost.is_set() else "conversation_not_active",
                    message=(
                        "Agent run coordination was lost."
                        if renewal_lost.is_set()
                        else "Conversation does not exist or is not active for this actor."
                    ),
                )
                if answer is None:
                    timing_summary = snapshot_timing(terminal_state=True)
                    with suppress(ConcurrentWriteError):
                        await self._store.transition_run(
                            run.run_id,
                            expected=expected,
                            status=AgentRunStatus.FAILED,
                            error_code=error.code,
                            error_message=error.message,
                            timing_summary=timing_summary,
                        )
                        commit_timing(timing_summary)
                await self._release_run_lease(run, renewal_lost)
                yield error
                return
            owner_task = asyncio.current_task()
            if owner_task is None:
                raise RuntimeError("Agent turn must execute inside an asyncio task.")
        except BaseException:
            await finish_before_cancelling(self._release_run_lease(run, renewal_lost))
            raise
        cancel_requested = asyncio.Event()
        active_key = (run.conversation_id, run.run_id)
        self._active_turns[active_key] = (
            owner_task,
            cancel_requested,
            renewal_lost,
            execution_finished,
        )
        renewal_task = self._start_renewal(
            run,
            renewal_lost,
            owner_task,
            acquired_at=acquired_at,
            execution_finished=execution_finished,
            initial_ttl=ttl,
        )
        monitor_task = self._start_lease_monitor(
            run,
            cancel_requested,
            renewal_lost,
            owner_task,
            execution_finished=execution_finished,
        )
        turn_stack = AsyncExitStack()  # noqa
        # Registered first, so ownership is released after all turn resources. The
        # stack runs every callback even if an earlier resource fails to close.
        turn_stack.push_async_callback(self._release_run_lease, run, renewal_lost)
        turn_stack.callback(self._active_turns.pop, active_key, None)
        for background_task in (monitor_task, renewal_task):
            if background_task is not None:
                turn_stack.push_async_callback(stop_background_task, background_task)
        terminal_event: RuntimeEvent | None = None
        try:
            pending_state = None
            if answer is None:
                started_run = await self._start_admitted_run(
                    run, expected, conversation.active_run_id
                )
                if on_run_updated is not None:
                    on_run_updated(started_run)
                timing_recorder.set_started_at(started_run.started_at)
                if append_input:
                    await self._resolve_pending_ask_before_new_input(run)
            else:
                pending_state = await self._validate_ask_answer(run, answer)
            prepare_start = timing_recorder.now()
            phase_image_ms = 0
            phase_compaction_ms = 0
            image_start: float | None = None
            compaction_start: float | None = None
            try:
                if bindings is None:
                    if bindings_factory is None:
                        raise RuntimeError("Turn bindings are not configured.")
                    bindings = await bindings_factory()
                if bindings.model_request_context is not None:
                    turn_stack.push_async_callback(bindings.model_request_context.aclose)
                turn_context = TurnContext(
                    run=run,
                    bindings=bindings,
                    store=self._store,
                    events=self._events,
                    history=self._context,
                    compaction=self._compaction,
                    image_payload_manager=self._image_payload_manager,
                )
                if answer is not None and pending_state is not None:
                    try:
                        await turn_context.prepare_ask_resources(
                            str(pending_state.payload.get("scene_asset_key") or "")
                        )
                    except (SceneUnavailableError, SkillUnavailableError, SafeExecutionError) as exc:
                        yield known_execution_error(exc)
                        return
                    started_run = await self._start_admitted_run(
                        run, expected, conversation.active_run_id
                    )
                    if on_run_updated is not None:
                        on_run_updated(
                            started_run.model_copy(update={"request_id": run.request_id})
                        )
                    timing_recorder.set_started_at(started_run.started_at)
                    yield await self._apply_ask_answer(run, answer, pending_state)
                async with aclosing(
                    turn_context.prepare(
                        turn_stack, append_input=append_input, attachments=attachments
                    )
                ) as preparation:
                    async for progress in preparation:
                        if isinstance(progress, ImageAnalysisProgress):
                            if progress.phase == "started":
                                image_start = timing_recorder.now()
                            elif image_start is not None:
                                delta_ms = timing_recorder.elapsed_ms(image_start)
                                phase_image_ms += delta_ms
                                timing_recorder.add_image_analysis_ms(delta_ms)
                                image_start = None
                        elif isinstance(progress, FullCompactProgress):
                            if progress.phase == "started":
                                compaction_start = timing_recorder.now()
                            elif compaction_start is not None:
                                delta_ms = timing_recorder.elapsed_ms(compaction_start)
                                phase_compaction_ms += delta_ms
                                timing_recorder.add_compaction_ms(delta_ms)
                                compaction_start = None
                        yield progress
            finally:
                if image_start is not None:
                    delta_ms = timing_recorder.elapsed_ms(image_start)
                    phase_image_ms += delta_ms
                    timing_recorder.add_image_analysis_ms(delta_ms)
                if compaction_start is not None:
                    delta_ms = timing_recorder.elapsed_ms(compaction_start)
                    phase_compaction_ms += delta_ms
                    timing_recorder.add_compaction_ms(delta_ms)
                timing_recorder.add_prepare_ms(
                    max(
                        0,
                        timing_recorder.elapsed_ms(prepare_start)
                        - phase_image_ms
                        - phase_compaction_ms,
                    )
                )
            registry = turn_context.registry
            subagent_events = SubagentEventChannel()
            executor = ToolExecutor(
                registry,
                bindings.tool_runtime.create_context(
                    conversation_id=run.conversation_id,
                    run_id=run.run_id,
                    workspace=bindings.workspace,
                    file_state_cache=turn_context.file_state_cache,
                ).model_copy(update={"subagent_event_sink": subagent_events.publish}),
            )
            engine = AgentEngine(
                model=bindings.model,
                model_provider=bindings.model_provider,
                tool_executor=executor,
                model_trace_sink=bindings.model_trace_sink,
                model_request_context=bindings.model_request_context,
                context_maintenance=turn_context.maintain,
                context_hard_limit_percent=(
                    bindings.compaction_policy.hard_limit_percent
                    if bindings.compaction_policy is not None
                    else DEFAULT_CONTEXT_HARD_LIMIT_PERCENT
                ),
                timing_recorder=timing_recorder,
            )
            terminal = False
            engine_events = await turn_stack.enter_async_context(
                aclosing(
                    subagent_events.stream(
                        engine.execute(
                            ExecutionRequest(
                                messages=tuple(turn_context.messages),
                                tools=registry.all(),
                                max_iterations=bindings.max_iterations,
                            )
                        )
                    )
                )
            )
            checked_delta_message_id: str | None = None
            async for event in engine_events:
                if renewal_lost.is_set():
                    raise ConcurrentRunError("Run lease was lost during execution.")
                if cancel_requested.is_set():
                    cancelled = ExecutionError(
                        code="cancelled",
                        message="Conversation run interrupted.",
                    )
                    await persist_cancelled((AgentRunStatus.RUNNING,))
                    terminal_event = cancelled
                    terminal = True
                    break
                if isinstance(event, (FullCompactProgress, SubagentEvent)):
                    yield event
                    continue
                if (
                    isinstance(event, AssistantDelta)
                    and event.message_id == checked_delta_message_id
                ):
                    yield event
                    continue
                lease_status = await self._run_lease.status(run.conversation_id, run.run_id)
                if lease_status is RunLeaseStatus.CANCEL_REQUESTED:
                    cancelled = ExecutionError(
                        code="cancelled",
                        message="Conversation run interrupted.",
                    )
                    await persist_cancelled((AgentRunStatus.RUNNING,))
                    terminal_event = cancelled
                    terminal = True
                    break
                if lease_status is RunLeaseStatus.LOST:
                    raise ConcurrentRunError("Run lease was lost during execution.")
                if isinstance(event, AssistantDelta):
                    checked_delta_message_id = event.message_id
                    yield event
                    continue
                if isinstance(event, ToolResultEvent):
                    await turn_context.persist_file_state()
                finish_status = None
                finish_error_code = ""
                finish_error_message = ""
                event_timing: RunTimingSummary | None = None
                if isinstance(event, AssistantFinal):
                    finish_status = AgentRunStatus.COMPLETED
                    event_timing = snapshot_timing(terminal_state=True)
                elif isinstance(event, ExecutionError):
                    finish_status = AgentRunStatus.FAILED
                    finish_error_code = event.code
                    finish_error_message = event.message
                    event_timing = snapshot_timing(terminal_state=True)
                elif isinstance(event, AskRequested):
                    event_timing = snapshot_timing(terminal_state=False)
                if isinstance(event, (AssistantFinal, ExecutionError, AskRequested)):
                    execution_finished.set()
                await self._events.persist(
                    run,
                    event,
                    registry,
                    finish_status=finish_status,
                    error_code=finish_error_code,
                    error_message=finish_error_message,
                    ask_scene_asset_key=(
                        turn_context.active_scene_asset_key
                        if isinstance(event, AskRequested)
                        else ""
                    ),
                    timing_summary=event_timing,
                )
                commit_timing(event_timing)
                if isinstance(event, ToolResultEvent):
                    await turn_context.record_tool_result(event.result)
                if isinstance(event, AskRequested):
                    terminal = True
                    terminal_event = event
                    break
                if isinstance(event, AssistantFinal):
                    terminal = True
                    terminal_event = event
                    break
                if isinstance(event, ExecutionError):
                    terminal = True
                    terminal_event = event
                    break
                yield event
            if not terminal:
                raise RuntimeError("Agent Engine ended without a terminal event.")
        except asyncio.CancelledError:
            if cancel_requested.is_set():
                cancelled = ExecutionError(
                    code="cancelled",
                    message="Conversation run interrupted.",
                )
                with suppress(ConcurrentWriteError):
                    await persist_cancelled((AgentRunStatus.PENDING, AgentRunStatus.RUNNING))
                terminal_event = cancelled
            elif renewal_lost.is_set():
                terminal_event = await persist_lease_lost()
            else:
                raise
        except (
            SafeExecutionError,
            ContextCompactionFailedError,
            ContextLimitExceededError,
            SceneUnavailableError,
            SkillUnavailableError,
            SkillCapacityExceededError,
            ImageCapacityExceededError,
            ModelAuthenticationError,
            ModelPermissionDeniedError,
            ModelRateLimitError,
            ModelRequestRejectedError,
            ModelTimeoutError,
            ModelUnavailableError,
            MessageWriteConflictError,
        ) as exc:
            error = known_execution_error(exc)
            if isinstance(exc, ModelInvocationError) and logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "MODEL_CALL_FAILED run_id=%s conversation_id=%s request_id=%s "
                    "error_code=%s http_status=%s exception_chain=%s",
                    run.run_id,
                    run.conversation_id,
                    run.request_id,
                    error.code,
                    model_failure_http_status(exc),
                    safe_exception_chain(exc),
                )
            execution_finished.set()
            await close_engine_events()
            if cancel_requested.is_set():
                logger.warning(
                    "Agent turn teardown raised during cancellation run_id=%s exception_type=%s",
                    run.run_id,
                    type(exc).__name__,
                )
                cancelled = ExecutionError(
                    code="cancelled",
                    message="Conversation run interrupted.",
                )
                with suppress(ConcurrentWriteError):
                    await persist_cancelled((AgentRunStatus.PENDING, AgentRunStatus.RUNNING))
                terminal_event = cancelled
            elif renewal_lost.is_set():
                logger.warning(
                    "Agent turn teardown raised during lease loss run_id=%s exception_type=%s",
                    run.run_id,
                    type(exc).__name__,
                )
                terminal_event = await persist_lease_lost()
            else:
                failed_timing = snapshot_timing(terminal_state=True)
                with suppress(ConcurrentWriteError):
                    await finish_before_cancelling(
                        self._events.persist(
                            run,
                            error,
                            ToolSet(),
                            finish_status=AgentRunStatus.FAILED,
                            error_code=error.code,
                            error_message=error.message,
                            timing_summary=failed_timing,
                        )
                    )
                    commit_timing(failed_timing)
                terminal_event = error
        except (ConcurrentRunError, ConcurrentWriteError):
            terminal_event = ExecutionError(
                code="",
                message="Agent run ownership was lost.",
            )
        except (AskExpiredError, AskNotPendingError):
            raise
        except Exception as exc:
            execution_finished.set()
            await close_engine_events()
            if cancel_requested.is_set():
                logger.warning(
                    "Agent turn teardown raised during cancellation run_id=%s exception_type=%s",
                    run.run_id,
                    type(exc).__name__,
                )
                cancelled = ExecutionError(
                    code="cancelled",
                    message="Conversation run interrupted.",
                )
                with suppress(ConcurrentWriteError):
                    await persist_cancelled((AgentRunStatus.PENDING, AgentRunStatus.RUNNING))
                terminal_event = cancelled
            elif renewal_lost.is_set():
                logger.warning(
                    "Agent turn teardown raised during lease loss run_id=%s exception_type=%s",
                    run.run_id,
                    type(exc).__name__,
                )
                terminal_event = await persist_lease_lost()
            else:
                error = internal_error("Agent turn failed.", log=logger)
                unexpected_timing = snapshot_timing(terminal_state=True)
                with suppress(ConcurrentWriteError):
                    await finish_before_cancelling(
                        self._events.persist(
                            run,
                            error,
                            ToolSet(),
                            finish_status=AgentRunStatus.FAILED,
                            error_code=error.code,
                            error_message=type(exc).__name__,
                            timing_summary=unexpected_timing,
                        )
                    )
                    commit_timing(unexpected_timing)
                terminal_event = error
        finally:
            # Keep lease tasks alive until resources close, but ownership loss must
            # not cancel cleanup and discard an already persisted terminal result.
            execution_finished.set()
            await finish_before_cancelling(turn_stack.aclose())
        if terminal_event is not None:
            yield terminal_event

    async def _start_admitted_run(
        self, run: AgentRun, expected: Sequence[AgentRunStatus], active_run_id: str | None
    ) -> AgentRun:
        started_run = await self._store.transition_run(
            run.run_id,
            expected=expected,
            status=AgentRunStatus.RUNNING,
            expected_active_run_id=active_run_id,
        )
        await self._store.reconcile_subagent_runs(run.conversation_id)
        return started_run

    async def _validate_ask_answer(
        self,
        run: AgentRun,
        answer: AskAnswer,
    ) -> ConversationState:
        return await validate_ask_answer(self._store, self._events, run, answer)

    async def _resolve_pending_ask_before_new_input(self, run: AgentRun) -> None:
        await resolve_pending_ask_before_new_input(self._store, self._events, run)

    async def _resolve_pending_ask(
        self,
        run: AgentRun,
        state: ConversationState,
        *,
        reason: Literal["expired", "new_user_input"],
    ) -> AgentRun | None:
        return await resolve_pending_ask(self._store, self._events, run, state, reason=reason)

    async def _apply_ask_answer(
        self,
        run: AgentRun,
        answer: AskAnswer,
        state: ConversationState,
    ) -> ToolResultEvent:
        return await apply_ask_answer(self._store, self._events, run, answer, state)

    async def _replay(self, run: AgentRun) -> AsyncGenerator[AgentEvent, None]:
        messages = await self._store.list_messages_for_run(run.run_id)
        for message in messages:
            if (
                message.kind is MessageKind.ASSISTANT
                and message.payload.get("final") is True
                and message.payload.get("llm_ignore") is not True
            ):
                yield AssistantFinal(message_id=message.message_id, content=message.content)
            elif message.kind is MessageKind.TOOL_USE:
                yield ToolUse(
                    assistant_message_id=str(
                        message.payload.get("assistant_message_id") or message.message_id
                    ),
                    call=ToolCall(
                        tool_call_id=str(message.payload.get("tool_call_id") or ""),
                        name=str(message.payload.get("tool_name") or ""),
                        arguments=_dict(message.payload.get("arguments")),
                    ),
                    assistant_text=message.content,
                )
            elif message.kind is MessageKind.ERROR:
                yield ExecutionError(
                    code=str(message.payload.get("code") or "runtime_error"),
                    message=message.content,
                    error_id=str(message.payload.get("error_id") or ""),
                    message_id=message.message_id,
                )

    async def _release_run_lease(self, run: AgentRun, lost: asyncio.Event) -> None:
        await release_run_lease(self._run_lease, run, lost, log=logger)

    def _start_renewal(
        self,
        run: AgentRun,
        lost: asyncio.Event,
        owner_task: asyncio.Task[Any],
        *,
        acquired_at: float,
        execution_finished: asyncio.Event,
        initial_ttl: float | None = None,
    ) -> asyncio.Task[None] | None:
        return start_renewal(
            self._run_lease,
            run,
            lost,
            owner_task,
            acquired_at=acquired_at,
            execution_finished=execution_finished,
            initial_ttl=initial_ttl,
            log=logger,
        )

    def _start_lease_monitor(
        self,
        run: AgentRun,
        cancel_requested: asyncio.Event,
        lost: asyncio.Event,
        owner_task: asyncio.Task[Any],
        *,
        execution_finished: asyncio.Event,
    ) -> asyncio.Task[None] | None:
        return start_lease_monitor(
            self._run_lease,
            run,
            cancel_requested,
            lost,
            owner_task,
            execution_finished=execution_finished,
            log=logger,
        )

    @staticmethod
    def _require_subscriber(left: PrincipalRef, right: PrincipalRef) -> None:
        if left.subscriber_id != right.subscriber_id:
            raise SubscriberMismatchError("Runtime data cannot cross subscribers.")

    @classmethod
    def _require_principal(cls, left: PrincipalRef, right: PrincipalRef) -> None:
        cls._require_subscriber(left, right)
        if left != right:
            raise PrincipalMismatchError("Runtime data cannot cross principals.")


__all__ = [
    "INTERNAL_AGENT_ERROR_CODE",
    "INTERNAL_AGENT_ERROR_MESSAGE",
    "PENDING_ASK_CLEANUP_BATCH_SIZE",
    "AgentRuntime",
    "AskAnswer",
    "PreparedAgentTurn",
    "RuntimeCompactionBoundary",
    "RuntimeConversationSnapshot",
    "RuntimeEvent",
    "TurnBindings",
    "TurnBindingsFactory",
    "TurnRequest",
    "TurnSession",
]
