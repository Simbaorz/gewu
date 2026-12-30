"""Bounded cumulative conversation compaction before the main model call."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator, Sequence
from functools import partial
from typing import Any

from gewu_agent_runtime.builtins.skills import reconcile_skill_state
from gewu_agent_runtime.compaction.contracts import (
    ESTIMATE_SAFETY_RATIO,
    FULL_COMPACT_CAPACITY_MESSAGE,
    IMAGE_ESTIMATE_TOKENS,
    MEMORY_COMPACTION_COMPLETED_CONTENT,
    MEMORY_COMPACTION_STARTED_CONTENT,
    MESSAGE_OVERHEAD_TOKENS,
    SUMMARY_STRUCTURE,
    SUMMARY_SYSTEM_PROMPT,
    TOOL_OVERHEAD_TOKENS,
    CandidateEstimate,
    CompactionBoundary,
    CompactionBudget,
    CompactionLifecycle,
    CompactionModel,
    CompactionModelProvider,
    CompactionOwnershipLostError,
    CompactionPolicy,
    ContextCompactionCapacityExceededError,
    ContextCompactionFailedError,
    ContextLimitExceededError,
    FullCompactResult,
    HeuristicTokenEstimator,
    LiveToolResults,
    PageProjection,
    ScriptedCompactionModel,
    TailScan,
    TokenEstimator,
)
from gewu_agent_runtime.compaction.summarizer import (
    serialize_summary_messages,
    summarize_cumulative,
    summarize_persisted_range,
    turn_groups,
)
from gewu_agent_runtime.context import ConversationContextBuilder, MicroCompactPolicy
from gewu_agent_runtime.context_tokens import ContextTokenEstimator
from gewu_agent_runtime.domain import (
    ConversationCompaction,
    ConversationCompactionCommit,
    ConversationMessage,
    FileStateCache,
    MessageKind,
    NewConversationMessage,
)
from gewu_agent_runtime.engine.events import FullCompactProgress
from gewu_agent_runtime.llm import Message
from gewu_agent_runtime.persistence import RuntimeStore
from gewu_agent_runtime.tools import Tool
from gewu_core.blocking import run_cpu_task


class CompactionService:
    """Apply Micro Compact, estimate the request and atomically Full Compact."""

    _turn_groups = staticmethod(turn_groups)

    def __init__(
        self,
        store: RuntimeStore,
        estimator: TokenEstimator | None = None,
        *,
        keep_recent_tool_results: int = 5,
    ) -> None:
        self._store = store
        self._estimator = estimator
        self._context = ConversationContextBuilder(
            store,
            keep_recent_tool_results=keep_recent_tool_results,
        )

    async def prepare(
        self,
        conversation_id: str,
        *,
        run_id: str,
        request_id: str,
        system_prompt: str,
        current_input_message: Message | None,
        tools: Sequence[Tool],
        policy: CompactionPolicy,
        model: CompactionModel,
        file_state_cache: FileStateCache,
        skill_state: dict[str, Any],
        reserved_context_tokens: int = 0,
        post_compaction_reserved_tokens: int = 0,
        allow_tool_boundaries: bool = False,
        context_window: int | None = None,
        live_messages: Sequence[Message] = (),
    ) -> FullCompactResult:
        result: FullCompactResult | None = None
        async for event in self.prepare_events(
            conversation_id,
            run_id=run_id,
            request_id=request_id,
            system_prompt=system_prompt,
            current_input_message=current_input_message,
            tools=tools,
            policy=policy,
            model=model,
            file_state_cache=file_state_cache,
            skill_state=skill_state,
            reserved_context_tokens=reserved_context_tokens,
            post_compaction_reserved_tokens=post_compaction_reserved_tokens,
            allow_tool_boundaries=allow_tool_boundaries,
            context_window=context_window,
            live_messages=live_messages,
        ):
            if isinstance(event, FullCompactResult):
                result = event
        if result is None:
            raise RuntimeError("Full Compact completed without a result.")
        return result

    async def prepare_events(
        self,
        conversation_id: str,
        *,
        run_id: str,
        request_id: str,
        system_prompt: str,
        current_input_message: Message | None,
        tools: Sequence[Tool],
        policy: CompactionPolicy,
        model: CompactionModel,
        file_state_cache: FileStateCache,
        skill_state: dict[str, Any],
        reserved_context_tokens: int = 0,
        post_compaction_reserved_tokens: int = 0,
        allow_tool_boundaries: bool = False,
        context_window: int | None = None,
        live_messages: Sequence[Message] = (),
    ) -> AsyncGenerator[FullCompactProgress | FullCompactResult, None]:
        context_window = context_window or model.context_window
        estimator: TokenEstimator = self._estimator or ContextTokenEstimator(model.model_name)
        live_results = await run_cpu_task(LiveToolResults.from_messages, live_messages)
        budget = CompactionBudget(
            max_messages=policy.max_history_messages,
            max_pages=policy.max_history_pages,
            wall_time_seconds=policy.wall_time_seconds,
        )
        skip_input_run_id = run_id if current_input_message is not None else ""
        system_message = Message.system(system_prompt.strip()) if system_prompt.strip() else None
        scan = await self._scan_history_tail(
            conversation_id,
            skip_input_run_id=skip_input_run_id,
            system_message=system_message,
            current_input_message=current_input_message,
            tools=tools,
            reserved_context_tokens=reserved_context_tokens,
            model=model,
            policy=policy,
            budget=budget,
            estimator=estimator,
            context_window=context_window,
            live_results=live_results,
        )
        trigger_tokens = context_window * policy.trigger_percent // 100
        hard_limit_tokens = context_window * policy.hard_limit_percent // 100
        if not policy.enabled:
            if not scan.complete:
                raise ContextLimitExceededError(
                    "Conversation context reached the safe model limit while Full Compact is disabled."
                )
            self._reconcile_states(scan.projected, file_state_cache, skill_state)
            yield FullCompactResult(
                messages=scan.candidate,
                history=scan.projected,
                summary=scan.boundary.compaction.summary if scan.boundary.compaction else "",
                estimated_tokens=scan.pre_compaction_tokens,
                context_window=context_window,
            )
            return
        if scan.complete and scan.pre_compaction_tokens < trigger_tokens:
            self._reconcile_states(scan.projected, file_state_cache, skill_state)
            yield FullCompactResult(
                messages=scan.candidate,
                history=scan.projected,
                summary=scan.boundary.compaction.summary if scan.boundary.compaction else "",
                estimated_tokens=scan.pre_compaction_tokens,
                context_window=context_window,
            )
            return

        lifecycle = CompactionLifecycle()
        yield lifecycle.progress("started")
        try:
            result = await self._compact(
                conversation_id,
                run_id=run_id,
                skip_input_run_id=skip_input_run_id,
                request_id=request_id,
                lifecycle=lifecycle,
                scan=scan,
                system_message=system_message,
                current_input_message=current_input_message,
                tools=tools,
                policy=policy,
                model=model,
                file_state_cache=file_state_cache,
                skill_state=skill_state,
                reserved_context_tokens=(
                    reserved_context_tokens + post_compaction_reserved_tokens
                ),
                allow_tool_boundaries=allow_tool_boundaries,
                context_window=context_window,
                budget=budget,
                estimator=estimator,
                live_results=live_results,
            )
        except (
            CompactionOwnershipLostError,
            ContextCompactionCapacityExceededError,
            ContextCompactionFailedError,
        ):
            yield lifecycle.progress("cancelled")
            raise
        except ContextLimitExceededError:
            if not scan.complete or scan.pre_compaction_tokens >= hard_limit_tokens:
                yield lifecycle.progress("cancelled")
                raise
            self._reconcile_states(scan.projected, file_state_cache, skill_state)
            yield lifecycle.progress("cancelled")
            yield FullCompactResult(
                messages=scan.candidate,
                history=scan.projected,
                summary=scan.boundary.compaction.summary if scan.boundary.compaction else "",
                estimated_tokens=scan.pre_compaction_tokens,
                context_window=context_window,
            )
            return
        except Exception as exc:  # noqa: BLE001
            if not scan.complete or scan.pre_compaction_tokens >= hard_limit_tokens:
                yield lifecycle.progress("cancelled")
                raise ContextCompactionFailedError(
                    "Conversation compaction failed near the context limit."
                ) from exc
            yield lifecycle.progress("cancelled")
            yield FullCompactResult(
                messages=scan.candidate,
                history=scan.projected,
                summary=scan.boundary.compaction.summary if scan.boundary.compaction else "",
                estimated_tokens=scan.pre_compaction_tokens,
                context_window=context_window,
            )
            return
        yield lifecycle.progress("completed")
        yield result

    async def _load_boundary(
        self, conversation_id: str, budget: CompactionBudget
    ) -> CompactionBoundary:
        conversation = await budget.run(lambda: self._store.get_conversation(conversation_id))
        if conversation is None:
            raise RuntimeError("Conversation does not exist.")
        expected = conversation.latest_compaction_id
        if not expected:
            return CompactionBoundary()
        compaction = await budget.run(lambda: self._store.get_compaction(conversation_id, expected))
        if compaction is None:
            return CompactionBoundary(expected_compaction_id=expected)
        return CompactionBoundary(
            compaction=compaction,
            expected_compaction_id=expected,
            observed_generation=compaction.generation,
            through_sequence=compaction.through_sequence,
        )

    async def _scan_history_tail(
        self,
        conversation_id: str,
        *,
        skip_input_run_id: str,
        system_message: Message | None,
        current_input_message: Message | None,
        tools: Sequence[Tool],
        reserved_context_tokens: int,
        model: CompactionModel,  # noqa
        policy: CompactionPolicy,
        budget: CompactionBudget,
        estimator: TokenEstimator,
        context_window: int,
        live_results: LiveToolResults,
    ) -> TailScan:
        boundary = await self._load_boundary(conversation_id, budget)
        previous_summary = boundary.compaction.summary if boundary.compaction is not None else ""
        projected: list[ConversationMessage] = []
        estimate = await budget.run(
            lambda: run_cpu_task(
                self._build_candidate_estimate,
                system_message,
                previous_summary,
                (),
                current_input_message,
                skip_input_run_id,
                tools,
                reserved_context_tokens,
                estimator,
            )
        )
        candidate = estimate.messages
        fixed_raw_tokens = estimate.raw_tokens
        history_raw_tokens = 0
        newer_compactable_results = 0
        stop_percent = policy.trigger_percent if policy.enabled else policy.hard_limit_percent
        stop_tokens = context_window * stop_percent // 100
        saturated = estimate.estimated_tokens >= stop_tokens
        before_sequence: int | None = None
        reached_boundary = False  # noqa
        tail_truncated = False
        current_input_loaded = not skip_input_run_id

        while True:
            page_limit = budget.page_limit(policy.history_page_size)
            page = await budget.run(
                partial(
                    self._store.list_recent_messages,
                    conversation_id,
                    limit=page_limit,
                    before_sequence=before_sequence,
                )
            )
            budget.record_messages(len(page))
            if not page:
                reached_boundary = True
                break
            relevant = [value for value in page if value.sequence > boundary.through_sequence]
            keep_recent = (
                policy.micro_compact.keep_recent_tool_results
                if policy.micro_compact is not None
                else self._context.keep_recent_tool_results
            )
            remaining_results = max(
                keep_recent - newer_compactable_results,
                0,
            )
            page_projection = await budget.run(
                partial(
                    run_cpu_task,
                    self._project_history_page,
                    relevant,
                    remaining_results,
                    skip_input_run_id,
                    estimator,
                    live_results,
                    policy.micro_compact,
                )
            )
            newer_compactable_results += page_projection.compactable_result_count
            history_raw_tokens += page_projection.raw_tokens
            if saturated and page_projection.compacted and current_input_loaded:
                tail_truncated = True
            else:
                projected[0:0] = page_projection.compacted
                estimate = await budget.run(
                    lambda: run_cpu_task(
                        self._build_candidate_estimate,
                        system_message,
                        previous_summary,
                        projected,
                        current_input_message,
                        skip_input_run_id,
                        tools,
                        reserved_context_tokens,
                        estimator,
                    )
                )
                candidate = estimate.messages
                saturated = estimate.estimated_tokens >= stop_tokens
            current_input_loaded = current_input_loaded or page_projection.contains_current_input
            first_sequence = page[0].sequence
            if first_sequence <= boundary.through_sequence + 1 or len(page) < page_limit:
                reached_boundary = True
                break
            before_sequence = first_sequence

        pre_tokens = (
            estimate.estimated_tokens
            if reached_boundary and not tail_truncated
            else estimator.apply_safety(fixed_raw_tokens + history_raw_tokens)
            + reserved_context_tokens
        )
        return TailScan(
            boundary=boundary,
            projected=tuple(projected),
            candidate=tuple(candidate),
            pre_compaction_tokens=pre_tokens,
            complete=reached_boundary and not tail_truncated,
        )

    async def _compact(
        self,
        conversation_id: str,
        *,
        run_id: str,
        skip_input_run_id: str,
        request_id: str,
        lifecycle: CompactionLifecycle,
        scan: TailScan,
        system_message: Message | None,
        current_input_message: Message | None,
        tools: Sequence[Tool],
        policy: CompactionPolicy,
        model: CompactionModel,
        file_state_cache: FileStateCache,
        skill_state: dict[str, Any],
        reserved_context_tokens: int,
        allow_tool_boundaries: bool,
        context_window: int,
        budget: CompactionBudget,
        estimator: TokenEstimator,
        live_results: LiveToolResults,
    ) -> FullCompactResult:
        boundary = scan.boundary
        previous_summary = boundary.compaction.summary if boundary.compaction is not None else ""
        target_tokens = context_window * policy.target_percent // 100
        keep_index = await budget.run(
            lambda: run_cpu_task(
                self._select_keep_index,
                scan.projected,
                previous_summary,
                system_message,
                current_input_message,
                skip_input_run_id,
                tools,
                reserved_context_tokens,
                target_tokens,
                estimator,
                allow_tool_boundaries,
            )
        )
        retained = scan.projected[keep_index:]
        advances_boundary = not scan.complete or keep_index > 0
        through_sequence = (
            retained[0].sequence - 1
            if advances_boundary and retained
            else (
                scan.projected[-1].sequence
                if advances_boundary and scan.projected
                else boundary.through_sequence
            )
        )
        if through_sequence <= boundary.through_sequence and not previous_summary:
            raise ContextLimitExceededError(
                "The current input and fixed prompt already exceed the context limit."
            )
        if through_sequence > boundary.through_sequence:
            summary = await summarize_persisted_range(
                self._store,
                conversation_id,
                model,
                previous_summary,
                after_sequence=boundary.through_sequence,
                through_sequence=through_sequence,
                policy=policy,
                budget=budget,
                estimator=estimator,
                live_results=live_results,
                micro_compact_policy=policy.micro_compact,
            )
        else:
            summary = await summarize_cumulative(
                model,
                previous_summary,
                (),
                budget=budget,
                estimator=estimator,
                live_results=live_results,
                summary_max_chars=policy.summary_max_chars,
            )
        post = await budget.run(
            lambda: run_cpu_task(
                self._build_candidate_estimate,
                system_message,
                summary,
                retained,
                current_input_message,
                skip_input_run_id,
                tools,
                reserved_context_tokens,
                estimator,
            )
        )

        input_starts = self._safe_starts(scan.projected, allow_tool_boundaries)
        while post.estimated_tokens > target_tokens:
            next_keep = next((index for index in input_starts if index > keep_index), None)
            if next_keep is None:
                break
            summary = await summarize_cumulative(
                model,
                summary,
                scan.projected[keep_index:next_keep],
                budget=budget,
                estimator=estimator,
                live_results=live_results,
                summary_max_chars=policy.summary_max_chars,
                micro_compact_policy=policy.micro_compact,
            )
            keep_index = next_keep
            retained = scan.projected[keep_index:]
            if retained:
                through_sequence = retained[0].sequence - 1
            elif scan.projected:
                through_sequence = scan.projected[-1].sequence
            post = await budget.run(
                partial(
                    run_cpu_task,
                    self._build_candidate_estimate,
                    system_message,
                    summary,
                    retained,
                    current_input_message,
                    skip_input_run_id,
                    tools,
                    reserved_context_tokens,
                    estimator,
                )
            )

        if post.estimated_tokens > target_tokens and summary:
            summary = await summarize_cumulative(
                model,
                summary,
                (),
                budget=budget,
                estimator=estimator,
                live_results=live_results,
                summary_max_chars=policy.summary_max_chars,
            )
            post = await budget.run(
                lambda: run_cpu_task(
                    self._build_candidate_estimate,
                    system_message,
                    summary,
                    retained,
                    current_input_message,
                    skip_input_run_id,
                    tools,
                    reserved_context_tokens,
                    estimator,
                )
            )

        hard_limit_tokens = context_window * policy.hard_limit_percent // 100
        if post.estimated_tokens >= hard_limit_tokens:
            raise ContextLimitExceededError(
                "The current turn cannot fit after conversation compaction."
            )
        budget.ensure_time()

        file_copy = FileStateCache.from_payload(file_state_cache.to_payload())
        skill_copy = json.loads(json.dumps(skill_state))
        self._reconcile_states(retained, file_copy, skill_copy)
        state_payloads: dict[str, dict[str, Any]] = {}
        delete_state_kinds: list[str] = []
        if file_copy.dirty:
            if file_copy.items():
                state_payloads["file"] = file_copy.to_payload()
            else:
                delete_state_kinds.append("file")
        if skill_copy != skill_state:
            if skill_copy:
                state_payloads["skill"] = skill_copy
            else:
                delete_state_kinds.append("skill")

        compaction = ConversationCompaction(
            compaction_id=lifecycle.compaction_id,
            conversation_id=conversation_id,
            generation=boundary.observed_generation + 1,
            previous_compaction_id=(
                boundary.compaction.compaction_id if boundary.compaction is not None else ""
            ),
            source_from_sequence=(
                boundary.through_sequence + 1
                if through_sequence > boundary.through_sequence
                else None
            ),
            through_sequence=through_sequence,
            summary=summary,
            model_ref=model.model_ref,
            model_name=model.model_name,
            context_window=context_window,
            pre_compaction_tokens=scan.pre_compaction_tokens,
            post_compaction_tokens=post.estimated_tokens,
        )
        commit = ConversationCompactionCommit(
            compaction=compaction,
            expected_previous_id=boundary.expected_compaction_id,
            messages=self._lifecycle_messages(
                run_id=run_id,
                request_id=request_id,
                lifecycle=lifecycle,
            ),
            state_payloads=state_payloads,
            delete_state_kinds=tuple(delete_state_kinds),
        )
        committed = await budget.run(lambda: self._store.commit_compaction_for_run(commit, run_id))
        if not committed:
            raise CompactionOwnershipLostError(
                "Compaction ownership or boundary comparison-and-set was lost."
            )
        file_state_cache.replace_with(file_copy)
        skill_state.clear()
        skill_state.update(skill_copy)
        return FullCompactResult(
            messages=post.messages,
            history=tuple(retained),
            summary=summary,
            estimated_tokens=post.estimated_tokens,
            context_window=context_window,
            compacted=True,
            changed_state_kinds=tuple((*state_payloads.keys(), *delete_state_kinds)),
        )

    @staticmethod
    def _lifecycle_messages(
        *,
        run_id: str,
        request_id: str,
        lifecycle: CompactionLifecycle,
    ) -> tuple[NewConversationMessage, NewConversationMessage]:
        common = {
            "role": "system",
            "kind": "memory_compaction",
            "request_id": request_id,
            "run_id": run_id,
        }
        return (
            NewConversationMessage(
                **common,
                message_id=lifecycle.started_message_id,
                content=MEMORY_COMPACTION_STARTED_CONTENT,
                payload={
                    "phase": "started",
                    "compaction_id": lifecycle.compaction_id,
                    "llm_ignore": True,
                },
                created_at=lifecycle.started_at,
            ),
            NewConversationMessage(
                **common,
                message_id=lifecycle.completed_message_id,
                content=MEMORY_COMPACTION_COMPLETED_CONTENT,
                payload={
                    "phase": "completed",
                    "compaction_id": lifecycle.compaction_id,
                    "llm_ignore": True,
                },
            ),
        )

    def _build_candidate_estimate(
        self,
        system_message: Message | None,
        summary: str,
        history: Sequence[ConversationMessage],
        current_input_message: Message | None,
        skip_input_run_id: str,
        tools: Sequence[Tool],
        reserved_context_tokens: int,
        estimator: TokenEstimator,
    ) -> CandidateEstimate:
        messages = tuple(
            self._context.build_messages(
                system_message,
                summary=summary,
                history=history,
                skip_input_run_id=skip_input_run_id,
                current_input_message=current_input_message,
            )
        )
        raw_tokens = estimator.estimate_raw(messages, tools)
        return CandidateEstimate(
            messages=messages,
            raw_tokens=raw_tokens,
            estimated_tokens=(estimator.apply_safety(raw_tokens) + reserved_context_tokens),
        )

    def _project_history_page(
        self,
        messages: Sequence[ConversationMessage],
        keep_recent_tool_results: int,
        current_run_id: str,
        estimator: TokenEstimator,
        live_results: LiveToolResults,
        micro_compact_policy: MicroCompactPolicy | None = None,
    ) -> PageProjection:
        if micro_compact_policy is not None:
            compacted_messages = self._context.compact_history_messages(
                messages,
                keep_recent_tool_results=keep_recent_tool_results,
                micro_compact_policy=micro_compact_policy,
            )
            compactable_count = self._context.compactable_tool_result_count(
                messages,
                micro_compact_policy=micro_compact_policy,
            )
        else:
            compacted_messages = self._context.compact_history_messages(
                messages,
                keep_recent_tool_results=keep_recent_tool_results,
            )
            compactable_count = self._context.compactable_tool_result_count(messages)
        compacted = live_results.apply(compacted_messages)
        raw_tokens = 0
        for message in compacted:
            if message.kind is MessageKind.INPUT and message.run_id == current_run_id:
                continue
            model_message = self._context.convert_message(message)
            if model_message is not None:
                raw_tokens += estimator.estimate_message_raw(model_message)
        return PageProjection(
            compacted=compacted,
            compactable_result_count=compactable_count,
            contains_current_input=any(
                message.kind is MessageKind.INPUT and message.run_id == current_run_id
                for message in compacted
            ),
            raw_tokens=raw_tokens,
        )

    def _select_keep_index(
        self,
        messages: Sequence[ConversationMessage],
        previous_summary: str,
        system_message: Message | None,
        current_input_message: Message | None,
        skip_input_run_id: str,
        tools: Sequence[Tool],
        reserved_context_tokens: int,
        target_tokens: int,
        estimator: TokenEstimator,
        allow_tool_boundaries: bool = False,
    ) -> int:
        starts = self._safe_starts(messages, allow_tool_boundaries)
        if not starts:
            return 0
        safe_starts = [
            index for index in starts if self._boundary_pairs_are_complete(messages, index)
        ]
        for index in safe_starts:
            candidate = self._context.build_messages(
                system_message,
                summary=previous_summary,
                history=messages[index:],
                skip_input_run_id=skip_input_run_id,
                current_input_message=current_input_message,
            )
            if estimator.estimate(candidate, tools) + reserved_context_tokens <= target_tokens:
                return index
        return safe_starts[-1] if safe_starts else 0

    @staticmethod
    def _input_starts(messages: Sequence[ConversationMessage]) -> list[int]:
        return [
            index for index, message in enumerate(messages) if message.kind is MessageKind.INPUT
        ]

    @classmethod
    def _safe_input_starts(cls, messages: Sequence[ConversationMessage]) -> list[int]:
        return [
            index
            for index in cls._input_starts(messages)
            if cls._boundary_pairs_are_complete(messages, index)
        ]

    @classmethod
    def _safe_starts(
        cls, messages: Sequence[ConversationMessage], allow_tool_boundaries: bool
    ) -> list[int]:
        starts = cls._input_starts(messages)
        if allow_tool_boundaries:
            seen_responses: set[str] = set()
            saw_input = False
            for index, message in enumerate(messages):
                saw_input = saw_input or message.kind is MessageKind.INPUT
                if message.kind is not MessageKind.TOOL_USE:
                    continue
                response = str(message.payload.get("assistant_message_id") or message.message_id)
                # The first batch in a paged tail may have started before that page.
                if response not in seen_responses and (saw_input or seen_responses):
                    starts.append(index)
                seen_responses.add(response)
            if messages:
                starts.append(len(messages))
        return sorted(
            index for index in set(starts) if cls._boundary_pairs_are_complete(messages, index)
        )

    @classmethod
    def _boundary_pairs_are_complete(
        cls,
        messages: Sequence[ConversationMessage],
        index: int,
    ) -> bool:
        return cls._tool_call_ids(messages[:index]).isdisjoint(cls._tool_call_ids(messages[index:]))

    @staticmethod
    def _tool_call_ids(messages: Sequence[ConversationMessage]) -> set[str]:
        values: set[str] = set()
        for message in messages:
            if message.kind not in {MessageKind.TOOL_USE, MessageKind.TOOL_RESULT}:
                continue
            value = message.payload.get("tool_call_id")
            if isinstance(value, str) and value:
                values.add(value)
            response_id = message.payload.get("assistant_message_id")
            if isinstance(response_id, str) and response_id:
                values.add(f"assistant:{response_id}")
        return values

    @staticmethod
    def _serialize_summary_messages(
        messages: Sequence[ConversationMessage],
        *,
        live_results: LiveToolResults | None = None,
    ) -> str:
        return serialize_summary_messages(messages, live_results=live_results)

    @staticmethod
    def _reconcile_states(
        messages: Sequence[ConversationMessage],
        file_state_cache: FileStateCache,
        skill_state: dict[str, Any],
    ) -> None:
        ConversationContextBuilder.reconcile_file_state(messages, file_state_cache)
        reconcile_skill_state(messages, skill_state)


__all__ = [
    "ESTIMATE_SAFETY_RATIO",
    "FULL_COMPACT_CAPACITY_MESSAGE",
    "IMAGE_ESTIMATE_TOKENS",
    "MEMORY_COMPACTION_COMPLETED_CONTENT",
    "MEMORY_COMPACTION_STARTED_CONTENT",
    "MESSAGE_OVERHEAD_TOKENS",
    "SUMMARY_STRUCTURE",
    "SUMMARY_SYSTEM_PROMPT",
    "TOOL_OVERHEAD_TOKENS",
    "CompactionModel",
    "CompactionModelProvider",
    "CompactionOwnershipLostError",
    "CompactionPolicy",
    "CompactionService",
    "ContextCompactionCapacityExceededError",
    "ContextCompactionFailedError",
    "ContextLimitExceededError",
    "FullCompactProgress",
    "FullCompactResult",
    "HeuristicTokenEstimator",
    "ScriptedCompactionModel",
    "TokenEstimator",
]
