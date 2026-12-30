"""Per-turn context preparation and in-execution maintenance."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, Sequence
from contextlib import AsyncExitStack, aclosing
from copy import deepcopy
from typing import Any

from gewu_agent_runtime.builtins.skills import (
    SkillRegistry,
    SkillTurnPreparation,
    bind_skill_tool,
    prepare_required_skill,
    prepare_skill_turn,
    record_skill_invocation,
)
from gewu_agent_runtime.compaction import CompactionPolicy, CompactionService, FullCompactResult
from gewu_agent_runtime.context import ConversationContextBuilder, MicroCompactPolicy
from gewu_agent_runtime.context_tokens import ContextTokenEstimator
from gewu_agent_runtime.domain import (
    AgentRun,
    ConversationMessage,
    ConversationState,
    FileStateCache,
    MessageKind,
    NewConversationMessage,
)
from gewu_agent_runtime.engine.events import FullCompactProgress
from gewu_agent_runtime.invocation import (
    InvocationTarget,
    InvocationTargetKind,
    input_content_with_subagent_selection,
)
from gewu_agent_runtime.llm import (
    ChatModel,
    ContentPartType,
    Message,
    MessageRole,
    PreparedModelRequest,
)
from gewu_agent_runtime.media import AttachmentRef, ImagePayloadManager
from gewu_agent_runtime.persistence import ConcurrentWriteError, RuntimeStore
from gewu_agent_runtime.runtime.contracts import ImageAnalysisProgress, TurnBindings
from gewu_agent_runtime.runtime.errors import SafeExecutionError
from gewu_agent_runtime.runtime.event_writer import (
    FILE_STATE,
    SKILL_STATE,
    RuntimeEventWriter,
    _dict,
    _new_meta_message,
)
from gewu_agent_runtime.tools import ToolResult, ToolSet
from gewu_core.ids import new_id


class TurnContext:
    """Own one turn's working context and state revisions."""

    def __init__(
        self,
        *,
        run: AgentRun,
        bindings: TurnBindings,
        store: RuntimeStore,
        events: RuntimeEventWriter,
        history: ConversationContextBuilder,
        compaction: CompactionService,
        image_payload_manager: ImagePayloadManager,
    ) -> None:
        self._run = run
        self._bindings = bindings
        self._store = store
        self._events = events
        self._history = history
        self._compaction = compaction
        self._image_payload_manager = image_payload_manager
        self._first_model_request = True
        self._append_input = False
        self.registry: ToolSet
        self.messages: list[Message]
        self.file_state_cache: FileStateCache
        self.file_state: ConversationState | None
        self.skill_state: ConversationState | None
        self.skill_payload: dict[str, Any]
        self.current_input_message: Message | None
        self.scene_context_bytes = 0
        self._skill_registry: SkillRegistry | None = None
        self._ask_preparation: SkillTurnPreparation | None = None
        self._ask_scene_asset_key: str | None = None

    def _effective_micro_compact_policy(self) -> MicroCompactPolicy | None:
        bindings = self._bindings
        if bindings.micro_compact_policy is not None:
            return bindings.micro_compact_policy
        if bindings.compaction_policy is not None:
            return bindings.compaction_policy.micro_compact
        return None

    def _effective_compaction_policy(self) -> CompactionPolicy | None:
        policy = self._bindings.compaction_policy
        if policy is None:
            return None
        micro = self._effective_micro_compact_policy()
        if micro is not None and policy.micro_compact != micro:
            return policy.model_copy(update={"micro_compact": micro})
        return policy

    @property
    def active_scene_asset_key(self) -> str:
        if not self.scene_context_bytes:
            return ""
        scene_context = _dict(self.skill_payload.get("scene_context"))
        return str(scene_context.get("asset_key") or "")

    async def prepare_ask_resources(self, scene_asset_key: str) -> None:
        """Validate the resources used to ask this question before consuming its answer."""

        self._ask_scene_asset_key = scene_asset_key
        target = _invocation_target(self._run.input_snapshot.get("invocation_target"))
        if target is not None and target.kind is InvocationTargetKind.SUBAGENT:
            delegate = self._bindings.tool_set.get("delegate_agent")
            keys = (
                delegate.input_schema.get("properties", {}).get("agent_key", {}).get("enum", [])
                if delegate is not None
                else []
            )
            if target.resource_id not in keys:
                raise SafeExecutionError(
                    code="subagent_unavailable",
                    message="The selected subagent is no longer available.",
                )
        if scene_asset_key or (target is not None and target.kind is InvocationTargetKind.SKILL):
            await self._load_skill_state()
            self._ask_preparation = await self._prepare_resources(
                resume=True, require_available_scene=bool(scene_asset_key)
            )

    async def _load_skill_state(self) -> None:
        self.skill_state = await self._events.get_state(self._run.conversation_id, SKILL_STATE)
        self.skill_payload = _dict(self.skill_state.payload) if self.skill_state is not None else {}

    async def prepare(
        self,
        turn_stack: AsyncExitStack,
        *,
        append_input: bool,
        attachments: Sequence[AttachmentRef],
    ) -> AsyncGenerator[FullCompactProgress | ImageAnalysisProgress, None]:
        """Prepare input, workflows, images and the initial model context."""

        run, bindings = self._run, self._bindings
        self._append_input = append_input
        skill_registry: SkillRegistry | None = None
        self.current_input_message = None
        target = _invocation_target(run.input_snapshot.get("invocation_target"))
        selection = {}
        if append_input and target is not None and target.kind is InvocationTargetKind.SUBAGENT:
            delegate = bindings.tool_set.get("delegate_agent")
            keys = (
                delegate.input_schema.get("properties", {}).get("agent_key", {}).get("enum", [])
                if delegate is not None
                else []
            )
            if target.resource_id not in keys:
                raise SafeExecutionError(
                    code="subagent_unavailable",
                    message="The selected subagent is no longer available.",
                )
            selection = {"agent_key": target.resource_id}
        preparation = self._ask_preparation
        if preparation is None:
            await self._load_skill_state()
            preparation = await self._prepare_resources(resume=not append_input)
        skill_registry = preparation.registry
        self._skill_registry = skill_registry
        self.scene_context_bytes = preparation.scene_context_bytes
        if append_input:
            input_metadata = dict(preparation.input_metadata)
            input_metadata.pop("subagent_selection", None)
            if selection:
                input_metadata["subagent_selection"] = selection
            input_values: dict[str, Any] = {
                "role": MessageRole.USER,
                "kind": MessageKind.INPUT,
                "content": str(run.input_snapshot.get("content") or ""),
                "payload": {
                    **input_metadata,
                    **(
                        {"attachments": [value.to_message_payload() for value in attachments]}
                        if attachments
                        else {}
                    ),
                },
                "run_id": run.run_id,
                "request_id": run.request_id,
            }
            input_message_id = run.input_snapshot.get("input_message_id")
            if isinstance(input_message_id, str) and input_message_id:
                input_values["message_id"] = input_message_id
            input_message = NewConversationMessage.model_validate(input_values)
            prepared_messages = tuple(
                value.model_copy(update={"run_id": run.run_id, "request_id": run.request_id})
                for value in (
                    input_message,
                    *(_new_meta_message(value) for value in preparation.messages),
                )
            )
            persisted_input = await self._store.append_messages_for_run(
                run.run_id,
                prepared_messages,
            )
            if persisted_input is None:
                raise ConcurrentWriteError("Run ownership was lost before input persistence.")
            self.skill_payload = preparation.state
            if preparation.state_dirty:
                self.skill_state = await self._events.persist_skill_state(
                    run,
                    self.skill_payload,
                    self.skill_state,
                )
            if preparation.input_metadata.get("llm_ignore") is not True:  # noqa
                raw_content = str(run.input_snapshot.get("content") or "")
                content = input_content_with_subagent_selection(raw_content, input_metadata)
                if attachments:
                    if bindings.attachment_loader is None:
                        raise RuntimeError("Chat attachment loader is not configured.")
                    if bindings.image_analyzer is not None:
                        analysis_id = new_id()
                        analysis_message_id = new_id()
                        attachment_ids = tuple(value.attachment_id for value in attachments)
                        image_count = len(attachments)
                        yield ImageAnalysisProgress(
                            analysis_id=analysis_id,
                            message_id=analysis_message_id,
                            phase="started",
                            attachment_ids=attachment_ids,
                            image_count=image_count,
                            content=f"正在识别 {image_count} 张图片内容…",
                        )
                        try:
                            async with self._image_payload_manager.prepare(
                                "",
                                attachments,
                                bindings.attachment_loader,
                            ) as encoded_message:
                                image_parts = tuple(
                                    part
                                    for part in encoded_message.content_parts
                                    if part.part_type is ContentPartType.IMAGE
                                )
                                prepared_analysis = (
                                    await bindings.image_analyzer.analyze_attachments(
                                        user_content=raw_content,
                                        attachments=attachments,
                                        image_parts=image_parts,
                                    )
                                )
                            display_content = (
                                prepared_analysis.display_content
                                or f"已识别 {image_count} 张图片内容"
                            )
                            analysis_message = NewConversationMessage(
                                message_id=analysis_message_id,
                                role=MessageRole.SYSTEM,
                                kind=MessageKind.IMAGE_ANALYSIS,
                                content=display_content,
                                payload={
                                    **prepared_analysis.payload,
                                    "analysis_id": analysis_id,
                                    "phase": "completed",
                                    "attachment_ids": list(attachment_ids),
                                    "image_count": image_count,
                                    "analysis": prepared_analysis.analysis,
                                    "model_text": prepared_analysis.model_text,
                                },
                                run_id=run.run_id,
                                request_id=run.request_id,
                            )
                            persisted_analysis = await self._store.append_messages_for_run(
                                run.run_id,
                                (analysis_message,),
                            )
                            if persisted_analysis is None:
                                raise ConcurrentWriteError(
                                    "Run ownership was lost before image analysis persistence."
                                )
                        except asyncio.CancelledError:
                            yield ImageAnalysisProgress(
                                analysis_id=analysis_id,
                                message_id=analysis_message_id,
                                phase="cancelled",
                                attachment_ids=attachment_ids,
                                image_count=image_count,
                                content="已取消图片识别",
                            )
                            raise
                        except Exception:
                            yield ImageAnalysisProgress(
                                analysis_id=analysis_id,
                                message_id=analysis_message_id,
                                phase="failed",
                                attachment_ids=attachment_ids,
                                image_count=image_count,
                                content="图片内容识别失败",
                            )
                            raise
                        yield ImageAnalysisProgress(
                            analysis_id=analysis_id,
                            message_id=analysis_message_id,
                            phase="completed",
                            attachment_ids=attachment_ids,
                            image_count=image_count,
                            content=display_content,
                            analysis=prepared_analysis.analysis,
                        )
                        placeholders = ConversationContextBuilder._attachment_placeholders(
                            [value.to_message_payload() for value in attachments]
                        )
                        base_input_text = "\n\n".join(
                            part for part in (raw_content, *placeholders) if part
                        )
                        self.current_input_message = Message.user(
                            input_content_with_subagent_selection(base_input_text, input_metadata)
                        )
                    else:
                        self.current_input_message = await turn_stack.enter_async_context(
                            self._image_payload_manager.prepare(
                                content,
                                attachments,
                                bindings.attachment_loader,
                            )
                        )
                else:
                    self.current_input_message = Message.user(content)
        else:
            await self._persist_preparation(preparation)
        self.registry = bind_skill_tool(
            bindings.tool_set,
            skill_registry,
            runtime_variables=bindings.skill_runtime_variables,
        )
        self.file_state = await self._events.get_state(run.conversation_id, FILE_STATE)
        self.file_state_cache = (
            FileStateCache.from_payload(self.file_state.payload)
            if self.file_state is not None
            else FileStateCache()
        )
        compact_result: FullCompactResult | None = None
        compaction_policy = self._effective_compaction_policy()
        if (
            append_input
            and compaction_policy is not None
            and compaction_policy.enabled
            and (
                bindings.compaction_model is not None
                or bindings.compaction_model_provider is not None
            )
        ):
            compaction_model = bindings.compaction_model
            if compaction_model is None:
                assert bindings.compaction_model_provider is not None
                compaction_model = await bindings.compaction_model_provider.resolve()
            skill_before_compaction = deepcopy(self.skill_payload)
            post_compaction_reserve = await self._estimate_restorable_resource_tokens(
                compaction_model.model_name
            )
            async for compact_event in self._compaction.prepare_events(
                run.conversation_id,
                run_id=run.run_id,
                request_id=run.request_id,
                system_prompt=bindings.prompt.full,
                current_input_message=self.current_input_message,
                tools=self.registry.all(),
                policy=compaction_policy,
                model=compaction_model,
                file_state_cache=self.file_state_cache,
                skill_state=self.skill_payload,
                post_compaction_reserved_tokens=post_compaction_reserve,
            ):
                if isinstance(compact_event, FullCompactProgress):
                    yield compact_event
                else:
                    compact_result = compact_event
            if compact_result is None:
                raise RuntimeError("Full Compact completed without a result.")
            if compact_result.compacted:
                await self._events.invalidate_cached_states(
                    run.conversation_id,
                    compact_result.changed_state_kinds,
                )
                self.file_state = await self._store.get_state(run.conversation_id, FILE_STATE)
                self.skill_state = await self._store.get_state(run.conversation_id, SKILL_STATE)
            elif self.skill_payload != skill_before_compaction:
                self.skill_state = await self._events.persist_skill_state(
                    run,
                    self.skill_payload,
                    self.skill_state,
                )
        self.messages = await self._restore_resources(
            preserve_current_input=append_input, compact_result=compact_result
        )
        self.file_state = await self._events.persist_file_state(
            run, self.file_state_cache, self.file_state
        )

    async def _prepare_resources(
        self, *, resume: bool, require_available_scene: bool = False
    ) -> SkillTurnPreparation:
        run, bindings = self._run, self._bindings
        return await prepare_skill_turn(
            metadata=_dict(run.input_snapshot.get("metadata")),
            invocation_target=_invocation_target(run.input_snapshot.get("invocation_target")),
            tool_context=bindings.tool_runtime.create_context(
                conversation_id=run.conversation_id, run_id=run.run_id, workspace=bindings.workspace
            ),
            skill_catalog=bindings.skill_catalog,
            scene_catalog=bindings.scene_catalog,
            persisted_state=self.skill_payload,
            max_visible_skills=bindings.max_visible_skills,
            max_skill_listing_bytes=bindings.max_skill_listing_bytes,
            runtime_variables=bindings.skill_runtime_variables,
            default_scene_asset_key=bindings.default_scene_asset_key,
            run_id=run.run_id,
            resume=resume,
            resume_scene_asset_key=self._ask_scene_asset_key,
            require_available_scene=require_available_scene,
            loaded_registry=self._skill_registry,
        )

    async def _persist_preparation(
        self, preparation: SkillTurnPreparation
    ) -> tuple[ConversationMessage, ...]:
        run = self._run
        persisted: tuple[ConversationMessage, ...] = ()
        if preparation.messages:
            appended = await self._store.append_messages_for_run(
                run.run_id,
                tuple(
                    _new_meta_message(value).model_copy(
                        update={"run_id": run.run_id, "request_id": run.request_id}
                    )
                    for value in preparation.messages
                ),
            )
            if appended is None:
                raise ConcurrentWriteError("Run ownership was lost before resource persistence.")
            persisted = tuple(appended)
        self.skill_payload = preparation.state
        if preparation.state_dirty:
            self.skill_state = await self._events.persist_skill_state(
                run, self.skill_payload, self.skill_state
            )
        return persisted

    async def _restore_resources(
        self, *, preserve_current_input: bool, compact_result: FullCompactResult | None = None
    ) -> list[Message]:
        run, bindings = self._run, self._bindings
        preparation = await self._prepare_resources(resume=True)
        self.scene_context_bytes = preparation.scene_context_bytes
        appended = await self._persist_preparation(preparation)
        if bindings.required_skill is not None:
            appended += await self._persist_preparation(
                prepare_required_skill(
                    bindings.required_skill,
                    tool_context=bindings.tool_runtime.create_context(
                        conversation_id=run.conversation_id,
                        run_id=run.run_id,
                        workspace=bindings.workspace,
                    ),
                    persisted_state=self.skill_payload,
                    runtime_variables=bindings.skill_runtime_variables,
                )
            )
        scene_context = _dict(self.skill_payload.get("scene_context"))
        scene_context_id = str(scene_context.get("id") or "") if self.scene_context_bytes else ""
        if compact_result is not None:
            return self._history.build_messages(
                (
                    Message.system(bindings.prompt.full.strip())
                    if bindings.prompt.full.strip()
                    else None
                ),
                summary=compact_result.summary,
                history=(*compact_result.history, *appended),
                skip_input_run_id=run.run_id if preserve_current_input else "",
                current_input_message=(
                    self.current_input_message if preserve_current_input else None
                ),
                include_required_skill=bindings.required_skill is not None,
                active_scene_context_id=scene_context_id,
            )
        return await self._history.build(
            run.conversation_id,
            system_prompt=bindings.prompt.full,
            file_state_cache=self.file_state_cache,
            skip_input_run_id=run.run_id if preserve_current_input else "",
            current_input_message=self.current_input_message if preserve_current_input else None,
            include_required_skill=bindings.required_skill is not None,
            active_scene_context_id=scene_context_id,
            micro_compact_policy=self._effective_micro_compact_policy(),
        )

    async def maintain(
        self,
        live_messages: list[Message],
        prepared: PreparedModelRequest,
        model: ChatModel,
        estimated_tokens: int,
    ) -> AsyncGenerator[FullCompactProgress, None]:
        run, bindings = self._run, self._bindings
        append_input = self._append_input
        preserve_current_input = self._first_model_request and append_input
        self._first_model_request = False
        policy = self._effective_compaction_policy()
        if (
            policy is None
            or not policy.enabled
            or estimated_tokens < model.context_window * policy.trigger_percent // 100
            or (bindings.compaction_model is None and bindings.compaction_model_provider is None)
        ):
            return
        summary_model = bindings.compaction_model
        if summary_model is None:
            assert bindings.compaction_model_provider is not None
            summary_model = await bindings.compaction_model_provider.resolve()
        # Transient messages (e.g. MCP image user messages) have already been admitted and
        # budgeted by the request context. Keep them in this request without re-appending
        # rewritten TOOL/ASSISTANT history rows or already-persisted turn input images.
        transient_messages = tuple(
            message
            for message in prepared.messages
            if message.role not in {MessageRole.TOOL, MessageRole.ASSISTANT}
            and message not in live_messages
            and message != self.current_input_message
        )
        transient_reserve = (
            await ContextTokenEstimator(model.model_name).estimate_async(transient_messages)
            if transient_messages
            else 0
        )
        post_compaction_reserve = await self._estimate_restorable_resource_tokens(model.model_name)
        before_skill = deepcopy(self.skill_payload)
        compact_result = None  # noqa
        async with aclosing(
            self._compaction.prepare_events(
                run.conversation_id,
                run_id=run.run_id,
                request_id=run.request_id,
                system_prompt=bindings.prompt.full,
                current_input_message=(
                    self.current_input_message if preserve_current_input else None
                ),
                tools=self.registry.all(),
                policy=policy,
                model=summary_model,
                file_state_cache=self.file_state_cache,
                skill_state=self.skill_payload,
                reserved_context_tokens=transient_reserve,
                post_compaction_reserved_tokens=post_compaction_reserve,
                allow_tool_boundaries=not preserve_current_input,
                context_window=model.context_window,
                live_messages=prepared.messages,
            )
        ) as maintenance:
            async for compact_event in maintenance:  # noqa
                if isinstance(compact_event, FullCompactProgress):
                    yield compact_event
                else:
                    compact_result = compact_event  # noqa
        if compact_result is None:
            raise RuntimeError("Full Compact completed without a result.")
        if compact_result.compacted:
            await self._events.invalidate_cached_states(
                run.conversation_id, compact_result.changed_state_kinds
            )
            self.file_state = await self._store.get_state(run.conversation_id, FILE_STATE)
            self.skill_state = await self._store.get_state(run.conversation_id, SKILL_STATE)
        else:
            self.file_state = await self._events.persist_file_state(
                run, self.file_state_cache, self.file_state
            )
            if self.skill_payload != before_skill:
                self.skill_state = await self._events.persist_skill_state(
                    run, self.skill_payload, self.skill_state
                )
        rebuilt = await self._restore_resources(
            preserve_current_input=preserve_current_input, compact_result=compact_result
        )
        actual = _restore_live_tool_results(rebuilt, prepared.messages)
        live_messages[:] = _restore_live_tool_results(rebuilt, live_messages)
        prepared.messages = (
            *actual,
            *(message for message in transient_messages if message not in actual),
        )

    async def _estimate_restorable_resource_tokens(self, model_name: str) -> int:
        tokens = 0
        if self.scene_context_bytes > 0:
            # Conservative token estimate from UTF-8 byte length (~3 bytes/token + overhead).
            tokens += (self.scene_context_bytes + 2) // 3 + 64
        if self._bindings.required_skill is not None:
            tokens += await ContextTokenEstimator(model_name).estimate_async(
                (Message.user(self._bindings.required_skill.content),)
            )
        return tokens

    async def persist_file_state(self) -> None:
        self.file_state = await self._events.persist_file_state(
            self._run, self.file_state_cache, self.file_state
        )

    async def record_tool_result(self, result: ToolResult) -> None:
        invocation = result.extra.get("skill_invocation")
        if isinstance(invocation, dict) and record_skill_invocation(self.skill_payload, invocation):
            self.skill_state = await self._events.persist_skill_state(
                self._run, self.skill_payload, self.skill_state
            )


def _restore_live_tool_results(
    rebuilt: Sequence[Message], live: Sequence[Message]
) -> list[Message]:
    results = {
        message.tool_call_id: message for message in live if message.role is MessageRole.TOOL
    }
    restored = []
    for message in rebuilt:
        if message.role is MessageRole.TOOL and message.tool_call_id in results:
            try:
                payload = json.loads(message.content)
            except ValueError:
                payload = None
            if not isinstance(payload, dict) or payload.get("cleared") is not True:
                message = results[message.tool_call_id]
        restored.append(message)
    return restored


def _invocation_target(value: object) -> InvocationTarget | None:
    if not isinstance(value, dict):
        return None
    return InvocationTarget.model_validate(value)
