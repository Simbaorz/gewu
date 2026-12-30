"""Pure model to tool execution loop."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import aclosing, asynccontextmanager

from gewu_agent_runtime.context_tokens import (
    DEFAULT_CONTEXT_HARD_LIMIT_PERCENT,
    ContextTokenEstimator,
)
from gewu_agent_runtime.engine.events import (
    AgentEvent,
    AskRequested,
    AssistantDelta,
    AssistantFinal,
    AssistantIntermediate,
    ExecutionError,
    ExecutionRequest,
    FullCompactProgress,
    ToolResultEvent,
    ToolUse,
)
from gewu_agent_runtime.engine.timing import RunTimingRecorder
from gewu_agent_runtime.llm import (
    ChatModel,
    ChatModelProvider,
    ContentPart,
    ContentPartType,
    Message,
    MessageRole,
    ModelRequestContext,
    ModelTool,
    ModelTraceSink,
    PreparedModelRequest,
    ToolCall,
)
from gewu_agent_runtime.tools import (
    AskSuspension,
    ToolError,
    ToolExecutor,
    ToolResult,
    ToolResultMode,
)
from gewu_core.ids import new_id

logger = logging.getLogger(__name__)
type ContextMaintenance = Callable[
    [list[Message], PreparedModelRequest, ChatModel, int], AsyncGenerator[FullCompactProgress, None]
]
_REDACTED_TOOL_RESULT = json.dumps(
    {"redacted": "sensitive tool result"},
    separators=(",", ":"),
)


class AgentEngine:
    """Run a model/tool loop without persistence, authorization, or transport."""

    def __init__(
        self,
        *,
        model: ChatModel | None = None,
        model_provider: ChatModelProvider | None = None,
        tool_executor: ToolExecutor,
        model_trace_sink: ModelTraceSink | None = None,
        model_request_context: ModelRequestContext | None = None,
        context_maintenance: ContextMaintenance | None = None,
        context_hard_limit_percent: int = DEFAULT_CONTEXT_HARD_LIMIT_PERCENT,
        timing_recorder: RunTimingRecorder | None = None,
    ) -> None:
        """Initialize one turn-bound engine."""

        if (model is None) == (model_provider is None):
            raise ValueError("Exactly one of model or model_provider is required.")
        if not 1 <= context_hard_limit_percent <= 100:
            raise ValueError("context_hard_limit_percent must be between 1 and 100.")
        self._model = model
        self._model_provider = model_provider
        self._tools = tool_executor
        self._model_trace_sink = model_trace_sink
        self._model_request_context = model_request_context
        self._context_maintenance = context_maintenance
        self._context_hard_limit_percent = context_hard_limit_percent
        self._timing = timing_recorder

    async def execute(
        self, request: ExecutionRequest
    ) -> AsyncGenerator[AgentEvent | FullCompactProgress, None]:
        """Execute until a final response, failure, or ask suspension."""

        try:
            async with aclosing(self._execute(request)) as events:
                async for event in events:
                    yield event
        finally:
            if self._model_request_context is not None:
                await self._model_request_context.aclose()

    @asynccontextmanager
    async def _prepare_request(
        self, messages: Sequence[Message], tools: Sequence[ModelTool]
    ) -> AsyncIterator[PreparedModelRequest]:
        if self._model_request_context is None:
            yield PreparedModelRequest(messages=messages)
        else:
            async with self._model_request_context.prepare(messages, tools) as prepared:
                yield prepared

    async def _execute(
        self, request: ExecutionRequest
    ) -> AsyncGenerator[AgentEvent | FullCompactProgress, None]:
        messages = list(request.messages)
        for _ in range(request.max_iterations):
            message_id = new_id()
            text_parts: list[str] = []
            has_visible_text = False
            tool_calls: list[ToolCall] = []
            async with self._prepare_request(messages, request.tools) as prepared:
                model = (
                    self._model
                    if self._model is not None
                    else await self._resolve_model(prepared.messages, request.tools)
                )
                if _messages_have_images(prepared.messages) and not model.support_vision:
                    yield ExecutionError(
                        code="vision_unsupported", message="当前模型不支持图片输入。"
                    )
                    return
                model_name = model.model_name or "unknown"
                estimated_tokens = await ContextTokenEstimator(model_name).estimate_async(
                    prepared.messages, request.tools
                )
                if self._context_maintenance is not None:
                    original_messages = prepared.messages
                    compaction_start = self._timing.now() if self._timing is not None else 0.0
                    compaction_triggered = False
                    try:
                        async with aclosing(
                            self._context_maintenance(messages, prepared, model, estimated_tokens)
                        ) as maintenance:
                            async for progress in maintenance:
                                compaction_triggered = True
                                yield progress
                    finally:
                        if self._timing is not None and (
                            compaction_triggered or prepared.messages is not original_messages
                        ):
                            self._timing.add_compaction_ms(
                                self._timing.elapsed_ms(compaction_start)
                            )
                    if prepared.messages is not original_messages:
                        estimated_tokens = await ContextTokenEstimator(model_name).estimate_async(
                            prepared.messages, request.tools
                        )
                hard_limit = model.context_window * self._context_hard_limit_percent // 100
                if estimated_tokens >= hard_limit:
                    yield ExecutionError(
                        code="context_limit_exceeded",
                        message="Conversation context cannot fit within the safe model limit.",
                    )
                    return
                await self._trace_request(model, prepared.messages, request.tools)
                llm_start = self._timing.now() if self._timing is not None else 0.0
                try:
                    async for chunk in model.stream_chat(prepared.messages, request.tools):
                        input_tokens = chunk.usage.get("input_tokens", 0)
                        if input_tokens > 0:
                            logger.info(
                                "LLM input token observation. model_ref=%s provider=%s model=%s "
                                "estimated_tokens=%s input_tokens=%s error_ratio=%.6f",
                                model.model_ref,
                                model.provider,
                                model_name,
                                estimated_tokens,
                                input_tokens,
                                (estimated_tokens - input_tokens) / input_tokens,
                            )
                        if chunk.content_delta:
                            text_parts.append(chunk.content_delta)
                            if not has_visible_text and chunk.content_delta.strip():
                                has_visible_text = True
                            if has_visible_text:
                                if self._timing is not None:
                                    self._timing.mark_first_output()
                                yield AssistantDelta(
                                    message_id=message_id, content=chunk.content_delta
                                )
                        tool_calls.extend(chunk.tool_calls)
                finally:
                    if self._timing is not None:
                        self._timing.record_llm_call(self._timing.elapsed_ms(llm_start))
                prepared.completed = bool(tool_calls or has_visible_text)

            assistant_text = "".join(text_parts)
            if tool_calls:
                yield AssistantIntermediate(message_id=message_id, content=assistant_text)
                messages.append(Message.assistant(assistant_text, tool_calls))
                async for event in self._execute_tools(
                    messages,
                    tool_calls,
                    assistant_text,
                    request.tools,
                    assistant_message_id=message_id,
                ):
                    yield event
                    if isinstance(event, AskRequested):
                        return
                continue
            if not assistant_text.strip():
                yield ExecutionError(
                    code="empty_response", message="LLM returned an empty response."
                )
                return
            if self._timing is not None:
                self._timing.mark_first_output()
            yield AssistantFinal(message_id=message_id, content=assistant_text)
            return
        yield ExecutionError(
            code="iteration_limit", message="Agent loop reached max LLM iterations."
        )

    async def _resolve_model(
        self,
        messages: Sequence[Message],
        tools: Sequence[ModelTool],
    ) -> ChatModel:
        if self._model_provider is None:
            raise RuntimeError("Chat model provider is not configured.")
        return await self._model_provider.resolve(messages, tools)

    async def _trace_request(
        self,
        model: ChatModel,
        messages: Sequence[Message],
        tools: Sequence[ModelTool],
    ) -> None:
        if self._model_trace_sink is None:
            return
        trace_request = getattr(model, "trace_request", None)
        if not callable(trace_request):
            return
        try:
            trace_messages = _redact_sensitive_tool_results(messages, tools)
            await self._model_trace_sink.write(trace_request(trace_messages, tools))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Failed to write model request trace snapshot exception_type=%s",
                type(exc).__name__,
            )

    async def _execute_tools(
        self,
        messages: list[Message],
        calls: Sequence[ToolCall],
        assistant_text: str,
        tools: Sequence[ModelTool],
        *,
        assistant_message_id: str,
    ) -> AsyncIterator[AgentEvent]:
        extra_messages: list[Message] = []
        for call in calls:
            tool_use = ToolUse(
                call=call,
                assistant_text=assistant_text if assistant_text.strip() else "",
                assistant_message_id=assistant_message_id,
            )
            if self._timing is not None:
                self._timing.mark_first_output()
            yield tool_use
            tool_start = self._timing.now() if self._timing is not None else 0.0
            suspended = False
            try:
                result = await self._tools.execute(call, tool_message_id=tool_use.message_id)
                suspended = result.mode is ToolResultMode.SUSPENDED and isinstance(
                    result.output, AskSuspension
                )
            finally:
                if self._timing is not None and not suspended:
                    self._timing.record_tool_call(self._timing.elapsed_ms(tool_start))
            if result.mode is ToolResultMode.SUSPENDED:
                if not isinstance(result.output, AskSuspension):
                    result = ToolResult(
                        output=ToolError(error="Suspended tool returned invalid output."),
                        is_error=True,
                    )
                else:
                    yield AskRequested(
                        call=call,
                        ask_id=result.output.ask_id,
                        questions=result.output.questions,
                        timeout_seconds=result.output.timeout_seconds,
                    )
                    return
            yield ToolResultEvent(call=call, result=result)
            messages.append(
                Message.tool(
                    call.tool_call_id,
                    json.dumps(result.output_payload(), ensure_ascii=False),
                    trace_result=_tool_result_trace_enabled(call.name, tools),
                )
            )
            if result.new_messages:
                extra_messages.extend(_extra_message(item) for item in result.new_messages)
        # A provider tool-call batch must be followed by all of its results before hints.
        if extra_messages:
            messages[:] = _normalize_messages([*messages, *extra_messages])


def _messages_have_images(messages: Sequence[Message]) -> bool:
    return any(
        any(part.part_type is ContentPartType.IMAGE for part in message.content_parts)
        for message in messages
    )


def _redact_sensitive_tool_results(
    messages: Sequence[Message],
    tools: Sequence[ModelTool],
) -> tuple[Message, ...]:
    trace_result_by_name = {tool.name: bool(getattr(tool, "trace_result", True)) for tool in tools}
    sensitive_call_ids = {
        call.tool_call_id
        for message in messages
        for call in message.tool_calls
        if not trace_result_by_name.get(call.name, True)
    }
    sensitive_call_ids.update(
        message.tool_call_id
        for message in messages
        if message.role is MessageRole.TOOL and not message.trace_result
    )
    return tuple(
        (
            message.model_copy(update={"content": _REDACTED_TOOL_RESULT})
            if message.role is MessageRole.TOOL and message.tool_call_id in sensitive_call_ids
            else message
        )
        for message in messages
    )


def _tool_result_trace_enabled(name: str, tools: Sequence[ModelTool]) -> bool:
    return next(
        (bool(getattr(tool, "trace_result", True)) for tool in tools if tool.name == name),
        True,
    )


def _extra_message(value: dict[str, object]) -> Message:
    role = value.get("role")
    content = str(value.get("content") or "")  # noqa
    if role == MessageRole.SYSTEM.value:
        return Message.system(content)
    if role == MessageRole.ASSISTANT.value:
        return Message.assistant(content)
    if role == MessageRole.TOOL.value:
        return Message.tool(str(value.get("tool_call_id") or ""), content)  # noqa
    return Message.user(content)


def _normalize_messages(messages: Sequence[Message]) -> list[Message]:
    normalized: list[Message] = []
    for message in messages:
        if (
            message.role is MessageRole.USER
            and normalized
            and normalized[-1].role is MessageRole.USER
        ):
            if normalized[-1].content_parts or message.content_parts:
                normalized[-1] = Message.user_parts(
                    (
                        *_message_content_parts(normalized[-1]),
                        *_message_content_parts(message),
                    )
                )
                continue
            normalized[-1] = Message.user(
                "\n\n".join(part for part in (normalized[-1].content, message.content) if part)
            )
            continue
        normalized.append(message)
    return normalized


def _message_content_parts(message: Message) -> tuple[ContentPart, ...]:
    if message.content_parts:
        return message.content_parts
    if message.content:
        return (ContentPart(part_type=ContentPartType.TEXT, text=message.content),)
    return ()
