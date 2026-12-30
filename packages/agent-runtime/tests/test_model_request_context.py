"""Temporary request content is budgeted and released before executing decisions."""

from contextlib import asynccontextmanager
from typing import Any

import pytest

from gewu_agent_runtime.engine import AgentEngine, ExecutionRequest
from gewu_agent_runtime.llm import (
    ContentPart,
    Message,
    ModelStreamChunk,
    PreparedModelRequest,
    ToolCall,
)
from gewu_agent_runtime.tools import Tool, ToolResult


def test_prepared_request_keeps_message_reference_and_mutable_completion_state() -> None:
    messages = [Message.user("inspect")]
    prepared = PreparedModelRequest(messages=messages)
    messages.append(Message.tool("image", "temporary content"))
    assert prepared.messages is messages
    assert len(prepared.messages) == 2
    assert not prepared.completed
    prepared.completed = True
    prepared.messages = ()
    assert prepared.completed and not prepared.messages
    assert len(messages) == 2


class TemporaryContext:
    def __init__(self) -> None:
        self.released = False
        self.closed = False
        self.completed = False

    @asynccontextmanager
    async def prepare(self, messages: Any, tools: Any) -> Any:
        prepared = PreparedModelRequest(
            messages=(
                *messages,
                Message.user_parts(
                    [
                        ContentPart.encoded_image(
                            mime_type="image/png", base64_data="YWJj", resource_id="image"
                        )
                        for _ in range(3)
                    ]
                ),
            )
        )
        try:
            yield prepared
        finally:
            self.completed = prepared.completed
            prepared.messages = tuple(messages)
            self.released = True

    async def aclose(self) -> None:
        self.closed = True


async def test_temporary_images_are_checked_before_invoking_model() -> None:
    context = TemporaryContext()

    class Model:
        model_ref = provider = model_name = "test"
        support_vision = True
        context_window = 4096
        called = False

        async def stream_chat(self, messages: Any, tools: Any) -> Any:
            self.called = True
            yield ModelStreamChunk(content_delta="unexpected")

    model = Model()
    engine = AgentEngine(model=model, tool_executor=None, model_request_context=context)
    events = [
        event
        async for event in engine.execute(ExecutionRequest(messages=(Message.user("inspect"),)))
    ]
    assert events[-1].code == "context_limit_exceeded"
    assert not model.called
    assert context.released and context.closed and not context.completed


async def test_temporary_content_is_released_before_tool_decision_executes() -> None:
    context = TemporaryContext()

    class Model:
        model_ref = provider = model_name = "test"
        support_vision = True
        context_window = 32768

        async def stream_chat(self, messages: Any, tools: Any) -> Any:
            yield ModelStreamChunk(tool_calls=(ToolCall(tool_call_id="call", name="next"),))

    class Executor:
        async def execute(self, call: Any, *, tool_message_id: str = "") -> ToolResult:
            assert context.released and context.completed
            return ToolResult(output={})

    tool = Tool(
        name="next",
        description="test",
        input_schema={"type": "object"},
        function=lambda a, c: ToolResult(output={}),
    )
    engine = AgentEngine(model=Model(), tool_executor=Executor(), model_request_context=context)
    _ = [
        event
        async for event in engine.execute(
            ExecutionRequest(messages=(Message.user("inspect"),), tools=(tool,), max_iterations=1)
        )
    ]
    assert context.closed


async def test_failed_model_request_releases_temporary_content_without_marking_seen() -> None:
    context = TemporaryContext()

    class Model:
        model_ref = provider = model_name = "test"
        support_vision = True
        context_window = 32768

        async def stream_chat(self, messages: Any, tools: Any) -> Any:
            raise RuntimeError("failed")
            yield

    engine = AgentEngine(model=Model(), tool_executor=None, model_request_context=context)
    with pytest.raises(RuntimeError):
        _ = [
            event
            async for event in engine.execute(ExecutionRequest(messages=(Message.user("inspect"),)))
        ]
    assert context.released and context.closed and not context.completed
