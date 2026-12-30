"""Tests for pre-turn ImageAnalyzer delegation and image_analysis progress events."""

from __future__ import annotations

from collections.abc import Sequence

import pytest

from gewu_agent_runtime import (
    AgentRuntime,
    AttachmentRef,
    ImageAnalysisProgress,
    PreparedImageAnalysis,
    TurnBindings,
    TurnRequest,
)
from gewu_agent_runtime.compaction.summarizer import serialize_summary_messages
from gewu_agent_runtime.domain import Conversation, ConversationMessage, MessageKind
from gewu_agent_runtime.engine import AssistantFinal, ExecutionError
from gewu_agent_runtime.identity import PrincipalRef, PrincipalType
from gewu_agent_runtime.invocation import InvocationTarget, InvocationTargetKind
from gewu_agent_runtime.llm import (
    ContentPart,
    ContentPartType,
    MessageRole,
    ModelStreamChunk,
    ScriptedChatModel,
)
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.tools import Tool, ToolResult, ToolSet


class _MemoryAttachmentLoader:
    def __init__(self, blobs: dict[str, bytes]) -> None:
        self._blobs = blobs

    async def read(self, resource_key: str) -> bytes:
        return self._blobs[resource_key]


class _FakeImageAnalyzer:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[tuple[str, tuple[str, ...], int]] = []

    async def analyze_attachments(
        self,
        *,
        user_content: str,
        attachments: Sequence[AttachmentRef],
        image_parts: Sequence[ContentPart],
    ) -> PreparedImageAnalysis:
        self.calls.append(
            (
                user_content,
                tuple(item.attachment_id for item in attachments),
                len(image_parts),
            )
        )
        if self.fail:
            raise RuntimeError("vision upstream timeout")
        return PreparedImageAnalysis(
            model_text=(
                '<attached_images count="1">\n'
                "[Image 1 | attachment_id=att-1 | file=shot.png]\n"
                "Summary: Error modal CBSS-40219\n"
                "</attached_images>"
            ),
            display_content="已识别 1 张图片内容",
            analysis={
                "images": [
                    {
                        "index": 1,
                        "attachment_id": "att-1",
                        "file_name": "shot.png",
                        "summary": "Error modal CBSS-40219",
                    }
                ]
            },
        )


_PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"\x00" * 24


@pytest.mark.asyncio
async def test_image_analyzer_emits_progress_merges_user_message_and_replays_identically() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    owner = PrincipalRef(
        subscriber_id="sub",
        principal_id="user-1",
        principal_type=PrincipalType.USER,
    )
    conversation = await store.create_conversation(
        Conversation(conversation_id="conv-img-1", owner=owner)
    )
    loader = _MemoryAttachmentLoader({"k/shot.png": _PNG_BYTES})
    attachment = AttachmentRef(
        attachment_id="att-1",
        resource_key="k/shot.png",
        original_name="shot.png",
        mime_type="image/png",
        size_bytes=len(_PNG_BYTES),
    )
    analyzer = _FakeImageAnalyzer()
    model = ScriptedChatModel(
        (
            (ModelStreamChunk(content_delta="这是 CBSS-40219 报错。"),),
            (ModelStreamChunk(content_delta="继续排查中。"),),
        )
    )
    bindings = TurnBindings(
        model=model,
        attachment_loader=loader,
        image_analyzer=analyzer,
    )

    session1 = await runtime.start_turn(
        TurnRequest(
            invoker=owner,
            conversation_id=conversation.conversation_id,
            content="帮我看下报错",
            attachments=(attachment,),
            request_id="req-1",
        ),
        bindings,
    )
    events1 = [event async for event in session1.stream()]
    progress_events = [event for event in events1 if isinstance(event, ImageAnalysisProgress)]
    assert [event.phase for event in progress_events] == ["started", "completed"]
    assert progress_events[0].image_count == 1
    assert progress_events[0].attachment_ids == ("att-1",)
    assert progress_events[1].analysis is not None
    assert progress_events[1].analysis["images"][0]["attachment_id"] == "att-1"
    assert any(isinstance(event, AssistantFinal) for event in events1)

    # Main model must receive ONLY text (no image parts) merged into one user message.
    first_messages = model.requests[0][0]
    turn1_user_messages = [m for m in first_messages if m.role.value == "user"]
    assert len(turn1_user_messages) == 1
    assert all(
        part.part_type is not ContentPartType.IMAGE
        for msg in first_messages
        for part in msg.content_parts
    )
    turn1_user_content = turn1_user_messages[0].content
    assert '<attached_images count="1">' in turn1_user_content
    assert "帮我看下报错" in turn1_user_content
    assert "attachment_id=att-1" in turn1_user_content

    # Persisted messages contain both INPUT (with attachments) and IMAGE_ANALYSIS.
    persisted = await store.list_messages(conversation.conversation_id)
    assert [m.kind for m in persisted[:2]] == [MessageKind.INPUT, MessageKind.IMAGE_ANALYSIS]
    assert persisted[0].payload["attachments"][0]["attachment_id"] == "att-1"
    assert persisted[1].payload["phase"] == "completed"

    # Turn 2 replays Turn 1's user message byte-for-byte without re-calling the analyzer.
    session2 = await runtime.start_turn(
        TurnRequest(
            invoker=owner,
            conversation_id=conversation.conversation_id,
            content="那工单怎么处理？",
            request_id="req-2",
        ),
        bindings,
    )
    _ = [event async for event in session2.stream()]
    assert len(analyzer.calls) == 1
    second_messages = model.requests[1][0]
    replayed_user_messages = [m for m in second_messages if m.role.value == "user"]
    assert len(replayed_user_messages) == 2
    assert replayed_user_messages[0].content == turn1_user_content
    assert replayed_user_messages[1].content == "那工单怎么处理？"


@pytest.mark.asyncio
async def test_image_analyzer_failure_emits_failed_progress_and_blocks_main_model() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    owner = PrincipalRef(
        subscriber_id="sub",
        principal_id="user-1",
        principal_type=PrincipalType.USER,
    )
    conversation = await store.create_conversation(
        Conversation(conversation_id="conv-img-fail", owner=owner)
    )
    loader = _MemoryAttachmentLoader({"k/shot.png": _PNG_BYTES})
    attachment = AttachmentRef(
        attachment_id="att-1",
        resource_key="k/shot.png",
        original_name="shot.png",
        mime_type="image/png",
        size_bytes=len(_PNG_BYTES),
    )
    model = ScriptedChatModel(((ModelStreamChunk(content_delta="should not run"),),))
    bindings = TurnBindings(
        model=model,
        attachment_loader=loader,
        image_analyzer=_FakeImageAnalyzer(fail=True),
    )

    session = await runtime.start_turn(
        TurnRequest(
            invoker=owner,
            conversation_id=conversation.conversation_id,
            content="",
            attachments=(attachment,),
            request_id="req-fail",
        ),
        bindings,
    )
    events = [event async for event in session.stream()]
    progress = [event for event in events if isinstance(event, ImageAnalysisProgress)]
    assert [event.phase for event in progress] == ["started", "failed"]
    assert any(isinstance(event, ExecutionError) for event in events)
    assert len(model.requests) == 0


def test_compaction_serializer_uses_model_text_and_omits_duplicate_analysis_payload() -> None:
    msg = ConversationMessage(
        message_id="ia-1",
        conversation_id="conv-1",
        sequence=2,
        role=MessageRole.SYSTEM,
        kind=MessageKind.IMAGE_ANALYSIS,
        content="已识别 1 张图片内容",
        payload={
            "analysis_id": "a-1",
            "phase": "completed",
            "attachment_ids": ["att-1"],
            "image_count": 1,
            "analysis": {"images": [{"index": 1, "summary": "DUPLICATE_JSON_MARKER"}]},
            "model_text": '<attached_images count="1">\nSummary: COMPACT_MODEL_TEXT\n</attached_images>',
        },
    )
    serialized = serialize_summary_messages((msg,))
    assert "COMPACT_MODEL_TEXT" in serialized
    assert "DUPLICATE_JSON_MARKER" not in serialized
    assert '"model_text"' not in serialized
    assert '"analysis"' not in serialized


@pytest.mark.asyncio
async def test_image_analyzer_with_subagent_selection_keeps_raw_prompt_and_exact_replay() -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    owner = PrincipalRef(
        subscriber_id="sub",
        principal_id="user-1",
        principal_type=PrincipalType.USER,
    )
    conversation = await store.create_conversation(
        Conversation(conversation_id="conv-img-sub", owner=owner)
    )
    loader = _MemoryAttachmentLoader({"k/shot.png": _PNG_BYTES})
    attachment = AttachmentRef(
        attachment_id="att-1",
        resource_key="k/shot.png",
        original_name="shot.png",
        mime_type="image/png",
        size_bytes=len(_PNG_BYTES),
    )

    async def _noop_delegate(_args: dict[str, object], _ctx: object) -> ToolResult:
        return ToolResult(output={"ok": True})

    delegate_tool = Tool(
        name="delegate_agent",
        description="delegate",
        input_schema={
            "type": "object",
            "properties": {"agent_key": {"type": "string", "enum": ["orders"]}},
            "required": ["agent_key"],
        },
        function=_noop_delegate,
    )
    analyzer = _FakeImageAnalyzer()
    model = ScriptedChatModel(
        (
            (ModelStreamChunk(content_delta="已交由订单专员处理。"),),
            (ModelStreamChunk(content_delta="后续跟进。"),),
        )
    )
    bindings = TurnBindings(
        model=model,
        tool_set=ToolSet((delegate_tool,)),
        attachment_loader=loader,
        image_analyzer=analyzer,
    )

    session1 = await runtime.start_turn(
        TurnRequest(
            invoker=owner,
            conversation_id=conversation.conversation_id,
            content="帮我查下这张单子",
            attachments=(attachment,),
            invocation_target=InvocationTarget(
                kind=InvocationTargetKind.SUBAGENT,
                resource_id="orders",
                name="订单专员",
            ),
            request_id="req-sub-1",
        ),
        bindings,
    )
    _ = [event async for event in session1.stream()]
    # VL analyzer must receive only the raw user content, without internal subagent reminder.
    assert analyzer.calls[0][0] == "帮我查下这张单子"
    turn1_user = [m for m in model.requests[0][0] if m.role.value == "user"][0].content

    session2 = await runtime.start_turn(
        TurnRequest(
            invoker=owner,
            conversation_id=conversation.conversation_id,
            content="进展如何？",
            request_id="req-sub-2",
        ),
        bindings,
    )
    _ = [event async for event in session2.stream()]
    replayed_users = [m for m in model.requests[1][0] if m.role.value == "user"]
    assert replayed_users[0].content == turn1_user
    assert replayed_users[1].content == "进展如何？"
