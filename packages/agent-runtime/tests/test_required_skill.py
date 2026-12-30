"""Host-required workflows retain the real input and are restored after compaction."""

import pytest

from gewu_agent_runtime import AttachmentRef
from gewu_agent_runtime.builtins import SkillDocument, ask_user_tool
from gewu_agent_runtime.compaction import CompactionPolicy, ScriptedCompactionModel
from gewu_agent_runtime.domain import ConversationState
from gewu_agent_runtime.engine import AskRequested, AssistantFinal
from gewu_agent_runtime.llm import ModelStreamChunk, ScriptedChatModel, ToolCall
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.runtime import AgentRuntime, AskAnswer, TurnBindings, TurnRequest
from gewu_agent_runtime.tools import ToolContext, ToolResult, ToolSet, tool


async def test_required_skill_and_external_tool_run_without_workspace(principal) -> None:
    @tool(description="Query a remote service.")
    async def remote_query(*, runtime: ToolContext) -> ToolResult:
        assert runtime.workspace is None
        return ToolResult(output={"status": "ready"})

    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(ToolCall(tool_call_id="q", name="remote_query", arguments={}),)
                )
            ],
            [ModelStreamChunk(content_delta="ready")],
        ]
    )
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="check status"),
            TurnBindings(
                model=model,
                tool_set=ToolSet((remote_query,)),
                required_skill=SkillDocument(
                    name="workflow", description="Workflow", content="Query the remote service."
                ),
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert events[-1].content == "ready"
        assert "Query the remote service." in str(model.requests[0][0])
        assert any('"status": "ready"' in str(m.content) for m in model.requests[1][0])
    finally:
        await runtime.stop()


async def test_required_skill_retains_input_and_loads_once(principal, workspace) -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="ok")]] * 3)
    bindings = TurnBindings(
        model=model,
        workspace=workspace,
        required_skill=SkillDocument(
            name="workflow",
            description="Workflow",
            asset_key="s",
            content="Follow these steps.",
            base_path="/workspace/private/.skills/workflow",
        ),
    )
    try:
        conversation_id = None
        for index in range(3):
            if index == 2:
                state = await store.get_state(conversation_id, "skill")
                await store.save_state(
                    ConversationState(
                        conversation_id=conversation_id,
                        kind="skill",
                        payload={},
                        revision=state.revision + 1,
                    ),
                    expected_revision=state.revision,
                )
            session = await runtime.start_turn(
                TurnRequest(
                    invoker=principal, conversation_id=conversation_id, content=f"question {index}"
                ),
                bindings,
            )
            conversation_id = session.conversation_id
            _ = [event async for event in session.stream()]
            text = "\n".join(str(m.content) for m in model.requests[index][0])
            assert f"question {index}" in text
            assert "<command-name>/workflow</command-name>" in text
            assert "Follow these steps." in text
        messages = await store.list_messages(conversation_id)
        assert sum(m.payload.get("attachment_type") == "skill_content" for m in messages) == 2
        assert all(m.payload.get("llm_ignore") is not True for m in messages)
    finally:
        await runtime.stop()


@pytest.mark.parametrize("with_workspace", [False, True])
async def test_required_skill_is_rehydrated_after_real_full_compaction(
    principal, workspace, with_workspace: bool
) -> None:
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]] * 2)
    bindings = TurnBindings(
        model=model,
        workspace=workspace if with_workspace else None,
        required_skill=SkillDocument(
            name="workflow",
            description="Workflow",
            content="Mandatory original workflow.",
            base_path="/workspace/private/.skills/workflow",
        ),
    )
    try:
        first = await runtime.start_turn(
            TurnRequest(invoker=principal, content="long history " * 6000), bindings
        )
        _ = [event async for event in first.stream()]
        second = await runtime.start_turn(
            TurnRequest(
                invoker=principal, conversation_id=first.conversation_id, content="continue now"
            ),
            bindings.model_copy(
                update={
                    "compaction_policy": CompactionPolicy(trigger_percent=50, target_percent=50),
                    "compaction_model": ScriptedCompactionModel(
                        ["Earlier conversation summary."] * 20, context_window=20_000
                    ),
                }
            ),
        )
        events = [event async for event in second.stream()]
        assert isinstance(events[-1], AssistantFinal)
        compacted = await store.get_latest_compaction(first.conversation_id)
        assert compacted is not None
        text = "\n".join(str(m.content) for m in model.requests[1][0])
        assert "Mandatory original workflow." in text and "continue now" in text
        messages = await store.list_messages(first.conversation_id)
        retained = [m for m in messages if m.sequence > compacted.through_sequence]
        assert any(m.payload.get("attachment_type") == "skill_content" for m in retained)
    finally:
        await runtime.stop()


@pytest.mark.parametrize("with_workspace", [False, True])
async def test_required_skill_keeps_images_and_is_available_on_ask_resume(
    principal, workspace, with_workspace: bool
) -> None:
    class Loader:
        async def read(self, resource_key: str) -> bytes:
            return b"abc"

    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="call",
                            name="ask_user",
                            arguments={
                                "questions": [
                                    {
                                        "question": "业务号码？",
                                        "header": "号码",
                                        "options": [{"label": "补充"}, {"label": "跳过"}],
                                    }
                                ],
                            },
                        ),
                    )
                )
            ],
            [ModelStreamChunk(content_delta="done")],
        ]
    )
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    bindings = TurnBindings(
        model=model,
        workspace=workspace if with_workspace else None,
        attachment_loader=Loader(),
        tool_set=ToolSet((ask_user_tool(),)),
        required_skill=SkillDocument(
            name="workflow",
            description="Workflow",
            content="Check evidence then ask.",
            base_path="/workspace/system/.skills/workflow",
        ),
    )
    try:
        session = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="看图片",
                attachments=(
                    AttachmentRef(
                        attachment_id="img",
                        resource_key="img",
                        original_name="test.png",
                        mime_type="image/png",
                        size_bytes=3,
                    ),
                ),
            ),
            bindings,
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AskRequested)
        parts = [part for m in model.requests[0][0] for part in m.content_parts]
        assert any(part.base64_data == "YWJj" for part in parts)
        resumed = await runtime.resume_ask(
            run_id=session.run_id,
            invoker=principal,
            answer=AskAnswer(ask_id=events[-1].ask_id, answers={"业务号码？": "123"}),
            bindings=bindings,
        )
        events = [event async for event in resumed.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert "Check evidence then ask." in "\n".join(str(m.content) for m in model.requests[1][0])
        messages = await store.list_messages(session.conversation_id)
        assert sum(m.payload.get("attachment_type") == "skill_content" for m in messages) == 1
    finally:
        await runtime.stop()
