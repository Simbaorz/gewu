"""Default guidance, scenes and explicit selections share one execution flow."""

from unittest.mock import AsyncMock

import pytest

from gewu_agent_runtime import AttachmentRef
from gewu_agent_runtime.builtins import SceneDocument, SkillDocument, ask_user_tool, skill
from gewu_agent_runtime.compaction import CompactionPolicy, ScriptedCompactionModel
from gewu_agent_runtime.context import ConversationContextBuilder
from gewu_agent_runtime.domain import AgentRunStatus, ConversationMessage, MessageKind
from gewu_agent_runtime.engine import AskRequested, AssistantFinal, ExecutionError
from gewu_agent_runtime.invocation import InvocationTarget
from gewu_agent_runtime.llm import MessageRole, ModelStreamChunk, ScriptedChatModel, ToolCall
from gewu_agent_runtime.persistence import InMemoryRuntimeStore
from gewu_agent_runtime.runtime import AgentRuntime, AskAnswer, TurnBindings, TurnRequest
from gewu_agent_runtime.tools import ToolSet


class MemorySkillCatalog:
    def __init__(self, *skills):
        self.skills = skills

    async def list_skills(self, *, limit=None):
        return tuple(value.model_copy(update={"content": ""}) for value in self.skills[:limit])

    async def get_skill(self, name):
        return next((value for value in self.skills if value.name == name), None)

    async def get_skill_by_asset_key(self, asset_key):
        return next((value for value in self.skills if value.asset_key == asset_key), None)


class MemorySceneCatalog:
    def __init__(self, *scenes):
        self.scenes = {value.asset_key: value for value in scenes}

    async def get_scene(self, asset_key):
        return self.scenes.get(asset_key)


@pytest.mark.parametrize("compaction_enabled", [False, True])
@pytest.mark.parametrize("with_resources", [False, True])
async def test_preparation_reads_history_once(principal, compaction_enabled, with_resources):
    document = SkillDocument(
        name="guide", asset_key="guide", description="Guide", content="GUIDANCE"
    )
    scene = SceneDocument(
        asset_key="scene", name="Scene", workspace_path="/scene", required_skill_asset_key="guide"
    )
    store = InMemoryRuntimeStore()
    store.list_message_page = AsyncMock(wraps=store.list_message_page)
    store.list_recent_messages = AsyncMock(wraps=store.list_recent_messages)
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="QUERY"),
            TurnBindings(
                model=model,
                required_skill=document if with_resources else None,
                skill_catalog=MemorySkillCatalog(document) if with_resources else None,
                scene_catalog=MemorySceneCatalog(scene) if with_resources else None,
                default_scene_asset_key="scene" if with_resources else "",
                compaction_policy=CompactionPolicy() if compaction_enabled else None,
                compaction_model=ScriptedCompactionModel([]) if compaction_enabled else None,
            ),
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert store.list_message_page.await_count + store.list_recent_messages.await_count == 1
        text = "\n".join(message.content for message in model.requests[0][0])
        assert "QUERY" in text
        if with_resources:
            assert text.index("GUIDANCE") < text.index("Scene entry path:") < text.index("QUERY")
    finally:
        await runtime.stop()


@pytest.mark.parametrize("selection", [None, "scene", "skill"])
async def test_default_guidance_precedes_scene_bound_skill_and_query(principal, selection):
    guidance = SkillDocument(
        name="guide", asset_key="guide", description="Guide", content="GUIDANCE"
    )
    bound = SkillDocument(
        name="bound", asset_key="bound", description="Bound", content="BOUND BODY"
    )
    chosen = SkillDocument(
        name="chosen", asset_key="chosen", description="Chosen", content="CHOSEN BODY"
    )
    default = SceneDocument(
        asset_key="default",
        name="Default scene",
        workspace_path="/default",
        required_skill_asset_key="bound",
    )
    explicit = default.model_copy(
        update={"asset_key": "explicit", "name": "Explicit scene", "workspace_path": "/explicit"}
    )
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    try:
        session = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="ORIGINAL QUERY",
                invocation_target=(
                    InvocationTarget(
                        kind=selection, resource_id="explicit" if selection == "scene" else "chosen"
                    )
                    if selection
                    else None
                ),
            ),
            TurnBindings(
                model=model,
                required_skill=guidance,
                default_scene_asset_key="default",
                skill_catalog=MemorySkillCatalog(guidance, bound, chosen),
                scene_catalog=MemorySceneCatalog(default, explicit),
                tool_set=ToolSet((skill,)),
            ),
        )
        _ = [event async for event in session.stream()]
        text = "\n".join(message.content for message in model.requests[0][0])
        assert text.index("GUIDANCE") < text.index("BOUND BODY") < text.index("ORIGINAL QUERY")
        if selection == "scene":
            assert "ORIGINAL QUERY\n\n<system-reminder>" in text
        else:
            assert text.index("Scene entry path:") < text.index("BOUND BODY")
        assert ("Explicit scene" in text) is (selection == "scene")
        assert ("Default scene" in text) is (selection != "scene")
        assert ("CHOSEN BODY" in text) is (selection == "skill")
        messages = await store.list_messages(session.conversation_id)
        rebuilt = ConversationContextBuilder.build_messages(None, summary="", history=messages)
        rebuilt_text = "\n".join(message.content for message in rebuilt)
        assert (
            rebuilt_text.index("GUIDANCE")
            < rebuilt_text.index("BOUND BODY")
            < rebuilt_text.index("ORIGINAL QUERY")
        )
        assert all(message.payload.get("llm_ignore") is not True for message in messages)
    finally:
        await runtime.stop()


async def test_selecting_default_skill_does_not_overwrite_default_loading_state(principal):
    guidance = SkillDocument(
        name="guide", asset_key="guide", description="Guide", content="GUIDANCE"
    )
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]] * 3)
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    bindings = TurnBindings(
        model=model,
        required_skill=guidance,
        skill_catalog=MemorySkillCatalog(guidance),
        tool_set=ToolSet((skill,)),
    )
    try:
        conversation_id = None
        for index in range(3):
            session = await runtime.start_turn(
                TurnRequest(
                    invoker=principal,
                    conversation_id=conversation_id,
                    content=f"QUERY {index}",
                    invocation_target=(
                        InvocationTarget(kind="skill", resource_id="guide") if index == 1 else None
                    ),
                ),
                bindings,
            )
            conversation_id = session.conversation_id
            _ = [event async for event in session.stream()]
        messages = await store.list_messages(conversation_id)
        defaults = [
            message
            for message in messages
            if message.payload.get("attachment_type") == "skill_content"
            and message.payload.get("skill_source") == "host"
        ]
        explicit = [
            message
            for message in messages
            if message.payload.get("attachment_type") == "skill_content"
            and message.payload.get("skill_source") == "user"
        ]
        assert len(defaults) == len(explicit) == 1
        assert all(f"QUERY {index}" in str(model.requests[index][0]) for index in range(3))
    finally:
        await runtime.stop()


async def test_selected_skill_keeps_query_and_image_even_when_arguments_are_consumed(principal):
    class Loader:
        async def read(self, resource_key):
            return b"image"

    document = SkillDocument(
        name="guide", asset_key="guide", description="Guide", content="Use ${ARGUMENTS}"
    )
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        session = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="QUERY",
                invocation_target=InvocationTarget(
                    kind="skill", resource_id="guide", arguments="QUERY"
                ),
                attachments=(
                    AttachmentRef(
                        attachment_id="image",
                        resource_key="image",
                        original_name="image.png",
                        mime_type="image/png",
                        size_bytes=5,
                    ),
                ),
            ),
            TurnBindings(
                model=model, skill_catalog=MemorySkillCatalog(document), attachment_loader=Loader()
            ),
        )
        _ = [event async for event in session.stream()]
        messages = model.requests[0][0]
        parts = [part for message in messages for part in message.content_parts]
        assert any(part.text == "QUERY" for part in parts)
        assert any(part.base64_data == "aW1hZ2U=" for part in parts)
        assert any("Use QUERY" in part.text for part in parts)
    finally:
        await runtime.stop()


async def test_explicit_skill_uses_authorized_name_for_command_markers(principal):
    document = SkillDocument(
        name="guide", asset_key="guide", description="Guide", content="GUIDANCE"
    )
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]])
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        session = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="QUERY",
                invocation_target=InvocationTarget(
                    kind="skill", resource_id="guide", name="forged-name"
                ),
            ),
            TurnBindings(model=model, skill_catalog=MemorySkillCatalog(document)),
        )
        _ = [event async for event in session.stream()]
        text = str(model.requests[0][0])
        assert "<command-name>/guide</command-name>" in text
        assert "forged-name" not in text
    finally:
        await runtime.stop()


async def test_default_scene_and_bound_skill_survive_ask_restart_without_reloading(principal):
    document = SkillDocument(
        name="bound", asset_key="bound", description="Bound", content="BOUND BODY"
    )
    original = SceneDocument(
        asset_key="original",
        name="Original scene",
        workspace_path="/original",
        required_skill_asset_key="bound",
    )
    changed = original.model_copy(
        update={"asset_key": "changed", "name": "Changed scene", "workspace_path": "/changed"}
    )
    model = ScriptedChatModel(
        [
            [
                ModelStreamChunk(
                    tool_calls=(
                        ToolCall(
                            tool_call_id="ask",
                            name="ask_user",
                            arguments={
                                "questions": [
                                    {
                                        "question": "Order?",
                                        "header": "Order",
                                        "options": [{"label": "Provide"}, {"label": "Skip"}],
                                    }
                                ]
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
    resumed_runtime = AgentRuntime(store=store)
    bindings = TurnBindings(
        model=model,
        skill_catalog=MemorySkillCatalog(document),
        scene_catalog=MemorySceneCatalog(original, changed),
        default_scene_asset_key="original",
        tool_set=ToolSet((ask_user_tool(),)),
    )
    try:
        session = await runtime.start_turn(
            TurnRequest(invoker=principal, content="QUERY"), bindings
        )
        events = [event async for event in session.stream()]
        assert isinstance(events[-1], AskRequested)
        resumed = await resumed_runtime.resume_ask(
            run_id=session.run_id,
            invoker=principal,
            answer=AskAnswer(ask_id=events[-1].ask_id, answers={"Order?": "123"}),
            bindings=bindings.model_copy(update={"default_scene_asset_key": "changed"}),
        )
        events = [event async for event in resumed.stream()]
        assert isinstance(events[-1], AssistantFinal)
        text = str(model.requests[1][0])
        assert "Original scene" in text and "Changed scene" not in text
        assert text.count("BOUND BODY") == 1
        messages = await store.list_messages(session.conversation_id)
        assert (
            sum(
                message.payload.get("skill_source") == "scene"
                and message.payload.get("attachment_type") == "skill_content"
                for message in messages
            )
            == 1
        )
    finally:
        await runtime.stop()
        await resumed_runtime.stop()


@pytest.mark.parametrize("explicit", [False, True])
async def test_scene_skill_is_restored_after_full_compaction(principal, explicit):
    guidance = SkillDocument(
        name="guide", asset_key="guide", description="Guide", content="GUIDANCE"
    )
    bound = SkillDocument(
        name="bound", asset_key="bound", description="Bound", content="BOUND BODY"
    )
    scene = SceneDocument(
        asset_key="scene",
        name="Current scene",
        workspace_path="/scene",
        required_skill_asset_key="bound",
    )
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]] * 2)
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    bindings = TurnBindings(
        model=model,
        required_skill=guidance,
        skill_catalog=MemorySkillCatalog(guidance, bound),
        scene_catalog=MemorySceneCatalog(scene),
        default_scene_asset_key="" if explicit else "scene",
    )
    try:
        first = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="long history " * 6000,
                invocation_target=(
                    InvocationTarget(kind="scene", resource_id="scene") if explicit else None
                ),
            ),
            bindings,
        )
        _ = [event async for event in first.stream()]
        second = await runtime.start_turn(
            TurnRequest(
                invoker=principal, conversation_id=first.conversation_id, content="CURRENT QUERY"
            ),
            bindings.model_copy(
                update={
                    "compaction_policy": CompactionPolicy(trigger_percent=50, target_percent=50),
                    "compaction_model": ScriptedCompactionModel(
                        ["Earlier facts."] * 20, context_window=20_000
                    ),
                }
            ),
        )
        events = [event async for event in second.stream()]
        assert isinstance(events[-1], AssistantFinal)
        compaction = await store.get_latest_compaction(first.conversation_id)
        assert compaction is not None
        text = "\n".join(message.content for message in model.requests[1][0])
        assert text.index("GUIDANCE") < text.index("BOUND BODY") < text.index("CURRENT QUERY")
        assert text.count("Scene name: Current scene") == 1
        assert text.count("BOUND BODY") == 1
        if explicit:
            original, restored = (
                row
                for row in await store.list_messages(first.conversation_id)
                if row.payload.get("attachment_type") == "scene_reminder"
            )
            assert original.sequence <= compaction.through_sequence < restored.sequence
            assert (original.run_id, restored.run_id) == (first.run_id, second.run_id)
            assert "CURRENT QUERY\n\n<system-reminder>" in text
    finally:
        await runtime.stop()


async def test_latest_scene_selection_is_reused_without_resending_its_reminder(principal):
    old = SceneDocument(asset_key="old", name="Refund", workspace_path="/refund")
    new = SceneDocument(asset_key="new", name="Shipping", workspace_path="/shipping")
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]] * 3)
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    bindings = TurnBindings(model=model, scene_catalog=MemorySceneCatalog(old, new))
    try:
        conversation_id = None
        for query, selection in (("FIRST QUERY", "old"), ("FOLLOW-UP", ""), ("SWITCH", "new")):
            session = await runtime.start_turn(
                TurnRequest(
                    invoker=principal,
                    conversation_id=conversation_id,
                    content=query,
                    invocation_target=(
                        InvocationTarget(kind="scene", resource_id=selection) if selection else None
                    ),
                ),
                bindings,
            )
            conversation_id = session.conversation_id
            events = [event async for event in session.stream()]
            assert isinstance(events[-1], AssistantFinal)

        first, second, third = (request[0] for request in model.requests)
        assert any("FIRST QUERY\n\n<system-reminder>" in message.content for message in first)
        assert any("FIRST QUERY\n\n<system-reminder>" in message.content for message in second)
        assert sum("Scene name: Refund" in message.content for message in second) == 1
        assert all("Scene name: Refund" not in message.content for message in third)
        assert any("SWITCH\n\n<system-reminder>" in message.content for message in third)

        messages = await store.list_messages(session.conversation_id)
        reminders = [
            row for row in messages if row.payload.get("attachment_type") == "scene_reminder"
        ]
        assert len(reminders) == 2
        assert {row.content for row in messages if row.kind.value == "input"} == {
            "FIRST QUERY",
            "FOLLOW-UP",
            "SWITCH",
        }
    finally:
        await runtime.stop()


def _ask_order() -> ModelStreamChunk:
    return ModelStreamChunk(
        tool_calls=(
            ToolCall(
                tool_call_id="ask",
                name="ask_user",
                arguments={
                    "questions": [
                        {
                            "question": "Order?",
                            "header": "Order",
                            "options": [{"label": "Provide"}, {"label": "Skip"}],
                        }
                    ]
                },
            ),
        )
    )


@pytest.mark.parametrize("resume", [False, True])
async def test_scene_rebinding_replaces_previous_skill_in_model_context(principal, resume):
    old = SkillDocument(asset_key="old", name="old", description="Old", content="OLD PROCEDURE")
    new = SkillDocument(asset_key="new", name="new", description="New", content="NEW PROCEDURE")
    scene = SceneDocument(
        asset_key="scene", name="Orders", workspace_path="/orders", required_skill_asset_key="old"
    )
    scenes = MemorySceneCatalog(scene)
    skills = MemorySkillCatalog(old)
    done = ModelStreamChunk(content_delta="done")
    model = ScriptedChatModel([[_ask_order() if resume else done], [done]])
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    bindings = TurnBindings(
        model=model,
        scene_catalog=scenes,
        skill_catalog=skills,
        tool_set=ToolSet((ask_user_tool(),)),
    )
    try:
        first = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="FIRST",
                invocation_target=InvocationTarget(kind="scene", resource_id="scene"),
            ),
            bindings,
        )
        events = [event async for event in first.stream()]
        assert "OLD PROCEDURE" in str(model.requests[0][0])
        scenes.scenes["scene"] = scene.model_copy(update={"required_skill_asset_key": "new"})
        skills.skills = (new,)
        if resume:
            assert isinstance(events[-1], AskRequested)
            second = await runtime.resume_ask(
                run_id=first.run_id,
                invoker=principal,
                answer=AskAnswer(ask_id=events[-1].ask_id, answers={"Order?": "123"}),
                bindings=bindings,
            )
        else:
            second = await runtime.start_turn(
                TurnRequest(
                    invoker=principal, conversation_id=first.conversation_id, content="NEXT"
                ),
                bindings,
            )
        events = [event async for event in second.stream()]
        assert isinstance(events[-1], AssistantFinal)
        text = "\n".join(message.content for message in model.requests[1][0])
        assert "OLD PROCEDURE" not in text
        assert "Bound skill: old" not in text
        assert text.count("NEW PROCEDURE") == text.count("Scene name: Orders") == 1
    finally:
        await runtime.stop()


@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("disabled", ["scene", "bound_skill"])
async def test_ask_remains_pending_when_a_scene_becomes_unavailable(principal, inherited, disabled):
    skill_doc = SkillDocument(
        asset_key="guide", name="guide", description="Guide", content="SCENE PROCEDURE"
    )
    scene = SceneDocument(
        asset_key="scene", name="Orders", workspace_path="/orders", required_skill_asset_key="guide"
    )
    done = [ModelStreamChunk(content_delta="done")]
    model = ScriptedChatModel(([done] if inherited else []) + [[_ask_order()], done])
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    bindings = TurnBindings(
        model=model,
        scene_catalog=MemorySceneCatalog(scene),
        skill_catalog=MemorySkillCatalog(skill_doc),
        tool_set=ToolSet((ask_user_tool(),)),
    )
    try:
        turn = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="FIRST",
                invocation_target=InvocationTarget(kind="scene", resource_id="scene"),
            ),
            bindings,
        )
        events = [event async for event in turn.stream()]
        if inherited:
            assert isinstance(events[-1], AssistantFinal)
            turn = await runtime.start_turn(
                TurnRequest(
                    invoker=principal, conversation_id=turn.conversation_id, content="NEXT"
                ),
                bindings,
            )
            events = [event async for event in turn.stream()]
        assert isinstance(events[-1], AskRequested)
        assert "SCENE PROCEDURE" in str(model.requests[-1][0])
        answer = AskAnswer(ask_id=events[-1].ask_id, answers={"Order?": "123"})
        before = await store.list_messages(turn.conversation_id)
        ask_message = next(message for message in before if message.kind is MessageKind.ASK)
        assert "scene_asset_key" not in ask_message.payload
        snapshot = await runtime.inspect_conversation(turn.conversation_id, principal)
        assert snapshot.pending_ask is not None
        assert "scene_asset_key" not in snapshot.pending_ask
        resumed = await runtime.resume_ask(
            run_id=turn.run_id,
            invoker=principal,
            answer=answer,
            bindings=bindings.model_copy(
                update={
                    "scene_catalog" if disabled == "scene" else "skill_catalog": None,
                }
            ),
        )
        events = [event async for event in resumed.stream()]
        assert len(events) == 1 and isinstance(events[0], ExecutionError)
        assert events[0].code == "scene_unavailable"
        run = await store.get_run(turn.run_id)
        assert run is not None and run.status is AgentRunStatus.WAITING_INPUT
        assert await store.list_messages(turn.conversation_id) == before

        retry = await runtime.resume_ask(
            run_id=turn.run_id,
            invoker=principal,
            answer=answer,
            bindings=bindings,
        )
        events = [event async for event in retry.stream()]
        assert isinstance(events[-1], AssistantFinal)
        text = "\n".join(message.content for message in model.requests[-1][0])
        assert "123" in text and text.count("SCENE PROCEDURE") == 1
    finally:
        await runtime.stop()


@pytest.mark.parametrize("with_compaction", [False, True])
@pytest.mark.parametrize("reopen_scenes", [False, True])
async def test_ask_without_a_scene_does_not_require_an_old_selection(
    principal, with_compaction, reopen_scenes
):
    scene = SceneDocument(asset_key="scene", name="Old scene", workspace_path="/old")
    done = [ModelStreamChunk(content_delta="done")]
    model = ScriptedChatModel([done, [_ask_order()], done])
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    enabled = TurnBindings(
        model=model,
        scene_catalog=MemorySceneCatalog(scene),
        tool_set=ToolSet((ask_user_tool(),)),
    )
    disabled = enabled.model_copy(
        update={
            "scene_catalog": None,
            "compaction_policy": CompactionPolicy() if with_compaction else None,
            "compaction_model": ScriptedCompactionModel([]) if with_compaction else None,
        }
    )
    try:
        selected = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="SELECT",
                invocation_target=InvocationTarget(kind="scene", resource_id="scene"),
            ),
            enabled,
        )
        events = [event async for event in selected.stream()]
        assert isinstance(events[-1], AssistantFinal)
        unrelated = await runtime.start_turn(
            TurnRequest(invoker=principal, conversation_id=selected.conversation_id, content="NEW"),
            disabled,
        )
        events = [event async for event in unrelated.stream()]
        assert isinstance(events[-1], AskRequested)
        assert "Scene name: Old scene" not in str(model.requests[1][0])
        resumed = await runtime.resume_ask(
            run_id=unrelated.run_id,
            invoker=principal,
            answer=AskAnswer(ask_id=events[-1].ask_id, answers={"Order?": "123"}),
            bindings=enabled if reopen_scenes else disabled,
        )
        events = [event async for event in resumed.stream()]
        assert isinstance(events[-1], AssistantFinal)
        assert "123" in str(model.requests[2][0])
        assert "Scene name: Old scene" not in str(model.requests[2][0])
    finally:
        await runtime.stop()


@pytest.mark.parametrize("with_compaction", [False, True])
async def test_new_task_does_not_reuse_a_previous_tasks_automatic_scene(principal, with_compaction):
    document = SkillDocument(
        name="bound", asset_key="bound", description="Bound", content="PREVIOUS SCENE PROCEDURE"
    )
    scene = SceneDocument(
        asset_key="scene",
        name="Previous scene",
        workspace_path="/previous",
        required_skill_asset_key="bound",
    )
    model = ScriptedChatModel([[ModelStreamChunk(content_delta="done")]] * 2)
    runtime = AgentRuntime(store=InMemoryRuntimeStore())
    try:
        first = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="FIRST QUERY",
                invocation_target=InvocationTarget(kind="scene", resource_id="scene"),
            ),
            TurnBindings(
                model=model,
                required_skill=SkillDocument(
                    name="old", description="Previous default", content="OLD HOST GUIDANCE"
                ),
                skill_catalog=MemorySkillCatalog(document),
                scene_catalog=MemorySceneCatalog(scene),
            ),
        )
        _ = [event async for event in first.stream()]
        second = await runtime.start_turn(
            TurnRequest(
                invoker=principal, conversation_id=first.conversation_id, content="NEW QUERY"
            ),
            TurnBindings(
                model=model,
                compaction_policy=CompactionPolicy() if with_compaction else None,
                compaction_model=ScriptedCompactionModel([]) if with_compaction else None,
            ),
        )
        _ = [event async for event in second.stream()]
        text = str(model.requests[1][0])
        assert "NEW QUERY" in text and "FIRST QUERY" in text
        assert "Previous scene" not in text and "PREVIOUS SCENE PROCEDURE" not in text
        assert "OLD HOST GUIDANCE" not in text
    finally:
        await runtime.stop()


@pytest.mark.parametrize("disabled", ["scene", "bound_skill"])
async def test_start_turn_reports_scene_unavailable_error_for_unavailable_selection(
    principal, disabled
):
    scene = SceneDocument(
        asset_key="scene",
        name="Orders",
        workspace_path="/orders",
        required_skill_asset_key="guide",
    )
    model = ScriptedChatModel([])
    store = InMemoryRuntimeStore()
    runtime = AgentRuntime(store=store)
    bindings = TurnBindings(
        model=model,
        scene_catalog=None if disabled == "scene" else MemorySceneCatalog(scene),
        skill_catalog=None,
    )
    try:
        turn = await runtime.start_turn(
            TurnRequest(
                invoker=principal,
                content="FIRST",
                invocation_target=InvocationTarget(kind="scene", resource_id="scene"),
            ),
            bindings,
        )
        events = [event async for event in turn.stream()]
        assert len(events) == 1 and isinstance(events[0], ExecutionError)
        assert events[0].code == "scene_unavailable"
        assert "no longer available" in events[0].message
        run = await store.get_run(turn.run_id)
        assert run is not None
        assert run.status is AgentRunStatus.FAILED
        assert run.error_code == "scene_unavailable"
    finally:
        await runtime.stop()


def test_historical_scene_reminder_follows_attachment_placeholders_and_subagent_hint():
    history = (
        ConversationMessage(
            message_id="m1",
            conversation_id="c1",
            sequence=1,
            role=MessageRole.USER,
            kind=MessageKind.INPUT,
            content="FIRST QUERY",
            payload={
                "attachments": [
                    {
                        "attachment_id": "att-1",
                        "original_name": "error.png",
                        "mime_type": "image/png",
                    }
                ],
                "subagent_selection": {"agent_key": "triage"},
            },
            run_id="r1",
            request_id="req1",
        ),
        ConversationMessage(
            message_id="m2",
            conversation_id="c1",
            sequence=2,
            role=MessageRole.USER,
            kind=MessageKind.META,
            content="<system-reminder>\nUser-selected Scene:\n- Scene name: Refund\n</system-reminder>",
            payload={
                "attachment_type": "scene_reminder",
                "scene_context_id": "ctx1",
                "scene_selected": True,
            },
            run_id="r1",
            request_id="req1",
        ),
    )
    messages = ConversationContextBuilder.build_messages(
        None,
        summary="",
        history=history,
        active_scene_context_id="ctx1",
    )
    assert len(messages) == 1
    content = messages[0].content
    assert (
        content.index("FIRST QUERY")
        < content.index("[Image: error.png, image/png, attachment_id=att-1]")
        < content.index("triage")
        < content.index("User-selected Scene:")
    )


@pytest.mark.parametrize("reason", ["skipped", "llm_ignore"])
def test_scene_reminder_is_not_dropped_when_matching_input_is_excluded(reason):
    history = (
        ConversationMessage(
            message_id="m1",
            conversation_id="c1",
            sequence=1,
            role=MessageRole.USER,
            kind=MessageKind.INPUT,
            content="IGNORED INPUT",
            payload={"llm_ignore": True} if reason == "llm_ignore" else {},
            run_id="r1",
            request_id="req1",
        ),
        ConversationMessage(
            message_id="m2",
            conversation_id="c1",
            sequence=2,
            role=MessageRole.USER,
            kind=MessageKind.META,
            content="<system-reminder>\nUser-selected Scene:\n- Scene name: Refund\n</system-reminder>",
            payload={
                "attachment_type": "scene_reminder",
                "scene_context_id": "ctx1",
                "scene_selected": True,
            },
            run_id="r1",
            request_id="req1",
        ),
    )
    messages = ConversationContextBuilder.build_messages(
        None,
        summary="",
        history=history,
        skip_input_run_id="r1" if reason == "skipped" else "",
        current_input_message=None,
        active_scene_context_id="ctx1",
    )
    assert len(messages) == 1
    assert "Scene name: Refund" in messages[0].content
    assert "IGNORED INPUT" not in messages[0].content
