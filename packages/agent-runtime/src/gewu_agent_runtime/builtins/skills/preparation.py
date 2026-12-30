"""Per-turn Skill and Scene context preparation, argument expansion, and state reconciliation."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Any
from uuid import uuid4

from gewu_agent_runtime.builtins.skills.contracts import (
    INVOKED_SKILLS_KEY,
    MAX_LISTING_DESC_CHARS,
    REQUIRED_SKILL_KEY,
    SENT_SKILL_NAMES_KEY,
    SKILL_INVOCATION_ARGS_MAX_BYTES,
    SKILL_LISTING_LEAD,
    RuntimeVariableProvider,
    SceneCatalog,
    SceneDocument,
    SceneUnavailableError,
    SkillCapacityExceededError,
    SkillCatalog,
    SkillDocument,
    SkillInvocation,
    SkillRegistry,
    SkillTurnPreparation,
    SkillUnavailableError,
    UserSkillCommand,
    skill_key,
)
from gewu_agent_runtime.domain import ConversationMessage, MessageKind
from gewu_agent_runtime.invocation import InvocationTarget, InvocationTargetKind
from gewu_agent_runtime.tools import ToolContext


async def prepare_skill_turn(
    *,
    metadata: Mapping[str, Any],
    invocation_target: InvocationTarget | None,
    tool_context: ToolContext,
    skill_catalog: SkillCatalog | None,
    scene_catalog: SceneCatalog | None,
    persisted_state: Mapping[str, Any] | None,
    max_visible_skills: int = 256,
    max_skill_listing_bytes: int = 256 * 1024,
    runtime_variables: RuntimeVariableProvider | None = None,
    default_scene_asset_key: str = "",
    run_id: str = "",
    resume: bool = False,
    resume_scene_asset_key: str | None = None,
    require_available_scene: bool = False,
    loaded_registry: SkillRegistry | None = None,
) -> SkillTurnPreparation:
    """Prepare Skill and Scene context for one Runtime turn."""

    registry = loaded_registry or (
        await SkillRegistry.load(
            skill_catalog,
            max_visible_skills=max_visible_skills,
        )
        if skill_catalog is not None
        else None
    )
    state = deepcopy(dict(persisted_state or {}))
    input_metadata = {
        key: deepcopy(value)
        for key, value in metadata.items()
        if key not in {"llm_ignore", "skill_command", "is_meta", "attachment_type", "attachments"}
    }
    messages: list[dict[str, Any]] = []
    scene_messages, scene_bytes = await _prepare_scene_context(
        invocation_target=invocation_target,
        scene_catalog=scene_catalog,
        registry=registry,
        state=state,
        run_id=run_id,
        resume=resume,
        resume_scene_asset_key=resume_scene_asset_key,
        require_available_scene=require_available_scene,
        default_scene_asset_key=default_scene_asset_key,
        tool_context=tool_context,
        runtime_variables=runtime_variables,
    )
    command = await _resolve_user_skill_command(invocation_target, registry)
    if (
        invocation_target is not None
        and invocation_target.kind is InvocationTargetKind.SKILL
        and command is None
    ):
        raise SkillUnavailableError("The selected Skill is no longer available.")
    listing = _new_skill_listing(
        registry,
        state,
        max_bytes=max_skill_listing_bytes,
    )

    if listing is not None:
        messages.append(listing)
        _mark_listing_sent(state, registry)
    messages.extend(scene_messages)

    if command is not None and not resume:
        variables = runtime_variables(tool_context, command.skill) if runtime_variables else {}
        invocation = expand_skill_invocation(
            command.skill,
            command.args,
            source="user",
            runtime_variables=variables,
        )
        input_metadata = {
            **input_metadata,
            "skill_command": {
                "asset_key": skill_key(command.skill),
                "skill_name": command.skill_name,
                "command_name": command.command_name,
                "args": command.args,
            },
        }
        selected_metadata = input_metadata.get("slash_target")
        if isinstance(selected_metadata, dict) and selected_metadata.get("kind") == "skill":
            selected_metadata["name"] = command.skill.name
        messages.extend(
            (
                _skill_command_message(command.command_name, command.args),
                _skill_content_message(command.skill_name, invocation.content),
            )
        )
        record_skill_invocation(state, invocation.metadata())
    dirty = state != dict(persisted_state or {})

    return SkillTurnPreparation(
        registry=registry,
        input_metadata=input_metadata,
        messages=tuple(messages),
        state=state,
        state_dirty=dirty,
        scene_context_bytes=scene_bytes,
    )


def record_skill_invocation(state: dict[str, Any], invocation: Mapping[str, Any]) -> bool:
    """Record compact invocation metadata without retaining expanded Skill text."""

    name = invocation.get("name") or invocation.get("skill_name")
    if not isinstance(name, str) or not name:
        return False
    invoked = state.get(INVOKED_SKILLS_KEY)
    values = dict(invoked) if isinstance(invoked, dict) else {}
    normalized = dict(invocation)
    if values.get(name) == normalized:
        return False
    values[name] = normalized
    state[INVOKED_SKILLS_KEY] = values
    return True


def prepare_required_skill(
    skill_document: SkillDocument,
    *,
    tool_context: ToolContext,
    persisted_state: Mapping[str, Any],
    runtime_variables: RuntimeVariableProvider | None = None,
) -> SkillTurnPreparation:
    """Supply a host-authorized workflow without replacing the user's input.

    Hosts decide whether the workflow is authorized. Retain one expanded copy
    until compaction reconciles away its content evidence, or its body changes.
    Arguments are empty: the question and images remain ordinary user input.
    """
    variables = runtime_variables(tool_context, skill_document) if runtime_variables else {}
    invocation = expand_skill_invocation(skill_document, source="host", runtime_variables=variables)
    content_hash = hashlib.sha256(invocation.content.encode("utf-8")).hexdigest()
    state = deepcopy(dict(persisted_state))
    previous = state.get(REQUIRED_SKILL_KEY)
    marker = {
        **invocation.metadata(),
        "asset_key": skill_key(skill_document),
        "content_hash": content_hash,
    }
    if previous == marker:
        return SkillTurnPreparation(state=state)
    state[REQUIRED_SKILL_KEY] = marker
    return SkillTurnPreparation(
        messages=(
            _skill_command_message(skill_document.name, "", source="host"),
            _skill_content_message(skill_document.name, invocation.content, source="host"),
        ),
        state=state,
        state_dirty=True,
    )


def reconcile_skill_state(
    messages: Sequence[ConversationMessage],
    state: dict[str, Any],
) -> bool:
    """Retain Skill markers only while their META evidence remains in context."""

    listing_names: set[str] = set()
    content_names: set[str] = set()
    required_names: set[str] = set()
    scene_context_ids: set[str] = set()
    scene_skill_contexts: set[tuple[str, str]] = set()
    for message in messages:
        if message.kind is not MessageKind.META:
            continue
        attachment_type = message.payload.get("attachment_type")
        context_id = message.payload.get("scene_context_id")
        if attachment_type == "skill_listing":
            raw_names = message.payload.get("skill_names")
            if isinstance(raw_names, (list, tuple)):
                listing_names.update(
                    value for value in raw_names if isinstance(value, str) and value
                )
        elif attachment_type == "skill_content":
            name = message.payload.get("skill_name")
            if isinstance(name, str) and name:
                content_names.add(name)
                if message.payload.get("skill_source") == "host":
                    required_names.add(name)
                if message.payload.get("skill_source") == "scene" and isinstance(context_id, str):
                    scene_skill_contexts.add((context_id, name))
        elif attachment_type == "scene_reminder" and isinstance(context_id, str):
            scene_context_ids.add(context_id)

    changed = False
    required = state.get(REQUIRED_SKILL_KEY)
    if isinstance(required, dict) and required.get("name") not in required_names:
        state.pop(REQUIRED_SKILL_KEY, None)
        changed = True
    scene_context = state.get("scene_context")
    if isinstance(scene_context, dict) and (
        scene_context.get("id") not in scene_context_ids
        or (
            scene_context.get("bound_skill_name")
            and (scene_context.get("id"), scene_context.get("bound_skill_name"))
            not in scene_skill_contexts
        )
    ):
        state.pop("scene_context", None)
        changed = True
    retained_sent = sorted(_sent_skill_names(state) & listing_names)
    if retained_sent:
        if state.get(SENT_SKILL_NAMES_KEY) != retained_sent:
            state[SENT_SKILL_NAMES_KEY] = retained_sent
            changed = True
    elif SENT_SKILL_NAMES_KEY in state:
        state.pop(SENT_SKILL_NAMES_KEY, None)
        changed = True

    raw_invoked = state.get(INVOKED_SKILLS_KEY)
    invoked = raw_invoked if isinstance(raw_invoked, dict) else {}
    retained_invoked = {name: value for name, value in invoked.items() if name in content_names}
    if retained_invoked:
        if state.get(INVOKED_SKILLS_KEY) != retained_invoked:
            state[INVOKED_SKILLS_KEY] = retained_invoked
            changed = True
    elif INVOKED_SKILLS_KEY in state:
        state.pop(INVOKED_SKILLS_KEY, None)
        changed = True
    return changed


def expand_skill_invocation(
    skill_document: SkillDocument,
    args: str | None = None,
    *,
    source: str = "model",
    runtime_variables: Mapping[str, str] | None = None,
) -> SkillInvocation:
    """Expand Claude-style arguments and host-provided runtime variables."""

    raw_args = (args or "").strip()
    content, replaced_args = _apply_argument_substitutions(
        skill_document.content,
        skill_document,
        raw_args,
    )
    for key, value in (runtime_variables or {}).items():
        content = content.replace(f"${{{key}}}", value)
    if raw_args and not replaced_args:
        content = f"{content}\n\nARGUMENTS: {raw_args}"
    return SkillInvocation(
        skill_name=skill_document.name,
        args=raw_args,
        base_path=skill_document.base_path,
        content=f"Base directory for this skill: {skill_document.base_path}\n\n{content}",
        source=source,
    )


def _apply_argument_substitutions(
    content: str,
    skill_document: SkillDocument,
    raw_args: str,
) -> tuple[str, bool]:
    replacements = _argument_replacements(skill_document, raw_args)
    if not replacements:
        return content, False
    replaced = False

    def replace_dollar(match: re.Match[str]) -> str:
        nonlocal replaced
        _key = match.group(1)
        if _key not in replacements:
            return match.group(0)
        replaced = True
        return replacements[_key]

    content = re.sub(
        r"\$(ARGUMENTS(?:\[\d+])?|\d+|[A-Za-z_][A-Za-z0-9_]*)",
        replace_dollar,
        content,
    )
    for key, value in replacements.items():
        for variant in (key, key.lower(), key.upper()):
            for template in (f"${{{variant}}}", f"{{{{{variant}}}}}"):
                if template in content:
                    replaced = True
                    content = content.replace(template, value)
    return content, replaced


def _argument_replacements(
    skill_document: SkillDocument,
    raw_args: str,
) -> dict[str, str]:
    if not raw_args:
        return {}
    try:
        tokens = shlex.split(raw_args)
    except ValueError:
        tokens = raw_args.split()
    replacements = {"ARGUMENTS": raw_args}
    for index, token in enumerate(tokens):
        replacements[str(index)] = token
        replacements[f"ARGUMENTS[{index}]"] = token
    key_values: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            continue
        key, parsed_value = token.split("=", 1)
        if key:
            key_values[key] = parsed_value
    for index, name in enumerate(skill_document.arguments):
        argument_value = key_values.get(name)
        if argument_value is None and index < len(tokens):
            argument_value = tokens[index]
        if argument_value is not None:
            replacements[name] = argument_value
    replacements.update(key_values)
    return replacements


async def _resolve_user_skill_command(
    invocation_target: InvocationTarget | None,
    registry: SkillRegistry | None,
) -> UserSkillCommand | None:
    if registry is None:
        return None
    if invocation_target is None or invocation_target.kind is not InvocationTargetKind.SKILL:
        return None
    skill_name = invocation_target.name.strip()
    args = invocation_target.arguments.strip()
    skill_document = None
    if invocation_target.resource_id:
        skill_document = await registry.get_skill_by_asset_key(invocation_target.resource_id)
    elif skill_name:
        skill_document = await registry.get_skill(skill_name)
    if skill_document is None or not skill_document.user_invocable:
        return None
    registry.select_asset(skill_key(skill_document))
    if len(args.encode()) > SKILL_INVOCATION_ARGS_MAX_BYTES:
        raise ValueError(f"Skill slash arguments exceed {SKILL_INVOCATION_ARGS_MAX_BYTES} bytes.")
    return UserSkillCommand(
        skill=skill_document,
        args=args,
        command_name=skill_document.name,
        skill_name=skill_document.name,
    )


_RESERVED_META_TAG_RE = re.compile(
    r"<(/?\s*(?:system-reminder|command-args|command-name|command-message|conversation-summary)\b)",
    re.IGNORECASE,
)


def _escape_meta_tags(text: str) -> str:
    return _RESERVED_META_TAG_RE.sub(r"&lt;\1", text)


def _new_skill_listing(
    registry: SkillRegistry | None,
    state: Mapping[str, Any],
    *,
    max_bytes: int,
) -> dict[str, Any] | None:
    if registry is None:
        return None
    sent = _sent_skill_names(state)
    skills = [
        value
        for value in sorted(registry.all(), key=lambda item: item.name)
        if not value.disable_model_invocation and value.name not in sent
    ]
    if not skills:
        return None
    entries: list[str] = []
    for value in skills:
        description = _listing_description(value)
        if len(description) > MAX_LISTING_DESC_CHARS:
            description = description[: MAX_LISTING_DESC_CHARS - 1] + "..."
        entries.append(f"- {_escape_meta_tags(value.name)}: {_escape_meta_tags(description)}")
    content = (
        f"<system-reminder>\n{SKILL_LISTING_LEAD}\n\n" + "\n".join(entries) + "\n</system-reminder>"
    )
    actual_bytes = len(content.encode())
    if actual_bytes > max_bytes:
        raise SkillCapacityExceededError(
            "Agent Skill listing exceeds configured limit of "
            f"{max_bytes} UTF-8 bytes (actual: {actual_bytes})."
        )
    return {
        "role": "user",
        "content": content,
        "is_meta": True,
        "attachment_type": "skill_listing",
        "skill_names": tuple(value.name for value in skills),
    }


def _mark_listing_sent(state: dict[str, Any], registry: SkillRegistry | None) -> None:
    if registry is None:
        return
    sent = _sent_skill_names(state)
    sent.update(value.name for value in registry.all() if not value.disable_model_invocation)
    state[SENT_SKILL_NAMES_KEY] = sorted(sent)


def _skill_command_message(skill_name: str, args: str, *, source: str = "user") -> dict[str, Any]:
    safe_name = _escape_meta_tags(skill_name)
    safe_args = _escape_meta_tags(args)
    content = "\n".join(
        (
            f"<command-message>{safe_name}</command-message>",
            f"<command-name>/{safe_name}</command-name>",
            f"<command-args>{safe_args}</command-args>",
        )
    )
    if source == "host":
        content = (
            "<system-reminder>\n"
            "The following skill is administrator-configured business guidance for this agent.\n"
            "Apply it alongside the current task and other loaded skills.\n"
            "</system-reminder>\n\n" + content
        )
    return {
        "role": "user",
        "content": content,
        "is_meta": True,
        "attachment_type": "skill_command_metadata",
        "skill_name": skill_name,
        "skill_source": source,
    }


def _skill_content_message(
    skill_name: str, content: str, *, source: str = "user"
) -> dict[str, Any]:
    return {
        "role": "user",
        "content": content,
        "is_meta": True,
        "attachment_type": "skill_content",
        "skill_name": skill_name,
        "skill_source": source,
    }


async def _prepare_scene_context(
    *,
    invocation_target: InvocationTarget | None,
    scene_catalog: SceneCatalog | None,
    registry: SkillRegistry | None,
    state: dict[str, Any],
    run_id: str,
    resume: bool,
    resume_scene_asset_key: str | None,
    require_available_scene: bool,
    default_scene_asset_key: str,
    tool_context: ToolContext,
    runtime_variables: RuntimeVariableProvider | None,
) -> tuple[list[dict[str, Any]], int]:
    new_selection = (
        not resume
        and invocation_target is not None
        and invocation_target.kind is InvocationTargetKind.SCENE
    )
    active = state.get("active_scene")
    if resume and resume_scene_asset_key is not None:
        asset_key = resume_scene_asset_key
        selected = (
            isinstance(active, dict)
            and active.get("asset_key") == asset_key
            and active.get("selected") is True
        )
    elif resume and not isinstance(active, dict):
        return [], 0
    elif (
        not new_selection
        and isinstance(active, dict)
        and (active.get("selected") is True or (resume and active.get("run_id") == run_id))
    ):
        asset_key = str(active.get("asset_key") or "")
        selected = active.get("selected") is True
    else:
        selected = new_selection
        asset_key = (
            invocation_target.resource_id
            if selected and invocation_target
            else default_scene_asset_key
        )
        if not asset_key:
            return [], 0
        active = {"run_id": run_id, "asset_key": asset_key, "selected": selected}
        state["active_scene"] = active
    if not asset_key:
        return [], 0
    scene = await scene_catalog.get_scene(asset_key) if scene_catalog is not None else None
    if scene is None:
        if new_selection or require_available_scene:
            raise SceneUnavailableError("The selected Scene is no longer available.")
        if not selected and isinstance(active, dict) and active.get("asset_key") == asset_key:
            active["asset_key"] = ""
        return [], 0
    messages: list[dict[str, Any]] = []
    invocation = None
    document = None
    if scene.required_skill_asset_key:
        document = (
            await registry.get_skill_by_asset_key(scene.required_skill_asset_key)
            if registry is not None
            else None
        )
        if document is None or not document.content.strip():
            if new_selection or require_available_scene or (not selected and not resume):
                raise SceneUnavailableError("The Scene's bound Skill is no longer available.")
            return [], 0
        variables = runtime_variables(tool_context, document) if runtime_variables else {}
        invocation = expand_skill_invocation(document, source="scene", runtime_variables=variables)
        assert registry is not None
        registry.select_asset(scene.required_skill_asset_key)
    content = _scene_reminder_content(scene, registry, selected=selected)
    fingerprint = hashlib.sha256(
        json.dumps(
            (
                content,
                scene.required_skill_asset_key,
                invocation.content if invocation else (document.content if document else ""),
                document.base_path if document else "",
            )
        ).encode()
    ).hexdigest()
    size = len(content.encode()) + (len(invocation.content.encode()) + 512 if invocation else 0)
    previous = state.get("scene_context")
    if (
        isinstance(previous, dict)
        and previous.get("id")
        and previous.get("asset_key") == asset_key
        and previous.get("content_hash") == fingerprint
        and (previous.get("run_id") == run_id or (selected and not new_selection))
    ):
        return [], size
    context_id = uuid4().hex
    state["scene_context"] = {
        "id": context_id,
        "run_id": run_id,
        "asset_key": asset_key,
        "content_hash": fingerprint,
        "bound_skill_name": invocation.skill_name if invocation else "",
    }
    messages.append(
        {
            "role": "user",
            "content": content,
            "is_meta": True,
            "attachment_type": "scene_reminder",
            "scene_context_id": context_id,
            "scene_selected": selected,
            "skill_name": scene.name,
        }
    )
    if invocation is not None:
        messages.extend(
            (
                {
                    **_skill_command_message(invocation.skill_name, "", source="scene"),
                    "scene_context_id": context_id,
                },
                {
                    **_skill_content_message(
                        invocation.skill_name, invocation.content, source="scene"
                    ),
                    "scene_context_id": context_id,
                },
            )
        )
    return messages, size


def _scene_reminder_content(
    scene: SceneDocument,
    registry: SkillRegistry | None,
    *,
    selected: bool = True,
) -> str:
    scene_path = scene.workspace_path.rstrip("/") or "/"
    lines = [
        "User-selected Scene:" if selected else "Default Scene for this task:",
        f"- Scene name: {_escape_meta_tags(scene.name)}",
        f"- Scene entry path: {_escape_meta_tags(scene_path)}",
    ]
    skill_name = (
        registry.skill_name_for_asset_key(scene.required_skill_asset_key)
        if registry is not None and scene.required_skill_asset_key
        else ""
    )
    if skill_name:
        lines.append(f"- Bound skill: {_escape_meta_tags(skill_name)}")
    lines.append(
        "This is the current Scene until the user selects another Scene."
        if selected
        else "This Scene applies to the current task and its clarification replies."
    )
    return "<system-reminder>\n" + "\n".join(lines) + "\n</system-reminder>"


def _sent_skill_names(state: Mapping[str, Any]) -> set[str]:
    raw = state.get(SENT_SKILL_NAMES_KEY)
    if not isinstance(raw, list):
        return set()
    return {str(value) for value in raw if str(value)}


def _listing_description(skill_document: SkillDocument) -> str:
    description = skill_document.description.strip()
    when_to_use = (skill_document.when_to_use or "").strip()
    if description and when_to_use:
        return f"{description} - {when_to_use}"
    return when_to_use or description
