"""Reference `skill` tool binding over an authorized Skill catalog."""

from __future__ import annotations

from typing import Any

from gewu_agent_runtime.builtins.skills.contracts import (
    RuntimeVariableProvider,
    SkillCatalog,
    SkillOutput,
    SkillRegistry,
)
from gewu_agent_runtime.builtins.skills.preparation import expand_skill_invocation
from gewu_agent_runtime.tools import Tool, ToolContext, ToolResult, ToolSet, tool


def bind_skill_tool(
    tool_set: ToolSet,
    registry: SkillRegistry | None,
    *,
    runtime_variables: RuntimeVariableProvider | None = None,
) -> ToolSet:
    """Replace the authorized `skill` Tool with its per-turn catalog binding."""

    if registry is None or tool_set.get(skill.name) is None:
        return tool_set
    tools = tuple(
        (
            skill_tool(registry, runtime_variables=runtime_variables)
            if value.name == skill.name
            else value
        )
        for value in tool_set.all()
    )
    return ToolSet(tools, name=tool_set.name, version=tool_set.version)


@tool(name="skill", category="execution")
async def skill(
    name: str,  # noqa
    args: str | None = None,  # noqa
    *,
    runtime: ToolContext,  # noqa
) -> ToolResult:
    """Invoke a skill by name.

    Skills provide specialized capabilities and domain knowledge for specific
    tasks. When you invoke a skill, the skill content is loaded from the current
    readable skill set and injected into the conversation as a user message,
    effectively activating that expert workflow.

    Usage:
    - Use this tool when the available skill list or user request indicates a
      matching skill should handle the task.
    - Use the skill name and optional arguments.
    - Only skills readable in the current context can be invoked.
    - Do not invoke a skill when the current turn already contains a
      <command-name>...</command-name> tag for that skill. That means the user
      already loaded it directly.

    Args:
        name: The skill name to invoke.
        args: Optional arguments for the skill as a string.

    Returns:
        A JSON object with skill_name, description, invoked and error.
        invoked indicates whether the skill was successfully loaded.

        The skill's full content is injected into the conversation as a user
        message for the next model turn.
    """

    del name, args, runtime
    return ToolResult(
        output=SkillOutput(error="No skill resolver configured", invoked=False),
        is_error=True,
    )


def skill_tool(
    catalog: SkillCatalog,
    *,
    runtime_variables: RuntimeVariableProvider | None = None,
) -> Tool:
    """Bind the exact Skill contract to an already-authorized host catalog."""

    async def execute(arguments: dict[str, Any], context: ToolContext) -> ToolResult:
        name = str(arguments.get("name") or "")
        raw_args = arguments.get("args")
        args = None if raw_args is None else str(raw_args)
        skill_document = await catalog.get_skill(name)
        if skill_document is None:
            return ToolResult(
                output=SkillOutput(error=f"Skill '{name}' not found", invoked=False),
                is_error=True,
            )
        if skill_document.disable_model_invocation:
            return ToolResult(
                output=SkillOutput(
                    error=f"Skill '{name}' cannot be invoked by the model",
                    invoked=False,
                ),
                is_error=True,
            )
        variables = runtime_variables(context, skill_document) if runtime_variables else {}
        invocation = expand_skill_invocation(
            skill_document,
            args,
            source="model",
            runtime_variables=variables,
        )
        return ToolResult(
            output=SkillOutput(
                skill_name=name,
                description=skill_document.description,
                invoked=True,
            ),
            extra={"skill_invocation": invocation.metadata()},
            new_messages=(
                {
                    "role": "user",
                    "content": invocation.content,
                    "is_meta": True,
                    "attachment_type": "skill_content",
                    "skill_name": invocation.skill_name,
                    "skill_source": "model",
                },
            ),
        )

    return skill.model_copy(update={"function": execute})


def load_skill_tool(catalog: SkillCatalog) -> Tool:
    """Compatibility alias for callers migrating to the exact `skill` Tool."""

    return skill_tool(catalog)
