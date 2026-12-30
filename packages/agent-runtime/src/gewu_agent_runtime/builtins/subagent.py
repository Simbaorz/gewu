"""Host-neutral delegation tool and its model-visible contracts."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from gewu_agent_runtime.tools import Tool, ToolContext, ToolError, ToolResult


class SubAgentDescriptor(BaseModel):
    """One host-provided subagent available to the parent agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = ""


class DelegateAgentInput(BaseModel):
    """The model supplies a target and task, never identity or execution settings."""

    model_config = ConfigDict(extra="forbid")

    agent_key: str
    task: str = Field(min_length=1, max_length=16000)


class SubAgentResult(BaseModel):
    """Result returned from child execution to the parent tool call."""

    status: str
    content: str = ""
    error: str = ""
    truncated: bool = False


SubAgentDelegate = Callable[[str, str, ToolContext], Awaitable[SubAgentResult]]


def _description(agents: Sequence[SubAgentDescriptor]) -> str:
    available = "\n".join(f"- {agent.key} ({agent.name}): {agent.description}" for agent in agents)
    return f"""Delegate a self-contained task to an available subagent.

Use this when a listed subagent's specialization matches part of the current task.

Usage:
    - Choose only from the subagents listed below; do not guess other targets.
    - The child has an independent context and does not automatically receive
      the parent conversation. Supply the facts and requirements it needs.
    - Collect missing user input yourself before delegating.
    - Execution limits are controlled by the host. Each accepted delegation
      attempt uses one call from this tool's budget, including failed attempts.

Args:
    agent_key: Exact key from Available subagents, rather than its display name.
    task: Task instructions, relevant context and the requested result,
        between 1 and 16000 characters.

Returns:
    A JSON object with status, content, error and truncated.
    status is completed, needs_input or failed. Read content for the result;
    needs_input requires the parent to collect missing information, and failed
    does not indicate successful task completion.
    truncated indicates that the returned content was shortened; omitted
    details must not be treated as verified facts.

Available subagents:
{available or '- none'}
""".strip()


def build_delegate_agent_tool(
    *,
    agents: Sequence[SubAgentDescriptor],
    delegate: SubAgentDelegate,
    max_delegations: int,
) -> Tool:
    """Bind host-authorized child execution and one parent-turn delegation budget.

    The host owns identity, authorization, model/tool selection and child resource
    preparation. Bind a new tool for each parent execution; children receive only
    the capabilities supplied by the host.
    """

    descriptors = tuple(agents)
    keys = frozenset(agent.key for agent in descriptors)
    if len(keys) != len(descriptors):
        raise ValueError("SubAgent keys must be unique.")
    if max_delegations < 0:
        raise ValueError("Delegation budget cannot be negative.")
    remaining = max_delegations

    async def execute(arguments: dict[str, Any], parent: ToolContext) -> ToolResult:
        nonlocal remaining
        value = DelegateAgentInput.model_validate(arguments)
        if value.agent_key not in keys or remaining <= 0:
            return ToolResult(
                output=ToolError(
                    error="SubAgent is unavailable or the delegation limit was reached."
                ),
                is_error=True,
            )
        # Reserve before awaiting the host so concurrent calls share the same cap.
        remaining -= 1
        try:
            result = await delegate(value.agent_key, value.task, parent)
        except Exception:
            result = SubAgentResult(status="failed", error="subagent_execution_failed")
        return ToolResult(output=result.model_dump(), is_error=result.status == "failed")

    schema = DelegateAgentInput.model_json_schema()
    schema["properties"]["agent_key"]["enum"] = [agent.key for agent in descriptors]
    return Tool(
        name="delegate_agent",
        description=_description(descriptors),
        input_schema=schema,
        function=execute,
        category="execution",
    )
