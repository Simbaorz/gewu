"""Host-bound Bash tool contract and capability-based model descriptions."""

from __future__ import annotations

import inspect
from textwrap import indent

from pydantic import BaseModel, ConfigDict

from gewu_agent_runtime.tools import Tool, ToolContext, ToolResult, tool, with_tool_description

MAX_TIMEOUT_MS = 600_000


class BashOutput(BaseModel):
    """Common execution result, including independently truncated output streams."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    interrupted: bool = False
    error: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class BashDescriptionProfile(BaseModel):
    """Host-provided capability facts; execution authorization stays with the host."""

    model_config = ConfigDict(frozen=True)

    relative_root: str = "the session's default workspace root"
    allowed_commands: tuple[str, ...] | None = None
    file_tool_names: tuple[str, ...] = ()
    usage_notes: tuple[str, ...] = ()
    command_usage: tuple[str, ...] = ()
    execution_notes: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()


DEFAULT_BASH_DESCRIPTION_PROFILE = BashDescriptionProfile()


def _description(profile: BashDescriptionProfile) -> str:
    preferred = (
        "    Preferred file tools: " + ", ".join(profile.file_tool_names) + ".\n"
        "    Use these dedicated tools when they can complete the task.\n"
        if profile.file_tool_names
        else ""
    )
    if profile.allowed_commands is None:
        allowed = "    Use only commands approved by the execution environment."
    elif profile.allowed_commands:
        allowed = "    Allowed commands: " + ", ".join(profile.allowed_commands) + "."
    else:
        allowed = "    No commands are available in this context."
    command_usage = (
        "    Supported options (other options are rejected):\n"
        + indent("\n".join(profile.command_usage), "        ")
        if profile.command_usage
        else ""
    )
    usage_notes = "\n".join("    - " + note for note in profile.usage_notes)
    execution_notes = "\n".join("    - " + note for note in profile.execution_notes)
    examples = (
        "\n    Examples:\n" + indent("\n".join(profile.examples), "        ")
        if profile.examples
        else ""
    )
    return f"""Execute an approved, non-interactive command in the current workspace.

    Use this when the available dedicated tools cannot complete the task.

    Usage:
{preferred}    - Use only commands and syntax supported by the execution environment.
    - Relative paths resolve under {profile.relative_root}.
{usage_notes}

{allowed}

{command_usage}

    Notes:
    - Execution limits are controlled by the server.
    - Automatic retries are disabled. Check the current state before retrying
      operations with side effects.
{execution_notes}

    Args:
        command: Non-empty command using the supported commands and syntax.
            Use workspace paths and quote paths containing spaces.
        description: Optional short action summary, such as Count report lines
            or Deduplicate a file list.

    Returns:
        A JSON object with stdout, stderr, exit_code, stdout_truncated,
        stderr_truncated, interrupted and error.
        Truncation flags indicate whether the returned output was shortened.

        Interpret exit_code together with stderr and error; empty stdout
        does not prove success.
{examples}
""".strip()


@tool(
    name="bash",
    description=_description(DEFAULT_BASH_DESCRIPTION_PROFILE),
    category="execution",
    writes_workspace=True,
)
async def bash(
    command: str,
    description: str = "",  # noqa
    *,
    runtime: ToolContext,  # noqa
) -> ToolResult:
    """Delegate one approved command to the host-bound executor."""

    del description
    if not command.strip():
        return ToolResult(
            output=BashOutput(exit_code=-1, error="Command cannot be empty"),
            is_error=True,
        )
    executor = runtime.bash_executor
    if executor is None:
        return ToolResult(
            output=BashOutput(exit_code=-1, error="No bash executor configured."),
            is_error=True,
        )
    result = executor(command, _normalize_timeout(runtime.bash_default_timeout_ms))
    if inspect.isawaitable(result):
        result = await result
    return result


def build_bash_tool(profile: BashDescriptionProfile = DEFAULT_BASH_DESCRIPTION_PROFILE) -> Tool:
    """Bind host capability facts without changing the Bash input or execution contract."""

    return with_tool_description(bash, _description(profile))


def _normalize_timeout(timeout_ms: int) -> int:
    """Bound the server-owned execution budget."""

    return min(max(int(timeout_ms), 1_000), MAX_TIMEOUT_MS)
