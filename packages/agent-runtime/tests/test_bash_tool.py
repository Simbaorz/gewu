"""Bash tool contract tests independent of a subscriber command policy."""

from __future__ import annotations

import asyncio

import pytest

from gewu_agent_runtime.builtins import BashDescriptionProfile, BashOutput, bash, build_bash_tool
from gewu_agent_runtime.tools import ToolContext, ToolResult
from gewu_agent_runtime.workspace import WorkspaceSession


def test_bash_contract_uses_server_limits() -> None:
    assert set(bash.input_schema["properties"]) == {"command", "description"}
    assert bash.input_schema["required"] == ["command"]
    assert bash.input_schema["additionalProperties"] is False
    assert "timeout" not in bash.description.lower()
    assert "stdout_truncated" in bash.description and "stderr_truncated" in bash.description
    assert "/workspace/private" not in bash.description


def test_bash_description_profiles_share_one_contract_without_mutating_the_default() -> None:
    original_description = bash.description
    original_schema = bash.input_schema.copy()
    first = build_bash_tool(
        BashDescriptionProfile(
            relative_root="/work",
            allowed_commands=("echo",),
            file_tool_names=("read",),
            usage_notes=("Use /work paths only.",),
            command_usage=("echo: text ...",),
            execution_notes=("Pipes are unsupported.",),
            examples=('bash(command="echo ready")',),
        )
    )
    second = build_bash_tool(
        BashDescriptionProfile(relative_root="/other", allowed_commands=("pwd",))
    )
    assert "Allowed commands: echo." in first.description
    assert "Preferred file tools: read." in first.description
    assert "echo: text ..." in first.description
    assert "Use /work paths only." in first.description
    assert "Pipes are unsupported." in first.description
    assert 'bash(command="echo ready")' in first.description
    assert "Allowed commands: pwd." in second.description and "/work" not in second.description
    assert first.function is second.function is bash.function
    assert first.input_schema == second.input_schema == original_schema
    assert bash.description == original_description and bash.input_schema == original_schema


def test_empty_command_profile_does_not_invent_available_commands() -> None:
    tool = build_bash_tool(BashDescriptionProfile(allowed_commands=()))
    assert "No commands are available" in tool.description
    assert 'bash(command="pwd")' not in tool.description


def test_bash_output_has_uniform_truncation_flags() -> None:
    output = BashOutput(stdout="partial", stdout_truncated=True)
    assert output.model_dump() == {
        "stdout": "partial",
        "stderr": "",
        "exit_code": 0,
        "interrupted": False,
        "error": "",
        "stdout_truncated": True,
        "stderr_truncated": False,
    }


async def test_bash_uses_host_executor_and_configured_default_timeout(
    workspace: WorkspaceSession,
) -> None:
    calls: list[tuple[str, int]] = []

    async def execute(command: str, timeout_ms: int) -> ToolResult:
        calls.append((command, timeout_ms))
        return ToolResult(output=BashOutput(stdout="ok"))

    runtime = ToolContext(
        conversation_id="conversation-1",
        run_id="run-1",
        workspace=workspace,
        bash_executor=execute,
        bash_default_timeout_ms=4_321,
    )

    for arguments in (
        {"command": "date"},
        {"command": "date", "timeout": "900000"},
        {"command": "date", "timeout": 1},
    ):
        result = await bash.execute(arguments, runtime)
        assert not result.is_error and result.output_payload()["stdout"] == "ok"
    assert calls == [("date", 4_321)] * 3


async def test_bash_preserves_executor_output_and_executes_failures_once(
    workspace: WorkspaceSession,
) -> None:
    calls = 0
    output = BashOutput(stderr="failed", exit_code=2, stderr_truncated=True)

    def execute(command: str, timeout_ms: int) -> ToolResult:
        nonlocal calls
        calls += 1
        return ToolResult(output=output, is_error=True)

    context = ToolContext(
        conversation_id="conversation-1",
        run_id="run-1",
        workspace=workspace,
        bash_executor=execute,
    )
    result = await build_bash_tool().execute({"command": "echo value"}, context)
    assert result.is_error and result.output is output
    assert result.output_payload()["stderr_truncated"] is True
    assert calls == 1


async def test_bash_propagates_execution_cancellation(workspace: WorkspaceSession) -> None:
    async def execute(command: str, timeout_ms: int) -> ToolResult:
        raise asyncio.CancelledError

    context = ToolContext(
        conversation_id="conversation-1",
        run_id="run-1",
        workspace=workspace,
        bash_executor=execute,
    )
    with pytest.raises(asyncio.CancelledError):
        await bash.execute({"command": "echo value"}, context)


async def test_bash_rejects_empty_command_and_missing_executor(
    workspace: WorkspaceSession,
) -> None:
    runtime = ToolContext(
        conversation_id="conversation-1",
        run_id="run-1",
        workspace=workspace,
    )

    empty = await bash.execute({"command": "  "}, runtime)
    missing = await bash.execute({"command": "date"}, runtime)

    assert empty.output_payload()["error"] == "Command cannot be empty"
    assert missing.output_payload()["error"] == "No bash executor configured."
    assert empty.is_error is True
    assert missing.is_error is True
