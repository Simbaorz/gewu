"""Relationship checks shared by durable child-run stores."""

from gewu_agent_runtime.domain import (
    AgentRun,
    AgentRunStatus,
    Conversation,
    ConversationMessage,
    MessageKind,
)
from gewu_agent_runtime.persistence.errors import ConcurrentWriteError


def validate_child_run(
    conversation: Conversation,
    run: AgentRun,
    parent: Conversation | None,
    parent_run: AgentRun | None,
    tool_message: ConversationMessage | None,
) -> None:
    if (
        parent is None
        or parent_run is None
        or tool_message is None
        or parent_run.status is not AgentRunStatus.RUNNING
        or parent.active_run_id != parent_run.run_id
        or parent_run.conversation_id != parent.conversation_id
        or conversation.conversation_type != "subagent"
        or conversation.parent_conversation_id != parent.conversation_id
        or conversation.owner != parent.owner
        or run.invoker != parent_run.invoker
        or run.conversation_id != conversation.conversation_id
        or run.parent_run_id != parent_run.run_id
        or run.parent_tool_message_id != tool_message.message_id
        or tool_message.conversation_id != parent.conversation_id
        or tool_message.run_id != parent_run.run_id
        or tool_message.kind is not MessageKind.TOOL_USE
        or run.status is not AgentRunStatus.PENDING
        or run.idempotency_key is not None
        or conversation.active_run_id is not None
    ):
        raise ConcurrentWriteError("Invalid or inactive parent tool call for child execution.")
