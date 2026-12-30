"""Rebuild provider-neutral model context from the append-only message log."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from gewu_agent_runtime.domain import ConversationMessage, FileStateCache, MessageKind
from gewu_agent_runtime.invocation import input_content_with_subagent_selection
from gewu_agent_runtime.llm import ContentPart, ContentPartType, Message, MessageRole, ToolCall
from gewu_agent_runtime.persistence import RuntimeStore

SUMMARY_TAG = "conversation-summary"
COMPACTABLE_TOOL_RESULT_NAMES = frozenset(
    {
        "append",
        "bash",
        "delete",
        "edit",
        "glob",
        "grep",
        "read",
        "write",
    }
)
DEFAULT_MICRO_COMPACT_EXCLUDED_TOOL_NAMES = frozenset(
    {
        "ask_user",
        "skill",
        "delegate_agent",
    }
)
CLEARED_TOOL_RESULT_CONTENT = "[Old tool result content cleared]"
CLEARED_TOOL_RESULT_PAYLOAD = {
    "cleared": True,
    "message": CLEARED_TOOL_RESULT_CONTENT,
}
DEFAULT_KEEP_RECENT_TOOL_RESULTS = 5


class MicroCompactPolicy(BaseModel):
    """Per-turn Micro Compact rules for clearing older tool results."""

    model_config = ConfigDict(frozen=True)

    keep_recent_tool_results: int = Field(default=DEFAULT_KEEP_RECENT_TOOL_RESULTS, ge=0)
    tool_mode: Literal["all", "selected"] = "all"
    tool_names: frozenset[str] = frozenset()
    excluded_tool_names: frozenset[str] = DEFAULT_MICRO_COMPACT_EXCLUDED_TOOL_NAMES

    @field_validator("tool_names", "excluded_tool_names", mode="before")
    @classmethod
    def _normalize_tool_name_set(cls, value: object) -> object:
        if isinstance(value, (set, frozenset, list, tuple)):
            return frozenset(
                stripped
                for item in value
                if isinstance(item, str) and (stripped := item.strip())
            )
        return value

    def is_compactable_tool(self, tool_name: str) -> bool:
        normalized = tool_name.strip()
        if not normalized:
            return False
        if self.tool_mode == "selected":
            return normalized in self.tool_names
        return normalized not in self.excluded_tool_names


DEFAULT_HISTORY_PAGE_SIZE = 500
LEGACY_TRUNCATED_READ_MARKER = "...(truncated at "
INTERRUPTED_TOOL_RESULT_CONTENT = json.dumps(
    {
        "error": "Tool execution was interrupted. The result is unavailable and the outcome is unknown. Do not assume success.",
    }
)


class ConversationContextBuilder:
    """Build model messages from the latest valid compaction boundary."""

    def __init__(
        self,
        store: RuntimeStore,
        *,
        keep_recent_tool_results: int = DEFAULT_KEEP_RECENT_TOOL_RESULTS,
        history_page_size: int = DEFAULT_HISTORY_PAGE_SIZE,
    ) -> None:
        if history_page_size <= 0:
            raise ValueError("history_page_size must be greater than zero")
        self._store = store
        self.keep_recent_tool_results = max(0, keep_recent_tool_results)
        self.history_page_size = history_page_size

    async def build(
        self,
        conversation_id: str,
        *,
        system_prompt: str = "",
        file_state_cache: FileStateCache | None = None,
        skip_input_run_id: str = "",
        current_input_message: Message | None = None,
        include_required_skill: bool = True,
        active_scene_context_id: str | None = None,
        micro_compact_policy: MicroCompactPolicy | None = None,
    ) -> list[Message]:
        compaction = await self._store.get_latest_compaction(conversation_id)
        boundary = compaction.through_sequence if compaction is not None else 0
        persisted = await self._load_history_pages(
            conversation_id,
            after_sequence=boundary,
        )
        keep_recent = (
            micro_compact_policy.keep_recent_tool_results
            if micro_compact_policy is not None
            else self.keep_recent_tool_results
        )
        compacted = self.compact_history_messages(
            persisted,
            keep_recent_tool_results=keep_recent,
            micro_compact_policy=micro_compact_policy,
        )
        self.reconcile_file_state(compacted, file_state_cache)
        return self.build_messages(
            Message.system(system_prompt.strip()) if system_prompt.strip() else None,
            summary=compaction.summary if compaction is not None else "",
            history=compacted,
            skip_input_run_id=skip_input_run_id,
            current_input_message=current_input_message,
            include_required_skill=include_required_skill,
            active_scene_context_id=active_scene_context_id,
        )

    async def _load_history_pages(
        self,
        conversation_id: str,
        *,
        after_sequence: int,
    ) -> tuple[ConversationMessage, ...]:
        """Load complete post-boundary history through bounded ascending pages."""

        messages: list[ConversationMessage] = []
        cursor = after_sequence
        while True:
            page = await self._store.list_message_page(
                conversation_id,
                after_sequence=cursor,
                limit=self.history_page_size,
            )
            if not page:
                break
            next_cursor = page[-1].sequence
            if next_cursor <= cursor:
                raise RuntimeError("Message history page did not advance the sequence cursor.")
            messages.extend(page)
            cursor = next_cursor
            if len(page) < self.history_page_size:
                break
        return tuple(messages)

    @classmethod
    def build_messages(
        cls,
        system_message: Message | None,
        *,
        summary: str,
        history: Sequence[ConversationMessage],
        skip_input_run_id: str = "",
        current_input_message: Message | None = None,
        include_required_skill: bool = True,
        active_scene_context_id: str | None = None,
    ) -> list[Message]:
        """Assemble one normalized provider-neutral model request."""

        messages: list[Message] = []
        attached_reminder: tuple[str, str] | None = None
        if active_scene_context_id is not None:
            history = [
                value
                for value in history
                if not (
                    value.kind is MessageKind.META
                    and (
                        value.payload.get("attachment_type") == "scene_reminder"
                        or value.payload.get("skill_source") == "scene"
                    )
                    and value.payload.get("scene_context_id") != active_scene_context_id
                )
            ]
            reminder = next(
                (
                    value
                    for value in reversed(history)
                    if value.kind is MessageKind.META
                    and value.payload.get("attachment_type") == "scene_reminder"
                    and value.payload.get("scene_selected") is True
                ),
                None,
            )
            if reminder is not None:
                if current_input_message is not None and reminder.run_id == skip_input_run_id:
                    (current_input_message,) = cls.normalize(
                        (current_input_message, Message.user(reminder.content))
                    )
                    history = [value for value in history if value is not reminder]
                elif any(
                    value.kind is MessageKind.INPUT
                    and value.run_id == reminder.run_id
                    and value.run_id != skip_input_run_id
                    and value.payload.get("llm_ignore") is not True
                    for value in history
                ):
                    attached_reminder = (reminder.run_id, reminder.content)
                    history = [value for value in history if value is not reminder]
        if system_message is not None:
            messages.append(system_message)
        required = [
            value
            for value in history
            if value.kind is MessageKind.META and value.payload.get("skill_source") == "host"
        ]
        if required and include_required_skill:
            messages.extend(cls.convert_messages(required[-2:]))
        history = [
            value
            for value in history
            if not (value.kind is MessageKind.META and value.payload.get("skill_source") == "host")
        ]
        if summary.strip():
            messages.append(Message.user(f"<{SUMMARY_TAG}>\n{summary.strip()}\n</{SUMMARY_TAG}>"))
        messages.extend(
            cls.convert_messages(
                history,
                skip_input_run_id=skip_input_run_id,
                attached_reminder=attached_reminder,
            )
        )
        if current_input_message is not None:
            messages.append(current_input_message)
        return cls.normalize(messages)

    @classmethod
    def reconcile_file_state(
        cls,
        messages: Sequence[ConversationMessage],
        file_state_cache: FileStateCache | None,
    ) -> None:
        """Keep writable state only while its real Read evidence remains in context."""

        if file_state_cache is None:
            return
        retained_reads: set[tuple[str, int, int]] = set()
        for message in messages:
            result = cls._retained_read_result(message)
            if result is None:
                continue
            file_path = result.get("file_path")
            start_line = result.get("start_line")
            num_lines = result.get("num_lines")
            if (
                isinstance(file_path, str)
                and file_path
                and isinstance(start_line, int)
                and isinstance(num_lines, int)
            ):
                retained_reads.add((file_path, start_line, num_lines))
        file_state_cache.retain_read_states(retained_reads)

    @staticmethod
    def _retained_read_result(message: ConversationMessage) -> dict[str, Any] | None:
        if (
            message.kind is not MessageKind.TOOL_RESULT
            or message.payload.get("is_error") is True
            or message.payload.get("tool_name") != "read"
        ):
            return None
        result = message.payload.get("result")
        if not isinstance(result, dict):
            return None
        if (
            result.get("type") != "text"
            or result.get("cleared") is True
            or result.get("unchanged") is True
            or result.get("truncated") is True
        ):
            return None
        content = result.get("content")
        if isinstance(content, str) and LEGACY_TRUNCATED_READ_MARKER in content:
            return None
        return result

    @classmethod
    def compact_history_messages(
        cls,
        messages: Sequence[ConversationMessage],
        *,
        keep_recent_tool_results: int = DEFAULT_KEEP_RECENT_TOOL_RESULTS,
        micro_compact_policy: MicroCompactPolicy | None = None,
    ) -> Sequence[ConversationMessage]:
        """Replace older low-value Tool results in only the model projection."""

        keep_recent_tool_results = max(0, keep_recent_tool_results)
        eligible_indexes = [
            index
            for index, message in enumerate(messages)
            if cls._is_compactable_tool_result(message, micro_compact_policy=micro_compact_policy)
        ]
        if not eligible_indexes:
            return messages
        keep_indexes = (
            set(eligible_indexes[-keep_recent_tool_results:]) if keep_recent_tool_results else set()
        )
        compacted: list[ConversationMessage] = []
        for index, message in enumerate(messages):
            if index not in eligible_indexes or index in keep_indexes:
                compacted.append(message)
                continue
            compacted.append(
                message.model_copy(
                    update={
                        "payload": {
                            **message.payload,
                            "result": CLEARED_TOOL_RESULT_PAYLOAD.copy(),
                        }
                    }
                )
            )
        return compacted

    @classmethod
    def compactable_tool_result_count(
        cls,
        messages: Sequence[ConversationMessage],
        *,
        micro_compact_policy: MicroCompactPolicy | None = None,
    ) -> int:
        """Count successful low-value Tool results eligible for Micro Compact."""

        return sum(
            cls._is_compactable_tool_result(message, micro_compact_policy=micro_compact_policy)
            for message in messages
        )

    @staticmethod
    def _is_compactable_tool_result(
        message: ConversationMessage,
        *,
        micro_compact_policy: MicroCompactPolicy | None = None,
    ) -> bool:
        if message.kind is not MessageKind.TOOL_RESULT:
            return False
        if message.payload.get("is_error") is True:  # noqa
            return False
        tool_name = message.payload.get("tool_name")
        if not isinstance(tool_name, str):
            return False
        if micro_compact_policy is not None:
            return micro_compact_policy.is_compactable_tool(tool_name)
        return tool_name in COMPACTABLE_TOOL_RESULT_NAMES

    @classmethod
    def convert_messages(
        cls,
        values: Sequence[ConversationMessage],
        *,
        skip_input_run_id: str = "",
        attached_reminder: tuple[str, str] | None = None,
    ) -> list[Message]:
        """Convert persisted messages while preserving tool-call structure."""

        converted: list[Message] = []
        batch: list[ConversationMessage] = []
        batch_id = ""
        ordered: list[ConversationMessage] = []
        pending_input: ConversationMessage | None = None
        for value in values:
            if pending_input is not None and (
                value.kind not in {MessageKind.META, MessageKind.IMAGE_ANALYSIS}
                or value.run_id != pending_input.run_id
            ):
                ordered.append(pending_input)
                pending_input = None
            if value.kind is MessageKind.INPUT:
                pending_input = value
            else:
                ordered.append(value)
        if pending_input is not None:
            ordered.append(pending_input)
        for value in ordered:
            if (
                skip_input_run_id
                and value.kind is MessageKind.INPUT
                and value.run_id == skip_input_run_id
            ):
                continue
            if value.payload.get("llm_ignore") is True:  # noqa
                continue
            if value.kind is MessageKind.TOOL_USE:
                response_id = str(value.payload.get("assistant_message_id") or value.message_id)
                if batch and response_id != batch_id:
                    converted.extend(cls._convert_tool_batch(batch))
                    batch = []
                batch_id = response_id
                batch.append(value)
                continue
            if batch and value.kind in {MessageKind.TOOL_RESULT, MessageKind.META}:
                batch.append(value)
                continue
            if batch:
                converted.extend(cls._convert_tool_batch(batch))
                batch = []
                batch_id = ""
            message = cls.convert_message(value)
            if message is not None:
                if (
                    attached_reminder is not None
                    and value.kind is MessageKind.INPUT
                    and value.run_id == attached_reminder[0]
                ):
                    (message,) = cls.normalize((message, Message.user(attached_reminder[1])))
                converted.append(message)
        if batch:
            converted.extend(cls._convert_tool_batch(batch))
        return converted

    @classmethod
    def _convert_tool_batch(cls, values: Sequence[ConversationMessage]) -> list[Message]:
        """Pair persisted calls with results before tool-added hints in the model projection."""

        calls: list[ToolCall] = []
        results: list[Message] = []
        extra: list[Message] = []
        for value in values:
            message = cls.convert_message(value)
            if message is None:
                continue
            if value.kind is MessageKind.TOOL_USE:
                calls.extend(message.tool_calls)
            elif value.kind is MessageKind.TOOL_RESULT:
                results.append(message)
            else:
                extra.append(message)
        # A cancelled run or failed result write may leave a durable call without
        # its outcome. Repair only the model projection; never execute the tool
        # again or record a fabricated outcome in the append-only history.
        answered = {result.tool_call_id for result in results}
        results.extend(
            Message.tool(call.tool_call_id, INTERRUPTED_TOOL_RESULT_CONTENT)
            for call in calls
            if call.tool_call_id not in answered
        )
        return [Message.assistant(values[0].content, calls), *results, *extra]

    @classmethod
    def convert_message(cls, value: ConversationMessage) -> Message | None:
        """Convert one persisted message or ignore transport-only records."""

        if value.payload.get("llm_ignore") is True:  # noqa
            return None
        if value.kind is MessageKind.INPUT:
            return Message.user(
                input_content_with_subagent_selection(
                    cls._input_content_with_attachment_placeholders(value), value.payload
                )
            )
        if value.kind is MessageKind.META:
            if value.role is MessageRole.SYSTEM:
                return Message.system(value.content)
            if value.role is MessageRole.ASSISTANT:
                return Message.assistant(value.content)
            if value.role is MessageRole.TOOL:
                return Message.tool(
                    str(value.payload.get("tool_call_id") or ""),
                    value.content,
                )
            return Message.user(value.content)
        if value.kind is MessageKind.IMAGE_ANALYSIS:
            model_text = str(value.payload.get("model_text") or "").strip()
            return Message.user(model_text) if model_text else None
        if value.kind is MessageKind.SYSTEM:
            return Message.system(value.content)
        if value.kind is MessageKind.ASSISTANT:
            return Message.assistant(value.content)
        if value.kind is MessageKind.TOOL_USE:
            call = ToolCall(
                tool_call_id=str(value.payload.get("tool_call_id") or ""),
                name=str(value.payload.get("tool_name") or ""),
                arguments=_mapping(value.payload.get("arguments")),
            )
            return Message.assistant(value.content, (call,))
        if value.kind is MessageKind.TOOL_RESULT:
            return Message.tool(
                str(value.payload.get("tool_call_id") or ""),
                json.dumps(value.payload.get("result", {}), ensure_ascii=False),
                trace_result=value.payload.get("trace_result") is not False,
            )
        return None

    @staticmethod
    def normalize(messages: Sequence[Message]) -> list[Message]:
        """Merge adjacent user messages without losing structured image parts."""

        normalized: list[Message] = []
        for message in messages:
            if (
                message.role is MessageRole.USER
                and normalized
                and normalized[-1].role is MessageRole.USER
            ):
                if normalized[-1].content_parts or message.content_parts:
                    normalized[-1] = Message.user_parts(
                        (
                            *ConversationContextBuilder._message_content_parts(normalized[-1]),
                            *ConversationContextBuilder._message_content_parts(message),
                        )
                    )
                    continue
                normalized[-1] = Message.user(
                    "\n\n".join(item for item in (normalized[-1].content, message.content) if item)
                )
                continue
            normalized.append(message)
        return normalized

    @classmethod
    def _input_content_with_attachment_placeholders(
        cls,
        message: ConversationMessage,
    ) -> str:
        """Represent historical images as public references, never retained bytes."""

        placeholders = cls._attachment_placeholders(message.payload.get("attachments"))
        return "\n\n".join(part for part in (message.content, *placeholders) if part)

    @staticmethod
    def _attachment_placeholders(value: Any) -> list[str]:
        if not isinstance(value, (list, tuple)):
            return []
        placeholders: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            attachment_id = str(item.get("attachment_id") or "")
            if not attachment_id:
                continue
            original_name = str(item.get("original_name") or attachment_id)
            mime_type = str(item.get("mime_type") or "image")
            placeholders.append(
                f"[Image: {original_name}, {mime_type}, attachment_id={attachment_id}]"
            )
        return placeholders

    @staticmethod
    def _message_content_parts(message: Message) -> tuple[ContentPart, ...]:
        if message.content_parts:
            return message.content_parts
        if message.content:
            return (ContentPart(part_type=ContentPartType.TEXT, text=message.content),)
        return ()


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
