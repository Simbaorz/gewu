"""Cumulative summary invocation, chunking, and transcript serialization for compaction."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Sequence
from functools import partial
from typing import Any

from pydantic import BaseModel, ConfigDict

from gewu_agent_runtime.compaction.contracts import (
    DEFAULT_SUMMARY_MAX_CHARS,
    FULL_COMPACT_CAPACITY_MESSAGE,
    SUMMARY_CONTENT_LIMIT,
    SUMMARY_STRUCTURE,
    SUMMARY_SUCCESS_TOOL_RESULT_LIMIT,
    CompactionBudget,
    CompactionModel,
    CompactionPolicy,
    ContextCompactionCapacityExceededError,
    ContextLimitExceededError,
    LiveToolResults,
    TokenEstimator,
    summary_system_prompt,
)
from gewu_agent_runtime.context import (
    CLEARED_TOOL_RESULT_PAYLOAD,
    ConversationContextBuilder,
    MicroCompactPolicy,
)
from gewu_agent_runtime.domain import ConversationMessage, MessageKind
from gewu_agent_runtime.llm import Message
from gewu_agent_runtime.persistence import RuntimeStore
from gewu_core.blocking import run_cpu_task


class CollectedSummaryText(BaseModel):
    """Collected text and final finish reason from one summary model call."""

    model_config = ConfigDict(frozen=True)

    text: str = ""
    finish_reason: str = ""


def _apply_persisted_micro_compact(
    messages: Sequence[ConversationMessage],
    *,
    micro_compact_policy: MicroCompactPolicy | None,
) -> tuple[ConversationMessage, ...]:
    if micro_compact_policy is None:
        return tuple(messages)
    compacted: list[ConversationMessage] = []
    for message in messages:
        if ConversationContextBuilder._is_compactable_tool_result(
            message,
            micro_compact_policy=micro_compact_policy,
        ):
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
        else:
            compacted.append(message)
    return tuple(compacted)


async def summarize_persisted_range(
    store: RuntimeStore,
    conversation_id: str,
    model: CompactionModel,
    previous_summary: str,
    *,
    after_sequence: int,
    through_sequence: int,
    policy: CompactionPolicy,
    budget: CompactionBudget,
    estimator: TokenEstimator,
    live_results: LiveToolResults,
    micro_compact_policy: MicroCompactPolicy | None = None,
) -> str:
    rolling = previous_summary
    pending: list[ConversationMessage] = []
    current_group: list[ConversationMessage] = []
    cursor = after_sequence
    input_budget = max(model.context_window - model.max_output_tokens, 1)
    summary_max_chars = policy.summary_max_chars

    async def queue_group(group: Sequence[ConversationMessage]) -> None:
        nonlocal rolling, pending
        proposed = [*pending, *group]
        request = summary_messages(
            rolling,
            serialize_summary_messages(proposed, live_results=live_results),
            summary_max_chars=summary_max_chars,
        )
        estimated_tokens = await budget.run(partial(estimator.estimate_async, request))
        if pending and estimated_tokens > input_budget:
            rolling = await summary_call(
                model,
                rolling,
                serialize_summary_messages(pending, live_results=live_results),
                budget=budget,
                estimator=estimator,
                summary_max_chars=summary_max_chars,
            )
            pending = list(group)
        else:
            pending = proposed

    while cursor < through_sequence:
        page_limit = budget.page_limit(policy.history_page_size)
        page = await budget.run(
            partial(
                store.list_message_page,
                conversation_id,
                after_sequence=cursor,
                before_sequence=through_sequence + 1,
                limit=page_limit,
            )
        )
        budget.record_messages(len(page))
        if not page:
            break
        projected_page = _apply_persisted_micro_compact(
            page,
            micro_compact_policy=micro_compact_policy,
        )
        for message in projected_page:
            if message.kind is MessageKind.INPUT and current_group:
                await queue_group(current_group)
                current_group = []
            current_group.append(message)
        cursor = page[-1].sequence
        if len(page) < page_limit:
            break
    if current_group:
        await queue_group(current_group)
    if pending:
        rolling = await summary_call(
            model,
            rolling,
            serialize_summary_messages(pending, live_results=live_results),
            budget=budget,
            estimator=estimator,
            summary_max_chars=summary_max_chars,
        )
    return rolling


async def summarize_cumulative(
    model: CompactionModel,
    previous_summary: str,
    messages: Sequence[ConversationMessage],
    *,
    budget: CompactionBudget,
    estimator: TokenEstimator,
    live_results: LiveToolResults,
    summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
    micro_compact_policy: MicroCompactPolicy | None = None,
) -> str:
    projected = _apply_persisted_micro_compact(
        messages,
        micro_compact_policy=micro_compact_policy,
    )
    groups = turn_groups(projected)
    rolling = previous_summary
    if not groups:
        return await summary_call(
            model,
            rolling,
            "",
            budget=budget,
            estimator=estimator,
            summary_max_chars=summary_max_chars,
        )
    pending: list[ConversationMessage] = []
    input_budget = max(model.context_window - model.max_output_tokens, 1)
    for group in groups:
        proposed = [*pending, *group]
        request = summary_messages(
            rolling,
            serialize_summary_messages(proposed, live_results=live_results),
            summary_max_chars=summary_max_chars,
        )
        estimated_tokens = await budget.run(partial(estimator.estimate_async, request))
        if pending and estimated_tokens > input_budget:
            rolling = await summary_call(
                model,
                rolling,
                serialize_summary_messages(pending, live_results=live_results),
                budget=budget,
                estimator=estimator,
                summary_max_chars=summary_max_chars,
            )
            pending = list(group)
        else:
            pending = proposed
    if pending:
        rolling = await summary_call(
            model,
            rolling,
            serialize_summary_messages(pending, live_results=live_results),
            budget=budget,
            estimator=estimator,
            summary_max_chars=summary_max_chars,
        )
    return rolling


async def summary_call(
    model: CompactionModel,
    previous_summary: str,
    segment: str,
    *,
    budget: CompactionBudget,
    estimator: TokenEstimator,
    summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
) -> str:
    messages = summary_messages(
        previous_summary,
        segment,
        summary_max_chars=summary_max_chars,
    )
    input_budget = max(model.context_window - model.max_output_tokens, 1)
    estimated_tokens = await budget.run(lambda: estimator.estimate_async(messages))
    if estimated_tokens > input_budget:
        rolling = ""
        for label, source in (
            ("[Previous summary fragment]", previous_summary),
            ("[Conversation segment fragment]", segment),
        ):
            remaining = source
            while remaining:
                chunk_size = await budget.run(
                    partial(
                        run_cpu_task,
                        largest_fitting_prefix,
                        model,
                        rolling,
                        label,
                        remaining,
                        estimator,
                        summary_max_chars=summary_max_chars,
                    )
                )
                if chunk_size <= 0:
                    raise ContextLimitExceededError(
                        "The summary prompt cannot fit the configured model context window."
                    )
                unit = f"{label}\n{remaining[:chunk_size]}"
                request = summary_messages(
                    rolling,
                    unit,
                    summary_max_chars=summary_max_chars,
                )
                if await budget.run(partial(estimator.estimate_async, request)) > input_budget:
                    raise ContextLimitExceededError(
                        "A summary fragment exceeded the configured input budget."
                    )
                rolling = await invoke_summary(
                    model,
                    request,
                    budget=budget,
                    summary_max_chars=summary_max_chars,
                )
                remaining = remaining[chunk_size:]
        if rolling:
            return rolling
        messages = summary_messages(
            "",
            "[No conversation content]",
            summary_max_chars=summary_max_chars,
        )
    return await invoke_summary(
        model,
        messages,
        budget=budget,
        summary_max_chars=summary_max_chars,
    )


def largest_fitting_prefix(
    model: CompactionModel,
    rolling_summary: str,
    label: str,
    value: str,
    estimator: TokenEstimator,
    *,
    summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
) -> int:
    input_budget = max(model.context_window - model.max_output_tokens, 1)
    low = 1
    high = len(value)
    fitted = 0
    while low <= high:
        middle = (low + high) // 2
        request = summary_messages(
            rolling_summary,
            f"{label}\n{value[:middle]}",
            summary_max_chars=summary_max_chars,
        )
        if estimator.estimate(request) <= input_budget:
            fitted = middle
            low = middle + 1
        else:
            high = middle - 1
    return fitted


def _is_length_truncated(finish_reason: str) -> bool:
    return finish_reason.strip().lower() in {"length", "max_tokens"}


async def invoke_summary(
    model: CompactionModel,
    messages: Sequence[Message],
    *,
    budget: CompactionBudget,
    summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
) -> str:
    collected = await collect_text(model, messages, budget=budget)
    parsed = parse_summary(collected.text)
    if parsed is not None:
        return parsed
    if _is_length_truncated(collected.finish_reason):
        truncated = parse_truncated_summary(collected.text)
        if truncated is not None:
            return truncated
    repair = (
        Message.system(
            summary_system_prompt(summary_max_chars)
            + "\n\nYour previous response was missing a closed non-empty <Summary> block. "
            "Repair only the format and return one closed non-empty <Summary>...</Summary> block."
        ),
        Message.user(f"Invalid response to repair:\n\n{collected.text}"),
    )
    repaired = await collect_text(model, repair, budget=budget)
    parsed = parse_summary(repaired.text)
    if parsed is not None:
        return parsed
    if _is_length_truncated(repaired.finish_reason):
        truncated = parse_truncated_summary(repaired.text)
        if truncated is not None:
            return truncated
    raise ValueError("Summary model returned an invalid envelope twice.")


async def collect_text(
    model: CompactionModel,
    messages: Sequence[Message],
    *,
    budget: CompactionBudget,
) -> CollectedSummaryText:
    parts: list[str] = []
    finish_reason = ""
    budget.ensure_time()
    try:
        async with asyncio.timeout(budget.remaining_seconds()):
            async for chunk in model.stream_chat(messages, ()):
                if chunk.content_delta:
                    parts.append(chunk.content_delta)
                if chunk.finish_reason:
                    finish_reason = chunk.finish_reason
    except TimeoutError as exc:
        raise ContextCompactionCapacityExceededError(FULL_COMPACT_CAPACITY_MESSAGE) from exc
    return CollectedSummaryText(text="".join(parts), finish_reason=finish_reason)


_SUMMARY_TAG_PATTERN = re.compile(r"<(/?)summary\b[^>]*>", re.IGNORECASE)
_TRAILING_PARTIAL_TAG_PATTERN = re.compile(
    r"</?(?:s(?:u(?:m(?:m(?:a(?:r(?:y)?)?)?)?)?)?)?$", re.IGNORECASE
)


def parse_summary(value: str) -> str | None:
    depth = 0
    content_start: int | None = None
    last_summary: str | None = None
    for match in _SUMMARY_TAG_PATTERN.finditer(value):
        if match.group(0).rstrip().endswith("/>"):
            continue
        is_closing = bool(match.group(1))
        if not is_closing:
            if depth == 0:
                content_start = match.end()
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0 and content_start is not None:
                candidate = value[content_start : match.start()].strip()
                if candidate:
                    last_summary = candidate
                content_start = None
    return last_summary


def parse_truncated_summary(value: str) -> str | None:
    """Recover an unclosed <Summary> body when generation was truncated by max_tokens."""

    depth = 0
    unclosed_start: int | None = None
    for match in _SUMMARY_TAG_PATTERN.finditer(value):
        if match.group(0).rstrip().endswith("/>"):
            continue
        is_closing = bool(match.group(1))
        if not is_closing:
            if depth == 0:
                unclosed_start = match.end()
            depth += 1
        elif depth > 0:
            depth -= 1
            if depth == 0:
                unclosed_start = None
    if unclosed_start is None:
        return None
    tail = value[unclosed_start:].rstrip()
    tail = _TRAILING_PARTIAL_TAG_PATTERN.sub("", tail).strip()
    return tail or None


def summary_messages(
    previous_summary: str,
    segment: str,
    *,
    summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
) -> tuple[Message, Message]:
    previous = previous_summary.strip() or "[No previous cumulative summary]"
    conversation_segment = segment.strip() or "[No new messages; shorten the summary]"
    return (
        Message.system(summary_system_prompt(summary_max_chars)),
        Message.user(
            f"Required output structure:\n{SUMMARY_STRUCTURE}\n\n"
            f"<previous-summary>\n{previous}\n</previous-summary>\n\n"
            f"<new-conversation-segment>\n{conversation_segment}\n"
            "</new-conversation-segment>"
        ),
    )


def turn_groups(
    messages: Sequence[ConversationMessage],
) -> list[list[ConversationMessage]]:
    groups: list[list[ConversationMessage]] = []
    for message in messages:
        if message.kind is MessageKind.INPUT or not groups:
            groups.append([])
        groups[-1].append(message)
    return groups


def serialize_summary_messages(
    messages: Sequence[ConversationMessage],
    *,
    live_results: LiveToolResults | None = None,
) -> str:
    if live_results is not None:
        messages = live_results.apply(messages, mutate=False)
    rows: list[str] = []
    for message in messages:
        if message.payload.get("llm_ignore") is True:  # noqa
            continue
        if message.kind is MessageKind.META and (
            message.payload.get("attachment_type") == "scene_reminder"
            or message.payload.get("skill_source") == "scene"
        ):
            continue
        payload = dict(message.payload)
        content = message.content
        if message.kind is MessageKind.IMAGE_ANALYSIS:
            model_text = str(payload.pop("model_text", "") or "").strip()
            payload.pop("analysis", None)
            if model_text:
                content = model_text
        if message.kind is MessageKind.INPUT:
            attachments = payload.pop("attachments", None)
            if isinstance(attachments, list):
                markers = [
                    "[Image attachment: "
                    f"{str(item.get('original_name') or item.get('attachment_id') or 'image')}, "
                    f"{str(item.get('mime_type') or 'image')}]"
                    for item in attachments
                    if isinstance(item, dict)
                ]
                content = "\n".join((content, *markers))
        if message.kind is MessageKind.TOOL_RESULT:
            result = payload.get("result")
            # Current text evidence must reach the summarizer intact. Oversized
            # requests are split by summary_call rather than losing the middle.
            live = (
                live_results is not None
                and message.payload.get("tool_call_id") in live_results.results
            )
            if isinstance(result, dict) and not live:
                limit = (
                    SUMMARY_CONTENT_LIMIT
                    if message.payload.get("is_error") is True
                    else SUMMARY_SUCCESS_TOOL_RESULT_LIMIT
                )
                payload["result"] = truncate_value(result, limit=limit)
        row = {
            "sequence": message.sequence,
            "role": message.role.value,
            "type": message.kind.value,
            "content": head_tail(content, SUMMARY_CONTENT_LIMIT),
            "payload": payload,
        }
        rows.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    return "\n".join(rows)


def truncate_value(
    value: dict[str, Any],
    *,
    limit: int = SUMMARY_CONTENT_LIMIT,
) -> dict[str, Any]:
    serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if len(serialized) <= limit:
        return value
    return {
        "truncated_for_summary": True,
        "content": head_tail(serialized, limit),
    }


def head_tail(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    half = max((limit - 80) // 2, 1)
    removed = len(value) - half * 2
    return (
        f"{value[:half]}\n[... {removed} characters omitted for compaction ...]\n"
        f"{value[-half:]}"
    )
