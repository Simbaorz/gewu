"""Safe error projection, redaction, and diagnostic helpers for AgentRuntime."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
from contextlib import suppress
from typing import Any, Literal

from pydantic_core import to_jsonable_python

from gewu_agent_runtime.builtins.skills import (
    SceneUnavailableError,
    SkillCapacityExceededError,
    SkillUnavailableError,
)
from gewu_agent_runtime.compaction import (
    ContextCompactionFailedError,
    ContextLimitExceededError,
)
from gewu_agent_runtime.engine import ExecutionError
from gewu_agent_runtime.llm import (
    ChatModel,
    ModelAuthenticationError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelTimeoutError,
    ModelUnavailableError,
)
from gewu_agent_runtime.media import ImageCapacityExceededError
from gewu_agent_runtime.persistence import MessageWriteConflictError
from gewu_agent_runtime.runtime.errors import SafeExecutionError
from gewu_core.ids import new_uuid4_id

INTERNAL_AGENT_ERROR_CODE = "agent_internal_error"
INTERNAL_AGENT_ERROR_MESSAGE = "Agent execution failed. Please try again later."

logger = logging.getLogger(__name__)


async def stop_background_task(task: asyncio.Task[None]) -> None:
    """Cancel one background task and wait for its cancellation to finish."""

    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


def internal_error(
    log_message: str,
    *,
    log: logging.Logger = logger,
) -> ExecutionError:
    """Log one private failure and return its correlated safe projection."""

    error_id = new_uuid4_id()
    error = sys.exception()
    log.error(
        "%s error_id=%s exception_type=%s exception_chain=%s",
        log_message,
        error_id,
        type(error).__name__ if error is not None else "unknown",
        safe_exception_chain(error),
    )
    return ExecutionError(
        code=INTERNAL_AGENT_ERROR_CODE,
        message=f"{INTERNAL_AGENT_ERROR_MESSAGE} Reference ID: {error_id}.",
        error_id=error_id,
    )


def known_execution_error(error: BaseException) -> ExecutionError:
    """Project one audited Runtime failure without assigning an internal reference ID."""

    if isinstance(error, SafeExecutionError):
        code = error.code
        message = error.message
    elif isinstance(error, ContextCompactionFailedError):
        code = "context_compaction_failed"
        message = str(error)
    elif isinstance(error, ContextLimitExceededError):
        code = "context_limit_exceeded"
        message = str(error)
    elif isinstance(error, SceneUnavailableError):
        code = "scene_unavailable"
        message = str(error)
    elif isinstance(error, SkillUnavailableError):
        code = "skill_unavailable"
        message = str(error)
    elif isinstance(error, SkillCapacityExceededError):
        code = "skill_capacity_exceeded"
        message = str(error)
    elif isinstance(error, ImageCapacityExceededError):
        code = "image_capacity_exceeded"
        message = str(error)
    elif isinstance(error, ModelAuthenticationError):
        code = "model_authentication_failed"
        message = "The configured model credentials were rejected."
    elif isinstance(error, ModelPermissionDeniedError):
        code = "model_permission_denied"
        message = "The configured model credentials cannot access the requested model."
    elif isinstance(error, ModelRateLimitError):
        code = "model_rate_limited"
        message = "The model service rate limit was reached. Please try again later."
    elif isinstance(error, ModelTimeoutError):
        code = "model_timeout"
        message = "The model service timed out. Please try again later."
    elif isinstance(error, ModelUnavailableError):
        code = "model_unavailable"
        message = "The model service is temporarily unavailable. Please try again later."
    elif isinstance(error, ModelRequestRejectedError):
        code = "model_request_rejected"
        message = "The model service rejected the request."
    elif isinstance(error, MessageWriteConflictError):
        code = "message_write_conflict"
        message = "A conversation message with the same identifier already exists."
    else:  # pragma: no cover - guarded by the caller's exception tuple
        raise TypeError(f"Unsupported known execution error: {type(error).__name__}")
    return ExecutionError(code=code, message=message)


def model_failure_http_status(error: BaseException) -> int | Literal["none"]:
    """Inspect chained provider failures without logging request or response contents."""

    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        status = getattr(current, "status_code", None)
        if not isinstance(status, int):
            status = getattr(getattr(current, "response", None), "status_code", None)
        if isinstance(status, int) and 100 <= status <= 599:
            return status
        next_error = current.__cause__
        if next_error is None and not current.__suppress_context__:
            next_error = current.__context__
        current = next_error
    return "none"


def safe_exception_chain(error: BaseException | None) -> str:
    """Return exception types and code locations without messages or frame values."""

    if error is None:
        return "unknown"
    parts: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        traceback = current.__traceback__
        if traceback is None:
            origin = "unknown"
        else:
            while traceback.tb_next is not None:
                traceback = traceback.tb_next
            frame = traceback.tb_frame
            module = str(frame.f_globals.get("__name__") or "unknown")
            origin = f"{module}:{traceback.tb_lineno}:{frame.f_code.co_qualname}"
        parts.append(f"{type(current).__name__}@{origin}")
        next_error = current.__cause__
        if next_error is None and not current.__suppress_context__:
            next_error = current.__context__
        current = next_error
    return " <- ".join(parts)


def model_snapshot(model: ChatModel) -> dict[str, Any]:
    """Capture public model metadata persisted on one AgentRun."""

    return {
        "model_ref": model.model_ref,
        "provider": model.provider,
        "model_name": model.model_name,
        "context_window": model.context_window,
        "support_vision": model.support_vision,
    }


def serialize_json(value: object) -> str:
    """Serialize one JSON-compatible payload using compact UTF-8 formatting."""

    return json.dumps(to_jsonable_python(value), ensure_ascii=False, separators=(",", ":"))
