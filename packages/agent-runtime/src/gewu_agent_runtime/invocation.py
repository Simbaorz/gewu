"""Typed, transport-neutral resource invocation selected by a host application."""

from __future__ import annotations

import json
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class InvocationTargetKind(StrEnum):
    """Runtime resource kinds that can be selected before a turn starts."""

    SKILL = "skill"
    SCENE = "scene"
    SUBAGENT = "subagent"


class InvocationTarget(BaseModel):
    """Opaque resource selection already normalized by the host application."""

    model_config = ConfigDict(frozen=True)

    kind: InvocationTargetKind
    resource_id: str = Field(default="", max_length=255)
    name: str = Field(default="", max_length=255)
    arguments: str = ""

    @model_validator(mode="after")
    def require_resource_reference(self) -> InvocationTarget:
        """Require an opaque ID or model-visible resource name."""

        if not self.resource_id.strip() and not self.name.strip():
            raise ValueError("Invocation target requires resource_id or name.")
        return self


def input_content_with_subagent_selection(content: str, payload: Mapping[str, Any]) -> str:
    """Project a trusted selection into the same user message, keeping storage untouched."""

    selection = payload.get("subagent_selection")
    key = selection.get("agent_key") if isinstance(selection, dict) else None
    if not isinstance(key, str) or not key:
        return content
    reminder = (
        "<system-reminder>\n"
        f"The user selected subagent {json.dumps(key, ensure_ascii=False)} for this task.\n"
        "Use `delegate_agent` to delegate to it; ask for missing information first.\n"
        "</system-reminder>"
    )
    return f"{content}\n\n{reminder}" if content else reminder
