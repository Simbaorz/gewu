"""Public contracts and session handle for the persistent Agent Runtime."""

from __future__ import annotations

from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from contextlib import aclosing
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, SkipValidation, model_validator

from gewu_agent_runtime.builtins.skills import (
    RuntimeVariableProvider,
    SceneCatalog,
    SkillCatalog,
    SkillDocument,
)
from gewu_agent_runtime.compaction import (
    CompactionModel,
    CompactionModelProvider,
    CompactionPolicy,
    MicroCompactPolicy,
)
from gewu_agent_runtime.domain import AgentRun, RunTimingSummary, SubagentEvent
from gewu_agent_runtime.engine import AgentEvent, FullCompactProgress
from gewu_agent_runtime.identity import PrincipalRef
from gewu_agent_runtime.invocation import InvocationTarget
from gewu_agent_runtime.llm import (
    ChatModel,
    ChatModelProvider,
    ContentPart,
    ModelRequestContext,
    ModelTraceSink,
)
from gewu_agent_runtime.media import AttachmentLoader, AttachmentRef
from gewu_agent_runtime.prompts import SystemPrompt, build_system_prompt
from gewu_agent_runtime.tools import ToolRuntimeBindings, ToolSet
from gewu_agent_runtime.workspace import WorkspaceSession
from gewu_core.ids import new_id


class ImageAnalysisProgress(BaseModel):
    """Public progress event emitted while pre-turn image analysis runs."""

    model_config = ConfigDict(frozen=True)

    type: Literal["image_analysis"] = "image_analysis"
    analysis_id: str = Field(min_length=1, max_length=64)
    message_id: str = Field(min_length=1, max_length=64)
    phase: Literal["started", "completed", "cancelled", "failed"]
    attachment_ids: tuple[str, ...] = ()
    image_count: int = Field(default=0, ge=0)
    content: str = ""
    analysis: dict[str, Any] | None = None


class PreparedImageAnalysis(BaseModel):
    """Structured image extraction returned by a host-supplied analyzer."""

    model_config = ConfigDict(frozen=True)

    model_text: str = Field(min_length=1)
    display_content: str = ""
    analysis: dict[str, Any] = Field(default_factory=dict)
    payload: dict[str, Any] = Field(default_factory=dict)


class ImageAnalyzer(Protocol):
    """Extract objective visual text/JSON from uploaded attachments before the main turn."""

    async def analyze_attachments(
        self,
        *,
        user_content: str,
        attachments: Sequence[AttachmentRef],
        image_parts: Sequence[ContentPart],
    ) -> PreparedImageAnalysis: ...


RuntimeEvent = AgentEvent | FullCompactProgress | ImageAnalysisProgress | SubagentEvent


class TurnRequest(BaseModel):
    """Caller input for a new runtime turn."""

    model_config = ConfigDict(frozen=True)

    run_id: str | None = Field(default=None, min_length=1, max_length=64)
    invoker: PrincipalRef
    content: str = ""
    attachments: tuple[AttachmentRef, ...] = ()
    invocation_target: InvocationTarget | None = None
    conversation_id: str | None = Field(default=None, min_length=1, max_length=64)
    owner: PrincipalRef | None = None
    request_id: str = Field(default_factory=new_id, min_length=1, max_length=128)
    input_message_id: str | None = Field(default=None, min_length=1, max_length=64)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)
    conversation_title: str = Field(default="", max_length=256)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_input(self) -> TurnRequest:
        """Require text, an image, or a structured Skill/Scene target."""

        if not self.content.strip() and not self.attachments and self.invocation_target is None:
            raise ValueError("content or attachments is required.")
        return self


class AskAnswer(BaseModel):
    """Caller response that resumes one suspended Ask tool call."""

    model_config = ConfigDict(frozen=True)

    ask_id: str = Field(min_length=1, max_length=128)
    answers: dict[str, str | list[str]] = Field(default_factory=dict)
    status: Literal["answered", "skipped"] = "answered"
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnBindings(BaseModel):
    """Already-authorized capabilities injected by the host for one turn."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    model: SkipValidation[ChatModel | None] = None
    model_provider: SkipValidation[ChatModelProvider | None] = None
    workspace: SkipValidation[WorkspaceSession | None] = None
    tool_set: SkipValidation[ToolSet] = Field(default_factory=ToolSet)
    tool_runtime: ToolRuntimeBindings = Field(default_factory=ToolRuntimeBindings)
    prompt: SystemPrompt = Field(default_factory=build_system_prompt)
    skill_catalog: SkipValidation[SkillCatalog | None] = None
    required_skill: SkillDocument | None = None
    default_scene_asset_key: str = ""
    scene_catalog: SkipValidation[SceneCatalog | None] = None
    skill_runtime_variables: SkipValidation[RuntimeVariableProvider | None] = None
    attachment_loader: SkipValidation[AttachmentLoader | None] = None
    image_analyzer: SkipValidation[ImageAnalyzer | None] = None
    max_visible_skills: int = Field(default=256, ge=1)
    max_skill_listing_bytes: int = Field(default=256 * 1024, ge=1)
    max_iterations: int = Field(default=20, ge=1)
    micro_compact_policy: MicroCompactPolicy | None = None
    compaction_policy: CompactionPolicy | None = None
    compaction_model: SkipValidation[CompactionModel | None] = None
    compaction_model_provider: SkipValidation[CompactionModelProvider | None] = None
    model_trace_sink: SkipValidation[ModelTraceSink | None] = None
    model_request_context: SkipValidation[ModelRequestContext | None] = None

    @model_validator(mode="after")
    def validate_model_bindings(self) -> TurnBindings:
        """Require one main model source and at most one compaction model source."""

        if (self.model is None) == (self.model_provider is None):
            raise ValueError("Exactly one of model or model_provider is required.")
        if self.compaction_model is not None and self.compaction_model_provider is not None:
            raise ValueError(
                "compaction_model and compaction_model_provider cannot both be configured."
            )
        return self


type TurnBindingsFactory = Callable[[], Awaitable[TurnBindings]]


class PreparedAgentTurn(BaseModel):
    """Caller input plus eager or deferred capabilities prepared by one host."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    request: TurnRequest
    bindings: TurnBindings | None = None
    bindings_factory: SkipValidation[TurnBindingsFactory | None] = None

    @model_validator(mode="after")
    def validate_bindings(self) -> PreparedAgentTurn:
        """Require one eager or deferred authorized capability binding."""

        if (self.bindings is None) == (self.bindings_factory is None):
            raise ValueError("Exactly one of bindings or bindings_factory is required.")
        return self


class RuntimeCompactionBoundary(BaseModel):
    """Public identity and sequence boundary of the latest compacted history."""

    model_config = ConfigDict(frozen=True)

    compaction_id: str = Field(min_length=1, max_length=64)
    generation: int = Field(ge=1)
    through_sequence: int = Field(ge=1)


class RuntimeConversationSnapshot(BaseModel):
    """Current durable run, Ask and compacted-history projections."""

    model_config = ConfigDict(frozen=True)

    run: AgentRun | None = None
    pending_ask: dict[str, Any] | None = None
    compaction_boundary: RuntimeCompactionBoundary | None = None


class TurnSession:
    """Single-consumption handle returned before streamed execution begins."""

    def __init__(
        self,
        *,
        run: AgentRun,
        replayed: bool,
        stream_factory: Callable[[], AsyncGenerator[RuntimeEvent, None]],
    ) -> None:
        self.run = run
        self.replayed = replayed
        self._stream_factory = stream_factory
        self._consumed = False
        self._timing_summary: RunTimingSummary | None = run.timing_summary if replayed else None

    @property
    def run_id(self) -> str:
        return self.run.run_id

    @property
    def conversation_id(self) -> str:
        return self.run.conversation_id

    @property
    def timing_summary(self) -> RunTimingSummary | None:
        return self._timing_summary

    def record_run(self, run: AgentRun) -> None:
        self.run = run

    def record_timing_summary(self, summary: RunTimingSummary | None) -> None:
        if summary is not None:
            self._timing_summary = summary

    async def stream(self) -> AsyncGenerator[RuntimeEvent, None]:
        """Stream this session exactly once."""

        if self._consumed:
            raise RuntimeError("A TurnSession stream can only be consumed once.")
        self._consumed = True
        async with aclosing(self._stream_factory()) as events:
            async for event in events:
                yield event


__all__ = [
    "AskAnswer",
    "ImageAnalysisProgress",
    "ImageAnalyzer",
    "PreparedAgentTurn",
    "PreparedImageAnalysis",
    "RuntimeCompactionBoundary",
    "RuntimeConversationSnapshot",
    "RuntimeEvent",
    "TurnBindings",
    "TurnBindingsFactory",
    "TurnRequest",
    "TurnSession",
]
