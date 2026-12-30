"""Subscriber-authorized Skill and Scene contracts and per-turn registry."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, SkipValidation

from gewu_agent_runtime.skill_contracts import SkillDescriptor
from gewu_agent_runtime.tools import ToolContext

SENT_SKILL_NAMES_KEY = "sent_skill_names"
INVOKED_SKILLS_KEY = "invoked_skills"
REQUIRED_SKILL_KEY = "required_skill"
SKILL_INVOCATION_ARGS_MAX_BYTES = 4 * 1024
MAX_LISTING_DESC_CHARS = 250
SKILL_LISTING_LEAD = "The following skills are available for use with the skill tool:"


class SkillCapacityExceededError(ValueError):
    """An authorized Skill catalog cannot fit in one Runtime turn."""


class SceneUnavailableError(ValueError):
    """A selected Scene or its required Skill is unavailable."""


class SkillUnavailableError(ValueError):
    """A selected Skill is unavailable."""


class SkillCatalogContractError(ValueError):
    """An authorized Skill catalog violated the Runtime boundary contract."""


class SkillDocument(SkillDescriptor):
    """Business-neutral Skill content returned by an authorized catalog."""

    model_config = ConfigDict(frozen=True)

    content: str = ""
    asset_key: str = ""
    base_path: str = ""
    source_path: str = ""
    content_hash: str = ""


class SkillCatalog(Protocol):
    """Subscriber-resolved Skill catalog authorized for one turn.

    Implementations own authorization and any business-specific same-name
    precedence. Returned descriptors have unique stable asset keys; the first
    descriptor for a name is its default. Explicit asset selections remain exact.
    The Runtime never interprets subscriber hierarchy.
    """

    async def list_skills(self, *, limit: int | None = None) -> Sequence[SkillDocument]:
        """List authorized descriptors in subscriber-defined name priority order."""

    async def get_skill(self, name: str) -> SkillDocument | None:
        """Return one readable Skill by its model-visible name."""

    async def get_skill_by_asset_key(self, asset_key: str) -> SkillDocument | None:
        """Load one authorized Skill body by its stable opaque key."""


class SceneDocument(BaseModel):
    """Authorized Scene metadata with a subscriber-defined logical path."""

    model_config = ConfigDict(frozen=True)

    asset_key: str = Field(min_length=1, max_length=128)
    name: str = Field(min_length=1, max_length=256)
    description: str = ""
    workspace_path: str = Field(min_length=1)
    required_skill_asset_key: str = ""
    recommended_skill_asset_keys: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class SceneCatalog(Protocol):
    """Catalog already filtered to Scenes authorized for one turn."""

    async def get_scene(self, asset_key: str) -> SceneDocument | None:
        """Return one authorized Scene by opaque asset key."""


class SkillOutput(BaseModel):
    """Normalized result produced by the reference Skill tool."""

    skill_name: str = ""
    description: str = ""
    invoked: bool = True
    error: str = ""


class SkillInvocation(BaseModel):
    """Expanded Skill content and compact state metadata."""

    model_config = ConfigDict(frozen=True)

    skill_name: str
    args: str
    base_path: str
    content: str
    source: str

    def metadata(self) -> dict[str, str]:
        return {
            "name": self.skill_name,
            "args": self.args,
            "base_path": self.base_path,
            "source": self.source,
        }


class UserSkillCommand(BaseModel):
    """A slash command resolved against the authorized Skill registry."""

    model_config = ConfigDict(frozen=True)

    skill: SkillDocument
    args: str
    command_name: str
    skill_name: str


def skill_key(skill_document: SkillDocument) -> str:
    return skill_document.asset_key or skill_document.name


def _matches_descriptor_identity(
    loaded: SkillDocument | None,
    descriptor: SkillDocument,
) -> bool:
    """Return whether a loaded body matches the exact indexed asset."""

    return bool(
        loaded is not None
        and loaded.name == descriptor.name
        and skill_key(loaded) == skill_key(descriptor)
    )


class SkillRegistry:
    """Per-turn index over an already-authorized subscriber catalog."""

    def __init__(
        self,
        catalog: SkillCatalog,
        descriptors: Sequence[SkillDocument],
    ) -> None:
        self._catalog = catalog
        self._by_name: dict[str, SkillDocument] = {}
        self._by_asset_key: dict[str, SkillDocument] = {}
        for descriptor in descriptors:
            name = descriptor.name.strip()
            asset_key = skill_key(descriptor)
            if not name:
                raise SkillCatalogContractError(
                    "Authorized Skill catalog returned an empty model-visible name."
                )
            if not asset_key:
                raise SkillCatalogContractError(
                    f"Authorized Skill catalog returned an empty asset key for: {name}."
                )
            if asset_key in self._by_asset_key:
                raise SkillCatalogContractError(
                    f"Authorized Skill catalog returned duplicate asset key: {asset_key}."
                )
            self._by_name.setdefault(name, descriptor)
            self._by_asset_key[asset_key] = descriptor

    @classmethod
    async def load(
        cls,
        catalog: SkillCatalog,
        *,
        max_visible_skills: int,
    ) -> SkillRegistry:
        """Load descriptors with explicit overflow detection."""

        descriptors = tuple(await catalog.list_skills(limit=max_visible_skills + 1))
        if len(descriptors) > max_visible_skills:
            raise SkillCapacityExceededError(
                "Agent visible Skill count exceeds configured limit of " f"{max_visible_skills}."
            )
        return cls(catalog, descriptors)

    def all(self) -> tuple[SkillDocument, ...]:
        """Return the subscriber-resolved model-visible descriptors."""

        return tuple(self._by_name.values())

    async def list_skills(self, *, limit: int | None = None) -> Sequence[SkillDocument]:
        """Expose the already-loaded descriptors when used as a bound catalog."""

        values = self.all()
        return values[:limit] if limit is not None else values

    async def get_skill(self, name: str) -> SkillDocument | None:
        """Load a full Skill by its model-visible name."""

        descriptor = self._by_name.get(name)
        if descriptor is None:
            return None
        return await self.get_skill_by_asset_key(skill_key(descriptor))

    async def get_skill_by_asset_key(self, asset_key: str) -> SkillDocument | None:
        """Load the explicitly selected authorized asset, including same-name variants."""

        descriptor = self._by_asset_key.get(asset_key)
        if descriptor is None:
            return None
        loaded = await self._catalog.get_skill_by_asset_key(asset_key)
        return loaded if _matches_descriptor_identity(loaded, descriptor) else None

    def skill_name_for_asset_key(self, asset_key: str) -> str:
        """Return a visible Skill name without loading its body."""

        descriptor = self._by_asset_key.get(asset_key)
        return descriptor.name if descriptor is not None else ""

    def select_asset(self, asset_key: str) -> None:
        """Keep subsequent name-based calls on an explicitly selected authorized asset."""
        descriptor = self._by_asset_key.get(asset_key)
        if descriptor is not None:
            self._by_name[descriptor.name] = descriptor


class SkillTurnPreparation(BaseModel):
    """Prepared input, attachments and mutable Skill state for one turn."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    registry: SkipValidation[SkillRegistry | None] = None
    input_metadata: dict[str, Any] = Field(default_factory=dict)
    messages: tuple[dict[str, Any], ...] = ()
    state: dict[str, Any] = Field(default_factory=dict)
    state_dirty: bool = False
    scene_context_bytes: int = 0


RuntimeVariableProvider = Callable[[ToolContext, SkillDocument], Mapping[str, str]]
