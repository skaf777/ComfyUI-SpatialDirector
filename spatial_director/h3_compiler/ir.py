"""Types for the standalone H3 compiler's input boundary."""
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum


class CompileError(ValueError):
    """The input cannot be compiled without inventing or losing information."""


class Visibility(str, Enum):
    VISIBLE_RASTER = 'visible_raster'
    VISIBLE_PROXY = 'visible_proxy'
    REFERENCE_PLANE = 'reference_plane'
    PERIPHERAL = 'peripheral'
    OCCLUDED = 'occluded'
    BEHIND_CAMERA = 'behind_camera'
    OUTSIDE_VIEW = 'outside_view'
    UNRESOLVED = 'unresolved'
    NOT_PRESENT = 'not_present'
    PROJECTED_ONLY = 'projected_only'


@dataclass(frozen=True)
class Entity:
    source_id: str
    name: str
    kind: str
    picture: int | None
    code: str | None
    evidence_line: int


@dataclass(frozen=True)
class Fact:
    id: str
    subjects: tuple[str, ...]
    relation: str
    value: object
    units: str | None
    coordinate_frame: str
    measurement: str
    shot_id: str | None
    start_s: Decimal | None
    end_s: Decimal | None
    evidence_lines: tuple[int, ...]
    certainty: str


@dataclass(frozen=True)
class ShotFacts:
    id: str
    start_s: Decimal
    end_s: Decimal
    evidence_line: int
    lines: tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class SpeechEvent:
    event_id: str
    actor_id: str
    picture: int
    language: str
    text: str
    start_s: Decimal
    end_s: Decimal
    source_quote: str | None = None


@dataclass(frozen=True)
class TakeFacts:
    entities: tuple[Entity, ...]
    facts: tuple[Fact, ...]
    shots: tuple[ShotFacts, ...]
    source_author_text: str
    source_sha256: str
    limitations: tuple[str, ...]
    source_sections: tuple[tuple[str, tuple[tuple[int, str], ...]], ...] = ()
    speech_events: tuple[SpeechEvent, ...] | None = None
    speech_complete: bool = True
    speech_unresolved: tuple[str, ...] = ()
    scene_type: str = 'INTERIOR'
