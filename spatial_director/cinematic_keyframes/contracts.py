"""Typed contracts of SpatialDirector Cinematic Keyframes.

Three documents travel through the subsystem and none of them is a second camera or
composition model:

``spatialdirector.shot_library/1``
    The persistent library of artistic images. One stable ``card_id`` per card, one stable
    ``code`` (``K01``) the director names, the image file, its content hash and the authored
    description.
``spatialdirector.keyframe_bindings/1``
    The director's answer: which library card belongs to the start of which shot. Written by
    the director inside ``[KEYFRAME BINDINGS]`` and parsed out of the storyboard text.
``spatialdirector.keyframe_timeline/1``
    What the runtime actually attached: the resolved shot, its real ``frame_start`` from
    ``DEBUG_DATA`` and the status of every binding.

Nothing here measures a scene, projects a frame or reads the rendered composition.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field

LIBRARY_SCHEMA = "spatialdirector.shot_library/1"
BINDINGS_SCHEMA = "spatialdirector.keyframe_bindings/1"
ANALYSIS_SCHEMA = "spatialdirector.keyframe_analysis/1"
TIMELINE_SCHEMA = "spatialdirector.keyframe_timeline/1"

BLOCK_OPEN = "[KEYFRAME BINDINGS]"
BLOCK_CLOSE = "[/KEYFRAME BINDINGS]"

SUPPORTED_ANCHORS = ("shot_start",)
DEFAULT_ANCHOR = "shot_start"

# Statuses of one binding, as the diagnostics report them.
STATUS_APPLIED = "APPLIED"
STATUS_REJECTED = "REJECTED"
STATUS_NO_MATCH = "NO_MATCH"
STATUS_DISABLED = "DISABLED"
STATUS_CONFLICT = "CONFLICT"
STATUS_UNVERIFIED = "UNVERIFIED"
STATUS_VERIFIED = "VERIFIED"

STATUSES = (STATUS_APPLIED, STATUS_REJECTED, STATUS_NO_MATCH, STATUS_DISABLED,
            STATUS_CONFLICT, STATUS_UNVERIFIED, STATUS_VERIFIED)

_BLOCK = re.compile(re.escape(BLOCK_OPEN) + r"(.*?)" + re.escape(BLOCK_CLOSE), re.DOTALL)
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


class KeyframeContractError(ValueError):
    """A cinematic keyframe document does not match its schema."""


def canonical_json(payload) -> str:
    """Stable text of a document, so equal content always hashes equally."""
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# --- the storyboard block --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StoryboardBlock:
    """One ``[KEYFRAME BINDINGS]`` block found in a storyboard result."""

    found: bool
    json_text: str = ""
    start: int = -1
    end: int = -1
    error: str = ""


def find_block(text: str) -> StoryboardBlock:
    """Locate the service block. The block is removed from the storyboard even when it is broken."""
    text = text or ""
    match = _BLOCK.search(text)
    if match is None:
        opened = text.find(BLOCK_OPEN)
        if opened == -1:
            return StoryboardBlock(found=False)
        return StoryboardBlock(found=True,
                               json_text=text[opened + len(BLOCK_OPEN):].strip(),
                               start=opened, end=len(text),
                               error="the [KEYFRAME BINDINGS] block has no closing tag")
    return StoryboardBlock(found=True, json_text=match.group(1).strip(),
                           start=match.start(), end=match.end())


def trim_text(text: str) -> str:
    """Leading and trailing blank lines removed, like ``camera._trim``."""
    return _trim(text)


def strip_block(text: str, block: StoryboardBlock | None = None) -> str:
    """The storyboard text without every service block, trimmed like ``camera._trim`` trims."""
    text = text or ""
    while True:
        found = find_block(text)
        if not found.found:
            break
        before = text[:found.start].rstrip()
        after = text[found.end:].lstrip()
        text = before + "\n\n" + after if before and after else (before or after)
    return _trim(text)


def _trim(text: str) -> str:
    lines = (text or "").splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def parse_block_json(json_text: str):
    """(document, error) of the block body. Fences around the JSON are tolerated."""
    body = _FENCE.sub("", (json_text or "").strip())
    if not body:
        return None, "the [KEYFRAME BINDINGS] block is empty"
    try:
        return json.loads(body), ""
    except json.JSONDecodeError as error:
        return None, (f"the [KEYFRAME BINDINGS] block is not valid JSON "
                      f"(line {error.lineno}, column {error.colno}: {error.msg})")


# --- bindings --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Binding:
    shot_id: str
    card_id: str
    anchor: str = DEFAULT_ANCHOR
    reason: str = ""
    card_uuid: str = ""
    image_sha256: str = ""

    def as_dict(self) -> dict:
        document = {"shot_id": self.shot_id, "card_id": self.card_id,
                    "anchor": self.anchor, "reason": self.reason}
        if self.card_uuid:
            document["card_uuid"] = self.card_uuid
        if self.image_sha256:
            document["image_sha256"] = self.image_sha256
        return document


@dataclass
class BindingDocument:
    bindings: list = field(default_factory=list)
    library_id: str = ""
    library_revision: int = 0
    library_content_revision: int = 0
    storyboard_sha256: str = ""
    enabled: bool = True

    @property
    def schema(self) -> str:
        return BINDINGS_SCHEMA

    def as_dict(self) -> dict:
        return {
            "schema": BINDINGS_SCHEMA,
            "enabled": bool(self.enabled),
            "library_id": self.library_id,
            "library_revision": int(self.library_revision or 0),
            "library_content_revision": int(self.library_content_revision or 0),
            "storyboard_sha256": self.storyboard_sha256,
            "bindings": [binding.as_dict() if isinstance(binding, Binding) else dict(binding)
                         for binding in self.bindings],
        }

    def dump(self) -> str:
        return json.dumps(self.as_dict(), ensure_ascii=False, indent=2)


def shape_binding(raw) -> Binding:
    """One binding entry as a ``Binding``, or a ``KeyframeContractError`` naming the defect."""
    if not isinstance(raw, dict):
        raise KeyframeContractError("a binding is not a JSON object")
    shot_id = raw.get("shot_id")
    if not isinstance(shot_id, str) or not shot_id.strip():
        raise KeyframeContractError("a binding has no shot_id")
    card_id = raw.get("card_id")
    if not isinstance(card_id, str) or not card_id.strip():
        card_id = raw.get("code")
    if not isinstance(card_id, str) or not card_id.strip():
        raise KeyframeContractError(f"binding for {shot_id} has no card_id")
    anchor = raw.get("anchor", DEFAULT_ANCHOR)
    if not isinstance(anchor, str) or not anchor.strip():
        anchor = DEFAULT_ANCHOR
    reason = raw.get("reason", "")
    if not isinstance(reason, str):
        reason = ""
    return Binding(shot_id=shot_id.strip(), card_id=card_id.strip(),
                   anchor=anchor.strip().lower(), reason=reason.strip(),
                   card_uuid=str(raw.get("card_uuid") or "").strip(),
                   image_sha256=str(raw.get("image_sha256") or "").strip())


def read_binding_document(document) -> list:
    """The binding list of a parsed document, or a ``KeyframeContractError``."""
    if not isinstance(document, dict):
        raise KeyframeContractError("the [KEYFRAME BINDINGS] block does not hold a JSON object")
    schema = document.get("schema")
    if schema is not None and schema != BINDINGS_SCHEMA:
        raise KeyframeContractError(
            f"the [KEYFRAME BINDINGS] schema is {schema!r}, expected {BINDINGS_SCHEMA!r}")
    raw = document.get("bindings")
    if raw is None:
        raw = []
    if not isinstance(raw, list):
        raise KeyframeContractError("the [KEYFRAME BINDINGS] bindings field is not a list")
    return raw


def load_bindings(text: str) -> BindingDocument:
    """Parse a ``KEYFRAME_BINDINGS`` string.

    An empty string is an empty document, not an error: the Control node must keep the
    existing conditioning when the director selected nothing.
    """
    if not (text or "").strip():
        return BindingDocument()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise KeyframeContractError(
            f"KEYFRAME_BINDINGS is not valid JSON (line {error.lineno}, "
            f"column {error.colno}: {error.msg})") from error
    if not isinstance(payload, dict):
        raise KeyframeContractError("KEYFRAME_BINDINGS does not hold a JSON object")
    schema = payload.get("schema")
    if schema is not None and schema != BINDINGS_SCHEMA:
        raise KeyframeContractError(
            f"KEYFRAME_BINDINGS schema is {schema!r}, expected {BINDINGS_SCHEMA!r}")
    raw = payload.get("bindings") or []
    if not isinstance(raw, list):
        raise KeyframeContractError("KEYFRAME_BINDINGS bindings is not a list")
    bindings = []
    for entry in raw:
        try:
            bindings.append(shape_binding(entry))
        except KeyframeContractError:
            # A malformed entry from an edited document is dropped, never guessed.
            continue
    revision = payload.get("library_revision")
    content_revision = payload.get("library_content_revision")
    return BindingDocument(
        bindings=bindings,
        library_id=str(payload.get("library_id") or ""),
        library_revision=int(revision) if isinstance(revision, int) and not isinstance(revision, bool) else 0,
        library_content_revision=(int(content_revision)
                                  if isinstance(content_revision, int)
                                  and not isinstance(content_revision, bool) else 0),
        storyboard_sha256=str(payload.get("storyboard_sha256") or ""),
        enabled=payload.get("enabled", True) is not False,
    )


# --- timeline --------------------------------------------------------------------------------------------------------

def timeline_document(**fields) -> dict:
    return {"schema": TIMELINE_SCHEMA, **fields}


def dump_timeline(document: dict) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2)
