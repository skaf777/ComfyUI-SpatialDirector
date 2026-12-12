"""Read, validate and store the director's automatic image analysis.

The block is a technical exchange format:

``[KEYFRAME ANALYSIS]`` ... ``[/KEYFRAME ANALYSIS]`` with a
``spatialdirector.keyframe_analysis/1`` JSON document.

How the director must fill that block is stated by the external keyframe skill, never by this
module. This module only checks the data, strips the service block from the storyboard and
stores the result on the card whose image was actually sent.

An analysis is a model observation, not a spatial fact: nothing here writes to the Semantic
Fact Contract or to any Render output.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from . import library as store
from .contracts import ANALYSIS_SCHEMA, KeyframeContractError, canonical_json, sha256_text

ANALYSIS_OPEN = "[KEYFRAME ANALYSIS]"
ANALYSIS_CLOSE = "[/KEYFRAME ANALYSIS]"
ANALYSIS_STATUS_PENDING = "PENDING"
ANALYSIS_STATUS_COMPLETE = "COMPLETE"
ANALYSIS_STATUS_FAILED = "FAILED"

_BLOCK = re.compile(re.escape(ANALYSIS_OPEN) + r"(.*?)" + re.escape(ANALYSIS_CLOSE), re.DOTALL)
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_PICTURE = re.compile(r"(\d+)")

_ANALYSIS_FIELDS = ("description", "characters", "identity_status", "shot_size", "view_angle",
                    "foreground", "main_subjects", "environment", "expression")


class AnalysisError(ValueError):
    """A keyframe analysis block cannot be trusted."""


@dataclass(frozen=True)
class AnalysisBlock:
    found: bool
    json_text: str = ""
    start: int = -1
    end: int = -1
    error: str = ""


@dataclass
class AnalysisValidation:
    entries: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    document: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


# --- block handling --------------------------------------------------------------------------------------------------

def find_analysis_block(text: str) -> AnalysisBlock:
    text = text or ""
    match = _BLOCK.search(text)
    if match is None:
        opened = text.find(ANALYSIS_OPEN)
        if opened == -1:
            return AnalysisBlock(found=False)
        return AnalysisBlock(found=True,
                             json_text=text[opened + len(ANALYSIS_OPEN):].strip(),
                             start=opened, end=len(text),
                             error="the [KEYFRAME ANALYSIS] block has no closing tag")
    return AnalysisBlock(found=True, json_text=match.group(1).strip(),
                         start=match.start(), end=match.end())


def strip_analysis_block(text: str) -> str:
    """The storyboard without every analysis block, trimmed like ``camera._trim``."""
    text = text or ""
    if ANALYSIS_OPEN not in text:
        return _trim(text)
    cleaned = _BLOCK.sub("", text)
    opened = cleaned.find(ANALYSIS_OPEN)
    if opened != -1:
        # An unclosed block is removed to the end: service data never reaches the prompt.
        cleaned = cleaned[:opened]
    return _trim(cleaned)


def parse_analysis_block(json_text: str):
    """(document, error) of the block body. Fences around the JSON are tolerated."""
    body = _FENCE.sub("", (json_text or "").strip())
    if not body:
        return None, "the [KEYFRAME ANALYSIS] block is empty"
    try:
        return json.loads(body), ""
    except json.JSONDecodeError as error:
        return None, (f"the [KEYFRAME ANALYSIS] block is not valid JSON "
                      f"(line {error.lineno}, column {error.colno}: {error.msg})")


def _trim(text: str) -> str:
    lines = (text or "").splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


# --- scene character map ---------------------------------------------------------------------------------------------

def _picture_number(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    match = _PICTURE.search(str(value))
    return int(match.group(1)) if match else None


def character_map(scene_json: str) -> tuple[dict, list]:
    """``char_id -> {"name", "picture"}`` from the supplied scene document.

    Only the supplied identities and their Picture numbers are read. A file name or a model
    guess never creates an identity.
    """
    if not (scene_json or "").strip():
        return {}, []
    try:
        payload = json.loads(scene_json)
    except json.JSONDecodeError as error:
        return {}, [f"scene_json is not valid JSON: {error.msg}"]
    if not isinstance(payload, dict):
        return {}, ["scene_json does not hold a JSON object"]

    characters = None
    for candidate in (payload.get("characters"),
                      (payload.get("scene") or {}).get("characters")
                      if isinstance(payload.get("scene"), dict) else None):
        if isinstance(candidate, list):
            characters = candidate
            break
    if characters is None:
        return {}, ["scene_json carries no characters list"]

    mapping, notes = {}, []
    for item in characters:
        if not isinstance(item, dict):
            continue
        char_id = str(item.get("char_id") or item.get("id") or "").strip()
        if not char_id:
            continue
        if char_id in mapping:
            notes.append(f"scene_json repeats character id {char_id!r}; the first entry is used")
            continue
        mapping[char_id] = {
            "name": str(item.get("name") or ""),
            "picture": _picture_number(item.get("picture")),
        }
    return mapping, notes


# --- validation ------------------------------------------------------------------------------------------------------

def _text(value) -> str:
    return value.strip() if isinstance(value, str) else ""


def _strings(value) -> list:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item).strip() for item in value if str(item or "").strip()]
    return []


def _index_cards(snapshot_cards) -> tuple[dict, dict]:
    by_code, by_id = {}, {}
    for card in snapshot_cards or ():
        if not isinstance(card, dict):
            continue
        by_code[str(card.get("code") or "").strip().upper()] = card
        by_id[str(card.get("card_id") or "").strip()] = card
    return by_code, by_id


def validate_analysis(document, snapshot_cards, characters=None, *,
                      provider: str = "", model: str = "",
                      skill_hash: str = "", reference_hashes=(),
                      image_analysis_size: str = "", image_quality: int = 0) -> AnalysisValidation:
    """Check one analysis document against the snapshot that was sent.

    Unknown characters do not delete a card: they keep an unresolved identity status. A card
    that was not in the snapshot, a repeated card or an image hash mismatch is not stored.
    """
    result = AnalysisValidation()
    if not isinstance(document, dict):
        result.errors.append("the [KEYFRAME ANALYSIS] block does not hold a JSON object")
        return result
    result.document = document
    schema = document.get("schema")
    if schema is not None and schema != ANALYSIS_SCHEMA:
        result.errors.append(f"the [KEYFRAME ANALYSIS] schema is {schema!r}, expected "
                             f"{ANALYSIS_SCHEMA!r}")
        return result
    raw_cards = document.get("cards")
    if not isinstance(raw_cards, list):
        result.errors.append("the [KEYFRAME ANALYSIS] cards field is not a list")
        return result

    by_code, by_id = _index_cards(snapshot_cards)
    characters = characters or {}
    seen = set()
    for raw in raw_cards:
        if not isinstance(raw, dict):
            result.notes.append("an analysis entry is not a JSON object and was skipped")
            continue
        key = _text(raw.get("card_id")) or _text(raw.get("code"))
        card = by_code.get(key.upper()) if key else None
        if card is None and key:
            card = by_id.get(key)
        if card is None:
            result.notes.append(f"{key or '(no card id)'}: not in the sent gallery snapshot and "
                                f"was not stored")
            continue
        card_id = str(card.get("card_id") or "")
        code = str(card.get("code") or key).upper()
        if card_id in seen:
            result.notes.append(f"{code}: repeated analysis entry was skipped")
            continue
        seen.add(card_id)

        declared_sha = _text(raw.get("image_sha256")) or _text(raw.get("sha256"))
        actual_sha = str(card.get("sha256") or "")
        if declared_sha and actual_sha and declared_sha != actual_sha:
            result.notes.append(f"{code}: the analysis names image sha256 {declared_sha[:16]}… "
                                f"but the card holds {actual_sha[:16]}…; the entry was not stored")
            continue

        analysis = {}
        for name in _ANALYSIS_FIELDS:
            if name not in raw:
                continue
            value = raw.get(name)
            if name in ("characters", "foreground", "main_subjects"):
                analysis[name] = _strings(value)
            else:
                analysis[name] = _text(value) if name != "description" else str(value or "").strip()

        known, unknown = [], []
        mentioned = []
        for field in ("characters", "foreground", "main_subjects"):
            mentioned.extend(analysis.get(field) or ())
        for char_id in dict.fromkeys(mentioned):
            if char_id in characters:
                known.append(char_id)
            else:
                unknown.append(char_id)
                result.notes.append(f"{code}: character id {char_id!r} is not in scene_json; "
                                    f"its identity stays unresolved")

        if unknown:
            analysis["identity_status"] = "unresolved"
            analysis["unresolved_characters"] = unknown
        elif "identity_status" not in analysis or not analysis["identity_status"]:
            analysis["identity_status"] = "identified" if known else "not_applicable"

        analysis["schema"] = ANALYSIS_SCHEMA
        analysis["card_id"] = code
        cache_key = analysis_cache_key(
            image_sha256=actual_sha,
            reference_hashes=reference_hashes,
            character_mapping=characters,
            provider=provider,
            model=model,
            external_analysis_skill_hash=skill_hash,
            image_analysis_size=image_analysis_size,
            image_quality=image_quality,
        )
        result.entries.append({
            "card_id": card_id,
            "code": code,
            "image_sha256": actual_sha,
            "analysis": analysis,
            "description": analysis.get("description") or "",
            "cache_key": cache_key,
        })
    return result


def analysis_cache_key(*, image_sha256: str, reference_hashes=(), character_mapping=None,
                       provider: str, model: str, external_analysis_skill_hash: str,
                       image_analysis_size: str = "", image_quality: int = 0) -> str:
    """Identity of everything one stored analysis depends on."""
    payload = {
        "image_sha256": str(image_sha256 or ""),
        "reference_images_sha256": [str(item) for item in (reference_hashes or ())],
        "character_mapping": character_mapping or {},
        "provider": str(provider or ""),
        "model": str(model or ""),
        "external_analysis_skill_hash": str(external_analysis_skill_hash or ""),
        "image_analysis_size": str(image_analysis_size or ""),
        "image_quality": int(image_quality or 0),
    }
    return sha256_text(canonical_json(payload))


def persist_analysis(library_name: str, entries, *, cache_key: str = "") -> tuple[dict, list, int]:
    """Store validated entries atomically through the library's locked write path."""
    if not entries:
        return {}, [], 0
    manifest, notes, stored = store.save_analysis(library_name, entries, cache_key=cache_key)
    if not stored:
        notes.append("no analysis entry matched a current card")
    return manifest, notes, stored


def analyze_response(text: str, snapshot_cards, characters=None, *, provider: str = "",
                     model: str = "", skill_hash: str = "", reference_hashes=(),
                     image_analysis_size: str = "", image_quality: int = 0) -> AnalysisValidation:
    """Parse and validate the analysis block of one answer; an absent block is not an error."""
    block = find_analysis_block(text)
    if not block.found:
        return AnalysisValidation(notes=["the answer carries no [KEYFRAME ANALYSIS] block"])
    if block.error:
        return AnalysisValidation(errors=[block.error])
    document, error = parse_analysis_block(block.json_text)
    if error:
        return AnalysisValidation(errors=[error])
    return validate_analysis(document, snapshot_cards, characters, provider=provider, model=model,
                             skill_hash=skill_hash, reference_hashes=reference_hashes,
                             image_analysis_size=image_analysis_size, image_quality=image_quality)


def dump_analysis(document) -> str:
    return json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)
