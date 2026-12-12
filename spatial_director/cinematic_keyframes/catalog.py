"""The compact catalog the director reads.

The model receives stable card codes and the authored descriptions. It never receives an
image, a file name, a filesystem path or a list index: the runtime resolves the code to the
card, the file and the hash after the answer arrives.

The block also carries the selection contract, so the subsystem works with any storyboard
skill without editing it. The same text is shipped as
``spatial_director/skills/keyframe_bindings.md`` for skill-based workflows.
"""

from __future__ import annotations

from .contracts import BINDINGS_SCHEMA, BLOCK_CLOSE, BLOCK_OPEN, LIBRARY_SCHEMA
from .library import card_code, enabled_cards

CATALOG_OPEN = "[AVAILABLE CINEMATIC KEYFRAMES]"
CATALOG_CLOSE = "[/AVAILABLE CINEMATIC KEYFRAMES]"

SELECTION_CONTRACT = """\
When AVAILABLE CINEMATIC KEYFRAMES is provided, treat it as an optional library of
pre-approved cinematic compositions.

Select suitable keyframe cards according to the dramatic meaning of the scene, dialogue,
character reactions, shot composition and cinematic continuity.

You may select a card for any compatible shot. Do not force a card into an incompatible shot.
Do not change the authored staging, character identity, dialogue or actions merely to use an
available card. Available keyframes are optional cinematic resources, not mandatory shots.

Choose camera parameters consistent with the selected card and existing spatial constraints.
A character who is speaking does not necessarily have to be the visual subject of every shot.
Reaction shots and dramatic inserts are allowed when consistent with the screenplay.

Use only card IDs present in the supplied catalog. Return selected card bindings in a separate
KEYFRAME BINDINGS block. Never calculate absolute pixel-frame indices: the SpatialDirector
runtime resolves these from the actual rendered shot boundaries."""

BINDINGS_INSTRUCTION = (
    "Bindings block format (one card per shot, anchor shot_start only, no frame numbers, "
    "no file names, empty list when nothing fits):\n"
    + BLOCK_OPEN
    + "\n"
    + '{"schema": "' + BINDINGS_SCHEMA + '", "bindings": ['
    + '{"shot_id": "shot_01", "card_id": "K01", "anchor": "shot_start", '
    + '"reason": "one sentence"}]}'
    + "\n"
    + BLOCK_CLOSE
)


def _line(card) -> str:
    description = " ".join(str(card.get("description") or "").split())
    if not description:
        description = "(no description)"
    return f"{card_code(card)} \u2014 {description}"


def catalog_text(manifest, *, library_hint: str = "") -> str:
    """The ``[AVAILABLE CINEMATIC KEYFRAMES]`` block, or an empty string when nothing is enabled."""
    cards = enabled_cards(manifest)
    if not cards:
        return ""
    library = str((manifest or {}).get("library_id") or library_hint or "").strip()
    lines = [CATALOG_OPEN, ""]
    if library:
        lines.extend([f"Library: {library}", ""])
    lines.extend(_line(card) for card in cards)
    lines.extend(["", SELECTION_CONTRACT, "", BINDINGS_INSTRUCTION, "", CATALOG_CLOSE])
    return "\n".join(lines)


def append_catalog(storyboard_input: str, catalog: str) -> str:
    """The original request plus the catalog. Never reorders or trims the request."""
    text = storyboard_input or ""
    if not catalog:
        return text
    if not text:
        return catalog
    return text.rstrip() + "\n\n" + catalog


def available_codes(manifest) -> list:
    return [card_code(card) for card in enabled_cards(manifest)]


def catalog_stats(manifest) -> dict:
    cards = enabled_cards(manifest)
    return {
        "schema": LIBRARY_SCHEMA,
        "library_id": str((manifest or {}).get("library_id") or ""),
        "revision": int((manifest or {}).get("revision") or 0),
        "available": len(cards),
        "total": len((manifest or {}).get("cards") or ()),
    }
