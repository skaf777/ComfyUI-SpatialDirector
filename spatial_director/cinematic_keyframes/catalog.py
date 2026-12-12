"""Serialization of the gallery data.

This module formats card identities and descriptions only. It contains no selection rules, no
directing instructions and no keyframe-bindings contract: behavioural instructions arrive from
the external ``system_prompt`` and ``keyframe_skill`` inputs of SpatialDirector Vision Director.

The block can still be appended to a request by a caller that wants a text catalogue, but the
Shot Library node no longer adds it automatically. Images are sent to the director as images,
not as a text catalogue.
"""

from __future__ import annotations

from .contracts import LIBRARY_SCHEMA
from .library import card_code, enabled_cards

CATALOG_OPEN = "[AVAILABLE CINEMATIC KEYFRAMES]"
CATALOG_CLOSE = "[/AVAILABLE CINEMATIC KEYFRAMES]"


def _line(card) -> str:
    description = " ".join(str(card.get("description") or "").split())
    if not description:
        description = "(no description)"
    return f"{card_code(card)} \u2014 {description}"


def catalog_text(manifest, *, library_hint: str = "") -> str:
    """The ``[AVAILABLE CINEMATIC KEYFRAMES]`` data block, or ``""`` when nothing is enabled."""
    cards = enabled_cards(manifest)
    if not cards:
        return ""
    library = str((manifest or {}).get("library_id") or library_hint or "").strip()
    lines = [CATALOG_OPEN, ""]
    if library:
        lines.extend([f"Library: {library}", ""])
    lines.extend(_line(card) for card in cards)
    lines.extend(["", CATALOG_CLOSE])
    return "\n".join(lines)


def append_catalog(storyboard_input: str, catalog: str) -> str:
    """The original request plus a data block. Never reorders or trims the request."""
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
        "content_revision": int((manifest or {}).get("content_revision") or 0),
        "analysis_revision": int((manifest or {}).get("analysis_revision") or 0),
        "available": len(cards),
        "total": len((manifest or {}).get("cards") or ()),
    }
