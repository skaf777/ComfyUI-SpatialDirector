"""Split the director's answer from the machine-readable keyframe block.

The storyboarder's answer becomes three things: the artistic storyboard without the service
block, the bindings the director selected, and a diagnostics report. The service block must
never reach the prompt, the resolved cinematic scene or MiniMax H3, which is why the block is
removed here instead of being ignored downstream: ``camera.split_camera()`` keeps everything
outside ``[CAMERA JSON]`` as the artistic prompt, so an unremoved block would be compiled into
the final prompt.

The resolver does not measure a scene, project a camera or repair an artistic choice. A binding
that cannot be validated is excluded with a reason; it is never replaced by another card.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace

from ..camera import split_camera
from . import contracts
from .contracts import (BINDINGS_SCHEMA, STATUS_CONFLICT, STATUS_DISABLED, STATUS_NO_MATCH,
                        STATUS_REJECTED, Binding, BindingDocument)
from .library import find_card, read_manifest_json

RESOLVER_HEADER = "SPATIALDIRECTOR KEYFRAME RESOLVER"

STATUS_OK = "OK"
STATUS_PARTIAL = "PARTIAL"
STATUS_NO_BINDINGS = "NO BINDINGS"
STATUS_DISABLED = "DISABLED"
STATUS_ERROR = "ERROR"


@dataclass
class ResolvedStoryboard:
    clean_storyboard: str
    bindings: BindingDocument
    diagnostics: str
    status: str = STATUS_OK
    accepted: list = field(default_factory=list)
    rejected: list = field(default_factory=list)
    library: dict = field(default_factory=dict)
    report: dict = field(default_factory=dict)

    @property
    def bindings_json(self) -> str:
        return self.bindings.dump()


def camera_shot_ids(storyboard_result: str) -> list:
    """The ``shot_id`` values of the [CAMERA JSON] block, or ``[]`` when it cannot be read.

    This reads the existing camera document; it does not re-plan, re-solve or re-time a shot.
    """
    _, camera_text = split_camera(storyboard_result or "")
    if not camera_text:
        return []
    try:
        document = json.loads(camera_text)
    except json.JSONDecodeError:
        return []
    if not isinstance(document, dict):
        return []
    shots = document.get("shots")
    if not isinstance(shots, list):
        return []
    return [str(shot.get("shot_id")) for shot in shots
            if isinstance(shot, dict) and shot.get("shot_id")]


def _library_from_json(text: str) -> tuple[dict, str]:
    return read_manifest_json(text)


def _gallery_enabled(text: str) -> bool:
    """The shared switch travels in the runtime manifest; a missing switch means ON."""
    if not (text or "").strip():
        return True
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return True
    if isinstance(payload, dict) and payload.get("enabled") is False:
        return False
    return True


def _strip_analysis(text: str) -> str:
    """Remove a stray [KEYFRAME ANALYSIS] block as well: only the Resolver may clean the text."""
    try:
        from .vision_analysis import strip_analysis_block  # noqa: PLC0415 - avoids a cycle
    except Exception:
        return text
    return strip_analysis_block(text)


def resolve(storyboard_result: str, shot_library_json: str, enabled: bool = True) -> ResolvedStoryboard:
    text = _strip_analysis(storyboard_result or "")
    gallery_enabled = _gallery_enabled(shot_library_json)
    if not enabled or not gallery_enabled:
        clean = contracts.strip_block(text)
        note = ("The subsystem is OFF: the service block is removed and the storyboard, the "
                "camera block and the conditioning are untouched.")
        if not enabled:
            note = ("The Resolver is OFF: the [KEYFRAME BINDINGS] block is still removed so it "
                    "never reaches the prompt, and no binding is passed on.")
        elif not gallery_enabled:
            note = ("CINEMATIC KEYFRAMES is OFF in the Shot Library: the [KEYFRAME BINDINGS] "
                    "block is removed and no binding is passed on.")
        return ResolvedStoryboard(
            clean_storyboard=clean,
            bindings=BindingDocument(enabled=False),
            diagnostics=_report(STATUS_DISABLED, [], [], {}, "", [note]),
            status=STATUS_DISABLED,
            report={"enabled": False},
        )

    block = contracts.find_block(text)
    clean = contracts.strip_block(text, block)
    library, library_note = _library_from_json(shot_library_json)
    shots = camera_shot_ids(clean) or camera_shot_ids(text)

    if not block.found:
        return ResolvedStoryboard(
            clean_storyboard=text,
            bindings=BindingDocument(enabled=True),
            diagnostics=_report(STATUS_NO_BINDINGS, [], [], library, library_note, [
                "The storyboard has no [KEYFRAME BINDINGS] block; the take continues without "
                "cinematic keyframes."]),
            status=STATUS_NO_BINDINGS,
            report={"enabled": True, "blocks": 0},
        )

    accepted, rejected = [], []
    if block.error:
        return ResolvedStoryboard(
            clean_storyboard=clean,
            bindings=BindingDocument(enabled=True),
            diagnostics=_report(STATUS_ERROR, [], [], library, library_note, [
                f"{block.error}. The truncated service block was removed and the take continues "
                f"without cinematic keyframes."]),
            status=STATUS_ERROR,
            report={"enabled": True, "blocks": 1, "error": block.error},
        )
    document, error = contracts.parse_block_json(block.json_text)
    if error:
        return ResolvedStoryboard(
            clean_storyboard=clean,
            bindings=BindingDocument(enabled=True),
            diagnostics=_report(STATUS_ERROR, [], [], library, library_note, [
                f"{error}. The service block was removed and the take continues without "
                f"cinematic keyframes."]),
            status=STATUS_ERROR,
            report={"enabled": True, "blocks": 1, "error": error},
        )

    try:
        raw_bindings = contracts.read_binding_document(document)
    except contracts.KeyframeContractError as exc:
        return ResolvedStoryboard(
            clean_storyboard=clean,
            bindings=BindingDocument(enabled=True),
            diagnostics=_report(STATUS_ERROR, [], [], library, library_note, [
                f"{exc}. The service block was removed and the take continues without "
                f"cinematic keyframes."]),
            status=STATUS_ERROR,
            report={"enabled": True, "blocks": 1, "error": str(exc)},
        )

    seen_shots = {}
    seen_pairs = set()
    for raw in raw_bindings:
        try:
            binding = contracts.shape_binding(raw)
        except contracts.KeyframeContractError as exc:
            rejected.append({"shot_id": str((raw or {}).get("shot_id") or ""),
                             "card_id": str((raw or {}).get("card_id") or ""),
                             "status": STATUS_REJECTED, "reason": str(exc)})
            continue

        if binding.anchor not in contracts.SUPPORTED_ANCHORS:
            rejected.append(_reject(binding, STATUS_REJECTED,
                                    f"anchor {binding.anchor!r} is not supported in schema 1; "
                                    f"only 'shot_start' is"))
            continue
        if (binding.shot_id, binding.card_id.upper()) in seen_pairs:
            rejected.append(_reject(binding, STATUS_REJECTED, "the same binding is repeated"))
            continue
        seen_pairs.add((binding.shot_id, binding.card_id.upper()))

        card = find_card(library, binding.card_id)
        if card is None:
            note = f" ({library_note})" if library_note else ""
            rejected.append(_reject(binding, STATUS_REJECTED,
                                    f"unknown card id{note}; a missing card is never replaced "
                                    f"by another one"))
            continue
        if not card.get("enabled", True):
            rejected.append(_reject(binding, STATUS_DISABLED, "the card is disabled in the library"))
            continue
        if shots and binding.shot_id not in shots:
            rejected.append(_reject(binding, STATUS_NO_MATCH,
                                    "the shot_id is not in the [CAMERA JSON] block"))
            continue
        if binding.shot_id in seen_shots:
            rejected.append(_reject(binding, STATUS_CONFLICT,
                                    f"shot {binding.shot_id} is already bound to "
                                    f"{seen_shots[binding.shot_id]}; one card per shot"))
            continue
        seen_shots[binding.shot_id] = binding.card_id.upper()
        accepted.append(replace(binding,
                                card_uuid=str(card.get("card_id") or ""),
                                image_sha256=str(card.get("sha256") or "")))

    document_out = BindingDocument(
        bindings=accepted,
        library_id=str(library.get("library_id") or ""),
        library_revision=int(library.get("revision") or 0),
        library_content_revision=int(library.get("content_revision") or 0),
        storyboard_sha256=contracts.sha256_text(clean),
        enabled=True,
    )
    status = STATUS_OK if not rejected else STATUS_PARTIAL
    notes = []
    if not shots:
        notes.append("The [CAMERA JSON] block was not readable, so shot IDs were not "
                     "cross-checked; the Control node checks them against DEBUG_DATA.")
    if library_note:
        notes.append(f"{library_note}; every binding was excluded.")
    if not accepted:
        notes.append("No binding survived validation; the take continues without cinematic keyframes.")

    report = {
        "enabled": True,
        "blocks": 1,
        "accepted": len(accepted),
        "rejected": len(rejected),
        "library_id": document_out.library_id,
        "library_revision": document_out.library_revision,
        "storyboard_sha256": document_out.storyboard_sha256,
        "camera_shots": len(shots),
    }
    return ResolvedStoryboard(
        clean_storyboard=clean,
        bindings=document_out,
        diagnostics=_report(status, accepted, rejected, library, "", notes),
        status=status,
        accepted=accepted,
        rejected=rejected,
        library=library,
        report=report,
    )


def _reject(binding: Binding, status: str, reason: str) -> dict:
    return {"shot_id": binding.shot_id, "card_id": binding.card_id,
            "anchor": binding.anchor, "status": status, "reason": reason}


def _report(status: str, accepted, rejected, library, library_note, notes) -> str:
    cards = (library.get("cards") or []) if isinstance(library, dict) else []
    enabled = [card for card in cards if isinstance(card, dict) and card.get("enabled", True)]
    lines = [
        RESOLVER_HEADER,
        "",
        f"Status: {status}",
        f"Schema: {BINDINGS_SCHEMA}",
    ]
    if isinstance(library, dict) and library.get("library_id"):
        lines.append(f"Library: {library.get('library_id')} (revision {library.get('revision', 0)})")
        lines.append(f"Cards: {len(cards)} total, {len(enabled)} enabled")
    if library_note:
        lines.append(f"Library note: {library_note}")
    lines.append(f"Accepted bindings: {len(accepted)}")
    lines.append(f"Rejected bindings: {len(rejected)}")
    for binding in accepted:
        lines.append(f"  + {binding.shot_id} \u2190 {binding.card_id.upper()}")
    for entry in rejected:
        lines.append(f"  - {entry['shot_id'] or '(no shot)'} \u2190 {entry['card_id'] or '(no card)'}: "
                     f"{entry['status']} \u2014 {entry['reason']}")
    for note in notes:
        lines.append(note)
    return "\n".join(lines)
