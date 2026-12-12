"""Check one binding against the take the Render node actually computed.

The take provides the facts; the card provides only the facts the user declared. A free-text
description is never treated as geometric proof, so a card without structured metadata is
``UNVERIFIED`` and stays selectable. A card is rejected only on a *proved* contradiction:
a shot mode, an OTS foreground/target or a declared character set that the resolved shot
contradicts.

Nothing here changes a camera, a composition, a shot boundary or the spatial contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..debug_map import DEBUG_SCHEMA, DebugDataError, read_debug_data
from . import library as store
from .contracts import (STATUS_APPLIED, STATUS_CONFLICT, STATUS_DISABLED, STATUS_NO_MATCH,
                        STATUS_REJECTED, STATUS_UNVERIFIED, STATUS_VERIFIED, Binding)
from .library import find_card, verify_card_file

VALIDATOR_HEADER = "SPATIALDIRECTOR KEYFRAME VALIDATION"


@dataclass
class GuidePlan:
    """One binding resolved against the computed take."""

    shot_id: str
    card_key: str
    code: str
    card_id: str
    card: dict
    shot: dict | None = None
    frame_index: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    status: str = STATUS_APPLIED
    spatial: str = STATUS_UNVERIFIED
    reason: str = ""
    image_file: str = ""
    sha256: str = ""
    description: str = ""

    @property
    def applies(self) -> bool:
        return self.status == STATUS_APPLIED

    def as_dict(self) -> dict:
        return {
            "shot_id": self.shot_id,
            "card_id": self.card_id,
            "code": self.code,
            "card_key": self.card_key,
            "frame_index": self.frame_index,
            "start_s": self.start_s,
            "end_s": self.end_s,
            "status": self.status,
            "spatial": self.spatial,
            "reason": self.reason,
            "image_file": self.image_file,
            "sha256": self.sha256,
            "description": self.description,
        }


@dataclass
class ValidationResult:
    plans: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    shots: dict = field(default_factory=dict)
    take: dict = field(default_factory=dict)

    @property
    def applied(self) -> list:
        return [plan for plan in self.plans if plan.applies]

    @property
    def rejected(self) -> list:
        return [plan for plan in self.plans if not plan.applies]

    def counts(self) -> dict:
        counts = {}
        for plan in self.plans:
            counts[plan.status] = counts.get(plan.status, 0) + 1
        return counts


def read_take(debug_data_text: str) -> dict:
    """DEBUG_DATA of exactly one Render result, or ``DebugDataError``."""
    payload = read_debug_data(debug_data_text)
    shots = payload.get("shots")
    if not isinstance(shots, list) or not shots:
        raise DebugDataError("SpatialDirector Cinematic Keyframes: DEBUG_DATA carries no shots.")
    seen_frames, seen_ids = set(), set()
    for shot in shots:
        if not isinstance(shot, dict):
            continue
        shot_id = str(shot.get("shot_id") or "")
        if not shot_id:
            raise DebugDataError("SpatialDirector Cinematic Keyframes: a DEBUG_DATA shot has no shot_id.")
        if shot_id in seen_ids:
            # Two takes would repeat shot ids; one Render never does.
            raise DebugDataError(
                f"SpatialDirector Cinematic Keyframes: DEBUG_DATA repeats shot {shot_id}; it does not "
                f"describe one take.")
        seen_ids.add(shot_id)
    for shot in shots:
        start = shot.get("frame_start")
        stop = shot.get("frame_end_exclusive")
        if isinstance(start, int) and isinstance(stop, int):
            span = set(range(start, stop))
            if span & seen_frames:
                raise DebugDataError(
                    "SpatialDirector Cinematic Keyframes: two DEBUG_DATA shots share frames; it does "
                    "not describe one take.")
            seen_frames |= span
    if payload.get("schema") != DEBUG_SCHEMA:
        raise DebugDataError(
            f"SpatialDirector Cinematic Keyframes: DEBUG_DATA schema is {payload.get('schema')!r}, "
            f"expected {DEBUG_SCHEMA!r}.")
    return payload


def _fact_registry(spatial_facts_text: str):
    """The typed fact registry of the same Render, or ``None`` when it is absent or unreadable."""
    if not (spatial_facts_text or "").strip():
        return None
    try:
        from ..semantic_v2.contract import parse_contract
        from ..semantic_v2.facts import Predicate
    except Exception:
        return None
    try:
        parsed = parse_contract(spatial_facts_text)
    except Exception:
        return None
    return (parsed.registry, Predicate)


def _visible_characters(registry, predicate, shot_id: str) -> set:
    if registry is None:
        return set()
    visible = set()
    for fact in registry.facts:
        if fact.shot_id != shot_id:
            continue
        if fact.predicate not in (predicate.SCREEN_BOUNDS, predicate.VISIBILITY):
            continue
        if fact.predicate is predicate.VISIBILITY:
            category = str(getattr(fact.value, "category", "") or "")
            if category.upper() != "VISIBLE":
                continue
        visible.add(fact.subject_id)
    return visible


def _entity_id(take: dict, name: str) -> str | None:
    wanted = " ".join(str(name or "").split()).casefold()
    if not wanted:
        return None
    for entity in take.get("entities") or ():
        if not isinstance(entity, dict):
            continue
        for field_name in ("label", "name", "key"):
            if str(entity.get(field_name) or "").casefold() == wanted:
                return str(entity.get("key"))
    return None


def _metadata(card: dict) -> dict:
    metadata = card.get("metadata")
    return metadata if isinstance(metadata, dict) else {}


def _names(value) -> list:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item or "").strip()]
    return []


def spatial_check(card: dict, shot: dict, take: dict, registry=None, predicate=None) -> tuple:
    """(spatial status, reason) of one card against one resolved shot."""
    metadata = _metadata(card)
    if not metadata:
        return STATUS_UNVERIFIED, "the card carries no structured spatial metadata"

    conflicts, unverified, verified = [], [], []
    modes = _names(metadata.get("shot_modes"))
    if modes:
        mode = str(shot.get("mode") or "")
        if mode and mode not in modes:
            conflicts.append(f"the card is declared for {', '.join(modes)} shots but {shot.get('shot_id')} "
                             f"is {mode or 'unknown'}")
        elif mode:
            verified.append("shot mode")

    ots = shot.get("ots") if isinstance(shot.get("ots"), dict) else None
    declared_foreground = str(metadata.get("ots_foreground") or "").strip()
    declared_target = str(metadata.get("ots_target") or "").strip()
    if declared_foreground or declared_target:
        if shot.get("mode") != "ots" or ots is None:
            conflicts.append(f"the card declares an over-the-shoulder composition but "
                             f"{shot.get('shot_id')} is {shot.get('mode') or 'unknown'}")
        else:
            for role, declared, actual_key in (
                    ("foreground", declared_foreground, "foreground_id"),
                    ("target", declared_target, "target_id")):
                if not declared:
                    continue
                declared_id = _entity_id(take, declared)
                actual_id = ots.get(actual_key)
                if declared_id is None:
                    unverified.append(f"the declared {role} {declared!r} is not a scene entity")
                elif actual_id is None:
                    unverified.append(f"the shot does not report its {role}")
                elif str(actual_id) != declared_id:
                    conflicts.append(f"the card declares {declared!r} as the {role}, the shot has "
                                     f"{_entity_name(take, actual_id)!r}")
                else:
                    verified.append(f"ots {role}")

    declared_characters = _names(metadata.get("characters"))
    if declared_characters:
        wanted = {}
        for name in declared_characters:
            entity_id = _entity_id(take, name)
            if entity_id is not None:
                wanted[entity_id] = name
        if not wanted:
            unverified.append("none of the declared characters is a scene entity")
        else:
            visible = _visible_characters(registry, predicate, str(shot.get("shot_id") or ""))
            if not visible:
                visible = _shot_cast(shot)
            if not visible:
                unverified.append("the shot does not report which characters it shows")
            elif not (set(wanted) & visible):
                conflicts.append("the card declares "
                                 + ", ".join(sorted(wanted.values()))
                                 + " but none of them is in this shot")
            else:
                verified.append("declared characters")

    if conflicts:
        return STATUS_CONFLICT, "; ".join(conflicts)
    if verified and not unverified:
        return STATUS_VERIFIED, "structured metadata agrees with the resolved shot: " + ", ".join(verified)
    if verified:
        return STATUS_UNVERIFIED, ("checked " + ", ".join(verified) + "; unverified: "
                                   + "; ".join(unverified))
    if unverified:
        return STATUS_UNVERIFIED, "; ".join(unverified)
    return STATUS_UNVERIFIED, "the card metadata has no checkable spatial field"


def _entity_name(take: dict, entity_id) -> str:
    for entity in take.get("entities") or ():
        if isinstance(entity, dict) and str(entity.get("key")) == str(entity_id):
            return str(entity.get("label") or entity.get("name") or entity_id)
    return str(entity_id)


def _shot_cast(shot: dict) -> set:
    cast = set()
    subject = shot.get("subject")
    if isinstance(subject, dict) and subject.get("char_id"):
        cast.add(str(subject["char_id"]))
    ots = shot.get("ots")
    if isinstance(ots, dict):
        for key in ("foreground_id", "target_id"):
            if ots.get(key):
                cast.add(str(ots[key]))
    return cast


def validate(bindings, library: dict, debug_data_text: str, spatial_facts_text: str = "",
             *, h3_frame_count: int | None = None) -> ValidationResult:
    """Resolve every binding to a real frame index and a status."""
    result = ValidationResult()
    try:
        take = read_take(debug_data_text)
    except DebugDataError as error:
        result.notes.append(str(error))
        for binding in bindings:
            card = find_card(library, binding.card_id) or {}
            result.plans.append(GuidePlan(
                shot_id=binding.shot_id, card_key=binding.card_id,
                code=str(card.get("code") or binding.card_id).upper(),
                card_id=str(card.get("card_id") or ""), card=card,
                status=STATUS_NO_MATCH, spatial=STATUS_UNVERIFIED,
                reason="DEBUG_DATA could not be read, so the shot has no resolved frame"))
        return result

    result.take = {"frame_count": take.get("frame_count"), "fps": take.get("fps")}
    shots_by_id = {str(shot.get("shot_id")): shot for shot in take.get("shots") or ()
                   if isinstance(shot, dict)}
    result.shots = shots_by_id

    registry_bundle = _fact_registry(spatial_facts_text)
    if registry_bundle is not None:
        registry, predicate = registry_bundle
        contract_shots = {shot.shot_id for shot in registry.shots}
        if contract_shots and contract_shots != set(shots_by_id):
            result.notes.append(
                "SPATIAL_FACTS_JSON and DEBUG_DATA list different shots; the spatial check "
                "stays per binding and the resolved frame indices come from DEBUG_DATA.")
        if int(registry.fps or 0) not in (0, int(take.get("fps") or 0)):
            result.notes.append("SPATIAL_FACTS_JSON and DEBUG_DATA disagree on fps.")

    used_frames = {}
    for binding in bindings:
        plan = _plan(binding, library, shots_by_id, take, h3_frame_count, registry_bundle)
        if plan.applies and plan.frame_index is not None:
            if plan.frame_index in used_frames:
                plan.status = STATUS_CONFLICT
                plan.reason = (f"frame {plan.frame_index} is already bound to "
                               f"{used_frames[plan.frame_index]}")
            else:
                used_frames[plan.frame_index] = plan.code
        result.plans.append(plan)
    return result


def _plan(binding: Binding, library: dict, shots_by_id: dict, take: dict,
          h3_frame_count: int | None, registry_bundle) -> GuidePlan:
    card = find_card(library, binding.card_id)
    if card is None:
        return GuidePlan(shot_id=binding.shot_id, card_key=binding.card_id,
                         code=binding.card_id.upper(), card_id="", card={},
                         status=STATUS_REJECTED, reason="the card no longer exists in the library")
    if binding.card_uuid and str(card.get("card_id") or "") != binding.card_uuid:
        return GuidePlan(shot_id=binding.shot_id, card_key=binding.card_id,
                         code=str(card.get("code") or binding.card_id).upper(),
                         card_id=str(card.get("card_id") or ""), card=card,
                         status=STATUS_REJECTED,
                         reason="the K-code now belongs to a different card UUID; the photograph "
                                "was replaced after the storyboard was parsed")
    if binding.image_sha256 and str(card.get("sha256") or "") != binding.image_sha256:
        return GuidePlan(shot_id=binding.shot_id, card_key=binding.card_id,
                         code=str(card.get("code") or binding.card_id).upper(),
                         card_id=str(card.get("card_id") or ""), card=card,
                         status=STATUS_REJECTED,
                         reason="the image sha256 changed after the storyboard was parsed; the "
                                "selected photograph is not the one the director saw")
    plan = GuidePlan(
        shot_id=binding.shot_id,
        card_key=binding.card_id,
        code=str(card.get("code") or binding.card_id).upper(),
        card_id=str(card.get("card_id") or ""),
        card=card,
        image_file=str(card.get("image_file") or ""),
        sha256=str(card.get("sha256") or ""),
        description=str(card.get("description") or ""),
    )
    if not card.get("enabled", True):
        plan.status = STATUS_DISABLED
        plan.reason = "the card is disabled in the library"
        return plan

    shot = shots_by_id.get(binding.shot_id)
    if shot is None:
        plan.status = STATUS_NO_MATCH
        plan.reason = f"shot {binding.shot_id} is not in DEBUG_DATA"
        return plan
    plan.shot = shot
    start = shot.get("frame_start")
    stop = shot.get("frame_end_exclusive")
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        plan.status = STATUS_REJECTED
        plan.reason = "the shot has no resolved frame_start"
        return plan
    plan.frame_index = start
    plan.start_s = shot.get("start_s")
    plan.end_s = shot.get("end_s")
    if h3_frame_count is not None and start >= int(h3_frame_count):
        plan.status = STATUS_REJECTED
        plan.reason = (f"frame {start} is outside the {int(h3_frame_count)} frames of the H3 latent")
        return plan
    if isinstance(stop, int) and stop <= start:
        plan.status = STATUS_REJECTED
        plan.reason = "the shot has no frames"

    ok, reason = verify_card_file(_library_name(library), card)
    if not ok:
        plan.status = STATUS_REJECTED
        plan.reason = reason
        return plan

    registry, predicate = registry_bundle if registry_bundle is not None else (None, None)
    plan.spatial, spatial_reason = spatial_check(card, shot, take, registry, predicate)
    plan.reason = spatial_reason
    if plan.spatial == STATUS_CONFLICT:
        plan.status = STATUS_CONFLICT
    return plan


def _library_name(library: dict) -> str:
    return store.resolve_library_name((library or {}).get("library_id"))


def report(result: ValidationResult, *, library: dict, available: int, selected: int,
           preservation=None, extra_notes=()) -> str:
    counts = result.counts()
    applied = len(result.applied)
    rejected = len(result.rejected)
    lines = [
        "SPATIALDIRECTOR CINEMATIC KEYFRAMES",
        "",
        f"Library: {(library or {}).get('library_id') or 'n/a'}",
        f"Revision: {(library or {}).get('revision', 0)}",
        f"Available cards: {available}",
        f"Selected cards: {selected}",
        f"Applied guides: {applied}",
        f"Rejected guides: {rejected}",
    ]
    if counts:
        ordered = ", ".join(f"{status}={counts[status]}"
                            for status in (STATUS_APPLIED, STATUS_VERIFIED, STATUS_UNVERIFIED,
                                           STATUS_REJECTED, STATUS_NO_MATCH, STATUS_CONFLICT,
                                           STATUS_DISABLED) if status in counts)
        if ordered:
            lines.append(f"Statuses: {ordered}")
    lines.extend(["", "Timeline:"])
    ordered = sorted(result.plans, key=lambda plan: (plan.frame_index if plan.frame_index is not None
                                                     else 10 ** 9, plan.code))
    if not ordered:
        lines.append("  (no binding selected)")
    for plan in ordered:
        seconds = "   n/a  " if plan.start_s is None else f"{float(plan.start_s):06.3f}"
        frame = "   n/a" if plan.frame_index is None else f"{plan.frame_index:03d}"
        line = f"{seconds} s | Frame {frame} | {plan.shot_id} | {plan.code} | {plan.status}"
        if plan.applies:
            line += f" | spatial {plan.spatial}"
        else:
            line += f" | spatial {plan.spatial} | {plan.reason}"
        lines.append(line)
    state = dict(preservation or {})
    lines.extend(["",
                  f"Original references: {state.get('references', 'preserved')}",
                  f"Original audio conditioning: {state.get('audio', 'preserved')}",
                  f"Original AV latent: {state.get('latent', 'preserved')}",
                  f"Spatial contract: {state.get('spatial_contract', 'unchanged')}"])
    for note in list(result.notes) + list(extra_notes):
        lines.append(f"Note: {note}")
    return "\n".join(lines)
