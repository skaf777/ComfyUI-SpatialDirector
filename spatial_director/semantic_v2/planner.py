"""Semantic Content Planner.

The planner separates storing a fact from expressing it.  Every fact keeps its
place in the registry; the planner assigns it a functional role:

* ``critical``      - the scene or the composition is reproduced incorrectly
                      without it (character staging, camera, visible cast).
* ``compositional`` - it shapes a compact sentence about architecture, the
                      worktop equipment, a shot's main objects or screen order.
* ``supporting``    - it is measured or implied by facts already selected; it
                      may be folded into an aggregate statement.
* ``redundant``     - an identical claim from another source or a symmetric or
                      transitive repeat.
* ``technical``     - a diagnostic measurement that does not belong in a prompt
                      (full mathematical projections, micro gaps, sub-pixel
                      slivers).

A mandate is now defined by the effect on reproduction, not by the mere
existence of a predicate.  Completeness is still enforced: every critical and
compositional fact must be expressed directly or by an aggregate fragment.

:func:`plan_contract_facts` is a second, separate policy used only by the
Semantic Fact Contract.  It reuses the roles above and changes what the contract
treats as a mandatory *claim*: absolute coordinates and the full mathematical
projection become context, while identity, occlusion and composition facts of a
small but decisive object are promoted.  It never changes the behaviour of the
published planner or of any existing compiler.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
import json
import re

from .facts import Fact, FactRegistry, value_to_json
from .ontology import Certainty, Predicate, TemporalScope, rank


class FactRole(str, Enum):
    CRITICAL = 'critical'
    COMPOSITIONAL = 'compositional'
    SUPPORTING = 'supporting'
    REDUNDANT = 'redundant'
    TECHNICAL = 'technical'


# A predicate that always answers a question about the visible composition.
_SCREEN = frozenset({
    Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA, Predicate.DEPTH,
    Predicate.VISIBILITY, Predicate.OCCLUSION, Predicate.CROP,
    Predicate.CAMERA_VIEW,
})

# Characters below this visible area are described as a sliver, not a subject.
SLIVER_AREA_PCT = Decimal('0.1')
# An object enters a shot's compact composition at this visible area.
PRIMARY_AREA_PCT = Decimal('0.8')
# Maximum objects named in one shot composition beside the primary support.
PRIMARY_LIMIT = 4
# A footprint gap below this value separates technical primitives, not rooms.
MICRO_GAP_M = Decimal('0.2')


@dataclass(frozen=True)
class FactPlan:
    registry: FactRegistry
    required: tuple[Fact, ...]
    contextual: tuple[Fact, ...]
    supporting: tuple[Fact, ...]
    redundant: tuple[Fact, ...]
    technical: tuple[Fact, ...]
    exclusions: tuple[tuple[str, str], ...]
    roles: dict = field(default_factory=dict)
    reasons: dict = field(default_factory=dict)
    primary: dict = field(default_factory=dict)
    visible_characters: dict = field(default_factory=dict)

    @property
    def selected(self) -> tuple[Fact, ...]:
        """Facts whose claims are checked and realized."""
        return self.required + self.contextual

    def for_shot(self, shot_id: str) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.selected if fact.shot_id == shot_id)

    def world(self) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.selected
                     if fact.temporal_scope in (TemporalScope.WHOLE_TAKE,)
                     and fact.shot_id is None)

    def events(self) -> tuple[Fact, ...]:
        return tuple(fact for fact in self.selected
                     if fact.temporal_scope in (TemporalScope.INTERVAL,
                                                TemporalScope.INSTANT))

    def role(self, fact_id: str) -> FactRole:
        return self.roles.get(fact_id, FactRole.SUPPORTING)

    def coverage(self) -> dict:
        return {
            'facts': len(self.registry.facts),
            'critical': len(self.required),
            'compositional': len(self.contextual),
            'supporting': len(self.supporting),
            'redundant': len(self.redundant),
            'technical': len(self.technical),
            'excluded': len(self.exclusions),
        }


def _key(fact: Fact) -> str:
    return json.dumps([fact.predicate.value, fact.subject_id, fact.object_id,
                       value_to_json(fact.typed_value()), fact.coordinate_frame.value,
                       fact.temporal_scope.value, fact.shot_id,
                       float(fact.start_s) if fact.start_s is not None else None,
                       float(fact.end_s) if fact.end_s is not None else None],
                      sort_keys=True, ensure_ascii=False, separators=(',', ':'))


_READABLE = re.compile(r"^[^\W\d_][\w .'’()\-–—/,]*$", re.UNICODE)


def readable_label(label: str | None) -> bool:
    """A label is usable when it contains readable authored text."""
    if not label:
        return False
    text = label.strip()
    if not text or not _READABLE.match(text):
        return False
    letters = sum(1 for character in text if character.isalpha())
    return letters >= 1


def _visible_area(fact: Fact) -> Decimal:
    value = fact.typed_value()
    area = getattr(value, 'visible_area_pct', None)
    return area if area is not None else Decimal('0')


def _shot_primary(registry: FactRegistry, shot_id: str) -> frozenset[str]:
    """Objects that carry a shot's composition: supports, subjects, big shapes."""
    entities = registry.entity_map()
    station_parents = {fact.typed_value().parent_id for fact in registry.facts
                       if fact.predicate == Predicate.RELATIVE_POSITION
                       and fact.typed_value().relation == 'station'
                       and fact.typed_value().parent_id}
    bound = [fact for fact in registry.facts
             if fact.predicate == Predicate.SCREEN_BOUNDS and fact.shot_id == shot_id]
    ranked = sorted(bound, key=lambda fact: (-_visible_area(fact), fact.subject_id))
    primary: set[str] = set(station_parents)
    # A support that carries a character is always part of the composition.
    for subject in sorted(primary):
        entity = entities.get(subject)
        if entity is not None and entity.kind == 'wall':
            primary.discard(subject)
    for fact in ranked:
        entity = entities.get(fact.subject_id)
        if entity is None or entity.is_character or entity.kind == 'wall':
            continue
        if not readable_label(entity.label):
            continue
        if fact.subject_id in primary:
            continue
        if _visible_area(fact) < PRIMARY_AREA_PCT:
            continue
        primary.add(fact.subject_id)
        if len(primary) >= PRIMARY_LIMIT:
            break
    return frozenset(primary)


def plan_facts(registry: FactRegistry) -> FactPlan:
    entities = registry.entity_map()
    characters = {entity.source_id for entity in registry.entities if entity.is_character}
    walls = {entity.source_id for entity in registry.entities if entity.kind == 'wall'}
    station_parents = {fact.typed_value().parent_id for fact in registry.facts
                       if fact.predicate == Predicate.RELATIVE_POSITION
                       and fact.typed_value().relation == 'station'
                       and fact.typed_value().parent_id}
    visible_by_shot: dict[str, set[str]] = {}
    for shot in registry.shots:
        visible_by_shot[shot.shot_id] = {
            fact.subject_id for fact in registry.facts
            if fact.predicate == Predicate.VISIBILITY and fact.shot_id == shot.shot_id
            and fact.typed_value().category in ('V', 'P')}
    primary = {shot.shot_id: _shot_primary(registry, shot.shot_id)
               for shot in registry.shots}
    primary_all = set().union(*primary.values()) if primary else set()
    primary_all |= station_parents
    for fact in registry.facts:
        if fact.predicate == Predicate.SUPPORT and fact.typed_value().parent_id in station_parents:
            primary_all.add(fact.subject_id)
    named = {entity.source_id for entity in registry.entities
             if readable_label(entity.label)}
    named |= station_parents

    seen: dict[str, Fact] = {}
    roles: dict[str, FactRole] = {}
    reasons: dict[str, str] = {}
    buckets: dict[FactRole, list[Fact]] = {role: [] for role in FactRole}
    exclusions: list[tuple[str, str]] = []

    ordered = sorted(registry.facts, key=lambda fact: (
        fact.predicate.value, fact.subject_id, fact.shot_id or '', fact.object_id or '',
        float(fact.start_s) if fact.start_s is not None else -1.0, fact.fact_id))

    def role_for(fact: Fact) -> tuple[FactRole, str]:
        predicate, subject = fact.predicate, fact.subject_id
        value = fact.typed_value()
        entity = entities.get(subject)
        is_character = subject in characters
        is_wall = subject in walls
        shot = fact.shot_id
        shot_primary = primary.get(shot or '', frozenset())
        is_primary = subject in shot_primary or (shot is None and subject in primary_all)
        is_station_parent = subject in station_parents

        if predicate == Predicate.PROJECTED_BOUNDS:
            return (FactRole.TECHNICAL,
                    'full mathematical projection and frame intersection are diagnostic; '
                    'confirmed visible bounds carry the composition')
        if predicate == Predicate.SCREEN_AXIS:
            if (is_station_parent or is_primary) and not value.entirely_off_frame:
                return (FactRole.COMPOSITIONAL, 'projected long axis of a principal object')
            return (FactRole.SUPPORTING, 'off-frame or secondary projected axis')
        if predicate in _SCREEN:
            if (predicate == Predicate.VISIBILITY and not is_character
                    and value.category not in ('V', 'P')):
                return (FactRole.SUPPORTING, 'secondary object is not visible in this shot')
            if is_character:
                return (FactRole.CRITICAL, 'visible cast member in this shot')
            if is_primary:
                return (FactRole.COMPOSITIONAL, 'primary object in this shot composition')
            if readable_label(entity.label if entity else None):
                return (FactRole.SUPPORTING,
                        'small named element; available as a frame sliver')
            return (FactRole.TECHNICAL,
                    'secondary or tiny unnamed element below the composition threshold')
        if predicate in (Predicate.SCREEN_ORDER, Predicate.SCREEN_OVERLAP):
            other = fact.object_id
            if is_character and other in characters:
                return (FactRole.COMPOSITIONAL, 'screen order between characters')
            return (FactRole.SUPPORTING, 'screen relation with a secondary object')
        if predicate in (Predicate.IDENTITY, Predicate.REFERENCE):
            if is_character:
                return (FactRole.COMPOSITIONAL, 'identity and reference of a visible character')
            if not readable_label(entity.label if entity else None):
                return (FactRole.SUPPORTING,
                        'unreadable label; the entity is described by its group and place')
            if is_primary or is_station_parent:
                return (FactRole.COMPOSITIONAL, 'identity and reference of a named subject')
            if is_wall:
                return (FactRole.COMPOSITIONAL, 'named architectural element')
            return (FactRole.SUPPORTING, 'name of a secondary object')
        if predicate == Predicate.POSITION:
            if is_character:
                return (FactRole.CRITICAL, 'character physical position')
            if is_wall or is_station_parent:
                return (FactRole.COMPOSITIONAL, 'world placement of the primary support')
            return (FactRole.SUPPORTING, 'world placement used only for grouping and order')
        if predicate == Predicate.ORIENTATION:
            if is_character:
                return (FactRole.CRITICAL, 'character body direction')
            if is_wall or is_station_parent:
                return (FactRole.COMPOSITIONAL, 'long axis of the primary support')
            return (FactRole.SUPPORTING, 'footprint axis of a secondary object')
        if predicate == Predicate.RELATIVE_POSITION:
            relation = value.relation
            if relation == 'station':
                return (FactRole.CRITICAL, 'character station on its support')
            if relation in ('nearest_character', 'nearest_object'):
                return (FactRole.CRITICAL, 'nearest neighbour in the physical staging')
            if relation == 'wall_relation':
                return (FactRole.CRITICAL, 'character orientation relative to walls')
            if relation == 'near_wall':
                return (FactRole.SUPPORTING,
                        'wall support of an element; stated once as a wall group')
            return (FactRole.SUPPORTING, 'relative position used for grouping')
        if predicate == Predicate.DISTANCE:
            measurement = value.measurement
            if measurement == 'base_point_to_footprint':
                return (FactRole.CRITICAL, 'distance from the character to its support edge')
            if measurement in ('centre_to_centre', 'nearest_object_gap'):
                return (FactRole.CRITICAL, 'distance to the nearest character or equipment')
            if measurement == 'footprint_gap':
                if value.distance_m < MICRO_GAP_M:
                    return (FactRole.TECHNICAL,
                            'microscopic gap between technical primitives')
                if subject in named:
                    return (FactRole.SUPPORTING,
                            'wall grouping states the support without the gap')
                return (FactRole.TECHNICAL, 'gap of an unnamed background object')
            if measurement == 'wall_footprint_gap':
                return (FactRole.SUPPORTING, 'wall separation is implied by the wall group')
            return (FactRole.SUPPORTING, 'derived distance')
        if predicate == Predicate.ALIGNMENT:
            return (FactRole.SUPPORTING, 'parallel and perpendicular wall axes are stated '
                                         'once as wall groups')
        if predicate == Predicate.SUPPORT:
            if getattr(value, 'parent_id', None) in station_parents:
                return (FactRole.COMPOSITIONAL, 'equipment carried by the primary support')
            return (FactRole.SUPPORTING, 'support of a secondary object')
        if predicate == Predicate.CONTAINMENT:
            if getattr(value, 'parent_id', None) in station_parents or is_primary:
                return (FactRole.COMPOSITIONAL, 'containment on the primary support')
            return (FactRole.SUPPORTING, 'containment of a secondary object')
        if predicate == Predicate.CONTACT:
            return (FactRole.SUPPORTING,
                    'plan footprint touch only; it does not prove surface contact')
        if predicate == Predicate.CAMERA:
            return (FactRole.CRITICAL, 'camera pose and framing')
        if predicate == Predicate.VISIBILITY:
            if is_character:
                return (FactRole.CRITICAL, 'presence or absence of a character in the shot')
            if is_primary:
                return (FactRole.COMPOSITIONAL, 'visibility of a primary object')
            return (FactRole.TECHNICAL, 'absence of a secondary object is not enumerated')
        if predicate in (Predicate.VISIBILITY_CHANGE, Predicate.CAMERA_MOVE,
                         Predicate.CHARACTER_MOVE, Predicate.SCALE_CHANGE):
            if is_character or subject == 'camera':
                return (FactRole.CRITICAL, 'timed change in the shot')
            return (FactRole.SUPPORTING, 'timed change of a secondary object')
        return (FactRole.SUPPORTING, 'predicate has no independent prompt role')

    for fact in ordered:
        key = _key(fact)
        role, reason = role_for(fact)
        if key in seen:
            previous = seen[key]
            new_rank = rank(fact.source)
            old_rank = rank(previous.source)
            if new_rank < old_rank:
                old_role = roles.pop(previous.fact_id, FactRole.REDUNDANT)
                if previous in buckets[old_role]:
                    buckets[old_role].remove(previous)
                seen[key] = fact
                roles[fact.fact_id] = role
                reasons[fact.fact_id] = reason
                buckets[role].append(fact)
                roles[previous.fact_id] = FactRole.REDUNDANT
                reasons[previous.fact_id] = f'replaced by {fact.fact_id} from a higher-precedence source'
                buckets[FactRole.REDUNDANT].append(previous)
                exclusions.append((previous.fact_id,
                                   reasons[previous.fact_id]))
            else:
                roles[fact.fact_id] = FactRole.REDUNDANT
                reasons[fact.fact_id] = (
                    f'identical to {previous.fact_id}; a repeated fact adds no information')
                buckets[FactRole.REDUNDANT].append(fact)
                exclusions.append((fact.fact_id, reasons[fact.fact_id]))
            continue
        seen[key] = fact
        roles[fact.fact_id] = role
        reasons[fact.fact_id] = reason
        buckets[role].append(fact)

    # A symmetric nearest-neighbour pair is stated once, from the first endpoint.
    pair_seen: dict[tuple[str, str, str], Fact] = {}
    for fact in list(buckets[FactRole.CRITICAL]):
        if fact.predicate != Predicate.RELATIVE_POSITION:
            continue
        value = fact.typed_value()
        if value.relation not in ('nearest_character', 'nearest_object') or not value.parent_id:
            continue
        key = tuple(sorted((fact.subject_id, value.parent_id))) + (value.relation,)
        previous = pair_seen.get(key)
        if previous is None:
            pair_seen[key] = fact
            continue
        buckets[FactRole.CRITICAL].remove(fact)
        roles[fact.fact_id] = FactRole.REDUNDANT
        reasons[fact.fact_id] = f'symmetric counterpart of {previous.fact_id}'
        buckets[FactRole.REDUNDANT].append(fact)
        exclusions.append((fact.fact_id, reasons[fact.fact_id]))

    # A wall gap already implied by the wall group statement is supporting, not critical.
    visible_characters = {shot: tuple(sorted(visible_by_shot[shot])) for shot in visible_by_shot}
    return FactPlan(
        registry=registry,
        required=tuple(buckets[FactRole.CRITICAL]),
        contextual=tuple(buckets[FactRole.COMPOSITIONAL]),
        supporting=tuple(buckets[FactRole.SUPPORTING]),
        redundant=tuple(buckets[FactRole.REDUNDANT]),
        technical=tuple(buckets[FactRole.TECHNICAL]),
        exclusions=tuple(exclusions),
        roles=roles, reasons=reasons, primary=primary,
        visible_characters=visible_characters)


# --- Semantic Fact Contract policy -------------------------------------------------------------------------------


CONTRACT_POLICY = 'semantic_contract/1'


@dataclass(frozen=True)
class ContractPlan:
    """Which facts the Semantic Fact Contract must carry, and how.

    ``required`` facts are mandatory semantic claims (EXACT or SEMANTIC);
    ``context_only`` facts must stay truthful if mentioned but never need their
    own sentence; ``excluded`` facts are repeats or diagnostics.  The published
    :class:`FactPlan` is kept intact inside ``base``.
    """

    registry: FactRegistry
    base: FactPlan
    required: tuple[Fact, ...]
    context_only: tuple[Fact, ...]
    excluded: tuple[Fact, ...]
    promoted: tuple[Fact, ...]
    demoted: tuple[Fact, ...]
    reasons: dict = field(default_factory=dict)
    roles: dict = field(default_factory=dict)

    def context(self, fact_id: str) -> str | None:
        return self.reasons.get(fact_id) if self.roles.get(fact_id) == 'CONTEXT_ONLY' else None

    def coverage(self) -> dict:
        return {
            'facts': len(self.registry.facts),
            'required': len(self.required),
            'context_only': len(self.context_only),
            'excluded': len(self.excluded),
            'promoted': len(self.promoted),
            'demoted': len(self.demoted),
        }


def _significant_entities(registry: FactRegistry) -> tuple[frozenset[str], dict[str, str]]:
    """Entities that carry the scene, the shot or an authored action.

    The set is built from the relation graph, visibility, occlusion, crop,
    projected axes and camera anchors.  Frame area is not a gate: a small object
    that occludes a face or anchors the camera is included, and there is no
    fixed count of primary objects.
    """
    station_parents = {fact.typed_value().parent_id for fact in registry.facts
                       if fact.predicate == Predicate.RELATIVE_POSITION
                       and fact.typed_value().relation == 'station'
                       and fact.typed_value().parent_id}
    signals: dict[str, set[str]] = {}

    def note(entity_id: str | None, reason: str) -> None:
        if entity_id:
            signals.setdefault(entity_id, set()).add(reason)

    for fact in registry.facts:
        if fact.predicate == Predicate.CAMERA:
            note(fact.typed_value().anchor_id, 'camera anchor')
        elif fact.predicate == Predicate.OCCLUSION:
            note(fact.subject_id, 'occluded subject')
            for occluder in fact.typed_value().occluder_ids:
                note(occluder, 'occluder')
        elif fact.predicate == Predicate.SCREEN_AXIS:
            note(fact.subject_id, 'projected principal axis')
        elif fact.predicate == Predicate.CROP:
            note(fact.subject_id, 'cropped by the frame')
        elif fact.predicate == Predicate.SUPPORT:
            if fact.typed_value().parent_id in station_parents:
                note(fact.subject_id, 'equipment on the primary support')
        elif fact.predicate == Predicate.SCREEN_BOUNDS:
            entity = registry.entity_map().get(fact.subject_id)
            if entity is not None and entity.is_character:
                note(fact.subject_id, 'visible cast')
        elif fact.predicate == Predicate.RELATIVE_POSITION:
            value = fact.typed_value()
            if value.relation in ('station', 'nearest_character'):
                note(fact.subject_id, 'character staging')
            if value.relation == 'nearest_object':
                note(value.parent_id, 'nearest equipment of a character')
    for parent in station_parents:
        note(parent, 'primary support')
    reasons = {entity_id: ', '.join(sorted(found))
               for entity_id, found in signals.items()}
    return frozenset(signals), reasons


def plan_contract_facts(registry: FactRegistry, base: FactPlan | None = None) -> ContractPlan:
    """Select the facts the Semantic Fact Contract carries.

    This is a policy of the contract, not of the published planner.  It keeps
    every critical and compositional fact of :func:`plan_facts` except the
    measurements that are context by nature (absolute coordinates and the full
    mathematical projection), and it promotes the identity, occlusion and
    composition facts of entities that the relation graph marks as decisive.
    """
    base = base or plan_facts(registry)
    entities = registry.entity_map()
    significant, significance = _significant_entities(registry)
    required: list[Fact] = []
    context_only: list[Fact] = []
    excluded: list[Fact] = []
    promoted: list[Fact] = []
    demoted: list[Fact] = []
    reasons: dict[str, str] = {}
    roles: dict[str, str] = {}

    def context(fact: Fact, reason: str) -> None:
        context_only.append(fact)
        reasons[fact.fact_id] = reason
        roles[fact.fact_id] = 'CONTEXT_ONLY'
        demoted.append(fact)

    for fact in base.selected:
        value = fact.typed_value()
        if fact.predicate == Predicate.POSITION:
            context(fact, 'absolute world coordinates are context, not a prompt claim')
            continue
        if fact.predicate == Predicate.PROJECTED_BOUNDS:
            context(fact, 'full mathematical projection is diagnostic')
            continue
        if fact.predicate == Predicate.SCREEN_AXIS and value.entirely_off_frame:
            context(fact, 'projected axis lies entirely outside the frame')
            continue
        if fact.predicate == Predicate.DISTANCE and value.measurement in (
                'footprint_gap', 'wall_footprint_gap') and value.distance_m < MICRO_GAP_M:
            context(fact, 'gap between technical primitives, below the room scale')
            continue
        if fact.certainty == Certainty.UNRESOLVED:
            context(fact, 'unresolved source; it must not become a mandatory claim')
            continue
        required.append(fact)
        reasons[fact.fact_id] = base.reasons.get(fact.fact_id, 'required semantic claim')
        roles[fact.fact_id] = 'REQUIRED'

    promoted_predicates = {
        Predicate.IDENTITY, Predicate.REFERENCE, Predicate.OCCLUSION, Predicate.CROP,
        Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA, Predicate.DEPTH,
        Predicate.CAMERA_VIEW, Predicate.RELATIVE_POSITION, Predicate.DISTANCE,
        Predicate.SUPPORT, Predicate.CONTAINMENT, Predicate.ATTACHMENT, Predicate.ALIGNMENT,
    }
    # An authored name is identity: every named entity keeps its own claim, whatever its
    # frame area.  No named object is reduced to an anonymous kind.  Support, containment,
    # attachment and wall alignment are the physical topology, so they are always claims.
    unconditional = {Predicate.IDENTITY, Predicate.REFERENCE, Predicate.SUPPORT,
                     Predicate.CONTAINMENT, Predicate.ATTACHMENT, Predicate.ALIGNMENT}
    for fact in base.supporting:
        value = fact.typed_value()
        if fact.predicate in unconditional or (
                fact.predicate in promoted_predicates and fact.subject_id in significant
                and not (fact.predicate == Predicate.DISTANCE
                         and value.measurement in ('footprint_gap', 'wall_footprint_gap')
                         and value.distance_m < MICRO_GAP_M)):
            required.append(fact)
            promoted.append(fact)
            reasons[fact.fact_id] = (f'promoted: {significance.get(fact.subject_id, "named entity")}'
                                     ' - the object carries the shot, the identity or the performance')
            roles[fact.fact_id] = 'REQUIRED'
            continue
        context(fact, base.reasons.get(fact.fact_id, 'supporting measurement; context only'))
    for fact in base.technical:
        if fact.predicate in promoted_predicates and fact.subject_id in significant:
            required.append(fact)
            promoted.append(fact)
            reasons[fact.fact_id] = (f'promoted: {significance.get(fact.subject_id, "named entity")}'
                                     ' - the object carries the shot or the performance')
            roles[fact.fact_id] = 'REQUIRED'
            continue
        context(fact, base.reasons.get(fact.fact_id, 'diagnostic measurement; context only'))

    seen = {fact.fact_id for fact in required} | {fact.fact_id for fact in context_only}
    for fact in base.redundant:
        if fact.fact_id in seen:
            continue
        excluded.append(fact)
        reasons[fact.fact_id] = base.reasons.get(fact.fact_id, 'repeated fact')
        roles[fact.fact_id] = 'EXCLUDED'

    order = {fact.fact_id: index for index, fact in enumerate(
        sorted(registry.facts, key=lambda item: item.fact_id))}
    required.sort(key=lambda fact: order[fact.fact_id])
    context_only.sort(key=lambda fact: order[fact.fact_id])
    excluded.sort(key=lambda fact: order[fact.fact_id])
    return ContractPlan(registry=registry, base=base, required=tuple(required),
                        context_only=tuple(context_only), excluded=tuple(excluded),
                        promoted=tuple(promoted), demoted=tuple(demoted),
                        reasons=reasons, roles=roles)
