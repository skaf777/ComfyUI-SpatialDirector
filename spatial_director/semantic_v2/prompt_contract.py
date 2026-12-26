"""Semantic Fact Contract for the two existing language stages.

The contract is an index, not a second description of the scene.  Every
obligation names the resolved facts and RCS records it depends on, states the
verification rule that applies, and adds one short requirement that a future
compiler or auditor can check.  Values stay in their existing source: the typed
:class:`~spatial_director.semantic_v2.facts.FactRegistry`, the parsed RCS v2.1
card and the structured speech records.

Three verification modes are used:

``EXACT``          literal values (Subject/Picture, dialogue, speaker, language,
                   montage boundaries, resolved intervals).
``SEMANTIC``       the meaning must survive; any natural wording is allowed.
``CONTEXT_ONLY``   needed to understand the scene, never a sentence of its own,
                   and never a licence to distort the value if mentioned.

The module performs no measurement, no projection, no visibility decision and no
language-model call.  It is deterministic given the same registry and card.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from decimal import Decimal
from enum import Enum
import hashlib
import json
import re

from ..text_numbers import metres, number, percent
from .contract import ContractError
from .facts import Fact, FactRegistry
from .ontology import Certainty, Predicate
from .planner import ContractPlan, plan_contract_facts
from .registry_digest import (payload_sha256, registry_sha256 as registry_digest,
                              registry_snapshot as _snapshot, verify_registry)
from .validator import validate as validate_fact_plan

CONTRACT_SCHEMA = 'spatialdirector.semantic_fact_contract/1'
CONTRACT_VERSION = '1.0'
PACKET_SCHEMA = 'spatialdirector.semantic_contract_packet/1'
REQUEST_SCHEMA = 'spatialdirector.semantic_contract_request/1'
DIAGNOSTICS_SCHEMA = 'spatialdirector.semantic_contract_diagnostics/1'
AUDIT_SCHEMA = 'spatialdirector.semantic_audit/1'

# The contract is a prompt-side artefact; it must stay far below the RCS.
MAX_REQUIREMENT_CHARS = 2400


class Category(str, Enum):
    IDENTITY = 'IDENTITY'
    WORLD_STRUCTURE = 'WORLD_STRUCTURE'
    STAGING = 'STAGING'
    CAMERA = 'CAMERA'
    SCREEN_COMPOSITION = 'SCREEN_COMPOSITION'
    VISIBILITY = 'VISIBILITY'
    OCCLUSION = 'OCCLUSION'
    SPATIAL_RELATION = 'SPATIAL_RELATION'
    TEMPORAL_CHANGE = 'TEMPORAL_CHANGE'
    PERFORMANCE = 'PERFORMANCE'
    SPEECH = 'SPEECH'
    REFERENCE_BINDING = 'REFERENCE_BINDING'


class VerificationMode(str, Enum):
    EXACT = 'EXACT'
    SEMANTIC = 'SEMANTIC'
    CONTEXT_ONLY = 'CONTEXT_ONLY'


class SourceStatus(str, Enum):
    VERIFIED = 'VERIFIED'
    REGISTRY_MISMATCH = 'REGISTRY_MISMATCH'
    RECORD_UNRESOLVED = 'RECORD_UNRESOLVED'


AUDIT_STATUSES = ('SUPPORTED', 'MISSING', 'CONTRADICTED', 'UNSUPPORTED', 'AMBIGUOUS')
AUDIT_DIRECTIONS = ('FORWARD', 'BACKWARD')

# Measurement kinds the contract must keep apart.  A value never changes kind.
MEASUREMENT_KINDS = (
    'optical_axis_depth',
    'camera_distance',
    'eye_distance',
    'surface_depth',
    'footprint_distance',
    'centre_distance',
    'screen_bounds',
    'height_above_support',
    'anchor_distance',
)

_MEASUREMENT_KIND = {
    'base_point_to_footprint': 'footprint_distance',
    'centre_to_centre': 'centre_distance',
    'nearest_object_gap': 'footprint_distance',
    'footprint_gap': 'footprint_distance',
    'wall_footprint_gap': 'footprint_distance',
}

_MICRO_GAP_M = Decimal('0.2')
_CONTEXT_MEASUREMENT = {
    'depth': ('optical_axis_depth', 'm', 'camera'),
    'camera_view': ('camera_distance', 'm', 'camera'),
    'screen_bounds': ('screen_bounds', None, 'screen'),
    'screen_area': ('screen_bounds', '% of frame area', 'screen'),
    'crop': ('screen_bounds', None, 'screen'),
    'screen_axis': ('projected_axis', None, 'screen'),
    'screen_order': ('screen_order', None, 'screen'),
    'screen_overlap': ('screen_overlap', None, 'screen'),
    'occlusion': ('visible_fraction', '%', 'screen'),
    'visibility': ('visibility_category', None, 'screen'),
}
_IDENTITY_CHUNK = 8


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _canonical(payload) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


# --- obligation ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptObligation:
    """One addressable semantic claim of the contract.

    The value itself is not copied here: ``fact_ids`` and ``record_ids`` address
    the existing source, and ``measurement``/``unit``/``coordinate_frame`` keep
    the kind of measurement explicit so two different distances can never be
    mistaken for each other.

    ``fact_query`` is an exact, provable filter over the same registry, used when
    a group obligation covers *every* fact of a predicate about its own entities
    (for example the visibility of one group of objects in one plan).  It is a
    query, not a copied value, and it is expanded by :func:`query_facts`.
    """

    obligation_id: str
    fact_ids: tuple[str, ...]
    record_ids: tuple[str, ...]
    shot_id: str | None
    entity_ids: tuple[str, ...]
    category: str
    verification_mode: str
    requirement: str
    source_path: str
    measurement: str = ''
    unit: str | None = None
    coordinate_frame: str = ''
    temporal_scope: str = ''
    subject_number: int | None = None
    picture_number: int | None = None
    first_appearance: bool = False
    fact_query: str = ''

    @property
    def context_only(self) -> bool:
        return self.verification_mode == VerificationMode.CONTEXT_ONLY.value

    @property
    def mandatory(self) -> bool:
        return not self.context_only

    def payload(self) -> dict:
        data = {
            'obligation_id': self.obligation_id,
            'fact_ids': list(self.fact_ids),
            'record_ids': list(self.record_ids),
            'shot_id': self.shot_id,
            'entity_ids': list(self.entity_ids),
            'category': self.category,
            'verification_mode': self.verification_mode,
            'requirement': self.requirement,
            'source_path': self.source_path,
        }
        if self.measurement:
            data['measurement'] = self.measurement
        if self.unit:
            data['unit'] = self.unit
        if self.coordinate_frame:
            data['coordinate_frame'] = self.coordinate_frame
        if self.temporal_scope:
            data['temporal_scope'] = self.temporal_scope
        if self.subject_number is not None:
            data['subject_number'] = self.subject_number
        if self.picture_number is not None:
            data['picture_number'] = self.picture_number
        if self.first_appearance:
            data['first_appearance'] = True
        if self.fact_query:
            data['fact_query'] = self.fact_query
        return data

    def to_json(self) -> dict:
        return self.payload()

    @classmethod
    def from_json(cls, data: dict) -> 'PromptObligation':
        try:
            return cls(
                obligation_id=str(data['obligation_id']),
                fact_ids=tuple(str(item) for item in data.get('fact_ids') or ()),
                record_ids=tuple(str(item) for item in data.get('record_ids') or ()),
                shot_id=None if data.get('shot_id') is None else str(data['shot_id']),
                entity_ids=tuple(str(item) for item in data.get('entity_ids') or ()),
                category=str(data['category']),
                verification_mode=str(data['verification_mode']),
                requirement=str(data['requirement']),
                source_path=str(data['source_path']),
                measurement=str(data.get('measurement') or ''),
                unit=None if data.get('unit') is None else str(data['unit']),
                coordinate_frame=str(data.get('coordinate_frame') or ''),
                temporal_scope=str(data.get('temporal_scope') or ''),
                subject_number=None if data.get('subject_number') is None
                else int(data['subject_number']),
                picture_number=None if data.get('picture_number') is None
                else int(data['picture_number']),
                first_appearance=bool(data.get('first_appearance', False)),
                fact_query=str(data.get('fact_query') or ''),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f'obligation is malformed: {exc}') from exc

    def line(self, mode: str | None = None) -> str:
        """One pipe line: identity, entities, sources, measurement kind, requirement.

        ``mode`` is written per line only inside a section that mixes modes.
        """
        facts = ','.join(self.fact_ids) if self.fact_ids else (
            'Q:' + _query_label(self.fact_query) if self.fact_query else '-')
        fields = [self.obligation_id] + ([mode] if mode else []) + [
            ','.join(self.entity_ids) or '-',
            facts,
            ','.join(self.record_ids) or '-',
            '/'.join(item for item in (self.measurement, self.unit, self.coordinate_frame,
                                       self.temporal_scope) if item) or '-',
        ]
        if self.subject_number is not None or self.picture_number is not None:
            fields.append(f'S{self.subject_number or "-"}/P{self.picture_number or "-"}'
                          + ('/first' if self.first_appearance else ''))
        return ' | '.join(fields) + ' | ' + self.requirement


# --- contract -----------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PromptContract:
    schema: str
    version: str
    title: str
    duration_s: Decimal
    fps: Decimal
    aspect: str
    registry_sha256: str
    rcs_registry_sha256: str | None
    rcs_sha256: str | None
    contract_sha256: str
    context_id: str
    source_status: str
    registry_digest: str
    obligations: tuple[PromptObligation, ...]
    stats: tuple[tuple[str, int], ...]
    limitations: tuple[str, ...] = ()
    conflicts: tuple[tuple[str, str, str], ...] = ()
    unmapped: tuple[tuple[str, int], ...] = ()
    checks: tuple[tuple[str, bool], ...] = ()
    delivery_spec_json: str = ''

    def obligation(self, obligation_id: str) -> PromptObligation | None:
        for item in self.obligations:
            if item.obligation_id == obligation_id:
                return item
        return None

    def for_shot(self, shot_id: str) -> tuple[PromptObligation, ...]:
        return tuple(item for item in self.obligations if item.shot_id == shot_id)

    def by_category(self, category: str) -> tuple[PromptObligation, ...]:
        return tuple(item for item in self.obligations if item.category == category)

    def by_mode(self, mode: str) -> tuple[PromptObligation, ...]:
        return tuple(item for item in self.obligations if item.verification_mode == mode)

    def stat(self, key: str) -> int:
        return dict(self.stats).get(key, 0)

    @property
    def verified(self) -> bool:
        return self.source_status == SourceStatus.VERIFIED.value

    @property
    def mandatory(self) -> tuple[PromptObligation, ...]:
        return tuple(item for item in self.obligations if item.mandatory)

    def to_json(self) -> dict:
        return {
            'schema': self.schema,
            'version': self.version,
            'title': self.title,
            'duration_s': float(self.duration_s),
            'fps': float(self.fps),
            'aspect': self.aspect,
            'registry_sha256': self.registry_sha256,
            'registry_digest': self.registry_digest,
            'rcs_registry_sha256': self.rcs_registry_sha256,
            'rcs_sha256': self.rcs_sha256,
            'contract_sha256': self.contract_sha256,
            'context_id': self.context_id,
            'source_status': self.source_status,
            'obligations': [item.to_json() for item in self.obligations],
            'stats': [list(item) for item in self.stats],
            'limitations': list(self.limitations),
            'conflicts': [list(item) for item in self.conflicts],
            'unmapped': [list(item) for item in self.unmapped],
            'checks': [list(item) for item in self.checks],
            **({'delivery_spec': json.loads(self.delivery_spec_json)} if self.delivery_spec_json else {}),
        }

    @classmethod
    def from_json(cls, data: dict) -> 'PromptContract':
        if data.get('schema') != CONTRACT_SCHEMA:
            raise ContractError(f'unsupported semantic contract schema {data.get("schema")!r}')
        try:
            contract = cls(
                schema=CONTRACT_SCHEMA,
                version=str(data.get('version') or CONTRACT_VERSION),
                title=str(data.get('title') or ''),
                duration_s=Decimal(str(data.get('duration_s', 0))),
                fps=Decimal(str(data.get('fps', 24))),
                aspect=str(data.get('aspect') or '16:9'),
                registry_sha256=str(data.get('registry_sha256') or ''),
                rcs_registry_sha256=_optional(data.get('rcs_registry_sha256')),
                rcs_sha256=_optional(data.get('rcs_sha256')),
                contract_sha256=str(data.get('contract_sha256') or ''),
                context_id=str(data.get('context_id') or ''),
                source_status=str(data.get('source_status') or SourceStatus.RECORD_UNRESOLVED.value),
                registry_digest=str(data.get('registry_digest') or ''),
                obligations=tuple(PromptObligation.from_json(item)
                                  for item in data.get('obligations') or ()),
                stats=tuple((str(item[0]), int(item[1])) for item in data.get('stats') or ()),
                limitations=tuple(str(item) for item in data.get('limitations') or ()),
                conflicts=tuple((str(item[0]), str(item[1]), str(item[2]))
                                for item in data.get('conflicts') or ()),
                unmapped=tuple((str(item[0]), int(item[1])) for item in data.get('unmapped') or ()),
                checks=tuple((str(item[0]), bool(item[1])) for item in data.get('checks') or ()),
                delivery_spec_json=_canonical(data['delivery_spec']) if 'delivery_spec' in data else '',
            )
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise ContractError(f'semantic contract is malformed: {exc}') from exc
        return contract


def _optional(value):
    return None if value is None else str(value)


# --- RCS index ----------------------------------------------------------------------------------------------------


_CODE = re.compile(r'^[WDAVOLPC][0-9A-Z]{1,2}$')
_ENTITY_ROW = re.compile(r'^(?P<code>[WDAVOLPC][0-9A-Z]{1,2})\s*\|\s*(?P<source>\S+)\s*\|')
_TOKEN = re.compile(r'[A-Za-z_][A-Za-z0-9_]*')


def _code_map(text: str, known: frozenset[str]) -> dict[str, str]:
    """CODE -> SOURCE_ID from the RCS ENTITY REGISTRY table.

    The mapping is read from the card, never recomputed: the codes were assigned
    once by the Render and both text and records use them.
    """
    found: dict[str, str] = {}
    if not text:
        return found
    for line in text.lstrip('\ufeff').splitlines():
        match = _ENTITY_ROW.match(line.strip())
        if not match:
            continue
        source = match.group('source')
        if source in known:
            found[match.group('code')] = source
    return found


class _RcsIndex:
    """Addressable records of the RCS card, linked to source entities by identity."""

    def __init__(self, card, registry: FactRegistry, text: str | None = None):
        self.card = card
        self.registry = registry
        self.known = frozenset(entity.source_id for entity in registry.entities)
        self.codes = dict(card.codes) if getattr(card, 'structured', False) else _code_map(text or '', self.known)
        self.records = {record.record_id: record for record in getattr(card, 'records', ())}
        self.kinds: dict[str, str] = {}
        self.entities: dict[str, tuple[str, ...]] = {}
        for record in self.records.values():
            if getattr(card, 'structured', False):
                self.kinds[record.record_id] = record.kind
                self.entities[record.record_id] = record.entity_ids
                continue
            self.kinds[record.record_id] = (record.text.split('|', 1)[0].strip().upper()
                                            if record.text else '')
            found: list[str] = []
            for code in record.entity_ids:
                source = self.codes.get(code)
                if source:
                    found.append(source)
            for token in _TOKEN.findall(record.text) + re.split(r'[^0-9A-Za-z_]+',
                                                               record.text):
                source = self.codes.get(token)
                if source:
                    found.append(source)
                elif token in self.known:
                    found.append(token)
            self.entities[record.record_id] = tuple(dict.fromkeys(found))

    def section(self, name: str) -> tuple[str, ...]:
        return tuple(record.record_id for record in self.records.values()
                     if record.section == name)

    def for_entities(self, shot_id, entity_ids, kinds=None, sections=None) -> tuple[str, ...]:
        entity_set = set(entity_ids)
        found = []
        for record in self.records.values():
            if shot_id is not None and record.shot_id not in (shot_id, None):
                continue
            if shot_id is None and record.shot_id is not None:
                continue
            if sections is not None and record.section not in sections:
                continue
            if kinds is not None and self.kinds.get(record.record_id) not in kinds:
                continue
            if entity_set and not (set(self.entities.get(record.record_id, ())) & entity_set):
                continue
            found.append(record.record_id)
        return tuple(found)

    def of_kind(self, shot_id, kinds) -> tuple[str, ...]:
        return tuple(record.record_id for record in self.records.values()
                     if record.shot_id == shot_id
                     and self.kinds.get(record.record_id) in kinds)


def build_fact_record_index(records):
    """Reverse index ``fact id -> record ids`` from the records' own fact lists.

    The link is written by the RCS when the record is formed; it is never
    reconstructed here from a character name, a category or a shot number.
    """
    from collections import defaultdict

    index = defaultdict(set)

    for record in records:
        for fact_id in record.fact_ids:
            index[fact_id].add(record.record_id)

    return {
        fact_id: tuple(sorted(record_ids))
        for fact_id, record_ids in index.items()
    }


def resolve_record_ids(fact_ids, index):
    """Every record that names at least one of these exact facts."""
    return tuple(sorted({
        record_id
        for fact_id in fact_ids
        for record_id in index.get(fact_id, ())
    }))


# --- small text helpers -------------------------------------------------------------------------------------------


def _join(items) -> str:
    items = [item for item in items if item]
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _side_word(side: str | None) -> str:
    return {'north': 'northern', 'south': 'southern', 'east': 'eastern',
            'west': 'western'}.get(side or '', side or '')


def _end_word(end: str | None) -> str:
    return {'north': 'northern', 'south': 'southern', 'east': 'eastern',
            'west': 'western', '-': ''}.get(end or '', end or '')


def _pos(x, y, z) -> str:
    return f'({number(x)}, {number(y)}, {number(z)}) m'


_VISIBILITY_WORD = {
    'VISIBLE': 'visible', 'OCCLUDED': 'occluded', 'BEHIND': 'behind the camera',
    'OUTSIDE': 'outside the frame', 'OUTSIDE_VIEW': 'outside the view',
    'NEAR_CLIP': 'the near clip plane', 'FAR': 'beyond the far plane',
    'PERIPHERAL': 'peripheral', 'NOT_PRESENT': 'not present', 'UNRESOLVED': 'unresolved',
}


def _state_word(value: str | None) -> str:
    if not value:
        return 'an unresolved state'
    return _VISIBILITY_WORD.get(str(value).upper(), str(value).replace('_', ' ').lower())


def _seconds(value) -> str:
    """Exact three-decimal time text; an interval is never rounded here."""
    try:
        return f'{Decimal(value):.3f}'
    except (ArithmeticError, TypeError, ValueError):
        return number(value, 3)


def _pct(value) -> str:
    return percent(value)


def _bounded(text: str) -> str:
    text = ' '.join(str(text).split())
    if len(text) <= MAX_REQUIREMENT_CHARS:
        return text
    return text[:MAX_REQUIREMENT_CHARS - 1].rstrip(' ,;') + '…'


_QUERY_KEYS = frozenset({'predicate', 'shot', 'category', 'relation', 'certainty'})


def _expand_codes(text: str, index: '_RcsIndex', label) -> str:
    """Replace map codes in an RCS record body with the authored names."""
    def replace(match):
        source = index.codes.get(match.group(0))
        return f'"{label(source)}"' if source else match.group(0)
    return re.sub(r'(?<![0-9A-Za-z_])[WDAVOLPC][0-9A-Z]{1,2}(?![0-9A-Za-z_])', replace, text)


def _query_label(query: str) -> str:
    """Compact display of a fact query: predicate plus the discriminating filter."""
    parts = dict(part.split('=', 1) for part in query.split(';') if '=' in part)
    label = parts.get('predicate', '')
    extra = parts.get('category') or parts.get('relation') or parts.get('certainty') or ''
    return label + (f'/{extra}' if extra else '')


def query_facts(registry: FactRegistry, query: str, entity_ids=()) -> tuple[Fact, ...]:
    """Expand a group obligation filter over the same registry.

    Supported keys: ``predicate``, ``shot``, ``category`` (visibility category),
    ``relation`` (relative-position relation) and ``certainty``.  The filter is
    always restricted to the entities the obligation itself names, so a group
    obligation can only cover facts about its own subjects.
    """
    if not query:
        return ()
    filters: dict[str, list[str]] = {}
    for part in query.split(';'):
        part = part.strip()
        if not part:
            continue
        key, _, value = part.partition('=')
        key = key.strip()
        if key not in _QUERY_KEYS:
            raise ContractError(f'unknown fact query key {key!r} in {query!r}')
        filters[key] = [item.strip() for item in value.split(',') if item.strip()]
    entities = set(entity_ids)
    found = []
    for fact in registry.facts:
        if entities and fact.subject_id not in entities:
            continue
        if 'predicate' in filters and fact.predicate.value not in filters['predicate']:
            continue
        if 'shot' in filters and (fact.shot_id or '-') not in filters['shot']:
            continue
        if 'certainty' in filters and fact.certainty.value not in filters['certainty']:
            continue
        value = fact.typed_value() if (filters.get('category') or filters.get('relation')) else None
        if 'category' in filters and getattr(value, 'category', None) not in filters['category']:
            continue
        if 'relation' in filters and getattr(value, 'relation', None) not in filters['relation']:
            continue
        found.append(fact)
    return tuple(found)


def obligation_facts(registry: FactRegistry, obligation: PromptObligation) -> tuple[Fact, ...]:
    """Every fact an obligation addresses, whether listed or addressed by a query."""
    facts = {fact_id: registry.by_id().get(fact_id) for fact_id in obligation.fact_ids}
    matched = {fact.fact_id: fact
               for fact in query_facts(registry, obligation.fact_query, obligation.entity_ids)}
    merged = {key: value for key, value in facts.items() if value is not None}
    for key, value in matched.items():
        merged.setdefault(key, value)
    return tuple(merged[key] for key in sorted(merged))


def measurement_kind(fact: Fact) -> tuple[str, str | None]:
    """Canonical measurement kind and unit of a fact, without changing its value."""
    value = fact.typed_value()
    if fact.predicate == Predicate.DEPTH:
        return 'optical_axis_depth', fact.unit or 'm'
    if fact.predicate == Predicate.CAMERA_VIEW:
        return 'camera_distance', fact.unit or 'm'
    if fact.predicate == Predicate.CAMERA:
        return 'camera_distance', 'm'
    if fact.predicate == Predicate.DISTANCE:
        return _MEASUREMENT_KIND.get(value.measurement, 'footprint_distance'), fact.unit or 'm'
    if fact.predicate == Predicate.SUPPORT:
        return 'height_above_support', 'm'
    if fact.predicate in (Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA, Predicate.CROP):
        return 'screen_bounds', fact.unit or None
    if fact.predicate == Predicate.DEPTH:
        return 'optical_axis_depth', fact.unit or 'm'
    return '', fact.unit


# --- builder ------------------------------------------------------------------------------------------------------


class _Builder:
    """Formats obligations from already resolved facts and records."""

    def __init__(self, registry: FactRegistry, card, plan: ContractPlan,
                 index: _RcsIndex, identities, characters, limitations, conflicts):
        self.registry = registry
        self.card = card
        self.plan = plan
        self.index = index
        self.identities = identities            # source id -> (label, subject, picture)
        self.characters = characters            # ordered character source ids
        self.limitations = limitations
        self.conflicts = conflicts
        self.entities = registry.entity_map()
        self.obligations: list[PromptObligation] = []
        self._seen: dict[str, str] = {}
        self.station_parents = self._parents('station')
        self.support_children = {fact.subject_id for fact in registry.of(Predicate.SUPPORT)
                                 if fact.typed_value().parent_id in self.station_parents}
        self.records_used: set[str] = set()
        self.facts_used: set[str] = set()
        # Exact provenance: fact id -> record ids, read from the records themselves.
        self.fact_records = build_fact_record_index(self.index.records.values())
        self.unresolved_record_links: list[tuple[str, tuple[str, ...]]] = []

    # -- addressing ------------------------------------------------------------------------------------------------

    def _parents(self, relation: str) -> frozenset[str]:
        return frozenset(fact.typed_value().parent_id
                         for fact in self.registry.of(Predicate.RELATIVE_POSITION)
                         if fact.typed_value().relation == relation
                         and fact.typed_value().parent_id)

    def _label(self, entity_id: str) -> str:
        entity = self.entities.get(entity_id)
        if entity is None:
            return entity_id
        return entity.label or entity.name or entity_id

    def _q(self, entity_id: str | None) -> str:
        """The authored name in quotes; the source id is carried by the ENTITY column."""
        if not entity_id:
            return 'the support'
        return f'"{self._label(entity_id)}"'

    def _name(self, entity_id: str) -> str:
        """``"Label" (source id, kind[, <Subject n>, <Picture n>])`` for declarations."""
        entity = self.entities.get(entity_id)
        label = self._label(entity_id)
        if entity is None:
            return f'{entity_id}'
        parts = [entity_id, entity.kind]
        identity = self.identities.get(entity_id)
        if identity is not None:
            if identity[1] is not None:
                parts.append(f'<Subject {identity[1]}>')
            if identity[2] is not None:
                parts.append(f'<Picture {identity[2]}>')
        return f'"{label}" ({", ".join(parts)})'

    def _add(self, category: Category, mode: VerificationMode, requirement: str,
             fact_ids=(), record_ids=(), shot_id=None, entity_ids=(),
             source_path='', measurement='', unit=None, coordinate_frame='',
             temporal_scope='', subject_number=None, picture_number=None,
             first_appearance=False, fact_query='') -> PromptObligation:
        facts: list[str] = []
        for fact_id in fact_ids:
            if fact_id and fact_id not in facts:
                facts.append(fact_id)
        entities: list[str] = []
        for entity_id in entity_ids:
            if entity_id and entity_id not in entities:
                entities.append(entity_id)
        matched = ()
        if fact_query:
            matched = query_facts(self.registry, fact_query, tuple(entities))
            if not matched:
                raise ContractError(f'{category.value} query {fact_query!r} matches no fact of '
                                    f'{entities}')
            if shot_id is not None and any(fact.shot_id != shot_id for fact in matched):
                raise ContractError(f'{category.value} query {fact_query!r} crosses the shot '
                                    f'boundary of {shot_id}')
        addressed = list(facts) + [fact.fact_id for fact in matched]
        if addressed:
            # Direct addressing: the obligation cites the records that name its own facts.
            # No name, category or shot proximity is used to guess a record.
            records = list(resolve_record_ids(addressed, self.fact_records))
            source_path = self._fact_path(addressed)
            if records:
                source_path += ';' + self._record_path(records)
            else:
                self.unresolved_record_links.append((category.value, tuple(sorted(set(addressed)))))
        else:
            # An obligation with no spatial fact (authored performance, conflict) keeps the
            # explicit record references it was given.
            records = []
            for record_id in record_ids:
                if record_id and record_id not in records:
                    records.append(record_id)
        # The identity of one claim is the asserted measurement of the addressed facts,
        # not the fact id alone: one resolved camera fact carries both the placement and
        # the eye-distance measurement.  Dropping the measurement here made those two
        # independent claims look like a duplicate whenever the camera anchor was also
        # the measured subject.  Measurement, temporal scope and coordinate frame are
        # programmatic, so the duplicate check stays strict for identical claims.
        key = _canonical([category.value, shot_id, entities, facts, records, fact_query,
                          measurement, temporal_scope, coordinate_frame])
        if key in self._seen:
            raise ContractError(f'duplicate {category.value} obligation for '
                                f'{shot_id or "take"} {entities}: {self._seen[key]}')
        identifier = f'O{len(self.obligations) + 1:03d}'
        obligation = PromptObligation(
            obligation_id=identifier,
            fact_ids=tuple(sorted(facts)),
            record_ids=tuple(sorted(records)),
            shot_id=shot_id,
            entity_ids=tuple(entities),
            category=category.value,
            verification_mode=mode.value,
            requirement=_bounded(requirement),
            source_path=source_path or 'registry:facts',
            measurement=measurement,
            unit=unit,
            coordinate_frame=coordinate_frame,
            temporal_scope=temporal_scope,
            subject_number=subject_number,
            picture_number=picture_number,
            first_appearance=first_appearance,
            fact_query=fact_query)
        self.obligations.append(obligation)
        self._seen[key] = identifier
        self.facts_used.update(obligation.fact_ids)
        self.records_used.update(obligation.record_ids)
        return obligation

    def _fact_path(self, facts) -> str:
        ids = [item if isinstance(item, str) else item.fact_id for item in facts if item]
        if not ids:
            return 'registry:facts'
        return 'registry:facts[' + ','.join(ids) + ']'

    def _record_path(self, records) -> str:
        records = [record for record in records if record]
        return ';'.join(['rcs:records[' + ','.join(records) + ']'] if records else [])

    def _source(self, facts, records) -> str:
        parts = [self._fact_path(facts), self._record_path(records)]
        return ';'.join(part for part in parts if part) or 'registry:facts'

    # -- world -----------------------------------------------------------------------------------------------------

    def build_world(self) -> None:
        self._identity_block()
        self._reference_block()
        self._architecture_block()
        self._staging_block()
        self._topology_block()
        self._position_block()

    def _identity_block(self) -> None:
        characters = list(self.characters)
        identities = {fact.subject_id: fact for fact in self.registry.of(Predicate.IDENTITY)}
        references = {fact.subject_id: fact for fact in self.registry.of(Predicate.REFERENCE)}
        for entity_id in characters:
            fact = identities.get(entity_id)
            if fact is None:
                self.limitations.append(f'{entity_id}: the character has no identity fact')
                continue
            reference = references.get(entity_id)
            facts = [fact.fact_id] + ([reference.fact_id] if reference else [])
            records = self.index.for_entities(None, (entity_id,),
                                              sections=('REFERENCE MANIFEST',))
            value = fact.typed_value()
            identity = self.identities.get(entity_id, (value.label, None, value.picture))
            parts = [f'<Subject {identity[1]}>' if identity[1] is not None else '',
                     f'<Picture {identity[2]}>' if identity[2] is not None else '']
            binding = ' and '.join(part for part in parts if part) or 'no Subject/Picture binding'
            proxy = (f', proxy {reference.typed_value().proxy_color}'
                     if reference is not None and reference.typed_value().proxy_color else '')
            self._add(
                Category.IDENTITY, VerificationMode.EXACT,
                f'"{value.label}" is {binding}, source identity {entity_id}{proxy}.',
                fact_ids=facts, record_ids=records, entity_ids=(entity_id,),
                source_path=self._source(facts, records),
                coordinate_frame='none', temporal_scope='whole_take',
                subject_number=identity[1], picture_number=identity[2])
        if not characters:
            self.limitations.append('the take has no characters; identity obligations are empty')

        named = [entity for entity in self.registry.entities if not entity.is_character]
        for kind in ('wall', 'object', 'placeholder'):
            rows: list[tuple[str, str, list[str]]] = []
            for entity in sorted((item for item in named if item.kind == kind),
                                 key=lambda item: item.label.casefold()):
                fact = identities.get(entity.source_id)
                reference = references.get(entity.source_id)
                if fact is None:
                    self.limitations.append(f'{entity.source_id}: entity has no identity fact')
                    continue
                entry = f'{entity.source_id}="{entity.label}"'
                if entity.picture is not None and reference is not None:
                    records = self.index.for_entities(
                        None, (entity.source_id,), sections=('REFERENCE MANIFEST',))
                    self._add(
                        Category.REFERENCE_BINDING, VerificationMode.EXACT,
                        f'{entity.kind.capitalize()} "{entity.label}" ({entity.source_id}) is '
                        f'<Picture {entity.picture}>; its only appearance reference.',
                        fact_ids=[fact.fact_id, reference.fact_id],
                        record_ids=records, entity_ids=(entity.source_id,),
                        source_path=self._source([fact.fact_id, reference.fact_id], records),
                        coordinate_frame='none', temporal_scope='whole_take',
                        picture_number=entity.picture)
                    continue
                rows.append((entity.source_id, entry, [fact.fact_id]))
            for start in range(0, len(rows), _IDENTITY_CHUNK):
                chunk = rows[start:start + _IDENTITY_CHUNK]
                self._add(
                    Category.IDENTITY, VerificationMode.EXACT,
                    f'{kind.capitalize()} identity (source_id="authored name"): '
                    + '; '.join(entry for _, entry, _ in chunk) +
                    '. Each keeps its own name; none becomes "piece of equipment".',
                    fact_ids=[fact for _, _, facts in chunk for fact in facts],
                    entity_ids=tuple(source for source, _, _ in chunk),
                    source_path=self._fact_path([fact for _, _, facts in chunk
                                                 for fact in facts]),
                    coordinate_frame='none', temporal_scope='whole_take')

    def _reference_block(self) -> None:
        environment = getattr(self.card, 'environment', None)
        # The environment's IDENTITY declaration can carry references even when
        # WORLD/ENVIRONMENT is plain descriptive text (legacy and mixed RCS cards).
        environment_sources = (self.card.environment_text or '',
                               getattr(environment, 'description', '') or '')
        pictures = (list(self.card.environment_pictures) if getattr(self.card, 'structured', False)
                    else sorted({int(item) for source in environment_sources
                                 for item in re.findall(r'<Picture\s+(\d+)>', source)}))
        records = self.index.section('REFERENCE MANIFEST')
        video = self.card.video_number
        parts = []
        if environment is not None:
            parts.append(f'"{environment.label}" is <Subject {environment.subject_number}>')
        if pictures:
            parts.append('reference ' + _join([f'<Picture {item}>' for item in pictures]))
        parts.append(f'structural video <Video {video}>' if video
                     else 'no verified video number')
        self._add(
            Category.REFERENCE_BINDING, VerificationMode.EXACT,
            'Environment: ' + _join(parts) + '; it is not a character and has no proxy body.',
            record_ids=records, shot_id=None,
            entity_ids=tuple(entity.source_id for entity in self.registry.entities
                             if entity.picture is not None),
            source_path=('rcs:[IDENTITY];rcs:[REFERENCE MANIFEST]' +
                         (';DirectorInput:REFERENCE_TRANSPORT' if getattr(self, 'delivery_transport', None)
                          and self.delivery_transport.get('source') == 'director_input' else '') +
                         (';registry:author_text:SOURCE AUTHORITY' if getattr(self, 'delivery_transport', None)
                          and self.delivery_transport.get('source') == 'storyboard_declaration' else '')),
            coordinate_frame='none', temporal_scope='whole_take')

    def _architecture_block(self) -> None:
        walls = sorted((entity for entity in self.registry.entities if entity.kind == 'wall'),
                       key=lambda entity: entity.label.casefold())
        orientation = {fact.subject_id: fact for fact in self.registry.of(Predicate.ORIENTATION)}
        for wall in walls:
            fact = orientation.get(wall.source_id)
            if fact is None:
                self.limitations.append(f'{wall.source_id}: wall has no orientation fact')
                continue
            value = fact.typed_value()
            axis = value.body_direction or 'unresolved'
            yaw = f' (yaw {number(value.yaw_deg, 1)}°)' if value.yaw_deg is not None else ''
            records = self.index.for_entities(None, (wall.source_id,),
                                              sections=('WORLD LAYOUT',),
                                              kinds=('WALL',))
            self._add(
                Category.WORLD_STRUCTURE, VerificationMode.SEMANTIC,
                f'Wall "{wall.label}" runs {axis}{yaw}; it is not rotated, shortened or moved.',
                fact_ids=(fact.fact_id,), record_ids=records, entity_ids=(wall.source_id,),
                source_path=self._source((fact.fact_id,), records),
                coordinate_frame=fact.coordinate_frame.value,
                temporal_scope=fact.temporal_scope.value)
        alignments = self.registry.of(Predicate.ALIGNMENT)
        if alignments:
            pairs = []
            targets: list[str] = []
            for fact in alignments:
                value = fact.typed_value()
                for target in value.target_ids:
                    pairs.append(f'{self._q(fact.subject_id)} {value.relation} {self._q(target)}')
                    targets.append(target)
            records = self.index.section('WORLD LAYOUT')
            self._add(
                Category.WORLD_STRUCTURE, VerificationMode.SEMANTIC,
                'Wall axes: ' + '; '.join(pairs) + ' (within 10°).',
                fact_ids=tuple(fact.fact_id for fact in alignments), record_ids=records,
                entity_ids=tuple(fact.subject_id for fact in alignments) + tuple(targets),
                source_path=self._source(tuple(fact.fact_id for fact in alignments), records),
                coordinate_frame='world', temporal_scope='whole_take')
        wall_gaps = [fact for fact in self.registry.of(Predicate.DISTANCE)
                     if fact.typed_value().measurement == 'wall_footprint_gap'
                     and fact.object_id is not None]
        if wall_gaps:
            self._add(
                Category.WORLD_STRUCTURE, VerificationMode.CONTEXT_ONLY,
                'Wall separation in plan: ' + '; '.join(
                    f'{self._q(fact.subject_id)}–{self._q(fact.object_id)} '
                    f'{metres(fact.typed_value().distance_m)}'
                    for fact in wall_gaps) + '. Context only.',
                fact_ids=tuple(fact.fact_id for fact in wall_gaps),
                entity_ids=tuple(dict.fromkeys(
                    [fact.subject_id for fact in wall_gaps] +
                    [fact.object_id for fact in wall_gaps])),
                source_path=self._fact_path(wall_gaps),
                measurement='footprint_distance', unit='m', coordinate_frame='world',
                temporal_scope='whole_take')
        for entity_id in sorted(self.station_parents):
            orientation_fact = orientation.get(entity_id)
            if orientation_fact is None:
                continue
            value = orientation_fact.typed_value()
            entity = self.entities.get(entity_id)
            size = ''
            if entity is not None and None not in (entity.width_m, entity.depth_m,
                                                   entity.height_m):
                size = (f', {number(entity.width_m)} × {number(entity.depth_m)} m, '
                        f'{number(entity.height_m)} m high')
            records = self.index.for_entities(None, (entity_id,),
                                              sections=('WORLD LAYOUT',))
            self._add(
                Category.SPATIAL_RELATION, VerificationMode.SEMANTIC,
                f'{self._q(entity_id)} is the primary support; long axis '
                f'{value.body_direction or "unresolved"}{size}.',
                fact_ids=(orientation_fact.fact_id,), record_ids=records,
                entity_ids=(entity_id,),
                source_path=self._source((orientation_fact.fact_id,), records),
                coordinate_frame=orientation_fact.coordinate_frame.value,
                temporal_scope=orientation_fact.temporal_scope.value)
        if not walls:
            self.limitations.append('the take has no wall entities; the world map is not a room')

    def _staging_block(self) -> None:
        stations = {fact.subject_id: fact for fact in self.registry.of(Predicate.RELATIVE_POSITION)
                    if fact.typed_value().relation == 'station'}
        distances = {}
        for fact in self.registry.of(Predicate.DISTANCE):
            if fact.typed_value().measurement == 'base_point_to_footprint':
                distances[(fact.subject_id, fact.object_id)] = fact
        orientations = {fact.subject_id: fact for fact in self.registry.of(Predicate.ORIENTATION)}
        nearest_characters = {fact.subject_id: fact
                              for fact in self.registry.of(Predicate.RELATIVE_POSITION)
                              if fact.typed_value().relation == 'nearest_character'}
        nearest_objects = {fact.subject_id: fact
                           for fact in self.registry.of(Predicate.RELATIVE_POSITION)
                           if fact.typed_value().relation == 'nearest_object'}
        wall_relations: dict[str, list[Fact]] = {}
        for fact in self.registry.of(Predicate.RELATIVE_POSITION):
            if fact.typed_value().relation == 'wall_relation':
                wall_relations.setdefault(fact.subject_id, []).append(fact)
        centre = {}
        for fact in self.registry.of(Predicate.DISTANCE):
            if fact.typed_value().measurement == 'centre_to_centre':
                centre[(fact.subject_id, fact.object_id)] = fact
        object_gaps = {}
        for fact in self.registry.of(Predicate.DISTANCE):
            if fact.typed_value().measurement == 'nearest_object_gap':
                object_gaps[(fact.subject_id, fact.object_id)] = fact

        for entity_id in self.characters:
            station = stations.get(entity_id)
            if station is not None:
                value = station.typed_value()
                distance = distances.get((entity_id, value.parent_id))
                facts = [station.fact_id] + ([distance.fact_id] if distance else [])
                edge = (f'; base point {metres(distance.typed_value().distance_m)} from the long '
                        'edge (surface distance, not centre to centre)'
                        if distance is not None else '')
                fraction = (f', {number(value.along_fraction)} along it'
                            if value.along_fraction is not None else '')
                end = (f', {metres(value.distance_to_end_m)} from the {_end_word(value.end)} end'
                       if value.distance_to_end_m is not None and value.end else '')
                records = self.index.for_entities(None, (entity_id,),
                                                  sections=('CHARACTER STAGING',))
                self._add(
                    Category.STAGING, VerificationMode.SEMANTIC,
                    f'{self._q(entity_id)} stands at the {_side_word(value.side_world) or "same"} '
                    f'side of {self._q(value.parent_id)}{fraction}{end}{edge}.',
                    fact_ids=facts, record_ids=records, entity_ids=(entity_id,),
                    source_path=self._source(facts, records),
                    measurement='footprint_distance', unit='m',
                    coordinate_frame=station.coordinate_frame.value,
                    temporal_scope=station.temporal_scope.value)
            orientation = orientations.get(entity_id)
            if orientation is not None:
                value = orientation.typed_value()
                facing = f', facing {self._q(value.facing_id)}' if value.facing_id else ''
                records = self.index.for_entities(None, (entity_id,),
                                                  sections=('CHARACTER STAGING',))
                self._add(
                    Category.STAGING, VerificationMode.SEMANTIC,
                    f'{self._q(entity_id)} has body direction '
                    f'{value.body_direction or "unresolved"}{facing}.',
                    fact_ids=(orientation.fact_id,), record_ids=records,
                    entity_ids=(entity_id,),
                    source_path=self._source((orientation.fact_id,), records),
                    measurement='body_direction', coordinate_frame=orientation.coordinate_frame.value,
                    temporal_scope=orientation.temporal_scope.value)
            nearest = nearest_characters.get(entity_id)
            walls = wall_relations.get(entity_id, [])
            if nearest is not None or walls:
                facts = ([nearest.fact_id] if nearest else []) + [fact.fact_id for fact in walls]
                path = []
                if nearest is not None:
                    value = nearest.typed_value()
                    distance = centre.get((entity_id, value.parent_id))
                    if distance is not None:
                        facts.append(distance.fact_id)
                    path.append(
                        f'nearest character {self._q(value.parent_id)} '
                        f'{value.local_forward or "level"}-{value.local_side or "level"} at '
                        + (metres(distance.typed_value().distance_m) if distance is not None
                           else 'an unresolved distance')
                        + ' centre to centre (not a surface distance)')
                for fact in sorted(walls, key=lambda item: item.fact_id):
                    value = fact.typed_value()
                    direction = {'ahead': 'ahead of the body', 'behind': 'behind the body',
                                 'anatomical_left': 'to the anatomical left',
                                 'anatomical_right': 'to the anatomical right'}.get(
                        value.vertical_relation or '', 'in an unresolved direction')
                    path.append(f'wall {direction} is {self._q(value.parent_id)} at '
                                f'{metres(value.distance_to_end_m)} (body-frame)')
                records = self.index.for_entities(None, (entity_id,),
                                                  sections=('CHARACTER STAGING',))
                self._add(
                    Category.STAGING, VerificationMode.SEMANTIC,
                    f'{self._q(entity_id)}: ' + '; '.join(path) + '.',
                    fact_ids=facts, record_ids=records, entity_ids=(entity_id,),
                    source_path=self._source(facts, records),
                    measurement='centre_distance', unit='m',
                    coordinate_frame='anatomical', temporal_scope='whole_take')
            nearest_object = nearest_objects.get(entity_id)
            if nearest_object is not None:
                value = nearest_object.typed_value()
                gap = object_gaps.get((entity_id, value.parent_id))
                facts = [nearest_object.fact_id] + ([gap.fact_id] if gap else [])
                records = self.index.for_entities(None, (entity_id,),
                                                  sections=('CHARACTER STAGING',))
                self._add(
                    Category.STAGING, VerificationMode.SEMANTIC,
                    f'{self._q(entity_id)}: nearest equipment {self._q(value.parent_id)} at '
                    f'{metres(value.distance_to_end_m)} (footprint gap, not a camera distance).',
                    fact_ids=facts, record_ids=records, entity_ids=(entity_id,),
                    source_path=self._source(facts, records),
                    measurement='footprint_distance', unit='m',
                    coordinate_frame=nearest_object.coordinate_frame.value,
                    temporal_scope=nearest_object.temporal_scope.value)
        if self.characters and not stations:
            self.limitations.append('no resolved character station fact; the staging obligations '
                                    'carry body direction only')

    def _topology_block(self) -> None:
        for fact in self.registry.of(Predicate.SUPPORT):
            value = fact.typed_value()
            records = self.index.for_entities(None, (fact.subject_id,),
                                              sections=('WORLD LAYOUT',),
                                              kinds=('PLACEMENT',))
            height = (f' {metres(value.height_above_top_m)} above its top'
                      if value.height_above_top_m is not None else '')
            self._add(
                Category.SPATIAL_RELATION, VerificationMode.SEMANTIC,
                f'{self._q(fact.subject_id)} is {value.relation.replace("_", " ")} '
                f'{self._q(value.parent_id)}{height}.',
                fact_ids=(fact.fact_id,), record_ids=records,
                entity_ids=(fact.subject_id, value.parent_id),
                source_path=self._source((fact.fact_id,), records),
                measurement='height_above_support', unit='m',
                coordinate_frame=fact.coordinate_frame.value,
                temporal_scope=fact.temporal_scope.value)
        for fact in self.registry.of(Predicate.CONTAINMENT):
            value = fact.typed_value()
            records = self.index.for_entities(None, (fact.subject_id,),
                                              sections=('WORLD LAYOUT',), kinds=('PLACEMENT',))
            self._add(
                Category.SPATIAL_RELATION, VerificationMode.SEMANTIC,
                f'{self._q(fact.subject_id)} is inside {self._q(value.parent_id)}; the containment '
                'is not reversed.',
                fact_ids=(fact.fact_id,), record_ids=records,
                entity_ids=(fact.subject_id, value.parent_id),
                source_path=self._source((fact.fact_id,), records),
                coordinate_frame=fact.coordinate_frame.value,
                temporal_scope=fact.temporal_scope.value)
        contacts = self.registry.of(Predicate.CONTACT)
        if contacts:
            entities = tuple(dict.fromkeys(
                [fact.subject_id for fact in contacts] +
                [fact.typed_value().target_id for fact in contacts]))
            records = self.index.section('WORLD LAYOUT')
            self._add(
                Category.SPATIAL_RELATION, VerificationMode.CONTEXT_ONLY,
                'Plan footprints touch: ' + _join(
                    [f'{self._q(fact.subject_id)}–{self._q(fact.typed_value().target_id)}'
                     for fact in contacts]) +
                '; that is not proof of surface contact.',
                fact_ids=tuple(fact.fact_id for fact in contacts), record_ids=records,
                entity_ids=entities, source_path=self._source(
                    tuple(fact.fact_id for fact in contacts), records),
                measurement='footprint_contact', coordinate_frame='world',
                temporal_scope='whole_take')
        near_walls = [fact for fact in self.registry.of(Predicate.RELATIVE_POSITION)
                      if fact.typed_value().relation == 'near_wall']
        if near_walls:
            gaps = {fact.subject_id: fact for fact in self.registry.of(Predicate.DISTANCE)
                    if fact.typed_value().measurement in ('footprint_gap', 'wall_footprint_gap')}
            ordered = sorted(near_walls, key=lambda item: item.subject_id)
            records = self.index.section('WORLD LAYOUT')
            for start in range(0, len(ordered), _IDENTITY_CHUNK):
                chunk = ordered[start:start + _IDENTITY_CHUNK]
                facts = []
                items = []
                for fact in chunk:
                    value = fact.typed_value()
                    gap = gaps.get(fact.subject_id)
                    facts.append(fact.fact_id)
                    if gap is not None:
                        facts.append(gap.fact_id)
                    items.append(f'{self._q(fact.subject_id)} at {self._q(value.parent_id)}'
                                 + (f' {metres(value.distance_to_end_m)}'
                                    if value.distance_to_end_m is not None else ''))
                self._add(
                    Category.SPATIAL_RELATION, VerificationMode.CONTEXT_ONLY,
                    'Wall-adjacent equipment: ' + '; '.join(items) +
                    '. Context only; no larger gap and no other wall.',
                    fact_ids=facts, record_ids=records,
                    entity_ids=tuple(fact.subject_id for fact in chunk),
                    source_path=self._source(facts, records),
                    measurement='footprint_distance', unit='m', coordinate_frame='world',
                    temporal_scope='whole_take')

    def _position_block(self) -> None:
        groups: dict[str, list[Fact]] = {}

        def group_of(entity) -> str:
            if entity is None:
                return 'objects'
            return 'characters' if entity.is_character else entity.kind + 's'

        for fact in self.registry.of(Predicate.POSITION):
            groups.setdefault(group_of(self.entities.get(fact.subject_id)), []).append(fact)
        for name, facts in sorted(groups.items()):
            for start in range(0, len(facts), _IDENTITY_CHUNK):
                chunk = facts[start:start + _IDENTITY_CHUNK]
                coordinates = []
                for fact in chunk:
                    value = fact.typed_value()
                    coordinates.append(
                        f'{fact.subject_id}={_pos(value.x_m, value.y_m, value.z_m)}')
                self._add(
                    Category.STAGING if name == 'characters' else Category.WORLD_STRUCTURE,
                    VerificationMode.CONTEXT_ONLY,
                    f'Absolute world placement, {name} (m): ' + '; '.join(coordinates) +
                    '. Context only; not a screen relation.',
                    fact_ids=tuple(fact.fact_id for fact in chunk),
                    entity_ids=tuple(fact.subject_id for fact in chunk),
                    source_path=self._fact_path(chunk),
                    measurement='world_position', unit='m', coordinate_frame='world',
                    temporal_scope='whole_take')

    # -- shots -----------------------------------------------------------------------------------------------------

    def build_shots(self) -> None:
        for shot in sorted(self.card.shots, key=lambda item: item.number):
            self._shot_boundary(shot)
            self._shot_camera(shot)
            principals = self._principals(shot)
            for entity_id in principals:
                if entity_id in self.characters:
                    self._character_identity(shot, entity_id)
                self._composition(shot, entity_id)
                self._occlusion(shot, entity_id)
            self._screen_order(shot)
            self._background(shot)
            self._visibility(shot)
            self._changes(shot)
            self._performance(shot)
            self._shot_context(shot, principals)

    def _shot_interval(self, shot) -> tuple[Decimal, Decimal]:
        record = self.registry.shot_map().get(shot.shot_id)
        if record is None or not record.frame_indices:
            return shot.displayed_start, shot.displayed_end
        fps = Decimal(self.registry.fps)
        return (Decimal(record.frame_indices[0]) / fps,
                Decimal(record.frame_indices[-1] + 1) / fps)

    def _shot_boundary(self, shot) -> None:
        start, end = self._shot_interval(shot)
        self._add(
            Category.TEMPORAL_CHANGE, VerificationMode.EXACT,
            f'{shot.shot_id} = {_seconds(start)}–{_seconds(end)} s, frames '
            f'{shot.first_frame}–{shot.last_frame}; the cut at {_seconds(end)} s is fixed.',
            shot_id=shot.shot_id,
            source_path=f'registry:shots[{shot.shot_id}];rcs:SHOTS/SHOT {shot.number:02d}',
            measurement='montage_interval', unit='s', coordinate_frame='none',
            temporal_scope='shot')

    def _shot_camera(self, shot) -> None:
        facts = [fact for fact in self.registry.of(Predicate.CAMERA)
                 if fact.shot_id == shot.shot_id]
        if not facts:
            self.limitations.append(f'{shot.shot_id}: no resolved camera fact')
            return
        fact = facts[0]
        value = fact.typed_value()
        moves = [item for item in self.registry.of(Predicate.CAMERA_MOVE)
                 if item.shot_id == shot.shot_id]
        motion = 'moving' if moves else 'static'
        anchor = (f'; anchored {value.anchor_side or ""}'
                  f'{"/" + _end_word(value.anchor_end) if value.anchor_end else ""} of '
                  f'{self._q(value.anchor_id)}'
                  f'{f" at {metres(value.anchor_distance_m)}" if value.anchor_distance_m is not None else ""}'
                  if value.anchor_id else '')
        axis = (f'; camera-to-axis {number(value.axis_angle_deg, 1)}° (a viewing angle)'
                if value.axis_angle_deg is not None else '')
        subject = (f'; frames {self._q(value.subject_id)} from the '
                   f'{value.subject_side or "unresolved"} side at '
                   f'{number(value.subject_offset_deg, 1)}°'
                   if value.subject_id else '')
        records = self.index.of_kind(shot.shot_id, ('CAMERA', 'CAMERA_KEYFRAMES'))
        self._add(
            Category.CAMERA, VerificationMode.SEMANTIC,
            f'{shot.shot_id}: {motion} camera at {_pos(value.x_m, value.y_m, value.z_m)} toward '
            f'{_pos(value.target_x_m, value.target_y_m, value.target_z_m)}, direction '
            f'{value.direction_world or "unresolved"}, vertical FOV '
            f'{number(value.fov_y_deg)}°{anchor}{axis}{subject}.',
            fact_ids=(fact.fact_id,), record_ids=records, shot_id=shot.shot_id,
            entity_ids=tuple(item for item in (value.anchor_id, value.subject_id) if item),
            source_path=self._source((fact.fact_id,), records),
            measurement='camera_placement', unit='m', coordinate_frame='camera',
            temporal_scope='frame')
        if value.eye_distance_m is not None:
            self._add(
                Category.CAMERA, VerificationMode.SEMANTIC,
                f'{shot.shot_id} eye distance to {self._q(value.subject_id)}: '
                f'{metres(value.eye_distance_m)}'
                + (f' ({metres(value.eye_offset_m)} above the eye line)'
                   if value.eye_offset_m is not None else '')
                + ' (camera to the subject eye line, not optical-axis depth).',
                fact_ids=(fact.fact_id,), record_ids=records, shot_id=shot.shot_id,
                entity_ids=tuple(item for item in (value.subject_id,) if item),
                source_path=self._source((fact.fact_id,), records),
                measurement='eye_distance', unit='m', coordinate_frame='camera',
                temporal_scope='frame')

    def _principals(self, shot) -> list[str]:
        """Entities that carry this shot: cast, anchors, supports, occluders, targets.

        Significance comes from the relation graph, not from frame area: a camera
        anchor, a support, an object on that support, a contained object, an
        occluder and an authored target are principals; a large decorative
        surface is not.  Architecture is carried by the world layout.
        """
        facts = self.registry.in_shot(shot.shot_id)
        found: dict[str, None] = {entity_id: None for entity_id in sorted(self.station_parents)}
        for fact in facts:
            if fact.predicate == Predicate.CAMERA:
                if fact.typed_value().anchor_id:
                    found[fact.typed_value().anchor_id] = None
            elif fact.predicate == Predicate.OCCLUSION:
                if fact.subject_id in self.characters:
                    found[fact.subject_id] = None
                for occluder in fact.typed_value().occluder_ids:
                    found[occluder] = None
            elif fact.predicate == Predicate.SCREEN_AXIS:
                found[fact.subject_id] = None
            elif fact.predicate == Predicate.VISIBILITY:
                value = fact.typed_value()
                entity = self.entities.get(fact.subject_id)
                if entity is not None and entity.is_character and value.category in ('V', 'P'):
                    found[fact.subject_id] = None
        for entity_id in sorted(self.support_children):
            found[entity_id] = None
        for fact in self.registry.of(Predicate.SUPPORT):
            if fact.typed_value().parent_id in found:
                found[fact.subject_id] = None
        anchors = {fact.subject_id for fact in self.registry.of(Predicate.SUPPORT)
                   if fact.typed_value().parent_id in self.station_parents}
        for fact in self.registry.of(Predicate.CONTAINMENT):
            if fact.typed_value().parent_id in found and (
                    fact.typed_value().parent_id in self.station_parents
                    or fact.typed_value().parent_id in anchors):
                found[fact.subject_id] = None
        return [entity_id for entity_id in found
                if entity_id in self.entities and self.entities[entity_id].kind != 'wall']

    def _character_identity(self, shot, entity_id: str) -> None:
        identity = self.identities.get(entity_id, (None, None, None))
        visibility = [fact for fact in self.registry.in_shot(shot.shot_id)
                      if fact.predicate == Predicate.VISIBILITY and fact.subject_id == entity_id]
        state = visibility[0].typed_value().category if visibility else 'U'
        first = not any(
            fact.predicate == Predicate.VISIBILITY and fact.subject_id == entity_id
            and fact.typed_value().category in ('V', 'P')
            and self._shot_number(fact.shot_id or '') < shot.number - 1
            for fact in self.registry.of(Predicate.VISIBILITY))
        records = self.index.for_entities(shot.shot_id, (entity_id,), sections=('SHOTS',),
                                          kinds=('CAST',))
        self._add(
            Category.IDENTITY, VerificationMode.EXACT,
            f'{shot.shot_id}: "{self._label(entity_id)}" = <Subject {identity[1]}> / '
            f'<Picture {identity[2]}>{", first appearance" if first else ""}; source identity '
            f'{entity_id}; visibility {state}.',
            fact_ids=tuple(fact.fact_id for fact in visibility), record_ids=records,
            shot_id=shot.shot_id, entity_ids=(entity_id,),
            source_path=self._source(tuple(fact.fact_id for fact in visibility), records),
            coordinate_frame='none', temporal_scope='shot',
            subject_number=identity[1], picture_number=identity[2], first_appearance=first)

    def _shot_number(self, shot_id: str) -> int:
        record = self.registry.shot_map().get(shot_id)
        return record.index if record is not None else 0

    def _composition(self, shot, entity_id: str) -> None:
        facts = [fact for fact in self.registry.in_shot(shot.shot_id)
                 if fact.subject_id == entity_id
                 and fact.certainty != Certainty.UNRESOLVED]
        bounds = next((fact for fact in facts if fact.predicate == Predicate.SCREEN_BOUNDS), None)
        area = next((fact for fact in facts if fact.predicate == Predicate.SCREEN_AREA), None)
        crop = next((fact for fact in facts if fact.predicate == Predicate.CROP), None)
        depth = next((fact for fact in facts if fact.predicate == Predicate.DEPTH), None)
        view = next((fact for fact in facts if fact.predicate == Predicate.CAMERA_VIEW), None)
        axis = next((fact for fact in facts if fact.predicate == Predicate.SCREEN_AXIS), None)
        visibility = next((fact for fact in facts if fact.predicate == Predicate.VISIBILITY), None)
        records = self.index.for_entities(shot.shot_id, (entity_id,), sections=('SHOTS',),
                                          kinds=('CAST', 'COMPOSITION'))
        screen_facts = [fact.fact_id for fact in (bounds, area, crop) if fact is not None]
        screen_facts += [axis.fact_id] if axis is not None and not axis.typed_value().entirely_off_frame else []
        if screen_facts:
            value = bounds.typed_value() if bounds is not None else None
            parts = []
            if value is not None:
                parts.append(f'x {_pct(value.x_min * 100)}–{_pct(value.x_max * 100)}, y '
                             f'{_pct(value.y_min * 100)}–{_pct(value.y_max * 100)} '
                             f'({value.region_horizontal}/{value.region_vertical}'
                             + ('' if value.bounds_type == 'visible' else f', {value.bounds_type}') +
                             ')')
            if area is not None:
                parts.append(f'{_pct(area.typed_value().visible_area_pct)} of frame')
            if crop is not None:
                parts.append('crop ' + '+'.join(crop.typed_value().edges))
            if axis is not None and not axis.typed_value().entirely_off_frame:
                axis_value = axis.typed_value()
                parts.append(f'projected long axis {axis_value.axis_kind}, {axis_value.orientation}, '
                             f'{axis_value.screen_direction or "no screen direction"} / '
                             f'{axis_value.depth_direction or "no depth direction"}')
            if visibility is not None and visibility.typed_value().category not in ('V', 'P'):
                parts.append(f'not confirmed visible ({visibility.typed_value().category})')
            self._add(
                Category.SCREEN_COMPOSITION, VerificationMode.SEMANTIC,
                f'{shot.shot_id} {self._q(entity_id)}: ' + '; '.join(parts) + '.',
                fact_ids=screen_facts, record_ids=records, shot_id=shot.shot_id,
                entity_ids=(entity_id,), source_path=self._source(screen_facts, records),
                measurement='screen_bounds', coordinate_frame='screen', temporal_scope='frame')
        camera_facts = [fact.fact_id for fact in (depth, view) if fact is not None]
        if camera_facts:
            parts = []
            if depth is not None:
                value = depth.typed_value()
                surface = (' (surface ' + metres(value.near_m) + '–' + metres(value.far_m) + ')'
                           if value.near_m is not None and value.far_m is not None else '')
                parts.append(f'optical-axis depth {value.band}, centre '
                             f'{metres(value.centre_m)}{surface}')
            if view is not None:
                value = view.typed_value()
                parts.append(f'seen {value.view_type.replace("_", " ")} from the '
                             f'{value.camera_side} side'
                             + (f' at {number(value.view_angle_deg, 1)}°'
                                if value.view_angle_deg is not None else ''))
                if value.body_screen_direction:
                    parts.append(f'body {value.body_screen_direction.replace("_", "-")} / '
                                 f'{value.body_world_direction or "unresolved"}')
                if value.camera_distance_m is not None:
                    parts.append(f'camera distance {metres(value.camera_distance_m)} '
                                 '(not optical depth)')
            self._add(
                Category.SCREEN_COMPOSITION, VerificationMode.SEMANTIC,
                f'{shot.shot_id} {self._q(entity_id)}: ' + '; '.join(parts) + '.',
                fact_ids=camera_facts, record_ids=records, shot_id=shot.shot_id,
                entity_ids=(entity_id,), source_path=self._source(camera_facts, records),
                measurement='optical_axis_depth', unit='m', coordinate_frame='camera',
                temporal_scope='frame')

    def _occlusion(self, shot, entity_id: str) -> None:
        facts = [fact for fact in self.registry.in_shot(shot.shot_id)
                 if fact.predicate == Predicate.OCCLUSION and fact.subject_id == entity_id]
        if not facts:
            return
        fact = facts[0]
        value = fact.typed_value()
        if value.relation == 'not_occluded':
            return
        occluders = [self._q(item) for item in value.occluder_ids]
        records = self.index.for_entities(shot.shot_id, (entity_id,), sections=('SHOTS',),
                                          kinds=('CAST', 'COMPOSITION'))
        self._add(
            Category.OCCLUSION, VerificationMode.SEMANTIC,
            f'{shot.shot_id} {self._q(entity_id)} is {value.relation.replace("_", " ")}'
            + (f' by {_join(occluders)}' if occluders else ' (proxy; occluder unresolved)')
            + (f'; {_pct(value.visible_fraction_pct)} of the mask visible'
               if value.visible_fraction_pct is not None else '')
            + '.',
            fact_ids=(fact.fact_id,), record_ids=records, shot_id=shot.shot_id,
            entity_ids=(entity_id,) + tuple(value.occluder_ids),
            source_path=self._source((fact.fact_id,), records),
            measurement='visible_fraction', unit='%', coordinate_frame='screen',
            temporal_scope='frame')

    def _screen_order(self, shot) -> None:
        order = [fact for fact in self.registry.in_shot(shot.shot_id)
                 if fact.predicate == Predicate.SCREEN_ORDER]
        overlap = [fact for fact in self.registry.in_shot(shot.shot_id)
                   if fact.predicate == Predicate.SCREEN_OVERLAP]
        records = self.index.of_kind(shot.shot_id, ('SCREEN_RELATIONS',))
        for mode, group in (
                (VerificationMode.SEMANTIC, [fact for fact in order
                                             if fact.certainty != Certainty.UNRESOLVED]),
                (VerificationMode.CONTEXT_ONLY, [fact for fact in order
                                                 if fact.certainty == Certainty.UNRESOLVED])):
            if not group:
                continue
            pairs = []
            for fact in sorted(group, key=lambda item: (item.subject_id, item.object_id or '')):
                value = fact.typed_value()
                pairs.append(f'{self._q(fact.subject_id)} {value.relation.replace("_", " ")} '
                             f'{self._q(value.other_id)}')
            entities = tuple(dict.fromkeys(
                [fact.subject_id for fact in group] +
                [fact.typed_value().other_id for fact in group]))
            self._add(
                Category.SCREEN_COMPOSITION, mode,
                f'{shot.shot_id} ' + ('unresolved ' if mode == VerificationMode.CONTEXT_ONLY else '') +
                'screen order: ' + '; '.join(pairs) +
                ' (horizontal intervals, not depth).',
                fact_ids=tuple(fact.fact_id for fact in group), record_ids=records,
                shot_id=shot.shot_id, entity_ids=entities,
                source_path=self._source(tuple(fact.fact_id for fact in group), records),
                measurement='screen_order', coordinate_frame='screen', temporal_scope='frame')
        for mode, group in (
                (VerificationMode.SEMANTIC, [fact for fact in overlap
                                             if fact.certainty != Certainty.UNRESOLVED
                                             and fact.typed_value().relation != 'indeterminate']),
                (VerificationMode.CONTEXT_ONLY, [fact for fact in overlap
                                                 if fact.certainty == Certainty.UNRESOLVED
                                                 or fact.typed_value().relation == 'indeterminate'])):
            if not group:
                continue
            pairs = []
            for fact in sorted(group, key=lambda item: (item.subject_id, item.object_id or '')):
                value = fact.typed_value()
                fraction = (f' {_pct(value.overlap_fraction * 100)}'
                            if value.overlap_fraction is not None else '')
                pairs.append(f'{self._q(fact.subject_id)}~{self._q(value.other_id)} '
                             f'{value.relation}{fraction}')
            entities = tuple(dict.fromkeys(
                [fact.subject_id for fact in group] +
                [fact.typed_value().other_id for fact in group]))
            self._add(
                Category.SCREEN_COMPOSITION, mode,
                f'{shot.shot_id} ' + ('unresolved ' if mode == VerificationMode.CONTEXT_ONLY else '') +
                'screen overlap: ' + '; '.join(pairs) +
                ' (bounding intervals, not occlusion).',
                fact_ids=tuple(fact.fact_id for fact in group), record_ids=records,
                shot_id=shot.shot_id, entity_ids=entities,
                source_path=self._source(tuple(fact.fact_id for fact in group), records),
                measurement='screen_overlap', coordinate_frame='screen',
                temporal_scope='frame')

    def _background(self, shot) -> None:
        for record_id in self.index.of_kind(shot.shot_id, ('BACKGROUND',)):
            entity_ids = self.index.entities.get(record_id, ())
            record = self.index.records[record_id]
            if getattr(self.card, 'structured', False):
                relations = (record.data or {}).get('relations', ())
                parts = [self._q(entity_ids[0])] if entity_ids else []
                ray = next((item for item in relations if item['relation'] == 'camera-subject ray wall'), None)
                if ray:
                    parts.append(f'ray_hits={self._q(ray["entity_id"])} at '
                                 f'{number(ray["value"], 2)} beyond the body centre')
                around = [item for item in relations if item['relation'] != 'camera-subject ray wall']
                around.sort(key=lambda item: -item['value']['pixels'])
                if around:
                    parts.append('around=' + ';'.join(
                        f'{self._q(item["entity_id"])}({number(item["value"]["near_m"], 2)}–'
                        f'{number(item["value"]["far_m"], 2)})' for item in around[:3]))
                parts.append('ray hit is bounding geometry')
                body = ' | '.join(parts)
            else:
                body = _expand_codes(record.text, self.index, self._label)
                body = body.split('|', 1)[1].strip() if '|' in body else body
            self._add(
                Category.SCREEN_COMPOSITION, VerificationMode.SEMANTIC,
                f'{shot.shot_id} architectural background: {body}.',
                record_ids=(record_id,), shot_id=shot.shot_id, entity_ids=entity_ids,
                source_path=f'rcs:records[{record_id}]',
                coordinate_frame='screen', temporal_scope='frame')

    _PRESENCE = (
        ('V', 'visible raster', 'objects on screen', 'on screen'),
        ('P', 'a reference plane', 'a reference plane', 'projection only, raster visibility unconfirmed'),
        ('H', 'occluded', 'objects present but hidden', 'present, hidden'),
        ('B', 'behind the camera', 'objects behind the camera', 'present, not in view'),
        ('O', 'outside the frame', 'objects outside the frame', 'present, not in view'),
        ('E', 'peripheral', 'objects at the frame edge (peripheral)', 'outside the rectangle'),
        ('U', 'unresolved', 'objects with unresolved visibility',
         'neither visible nor absent may be asserted'),
        ('N', 'not present', 'objects not present', 'physically absent, not invisible'),
    )

    def _visibility(self, shot) -> None:
        facts = [fact for fact in self.registry.in_shot(shot.shot_id)
                 if fact.predicate == Predicate.VISIBILITY]
        by_entity: dict[str, list[Fact]] = {}
        for fact in facts:
            by_entity.setdefault(fact.subject_id, []).append(fact)
        disputed = {entity_id: group for entity_id, group in by_entity.items()
                    if len({fact.typed_value().category for fact in group}) > 1}
        for entity_id, group in sorted(disputed.items()):
            states = sorted({f'{fact.typed_value().category} ({fact.fact_id})' for fact in group})
            self.conflicts.append((f'{shot.shot_id}:{entity_id}', shot.shot_id,
                                   'the source reports more than one visibility state for this '
                                   'entity: ' + ', '.join(states)))
            self._add(
                Category.VISIBILITY, VerificationMode.CONTEXT_ONLY,
                f'{shot.shot_id} {self._q(entity_id)}: source visibility is contradictory '
                f'({", ".join(states)}); neither state may be asserted.',
                fact_ids=tuple(fact.fact_id for fact in group), shot_id=shot.shot_id,
                entity_ids=(entity_id,), source_path=self._fact_path(group),
                coordinate_frame='screen', temporal_scope='frame')
        by_category: dict[str, list[Fact]] = {}
        for fact in facts:
            if fact.subject_id in disputed:
                continue
            by_category.setdefault(fact.typed_value().category, []).append(fact)
        for category, label, group_label, meaning in self._PRESENCE:
            group = by_category.get(category, [])
            if not group:
                continue
            mode = (VerificationMode.CONTEXT_ONLY
                    if category == 'U' or any(fact.certainty == Certainty.UNRESOLVED
                                              for fact in group)
                    else VerificationMode.SEMANTIC)
            query = f'predicate=visibility;shot={shot.shot_id};category={category}'
            kinds = {'V': ('VISIBILITY_SCOPE',), 'P': ('REFERENCE_PLANE',),
                     'H': ('OFFSCREEN',), 'B': ('OFFSCREEN',), 'O': ('OFFSCREEN',),
                     'E': ('PERIPHERAL',), 'N': ('OFFSCREEN',), 'U': ('UNRESOLVED',)}[category]
            records = self.index.of_kind(shot.shot_id, kinds)
            for fact in sorted((item for item in group
                                if item.subject_id in self.characters),
                               key=lambda item: item.subject_id):
                self._add(
                    Category.VISIBILITY, mode,
                    f'{shot.shot_id} {self._q(fact.subject_id)} is {label}; {meaning}.',
                    fact_query=query, record_ids=records, shot_id=shot.shot_id,
                    entity_ids=(fact.subject_id,),
                    source_path=self._source((), records),
                    coordinate_frame=fact.coordinate_frame.value,
                    temporal_scope=fact.temporal_scope.value)
            others = [fact for fact in group if fact.subject_id not in self.characters]
            if not others:
                continue
            names = _join([self._q(fact.subject_id)
                           for fact in sorted(others, key=lambda item: item.subject_id)])
            if category == 'P' and any(f.typed_value().basis.startswith('proxy_') for f in others):
                names = _join([self._q(f.subject_id) + ' (' +
                               (f.typed_value().basis[6:].replace('_', ' ')
                                if f.typed_value().basis.startswith('proxy_') else 'projection only') + ')'
                               for f in sorted(others, key=lambda item: item.subject_id)])
                meaning = 'depth test of reference planes where available'
            self._add(
                Category.VISIBILITY, mode,
                f'{shot.shot_id} {group_label}: {names} ({meaning}).',
                fact_query=query, record_ids=records,
                shot_id=shot.shot_id,
                entity_ids=tuple(fact.subject_id for fact in others),
                source_path=self._source((), records),
                coordinate_frame='screen', temporal_scope='frame')

    def _changes(self, shot) -> None:
        groups: dict[tuple[str, str], list[Fact]] = {}
        for predicate in (Predicate.CAMERA_MOVE, Predicate.VISIBILITY_CHANGE,
                          Predicate.CHARACTER_MOVE, Predicate.SCALE_CHANGE):
            for fact in self.registry.of(predicate):
                if fact.shot_id != shot.shot_id:
                    continue
                groups.setdefault((predicate.value, fact.subject_id), []).append(fact)
        for (kind, subject), facts in sorted(groups.items()):
            facts = sorted(facts, key=lambda item: (item.start_s or Decimal(0), item.fact_id))
            parts = []
            for fact in facts:
                value = fact.typed_value()
                part = ''
                if kind == 'camera_move':
                    extra = (f' ({value.detail})' if value.detail
                             and not value.detail.startswith('FOV ') else '')
                    part = (f'moves {metres(value.distance_m)}'
                            f'{f" toward {value.toward}" if value.toward else ""}{extra} '
                            f'{_seconds(value.at_s)}–{_seconds(value.end_s)} s')
                elif kind == 'character_move':
                    part = (f'{self._q(subject)} moves {metres(value.distance_m)}'
                            f'{f" toward {value.toward}" if value.toward else ""} '
                            f'{_seconds(value.at_s)}–{_seconds(value.end_s)} s')
                elif kind == 'visibility_change':
                    part = (f'{self._q(subject)} changes from {_state_word(value.before)} to '
                            f'{_state_word(value.after)} at '
                            f'{_seconds(value.at_s)} s'
                            f'{f" ({value.cause})" if value.cause else ""}'
                            f'{f" {value.detail} edge" if value.detail else ""}')
                    if fact.object_id and self.entities[subject].kind == 'placeholder':
                        part += f', occluded by {self._q(fact.object_id)}'
                elif kind == 'scale_change':
                    part = (f'{self._q(subject)} apparent height {value.before}->{value.after} by '
                            f'{_seconds(value.at_s)} s (apparent, not physical)')
                if part:
                    parts.append(part)
            if not parts:
                continue
            records = self.index.for_entities(shot.shot_id, (subject,), sections=('SHOTS',))
            entities = () if subject == 'camera' else (subject,)
            label = {'camera_move': f'{shot.shot_id} camera movement: ',
                     'character_move': f'{shot.shot_id} character movement: ',
                     'visibility_change': f'{shot.shot_id} visibility change: ',
                     'scale_change': f'{shot.shot_id} scale change: '}[kind]
            self._add(
                Category.TEMPORAL_CHANGE, VerificationMode.SEMANTIC,
                label + '; '.join(parts) + '.',
                fact_ids=tuple(fact.fact_id for fact in facts), record_ids=records,
                shot_id=shot.shot_id, entity_ids=entities,
                source_path=self._source(tuple(fact.fact_id for fact in facts), records),
                measurement='timed_change',
                coordinate_frame='camera' if kind == 'camera_move' else 'screen',
                temporal_scope='interval')

    def _performance(self, shot) -> None:
        records = self.index.of_kind(shot.shot_id, ('PERFORMANCE_EVENT', 'AUTHOR_CONFLICT'))
        if not records:
            return
        conflict = [record for record in records
                    if self.index.kinds.get(record) == 'AUTHOR_CONFLICT']
        mentions: list[str] = []
        for record in records:
            if getattr(self.card, 'structured', False):
                for entity_id in (self.index.records[record].data or {}).get('mentioned', ()):
                    if entity_id not in mentions:
                        mentions.append(entity_id)
                continue
            body = self.index.records[record].text
            found = re.search(r'mentions=([^|]+)', body)
            if found:
                for token in found.group(1).split(','):
                    entity_id = self.index.codes.get(token.strip())
                    if entity_id and entity_id not in mentions:
                        mentions.append(entity_id)
        start, end = self._shot_interval(shot)
        requirement = (f'{shot.shot_id} authored performance {_seconds(start)}–'
                       f'{_seconds(end)} s'
                       + (f' naming {_join([self._q(item) for item in mentions])}'
                          if mentions else '') +
                       '. Perform the authored actions, gestures and expressions as written; they '
                       'are not reconstructed from geometry.')
        if conflict:
            requirement += (' An authored instruction conflicts with the resolved frame: keep the '
                            'authored sentence, keep the resolved composition, state the conflict.')
        self._add(
            Category.PERFORMANCE, VerificationMode.SEMANTIC, requirement,
            record_ids=records, shot_id=shot.shot_id, entity_ids=tuple(mentions),
            source_path=f'rcs:records[{",".join(records)}];'
                        f'rcs:SHOTS/SHOT {shot.number:02d}/PERFORMANCE',
            coordinate_frame='none', temporal_scope='shot')
        for record in records:
            if self.index.kinds.get(record) != 'PERFORMANCE_EVENT':
                continue
            if getattr(self.card, 'structured', False):
                gesture_count = len((self.index.records[record].data or {}).get('gestures', ()))
            else:
                gestures = re.search(r'gestures=(\d+)', self.index.records[record].text)
                gesture_count = int(gestures.group(1)) if gestures else 0
            if not gesture_count:
                continue
            entity_ids = self.index.entities.get(record, ())
            self._add(
                Category.PERFORMANCE, VerificationMode.SEMANTIC,
                f'{_join([self._q(item) for item in entity_ids]) or "A character"}: '
                f'{gesture_count} authored gesture statements at the taking start.',
                record_ids=(record,), shot_id=shot.shot_id, entity_ids=entity_ids,
                source_path=f'rcs:records[{record}]',
                coordinate_frame='none', temporal_scope='shot')

    def _shot_context(self, shot, principals) -> None:
        """Everything else resolved for this shot stays truthful but is not a sentence."""
        covered = {fact.fact_id for obligation in self.obligations
                   for fact in obligation_facts(self.registry, obligation)}
        facts = [fact for fact in self.registry.in_shot(shot.shot_id)
                 if fact.fact_id not in covered
                 and fact.predicate in (Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA,
                                        Predicate.DEPTH, Predicate.CROP, Predicate.SCREEN_ORDER,
                                        Predicate.SCREEN_OVERLAP, Predicate.VISIBILITY,
                                        Predicate.SCREEN_AXIS, Predicate.CAMERA_VIEW,
                                        Predicate.OCCLUSION)]
        if not facts:
            return
        groups: dict[str, list[Fact]] = {}
        for fact in facts:
            groups.setdefault(fact.predicate.value, []).append(fact)
        records = self.index.of_kind(shot.shot_id, ('COMPOSITION',))
        for name, group in sorted(groups.items()):
            entities = tuple(sorted({fact.subject_id for fact in group}))
            measurement, unit, frame = _CONTEXT_MEASUREMENT.get(
                name, ('screen_bounds', None, 'screen'))
            self._add(
                Category.SCREEN_COMPOSITION, VerificationMode.CONTEXT_ONLY,
                f'{shot.shot_id} secondary {name}, {len(entities)} '
                + ('entity' if len(entities) == 1 else 'entities') + '.',
                fact_ids=tuple(fact.fact_id for fact in group),
                record_ids=records, shot_id=shot.shot_id, entity_ids=entities,
                source_path=self._fact_path(group),
                measurement=measurement, unit=unit, coordinate_frame=frame,
                temporal_scope='frame')

    # -- audio -----------------------------------------------------------------------------------------------------

    def build_audio(self) -> None:
        records = self.index.section('AUDIO')
        for index, record in enumerate(self.registry.speech, 1):
            addressee = None
            for parsed in self.card.speech:
                if parsed.number == index:
                    addressee = parsed.addressee
                    break
            entity_ids = [record.actor_id] + list(record.addressee_ids)
            addressee_id = None
            if addressee and not record.addressee_ids:
                for entity in self.registry.characters():
                    if entity.label.casefold() == addressee.casefold():
                        addressee_id = entity.source_id
                        break
                if addressee_id:
                    entity_ids.append(addressee_id)
                else:
                    self.limitations.append(f'{record.event_id}: the RCS addressee {addressee!r} '
                                            'has no source entity')
            targets = record.addressee_ids or ((addressee_id,) if addressee_id else ())
            spoken_to = ' to ' + ', '.join(self._name(item) for item in targets) if targets else ''
            self._add(
                Category.SPEECH, VerificationMode.EXACT,
                f'{record.event_id}: {self._name(record.actor_id)} speaks '
                f'[{record.language}] "{record.text}" from {_seconds(record.start_s)} to '
                f'{_seconds(record.end_s)} s{spoken_to}; speaker, language, wording and interval '
                'are exact and must not be paraphrased or reassigned.',
                record_ids=records, entity_ids=tuple(entity_ids),
                source_path=f'registry:speech[{record.event_id}];rcs:[AUDIO]/A{index}',
                measurement='speech_interval', unit='s', coordinate_frame='none',
                temporal_scope='interval',
                subject_number=self.identities.get(record.actor_id, (None, None, None))[1],
                picture_number=int(record.picture))
        if not self.registry.speech:
            self.limitations.append('the take has no structured speech event')


# --- build --------------------------------------------------------------------------------------------------------


def _identities(registry: FactRegistry, card) -> dict[str, tuple[str, int | None, int | None]]:
    """source id -> (label, subject number, picture number), from the card bindings."""
    by_label = {identity.label.casefold(): identity for identity in card.identities}
    found: dict[str, tuple[str, int | None, int | None]] = {}
    for entity in registry.characters():
        identity = by_label.get(entity.label.casefold())
        if identity is None:
            found[entity.source_id] = (entity.label, None,
                                      None if entity.picture is None else int(entity.picture))
            continue
        found[entity.source_id] = (entity.label, identity.subject_number,
                                   identity.picture_number)
    return found


def _conflicts(registry: FactRegistry, card, index: _RcsIndex):
    """Contradictions inside the provided sources, addressed by record or fact."""
    found: list[tuple[str, str, str]] = []
    for record in getattr(card, 'records', ()):
        kind = index.kinds.get(record.record_id, '')
        if kind == 'AUTHOR_CONFLICT':
            entities = index.entities.get(record.record_id, ())
            if getattr(card, 'structured', False):
                data = record.data or {}
                start = _seconds(data.get('start_s'))
                end = _seconds(data.get('end_s'))
                timing = start if start == end else start + '–' + end
                codes = {entity_id: code for code, entity_id in index.codes.items()}
                required = ','.join(codes.get(item, item) for item in data.get('conflict', ()))
                confirmed = ','.join(codes.get(item, item) for item in data.get('resolved_confirmed', ())) or 'none'
                body = ('AUTHOR_CONFLICT | ' + timing + ' | author_requires=' + required +
                        ' | resolved_confirmed=' + confirmed +
                        ' | resolved geometry wins; the author sentence is retained verbatim')
            else:
                body = record.text
            found.append((record.record_id, record.shot_id or '-',
                          'authored instruction contradicts the resolved composition: '
                          + body
                          + (f' (entities {", ".join(entities)})' if entities else '')))
    claims: dict[tuple[str, str], dict[str, str]] = {}
    for fact in registry.of(Predicate.VISIBILITY):
        key = (fact.shot_id or '-', fact.subject_id)
        claims.setdefault(key, {})[fact.fact_id] = fact.typed_value().category
    for (shot_id, entity_id), values in sorted(claims.items()):
        if len(set(values.values())) > 1:
            found.append((f'{shot_id}:{entity_id}', shot_id,
                          'the same entity carries more than one visibility state: ' +
                          ', '.join(f'{fact}={"".join(cats)}' for fact, cats in values.items())))
    return tuple(found)


def _limitations(registry: FactRegistry, card) -> list[str]:
    found: list[str] = []
    unresolved = [fact.fact_id for fact in registry.facts
                  if fact.certainty == Certainty.UNRESOLVED]
    if unresolved:
        found.append(f'{len(unresolved)} facts are unresolved and stay context only: '
                     + ', '.join(unresolved[:12]) + ('…' if len(unresolved) > 12 else ''))
    missing_direction = [fact.fact_id for fact in registry.of(Predicate.SCREEN_AXIS)
                         if fact.typed_value().screen_direction is None]
    if missing_direction:
        found.append(f'{len(missing_direction)} projected axes carry no resolved screen '
                     'direction; the contract does not invent one')
    offscreen_axes = [fact.fact_id for fact in registry.of(Predicate.SCREEN_AXIS)
                      if fact.typed_value().entirely_off_frame]
    if offscreen_axes:
        found.append(f'{len(offscreen_axes)} projected '
                     + ('axis lies' if len(offscreen_axes) == 1 else 'axes lie')
                     + ' entirely outside the frame and is context only'
                     if len(offscreen_axes) == 1 else
                     f'{len(offscreen_axes)} projected axes lie entirely outside the frame and '
                     'are context only')
    if not registry.speech_complete:
        found.append('structured speech is incomplete: ' +
                     ('; '.join(registry.speech_unresolved) or 'no reason recorded'))
    if not any(entity.picture is not None for entity in registry.entities
               if not entity.is_character):
        found.append('no environment object carries a Picture binding in this take')
    characters = registry.characters()
    if characters and not registry.of(Predicate.CAMERA):
        found.append('no camera fact is resolved; camera obligations are missing')
    if not characters:
        found.append('the take has no character; identity, staging and speech obligations are '
                     'limited to the environment')
    if not registry.of(Predicate.SUPPORT) and not registry.of(Predicate.CONTAINMENT):
        found.append('no support or containment relation is resolved between objects')
    if not any(entity.kind == 'wall' for entity in registry.entities):
        found.append('the take has no wall entity; architecture obligations describe solids only')
    non_latin = [entity.label for entity in registry.entities
                 if entity.label and not entity.label.isascii()]
    if non_latin:
        found.append(f'{len(non_latin)} authored '
                     + ('name is' if len(non_latin) == 1 else 'names are')
                     + ' not written in Latin script; '
                     + ('it is kept' if len(non_latin) == 1 else 'they are kept')
                     + ' verbatim as identity, never translated or replaced by a generic kind')
    return found


def build_prompt_contract(registry: FactRegistry, rcs_card, *,
                          rcs_text: str | None = None,
                          allow_registry_mismatch: bool = False,
                          registry_payload: dict | None = None,
                          delivery_spec_json: str = '') -> PromptContract:
    """Build the semantic obligations of one Render from the registry and the RCS card.

    ``registry_payload`` is the registry body exactly as received in
    ``SPATIAL_FACTS_JSON``. When supplied, its digest is computed independently from
    the bytes and compared with the digest the RCS declares. The two compared values
    never come from one input argument.
    """
    if rcs_card is None:
        raise ContractError('the semantic fact contract needs the parsed RCS card')
    plan = plan_contract_facts(registry)
    # The typed registry is validated once, by its own validator, before any
    # obligation is formed: a contradiction inside one scope is not repaired here.
    fact_report = validate_fact_plan(plan.base)
    if fact_report.errors:
        raise ContractError('the typed fact registry is inconsistent: '
                            + '; '.join(fact_report.errors))
    index = _RcsIndex(rcs_card, registry, rcs_text)
    identities = _identities(registry, rcs_card)
    characters = [entity.source_id for entity in registry.characters()]
    limitations = _limitations(registry, rcs_card) + list(fact_report.warnings)
    conflicts = list(_conflicts(registry, rcs_card, index))
    builder = _Builder(registry, rcs_card, plan, index, identities, characters,
                       limitations, conflicts)
    builder.delivery_transport = json.loads(delivery_spec_json)['transport'] if delivery_spec_json else None
    builder.build_world()
    builder.build_shots()
    builder.build_audio()
    obligations = tuple(builder.obligations)

    if registry_payload is not None:
        # Independent consumer-side digest of the bytes actually received.
        registry_sha = payload_sha256(registry_payload)
    else:
        registry_sha = registry_digest(registry)
    declared = dict(getattr(rcs_card, 'context_header', ()) or ())
    declared_registry = declared.get('REGISTRY_SHA256')
    if rcs_text is not None and not getattr(rcs_card, 'structured', False):
        for line in rcs_text.lstrip('\ufeff').splitlines():
            if line.startswith('REGISTRY_SHA256=') and declared_registry is None:
                declared_registry = line.split('=', 1)[1].strip()
    status = SourceStatus.VERIFIED
    if declared_registry and declared_registry != registry_sha:
        status = SourceStatus.REGISTRY_MISMATCH
        limitations.append(
            'RCS REGISTRY_SHA256 ' + declared_registry[:16] + '… does not match the supplied '
            'FactRegistry digest ' + registry_sha[:16] + '…; no record link is trusted')
        if not allow_registry_mismatch:
            payload = registry_payload if registry_payload is not None else _snapshot(registry)
            try:
                verify_registry(payload, declared_registry)
            except ValueError as exc:
                raise ContractError(
                    'RESOLVED_CINEMATIC_SCENE and SPATIAL_FACTS_JSON are not hash-matched: '
                    + str(exc) + '. They may come from different Renders.') from exc
    if not index.codes:
        status = (SourceStatus.RECORD_UNRESOLVED if status == SourceStatus.VERIFIED else status)
        limitations.append('the ENTITY REGISTRY table could not be read; RCS record links use '
                           'section, shot and identity only')
    if builder.unresolved_record_links:
        links = len(builder.unresolved_record_links)
        affected = sum(len(item[1]) for item in builder.unresolved_record_links)
        limitations.append(
            f'{links} obligations address {affected} facts that no RCS record names; their '
            'record link is recorded as unresolved instead of being guessed from a name, a '
            'category or a shot number')

    unmapped = _unmapped(registry, plan, obligations)
    if unmapped:
        limitations.append(
            f'{sum(count for _, count in unmapped)} required facts have no obligation: '
            + ', '.join(f'{name}={count}' for name, count in unmapped))
    unknown_records = sorted({record for obligation in obligations
                              for record in obligation.record_ids}
                             - set(index.records))
    if unknown_records:
        raise ContractError('obligations cite records that the RCS does not contain: '
                            + ', '.join(unknown_records))
    unknown_facts = sorted({fact for obligation in obligations
                            for fact in obligation.fact_ids}
                           - set(registry.by_id()))
    if unknown_facts:
        raise ContractError('obligations cite facts that the registry does not contain: '
                            + ', '.join(unknown_facts))
    unknown_entities = sorted({entity for obligation in obligations
                               for entity in obligation.entity_ids}
                              - set(registry.entity_map()))
    if unknown_entities:
        raise ContractError('obligations cite unknown entities: ' + ', '.join(unknown_entities))

    contract = PromptContract(
        schema=CONTRACT_SCHEMA,
        version=CONTRACT_VERSION,
        title=getattr(rcs_card, 'title', '') or '',
        duration_s=Decimal(registry.duration_s),
        fps=Decimal(registry.fps),
        aspect=str(registry.aspect),
        registry_sha256=registry_sha,
        rcs_registry_sha256=declared_registry,
        rcs_sha256=_sha(rcs_text) if rcs_text is not None else None,
        contract_sha256='',
        context_id='',
        source_status=status.value,
        registry_digest=registry_sha,
        obligations=obligations,
        stats=(),
        limitations=tuple(dict.fromkeys(limitations)),
        conflicts=tuple(conflicts),
        unmapped=unmapped,
        checks=(),
        delivery_spec_json=delivery_spec_json)
    contract = replace(contract, stats=_stats(contract, plan),
                       checks=_checks(contract, registry,
                                      ({'matches': True} if getattr(rcs_card, 'structured', False)
                                       else _rcs_counts(rcs_text, registry))))
    contract_sha = contract_digest(contract)
    context_id = _sha(_canonical({'schema': CONTRACT_SCHEMA, 'registry': registry_sha,
                                  'rcs': contract.rcs_sha256, 'contract': contract_sha}))[:32]
    return replace(contract, contract_sha256=contract_sha, context_id=context_id)


def _unmapped(registry: FactRegistry, plan: ContractPlan,
              obligations) -> tuple[tuple[str, int], ...]:
    covered = {fact.fact_id for obligation in obligations
               for fact in obligation_facts(registry, obligation)}
    missing: dict[str, int] = {}
    for fact in plan.required:
        if fact.fact_id in covered:
            continue
        missing[fact.predicate.value] = missing.get(fact.predicate.value, 0) + 1
    return tuple(sorted(missing.items()))


def _stats(contract: PromptContract, plan: ContractPlan) -> tuple[tuple[str, int], ...]:
    obligations = contract.obligations
    registry = plan.registry
    context_facts = {fact.fact_id for obligation in obligations if obligation.context_only
                     for fact in obligation_facts(registry, obligation)}
    mandatory_facts = {fact.fact_id for obligation in obligations if obligation.mandatory
                       for fact in obligation_facts(registry, obligation)}
    per_shot = tuple(
        (shot.shot_id,
         sum(1 for obligation in obligations if obligation.shot_id == shot.shot_id))
        for shot in sorted(registry.shots, key=lambda item: item.index))
    unresolved = sum(1 for fact in registry.facts if fact.certainty == Certainty.UNRESOLVED)
    unresolved += sum(1 for fact in registry.of(Predicate.VISIBILITY)
                      if fact.typed_value().category == 'U')
    unresolved += len(registry.speech_unresolved) + (0 if registry.speech_complete else 1)
    performance = tuple(obligation for obligation in obligations
                        if obligation.category == Category.PERFORMANCE.value)
    contexts = tuple(obligation for obligation in obligations if obligation.context_only)
    return (
        ('source_facts', len(registry.facts)),
        ('obligations_total', len(obligations)),
        ('exact_obligations', sum(1 for obligation in obligations
                                  if obligation.verification_mode == 'EXACT')),
        ('semantic_obligations', sum(1 for obligation in obligations
                                     if obligation.verification_mode == 'SEMANTIC')),
        ('context_only_obligations', len(contexts)),
        ('context_only_facts', len(context_facts - mandatory_facts)),
        ('required_facts', len(plan.required)),
        ('unresolved_sources', unresolved),
        ('conflicting_sources', len(contract.conflicts)),
        ('unmapped_required_sources', sum(count for _, count in contract.unmapped)),
        ('performance_obligations', len(performance)),
        ('records_referenced', len({record for obligation in obligations
                                    for record in obligation.record_ids})),
        ('record_links_unresolved', sum(1 for obligation in obligations
                                        if obligation_facts(registry, obligation)
                                        and not obligation.record_ids)),
        ('fact_ids_referenced', len(mandatory_facts | context_facts)),
        ('entities_referenced', len({entity for obligation in obligations
                                     for entity in obligation.entity_ids})),
    ) + tuple((f'obligations_{shot}', count) for shot, count in per_shot)


def _checks(contract: PromptContract, registry: FactRegistry,
            counts: dict) -> tuple[tuple[str, bool], ...]:
    obligations = contract.obligations
    return (
        ('registry_hash_recorded', bool(contract.registry_sha256)),
        ('rcs_registry_hash_matches', contract.source_status == SourceStatus.VERIFIED.value),
        ('rcs_counts_match', counts.get('matches', True)),
        ('obligation_ids_unique', len({item.obligation_id for item in obligations})
         == len(obligations)),
        ('fact_ids_resolve', all(item in registry.by_id() for obligation in obligations
                                 for item in obligation.fact_ids)),
        ('fact_record_links_exact', all(
            obligation.record_ids for obligation in obligations
            if obligation_facts(registry, obligation))),
        ('required_facts_mapped', not contract.unmapped),
        ('no_unresolved_mandatory_claim', all(
            obligation.verification_mode == VerificationMode.CONTEXT_ONLY.value
            for obligation in obligations
            for fact in obligation_facts(registry, obligation)
            if fact.certainty == Certainty.UNRESOLVED)),
        ('context_only_is_never_mandatory', all(not obligation.mandatory
                                                for obligation in obligations
                                                if obligation.verification_mode
                                                == VerificationMode.CONTEXT_ONLY.value)),
    )


def _rcs_counts(rcs_text: str | None, registry: FactRegistry) -> dict:
    """Compare the RCS ``SCENE`` counts with the registry; counts never prove identity."""
    if not rcs_text:
        return {'declared': {}, 'matches': True}
    from ..director_compiler.rcs_adapter import declared_counts
    declared = dict(declared_counts(rcs_text))
    expected = {'entities': len(registry.entities),
                'characters': len(registry.characters()),
                'shots': len(registry.shots),
                'facts': len(registry.facts),
                'speech_events': len(registry.speech)}
    matches = all(declared.get(key, value) == value for key, value in expected.items())
    return {'declared': declared, 'expected': expected, 'matches': matches}


# --- validation ---------------------------------------------------------------------------------------------------


def validate_prompt_contract(contract: PromptContract, registry: FactRegistry,
                             rcs_card, *, require_registry_match: bool = True) -> tuple[str, ...]:
    """Structural and source integrity checks of a contract.

    Returns a tuple of failures; an empty tuple means the contract is internally
    consistent and its identifiers resolve.  Semantic equivalence of natural
    language is *not* decided here: that is the auditor's job.
    """
    failures: list[str] = []
    if not isinstance(contract, PromptContract):
        return ('the contract is not a PromptContract',)
    facts = registry.by_id()
    entities = registry.entity_map()
    shots = registry.shot_map()
    records = {record.record_id: record for record in getattr(rcs_card, 'records', ())}
    # Only a card whose records carry their own fact lists can prove a Fact -> Record link.
    # Legacy cards without the lists are checked structurally but not accused of false links.
    fact_linked_records = any(record.fact_ids for record in records.values())
    seen: set[str] = set()
    for index, obligation in enumerate(contract.obligations, 1):
        where = obligation.obligation_id
        if obligation.obligation_id in seen:
            failures.append(f'{where}: duplicated obligation id')
        seen.add(obligation.obligation_id)
        if obligation.obligation_id != f'O{index:03d}':
            failures.append(f'{where}: obligation ids are not contiguous at position {index}')
        try:
            Category(obligation.category)
        except ValueError:
            failures.append(f'{where}: unknown category {obligation.category!r}')
        try:
            VerificationMode(obligation.verification_mode)
        except ValueError:
            failures.append(f'{where}: unknown verification mode {obligation.verification_mode!r}')
        if not obligation.requirement.strip():
            failures.append(f'{where}: empty requirement')
        if not (obligation.fact_ids or obligation.record_ids or obligation.source_path):
            failures.append(f'{where}: the obligation has no addressable source')
        for fact_id in obligation.fact_ids:
            fact = facts.get(fact_id)
            if fact is None:
                failures.append(f'{where}: unknown fact id {fact_id}')
                continue
            if obligation.shot_id is not None and fact.shot_id not in (None, obligation.shot_id):
                failures.append(f'{where}: fact {fact_id} belongs to {fact.shot_id}, not '
                                f'{obligation.shot_id}')
            if obligation.shot_id is None and fact.shot_id is not None:
                failures.append(f'{where}: take-level obligation cites shot fact {fact_id}')
        for record_id in obligation.record_ids:
            record = records.get(record_id)
            if record is None:
                failures.append(f'{where}: unknown RCS record {record_id}')
                continue
            if obligation.shot_id is not None and record.shot_id not in (None, obligation.shot_id):
                failures.append(f'{where}: record {record_id} belongs to {record.shot_id}, not '
                                f'{obligation.shot_id}')
        addressed = {fact.fact_id for fact in obligation_facts(registry, obligation)}
        if addressed and fact_linked_records:
            for record_id in obligation.record_ids:
                record = records.get(record_id)
                if record is None:
                    continue
                if not (set(record.fact_ids) & addressed):
                    failures.append(f'{where}: record {record_id} is cited but does not address '
                                    'any fact of the obligation')
        for entity_id in obligation.entity_ids:
            if entity_id not in entities:
                failures.append(f'{where}: unknown entity id {entity_id}')
        if obligation.shot_id is not None and obligation.shot_id not in shots:
            failures.append(f'{where}: unknown shot id {obligation.shot_id}')
        if obligation.measurement and obligation.measurement not in (
                MEASUREMENT_KINDS + ('body_direction', 'world_position', 'montage_interval',
                                     'speech_interval', 'timed_change', 'projected_axis',
                                     'visible_fraction', 'screen_order', 'screen_overlap',
                                     'footprint_contact', 'camera_placement')):
            failures.append(f'{where}: undeclared measurement kind {obligation.measurement!r}')
        if obligation.verification_mode != VerificationMode.CONTEXT_ONLY.value:
            for fact in obligation_facts(registry, obligation):
                if fact.certainty == Certainty.UNRESOLVED:
                    failures.append(f'{where}: unresolved fact {fact.fact_id} is a mandatory '
                                    'claim')
        if obligation.fact_query:
            try:
                matched = query_facts(registry, obligation.fact_query, obligation.entity_ids)
            except ContractError as exc:
                failures.append(f'{where}: {exc}')
                matched = ()
            if not matched:
                failures.append(f'{where}: the fact query matches no fact')
            for fact in matched:
                if obligation.shot_id is not None and fact.shot_id != obligation.shot_id:
                    failures.append(f'{where}: the fact query crosses the shot boundary')
                    break
    failures.extend(_contradictions(contract, registry))
    declared = dict(getattr(rcs_card, 'context_header', ()) or ())
    declared_registry = declared.get('REGISTRY_SHA256')
    if declared_registry and declared_registry != registry_digest(registry):
        if require_registry_match:
            failures.append('RCS REGISTRY_SHA256 does not match the supplied FactRegistry; the two '
                            'sources are not hash-matched')
    if contract.registry_sha256 != registry_digest(registry):
        failures.append('the contract registry digest does not match the supplied registry')
    checks = dict(contract.checks)
    if checks and not checks.get('rcs_counts_match', True):
        failures.append('the RCS SCENE counts do not match the supplied FactRegistry')
    if contract.contract_sha256:
        body = contract.to_json()
        body.pop('contract_sha256', None)
        body.pop('context_id', None)
        if _sha(_canonical(body)) != contract.contract_sha256:
            failures.append('the contract digest does not match its own body')
    return tuple(failures)


def _contradictions(contract: PromptContract, registry: FactRegistry) -> list[str]:
    """Two obligations must never assert opposite states of the same entity and shot.

    An entity whose source visibility is contradictory is carried by one
    CONTEXT_ONLY obligation; any other claim about it is a failure.
    """
    failures: list[str] = []
    context_keys: set[tuple[str, str]] = set()
    for obligation in contract.obligations:
        if obligation.category != Category.VISIBILITY.value or obligation.shot_id is None:
            continue
        if obligation.context_only:
            context_keys.update((obligation.shot_id, entity)
                                for entity in obligation.entity_ids)
    claims: dict[tuple[str, str], set[str]] = {}
    for obligation in contract.obligations:
        if obligation.category != Category.VISIBILITY.value or obligation.shot_id is None:
            continue
        if obligation.context_only:
            continue
        states = _visibility_states(obligation, registry)
        for entity_id in obligation.entity_ids:
            key = (obligation.shot_id, entity_id)
            if key in context_keys:
                failures.append(f'{obligation.shot_id}/{entity_id}: a mandatory visibility '
                                'claim contradicts a disputed or unresolved one')
                continue
            claims.setdefault(key, set()).update(states)
    for (shot_id, entity_id), states in sorted(claims.items()):
        if len(states) > 1:
            failures.append(f'{shot_id}/{entity_id}: contradictory visibility claims '
                            + ', '.join(sorted(states)))
    return failures


_STATE_WORDS = (('visible raster', 'V'), ('occluded', 'H'), ('behind the camera', 'B'),
                ('outside the frame', 'O'), ('peripheral', 'E'), ('not present', 'N'),
                ('unresolved', 'U'))


def _visibility_states(obligation: PromptObligation, registry: FactRegistry) -> set[str]:
    """Visibility categories an obligation actually claims, read from its facts."""
    states = {fact.typed_value().category
              for fact in obligation_facts(registry, obligation)
              if fact.predicate == Predicate.VISIBILITY}
    if states:
        return states
    text = ' ' + obligation.requirement + ' '
    found = set()
    for word, token in _STATE_WORDS:
        if re.search(rf'(?:\bis\s+{re.escape(word)}\b|\bobjects[^:]*{re.escape(word)}\b)',
                     text):
            found.add(token)
    return found


def contract_digest(contract: PromptContract) -> str:
    """Digest of the contract body; the digest and the context id are not inputs."""
    body = contract.to_json()
    body.pop('contract_sha256', None)
    body.pop('context_id', None)
    return _sha(_canonical(body))


# --- serialization ------------------------------------------------------------------------------------------------


def serialize_prompt_contract(contract: PromptContract) -> str:
    """Compact text form: one line per obligation, no second scene description."""
    lines = [
        f'SEMANTIC FACT CONTRACT v{contract.version}',
        f'SCHEMA={contract.schema}',
        f'TITLE={contract.title}',
        f'DURATION={number(contract.duration_s, 3)} s | FPS={number(contract.fps, 3)} | '
        f'ASPECT={contract.aspect}',
        f'CONTEXT_ID={contract.context_id}',
        f'REGISTRY_SHA256={contract.registry_sha256}',
        f'RCS_REGISTRY_SHA256={contract.rcs_registry_sha256 or "not declared"}',
        f'SOURCE_STATUS={contract.source_status}',
        f'CONTRACT_SHA256={contract.contract_sha256}',
        'COUNTS | ' + ' | '.join(f'{key}={value}' for key, value in contract.stats),
    ]
    order = (Category.IDENTITY, Category.REFERENCE_BINDING, Category.WORLD_STRUCTURE,
             Category.SPATIAL_RELATION, Category.STAGING)
    shot_order = (Category.TEMPORAL_CHANGE, Category.CAMERA, Category.IDENTITY,
                  Category.SCREEN_COMPOSITION, Category.VISIBILITY, Category.OCCLUSION,
                  Category.PERFORMANCE)
    groups: list[tuple[str, str, str, list[PromptObligation]]] = []

    def collect(scope, categories, items):
        for category in categories:
            for mode in ('EXACT', 'SEMANTIC', 'CONTEXT_ONLY'):
                found = [item for item in items
                         if item.category == category.value
                         and item.verification_mode == mode]
                if found:
                    groups.append((scope, category.value, mode, found))

    collect('WORLD', order,
            [item for item in contract.obligations if item.shot_id is None])
    for shot in sorted({item.shot_id for item in contract.obligations if item.shot_id}):
        collect(shot, shot_order,
                [item for item in contract.obligations if item.shot_id == shot])
    collect('AUDIO', (Category.SPEECH,),
            [item for item in contract.obligations
             if item.category == Category.SPEECH.value])
    for scope, category, mode, items in groups:
        lines.append(f'[{scope}] {category} | {mode}')
        for obligation in items:
            lines.append(obligation.line())
    if contract.conflicts:
        lines.append(f'[CONFLICTS] {len(contract.conflicts)}')
        for identifier, shot_id, detail in contract.conflicts:
            lines.append(f'{identifier} | {shot_id} | {detail}')
    if contract.unmapped:
        lines.append('UNMAPPED | ' + ' | '.join(f'{name}={count}'
                                                for name, count in contract.unmapped))
    if contract.limitations:
        lines.append(f'[LIMITATIONS] {len(contract.limitations)}')
        for limitation in contract.limitations:
            lines.append(f'L | {limitation}')
    return '\n'.join(lines) + '\n'


def _mode(items) -> str:
    modes = sorted({item.verification_mode for item in items})
    return 'MIXED' if len(modes) > 1 else modes[0]


# --- packet -------------------------------------------------------------------------------------------------------


def build_contract_from_sources(rcs_text: str, facts_text: str, *,
                                allow_registry_mismatch: bool = False,
                                reference_transport: str | None = None):
    """Build the contract from the two Render outputs, without re-rendering."""
    from .contract import parse_contract
    from ..director_compiler.rcs_adapter import parse_rcs

    parsed = parse_contract(facts_text)
    registry = parsed.registry
    from .structured_context_adapter import card_from_sources
    card = card_from_sources(parsed, rcs_text)
    if card is None:
        card = parse_rcs(rcs_text, registry)
    delivery_spec_json = ''
    if reference_transport is not None or getattr(card, 'structured', False):
        from ..director_compiler.delivery_guard import resolve_transport, build_spec
        if not registry.speech_complete:
            raise ContractError('SPEECH_CONTRACT_INCOMPLETE: ' + '; '.join(registry.speech_unresolved))
        try:
            transport = resolve_transport(card, reference_transport, author_text=registry.author_text)
            card = replace(card, video_number=transport['number'])
            codes = (card.codes if getattr(card, 'structured', False)
                     else _code_map(rcs_text, frozenset(registry.entity_map())))
            delivery_spec_json = _canonical(build_spec(registry, card, transport, codes))
        except (ValueError, TypeError) as exc:
            raise ContractError('H3 delivery contract rejected: ' + str(exc)) from exc
    # The registry body exactly as it arrived, and the RCS exactly as it arrived: the
    # consumer hashes the received bytes and compares them with the declared digest.
    contract = build_prompt_contract(registry, card, rcs_text=rcs_text,
                                     allow_registry_mismatch=allow_registry_mismatch,
                                     registry_payload=parsed.payload,
                                     delivery_spec_json=delivery_spec_json)
    failures = validate_prompt_contract(contract, registry, card,
                                        require_registry_match=not allow_registry_mismatch)
    if failures:
        raise ContractError('semantic contract validation failed: ' + '; '.join(failures))
    return contract, registry, card


def semantic_packet_body(contract: PromptContract) -> dict:
    return {
        'schema': PACKET_SCHEMA,
        'contract_version': contract.version,
        'context_id': contract.context_id,
        'registry_sha256': contract.registry_sha256,
        'rcs_sha256': contract.rcs_sha256,
        'contract_sha256': contract.contract_sha256,
        'source_status': contract.source_status,
        'stats': [list(item) for item in contract.stats],
        'contract': contract.to_json(),
    }


def semantic_packet_id(contract: PromptContract) -> str:
    return _sha(_canonical(semantic_packet_body(contract)))


def semantic_diagnostics(contract: PromptContract) -> dict:
    """Separate counts, never a "semantic accuracy" percentage."""
    categories: dict[str, int] = {}
    modes: dict[str, int] = {}
    for obligation in contract.obligations:
        categories[obligation.category] = categories.get(obligation.category, 0) + 1
        modes[obligation.verification_mode] = modes.get(obligation.verification_mode, 0) + 1
    per_shot = {shot: len(contract.for_shot(shot))
                for shot in sorted({item.shot_id for item in contract.obligations
                                    if item.shot_id})}
    return {
        'schema': DIAGNOSTICS_SCHEMA,
        'context_id': contract.context_id,
        'contract_sha256': contract.contract_sha256,
        'source_status': contract.source_status,
        'counts': dict(contract.stats),
        'obligations_per_shot': per_shot,
        'obligations_per_category': dict(sorted(categories.items())),
        'obligations_per_mode': dict(sorted(modes.items())),
        'unmapped_required_sources': dict(contract.unmapped),
        'checks': {key: value for key, value in contract.checks},
        'limitations': list(contract.limitations),
        'conflicts': [list(item) for item in contract.conflicts],
        'note': ('these counts address obligations and sources; they are not a semantic score '
                 'of any prompt'),
    }


def dump_semantic_packet(contract: PromptContract) -> str:
    body = semantic_packet_body(contract)
    return _canonical({'schema': PACKET_SCHEMA, 'sha256': _sha(_canonical(body)),
                       'packet': body})


def looks_like_semantic_packet(text: str) -> bool:
    if not isinstance(text, str):
        return False
    stripped = text.lstrip('\ufeff \t\r\n')
    if not stripped.startswith('{'):
        return False
    try:
        data = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get('schema') == PACKET_SCHEMA


def load_semantic_packet(text: str) -> tuple[PromptContract, str]:
    if not isinstance(text, str) or not text.strip():
        raise ContractError('DIRECTOR_PACKET is empty')
    try:
        data = json.loads(text.lstrip('\ufeff'))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ContractError('DIRECTOR_PACKET is not valid JSON') from exc
    if not isinstance(data, dict):
        raise ContractError('DIRECTOR_PACKET must be a JSON object')
    if data.get('schema') != PACKET_SCHEMA:
        raise ContractError(f'unsupported semantic packet schema {data.get("schema")!r}')
    body = data.get('packet')
    if not isinstance(body, dict):
        raise ContractError('DIRECTOR_PACKET has no packet body')
    actual = _sha(_canonical(body))
    if data.get('sha256') != actual:
        raise ContractError('DIRECTOR_PACKET checksum does not match its body; the contract was '
                            'modified after Director Input')
    contract = PromptContract.from_json(body.get('contract') or {})
    if body.get('contract_sha256') and body['contract_sha256'] != contract.contract_sha256:
        raise ContractError('the packet contract digest disagrees with the contract body')
    if contract_digest(contract) != contract.contract_sha256:
        raise ContractError('the contract digest does not match its own body')
    return contract, actual


# --- audit interface ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AuditFinding:
    """One result of the forward or backward audit, in the format the auditor will use."""

    status: str
    direction: str
    shot_id: str | None
    obligation_id: str | None
    fact_ids: tuple[str, ...]
    record_ids: tuple[str, ...]
    entity_ids: tuple[str, ...]
    prompt_excerpt: str
    expected_semantics: str
    reason: str

    def to_json(self) -> dict:
        return {
            'schema': AUDIT_SCHEMA,
            'obligation_id': self.obligation_id,
            'shot_id': self.shot_id,
            'status': self.status,
            'direction': self.direction,
            'fact_ids': list(self.fact_ids),
            'record_ids': list(self.record_ids),
            'entity_ids': list(self.entity_ids),
            'prompt_excerpt': self.prompt_excerpt,
            'expected_semantics': self.expected_semantics,
            'reason': self.reason,
        }

    @classmethod
    def from_json(cls, data: dict) -> 'AuditFinding':
        try:
            return cls(
                status=str(data['status']).upper(),
                direction=str(data.get('direction') or 'FORWARD').upper(),
                shot_id=None if data.get('shot_id') is None else str(data['shot_id']),
                obligation_id=None if data.get('obligation_id') is None
                else str(data['obligation_id']),
                fact_ids=tuple(str(item) for item in data.get('fact_ids') or ()),
                record_ids=tuple(str(item) for item in data.get('record_ids') or ()),
                entity_ids=tuple(str(item) for item in data.get('entity_ids') or ()),
                prompt_excerpt=str(data.get('prompt_excerpt') or ''),
                expected_semantics=str(data.get('expected_semantics') or ''),
                reason=str(data.get('reason') or ''),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractError(f'audit finding is malformed: {exc}') from exc


def parse_audit_findings(payload) -> tuple[AuditFinding, ...]:
    """Read and validate the shape of an auditor answer; no semantic judgement here."""
    if isinstance(payload, str):
        try:
            data = json.loads(payload.lstrip('\ufeff'))
        except (TypeError, json.JSONDecodeError) as exc:
            raise ContractError('the audit result is not valid JSON') from exc
    else:
        data = payload
    if isinstance(data, dict) and data.get('schema') not in (None, AUDIT_SCHEMA):
        raise ContractError(f'unsupported audit schema {data.get("schema")!r}')
    items = data.get('findings') if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise ContractError('the audit result must contain a list of findings')
    findings = []
    for item in items:
        if not isinstance(item, dict):
            raise ContractError('every audit finding must be an object')
        findings.append(AuditFinding.from_json(item))
    return tuple(findings)


def validate_audit_findings(findings, contract: PromptContract) -> tuple[str, ...]:
    """Check addresses and statuses of audit findings against the contract."""
    failures: list[str] = []
    for index, finding in enumerate(findings, 1):
        where = finding.obligation_id or f'finding {index}'
        if finding.status not in AUDIT_STATUSES:
            failures.append(f'{where}: unknown audit status {finding.status!r}')
        if finding.direction not in AUDIT_DIRECTIONS:
            failures.append(f'{where}: unknown audit direction {finding.direction!r}')
        if not finding.reason.strip():
            failures.append(f'{where}: the finding has no reason')
        if finding.direction == 'FORWARD' and not finding.obligation_id:
            failures.append(f'{where}: a forward finding must name its obligation')
        if finding.obligation_id:
            obligation = contract.obligation(finding.obligation_id)
            if obligation is None:
                failures.append(f'{where}: unknown obligation id')
                continue
            if finding.shot_id and obligation.shot_id and finding.shot_id != obligation.shot_id:
                failures.append(f'{where}: finding shot {finding.shot_id} disagrees with '
                                f'obligation shot {obligation.shot_id}')
            unknown = set(finding.fact_ids) - set(obligation.fact_ids)
            if unknown:
                failures.append(f'{where}: cites facts outside the obligation: '
                                + ', '.join(sorted(unknown)))
            if finding.status == 'SUPPORTED' and not finding.prompt_excerpt.strip():
                failures.append(f'{where}: SUPPORTED requires the prompt excerpt that supports it')
        elif finding.status in ('MISSING', 'CONTRADICTED', 'AMBIGUOUS') and not finding.prompt_excerpt:
            if finding.status != 'MISSING':
                failures.append(f'{where}: {finding.status} requires a prompt excerpt')
    return tuple(failures)
