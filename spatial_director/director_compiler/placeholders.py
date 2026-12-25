"""Protected placeholder fragments for the Director Compiler.

The fragments are built once, before any language model receives the request, from
the already resolved data: the typed :class:`FactRegistry`, the parsed RCS v2.1
card and the frozen :class:`DirectorPacket`.  Nothing here re-projects a frame,
re-measures a scene or re-decides visibility.

The language model returns a draft that may only contain the canonical tokens
``{{SD:...}}``.  :func:`expand_placeholders` substitutes them in one pass over the
recognised tokens; :func:`validate_expanded_prompt` proves that no token, record
id, fact id or protected sentence was lost or duplicated.

LOCK means "this resolved value must not be changed arbitrarily", not "this
sentence must appear verbatim in the final H3 prompt".  Only the fragments listed
in :func:`build_protected_packet` are protected here: the world layout, the
start-of-take staging, the camera, cast and composition of each shot, and the
authored dialogue.  The remaining 820 resolved facts stay in the contract and in
the request, not in the prompt.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re

from ..orientation import BODY_PHRASES
from ..semantic_v2.ontology import Predicate
from ..text_numbers import degrees, metres, percent
from .assembler import _subject_definitions
from .contracts import (HEADINGS, DirectorError, SpeechBinding, SubjectBinding, canonical_json,
                        format_seconds, sha256_payload, sha256_text)
from .performance import _BODY, _HEAD_OR_FACE, _MOTION, _RELATIONS, _TURNS_SIDE

PLACEHOLDER_PACKET_SCHEMA = 'spatialdirector.protected_packet/1'
PLACEHOLDER_REQUEST_SCHEMA = 'spatialdirector.placeholder_request/1'
PLACEHOLDER_DRAFT_SCHEMA = 'spatialdirector.placeholder-draft/1'
PLACEHOLDER_DIAGNOSTICS_SCHEMA = 'spatialdirector.placeholder_diagnostics/1'
PLACEHOLDER_VERSION = '1.0'

_TOKENS = re.compile(r'\{\{SD:(?P<body>[A-Z0-9_]+(?::[A-Z0-9_]+)*)\}\}')
_STRAY = re.compile(r'\{\{|\}\}')
_RECORD_ID = re.compile(r'\bR\d{3}\b')
_FACT_ID = re.compile(r'\bf_\d{3,}\b|\bF=[0-9A-Za-z_,]+')
_REFERENCE = re.compile(r'<|>|\b(?:Picture|Subject|Video)\s+\d+\b', re.I)
_QUOTES = re.compile(r'["\u201c\u201d]')
_MEASUREMENT = re.compile(r'\b\d+(?:\.\d+)?\s*(?:m|cm|mm|deg|°|%)\b', re.I)
_HEADINGS_TEXT = HEADINGS

WORLD_LAYOUT = '{{SD:WORLD:LAYOUT}}'
WORLD_STAGING = '{{SD:WORLD:STAGING}}'

_SIDE_WORD = {'north': 'northern', 'south': 'southern', 'east': 'eastern', 'west': 'western'}
_END_WORD = {'east': 'eastern', 'west': 'western', 'north': 'northern', 'south': 'southern',
             '-': '', None: ''}
_VIEW_WORD = {'frontal': 'from the front', 'front three-quarter': 'from a front three-quarter angle',
              'profile': 'in profile', 'rear three-quarter': 'from a rear three-quarter angle',
              'rear': 'from behind'}
_PRESENCE_WORD = {'E': 'outside the frame', 'H': 'occluded', 'B': 'behind the camera',
                  'O': 'outside the view', 'U': 'visibility unresolved', 'P': 'a reference plane',
                  'N': 'not present'}


class PlaceholderError(DirectorError):
    """The draft, the packet or the expanded prompt violates the protected contract."""


# --- fragment record ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ProtectedFragment:
    token: str
    section: str
    shot_id: str | None
    entity_ids: tuple[str, ...]
    fact_ids: tuple[str, ...]
    record_ids: tuple[str, ...]
    text: str
    required: bool
    checksum: str

    def payload(self) -> dict:
        return {
            'token': self.token,
            'section': self.section,
            'shot_id': self.shot_id,
            'entity_ids': list(self.entity_ids),
            'fact_ids': list(self.fact_ids),
            'record_ids': list(self.record_ids),
            'text': self.text,
            'required': bool(self.required),
        }

    def to_json(self) -> dict:
        data = self.payload()
        data['checksum'] = self.checksum
        return data

    @classmethod
    def from_json(cls, data: dict) -> 'ProtectedFragment':
        token = str(data['token'])
        section = str(data['section'])
        shot_id = None if data.get('shot_id') is None else str(data['shot_id'])
        entity_ids = tuple(str(item) for item in data.get('entity_ids') or ())
        fact_ids = tuple(str(item) for item in data.get('fact_ids') or ())
        record_ids = tuple(str(item) for item in data.get('record_ids') or ())
        text = str(data['text'])
        required = bool(data.get('required', True))
        checksum = fragment_checksum(token, section, shot_id, entity_ids, fact_ids, record_ids, text)
        declared = str(data.get('checksum') or '')
        if declared and declared != checksum:
            raise PlaceholderError(f'{token}: protected fragment text does not match its '
                                   'declared checksum')
        return cls(token, section, shot_id, entity_ids, fact_ids, record_ids, text, required,
                   checksum)


def fragment_checksum(token, section, shot_id, entity_ids, fact_ids, record_ids, text) -> str:
    return sha256_payload({
        'token': token,
        'section': section,
        'shot_id': shot_id,
        'entity_ids': list(entity_ids),
        'fact_ids': list(fact_ids),
        'record_ids': list(record_ids),
        'text': text,
    })


# --- packet -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaceholderShot:
    shot_id: str
    shot_number: int
    start_s: object
    end_s: object
    first_frame: int
    last_frame: int

    def to_json(self) -> dict:
        return {
            'shot_id': self.shot_id,
            'shot_number': self.shot_number,
            'start_s': format_seconds(self.start_s),
            'end_s': format_seconds(self.end_s),
            'first_frame': self.first_frame,
            'last_frame': self.last_frame,
        }

    @classmethod
    def from_json(cls, data: dict) -> 'PlaceholderShot':
        from decimal import Decimal
        return cls(str(data['shot_id']), int(data['shot_number']),
                   Decimal(str(data['start_s'])), Decimal(str(data['end_s'])),
                   int(data['first_frame']), int(data['last_frame']))


@dataclass(frozen=True)
class PlaceholderPacket:
    schema: str
    version: str
    rcs_version: str
    rcs_sha256: str
    registry_sha256: str
    title: str
    duration_s: object
    fps: object
    aspect: str
    subjects: tuple[SubjectBinding, ...]
    environment_subject_number: int
    environment_text: str
    environment_pictures: tuple[int, ...]
    subject_definitions: str
    shots: tuple[PlaceholderShot, ...]
    speech: tuple[SpeechBinding, ...]
    fragments: tuple[ProtectedFragment, ...]
    video_number: int
    diagnostics: tuple[str, ...]
    coverage: tuple[tuple[str, int], ...]
    limitations: tuple[str, ...] = ()

    # -- lookup ---------------------------------------------------------------------------------------------------

    def fragment_map(self) -> dict[str, ProtectedFragment]:
        return {fragment.token: fragment for fragment in self.fragments}

    def shot_map(self) -> dict[str, PlaceholderShot]:
        return {shot.shot_id: shot for shot in self.shots}

    def world_tokens(self) -> tuple[str, ...]:
        return (WORLD_LAYOUT, WORLD_STAGING)

    def shot_tokens(self, shot_id: str) -> tuple[str, ...]:
        shot = self.shot_map().get(shot_id)
        if shot is None:
            return ()
        return tuple(token for token in (f'{{{{SD:SHOT_{shot.shot_number:02d}:CAMERA}}}}',
                                         f'{{{{SD:SHOT_{shot.shot_number:02d}:CAST}}}}',
                                         f'{{{{SD:SHOT_{shot.shot_number:02d}:COMPOSITION}}}}')
                     if token in self.fragment_map())

    def speech_tokens(self) -> tuple[str, ...]:
        return tuple(f'{{{{SD:SPEECH:A{index}}}}}' for index in range(1, len(self.speech) + 1))

    def token_scope(self, token: str) -> str:
        fragment = self.fragment_map().get(token)
        if fragment is None:
            raise PlaceholderError(f'unknown placeholder {token}')
        if fragment.section == 'WORLD':
            return 'world'
        if fragment.section == 'SPEECH':
            return 'speech'
        return fragment.shot_id or ''

    def speech_start_shot(self, token: str) -> str | None:
        """The one shot in which a continuous line starts; continuation is written without it."""
        index = int(token.rsplit('A', 1)[-1].rstrip('}'))
        if not 1 <= index <= len(self.speech):
            return None
        record = self.speech[index - 1]
        for shot in self.shots:
            if record.start_s >= shot.start_s and record.start_s < shot.end_s:
                return shot.shot_id
        return None

    def required_tokens(self) -> tuple[str, ...]:
        return tuple(fragment.token for fragment in self.fragments if fragment.required)

    def entity_map(self) -> dict[str, SubjectBinding]:
        return {subject.entity_id: subject for subject in self.subjects}

    def to_json(self) -> dict:
        return {
            'schema': self.schema,
            'version': self.version,
            'rcs_version': self.rcs_version,
            'rcs_sha256': self.rcs_sha256,
            'registry_sha256': self.registry_sha256,
            'title': self.title,
            'duration_s': format_seconds(self.duration_s),
            'fps': format_seconds(self.fps),
            'aspect': self.aspect,
            'subjects': [subject.to_json() for subject in self.subjects],
            'environment_subject_number': self.environment_subject_number,
            'environment_text': self.environment_text,
            'environment_pictures': list(self.environment_pictures),
            'subject_definitions': self.subject_definitions,
            'shots': [shot.to_json() for shot in self.shots],
            'speech': [record.to_json() for record in self.speech],
            'fragments': [fragment.to_json() for fragment in self.fragments],
            'video_number': self.video_number,
            'diagnostics': list(self.diagnostics),
            'coverage': [list(item) for item in self.coverage],
            'limitations': list(self.limitations),
        }

    @classmethod
    def from_json(cls, data: dict) -> 'PlaceholderPacket':
        from decimal import Decimal
        if data.get('schema') != PLACEHOLDER_PACKET_SCHEMA:
            raise PlaceholderError(f'unsupported protected packet schema {data.get("schema")!r}')
        try:
            return cls(
                schema=PLACEHOLDER_PACKET_SCHEMA,
                version=str(data.get('version') or PLACEHOLDER_VERSION),
                rcs_version=str(data['rcs_version']),
                rcs_sha256=str(data['rcs_sha256']),
                registry_sha256=str(data['registry_sha256']),
                title=str(data.get('title') or ''),
                duration_s=Decimal(str(data['duration_s'])),
                fps=Decimal(str(data['fps'])),
                aspect=str(data.get('aspect') or '16:9'),
                subjects=tuple(SubjectBinding.from_json(item) for item in data['subjects']),
                environment_subject_number=int(data['environment_subject_number']),
                environment_text=str(data.get('environment_text') or ''),
                environment_pictures=tuple(int(item) for item in
                                           data.get('environment_pictures') or ()),
                subject_definitions=str(data['subject_definitions']),
                shots=tuple(PlaceholderShot.from_json(item) for item in data['shots']),
                speech=tuple(SpeechBinding.from_json(item) for item in data['speech']),
                fragments=tuple(ProtectedFragment.from_json(item) for item in data['fragments']),
                video_number=int(data.get('video_number') or 1),
                diagnostics=tuple(str(item) for item in data.get('diagnostics') or ()),
                coverage=tuple((str(item[0]), int(item[1]))
                               for item in data.get('coverage') or ()),
                limitations=tuple(str(item) for item in data.get('limitations') or ()),
            )
        except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
            raise PlaceholderError(f'protected packet is malformed: {exc}') from exc


def placeholder_packet_id(packet: PlaceholderPacket) -> str:
    return sha256_payload(packet.to_json())


def dump_protected_packet(packet: PlaceholderPacket) -> str:
    body = packet.to_json()
    return canonical_json({'schema': PLACEHOLDER_PACKET_SCHEMA,
                           'sha256': sha256_payload(body), 'packet': body})


def looks_like_protected_packet(text: str) -> bool:
    if not isinstance(text, str):
        return False
    stripped = text.lstrip('\ufeff \t\r\n')
    if not stripped.startswith('{'):
        return False
    try:
        data = json.loads(stripped)
    except (TypeError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get('schema') == PLACEHOLDER_PACKET_SCHEMA


def load_protected_packet(text: str) -> tuple[PlaceholderPacket, str]:
    if not isinstance(text, str) or not text.strip():
        raise PlaceholderError('DIRECTOR_PACKET is empty')
    try:
        data = json.loads(text.lstrip('\ufeff'))
    except (TypeError, json.JSONDecodeError) as exc:
        raise PlaceholderError('DIRECTOR_PACKET is not valid JSON') from exc
    if not isinstance(data, dict):
        raise PlaceholderError('DIRECTOR_PACKET must be a JSON object')
    if data.get('schema') != PLACEHOLDER_PACKET_SCHEMA:
        raise PlaceholderError(f'unsupported protected packet schema {data.get("schema")!r}')
    body = data.get('packet')
    if not isinstance(body, dict):
        raise PlaceholderError('DIRECTOR_PACKET has no packet body')
    actual = sha256_payload(body)
    if data.get('sha256') != actual:
        raise PlaceholderError('DIRECTOR_PACKET checksum does not match its body; the protected '
                               'package was modified after Director Input')
    packet = PlaceholderPacket.from_json(body)
    for fragment in packet.fragments:
        if not fragment.text.strip():
            raise PlaceholderError(f'{fragment.token}: protected fragment is empty')
    return packet, actual


# --- small text helpers -------------------------------------------------------------------------------------------


def _sentence(text: str) -> str:
    text = (text or '').strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in '.!?' else text + '.'


def _join(items) -> str:
    items = [item for item in items if item]
    if not items:
        return ''
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return items[0] + ' and ' + items[1]
    return ', '.join(items[:-1]) + ' and ' + items[-1]


def _latin(text: str) -> bool:
    return bool(text) and str(text).isascii()


def _display(entity, notes) -> str:
    """Authored label when it is Latin script, a bare kind noun otherwise.

    A name is identity, so a Latin label is used as written (minus a leading article so it
    can follow ``the``).  A label in another script is not silently translated; the
    fragment describes the entity by kind and the limitation is recorded once.
    """
    label = ' '.join(str(entity.label or '').split())
    if _latin(label):
        stripped = re.sub(r'^(?:a|an|the)\s+', '', label, flags=re.I).strip()
        return stripped or label
    notes.add(f'{entity.kind} names that are not written in Latin script are described by kind, '
              'not translated')
    return {'wall': 'wall segment', 'placeholder': 'opening',
            'character': 'character'}.get(entity.kind, 'piece of equipment')


def _wall_name(entity, frame, origin, notes) -> str:
    side = _offset_cardinal(frame, origin, entity)
    if side:
        return f'{side} wall'
    return _display(entity, notes)


def _identity(packet, entity_id) -> str:
    for subject in packet.subjects:
        if subject.entity_id == entity_id:
            text = f'{subject.label} (<Subject {subject.subject_number}>'
            if subject.picture_number is not None:
                text += f', <Picture {subject.picture_number}>'
            return text + ')'
    for identity, label, _ in packet.entities:
        if identity == entity_id:
            return label
    return entity_id


def _picture_tag(entity) -> str:
    return f' (<Picture {entity.picture}>)' if entity.picture is not None else ''


def _shot_interval(shot) -> str:
    return f'{format_seconds(shot.start_s)}–{format_seconds(shot.end_s)} s'


# --- world frame and footprints -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Frame:
    """World directions derived from resolved station facts, not from a room assumption."""

    east: tuple[float, float] | None
    south: tuple[float, float] | None

    def cardinal(self, dx, dz) -> str | None:
        if self.east is None or self.south is None:
            return None
        east = dx * self.east[0] + dz * self.east[1]
        south = dx * self.south[0] + dz * self.south[1]
        if abs(east) < 1e-6 and abs(south) < 1e-6:
            return None
        if abs(east) >= abs(south):
            return 'east' if east > 0 else 'west'
        return 'south' if south > 0 else 'north'


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if not count:
        return None
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2


def _normalise(vector):
    length = math.hypot(vector[0], vector[1])
    if length < 1e-6:
        return None
    return (vector[0] / length, vector[1] / length)


def _world_frame(registry) -> _Frame:
    positions = registry.entity_map()
    stations = []
    for fact in registry.of(Predicate.RELATIVE_POSITION):
        value = fact.typed_value()
        if value.relation != 'station':
            continue
        entity = positions.get(fact.subject_id)
        if entity is None or entity.x_m is None:
            continue
        stations.append((fact.subject_id, value, float(entity.x_m), float(entity.z_m)))
    east_vectors = []
    south_vectors = []
    for first in stations:
        for second in stations:
            if first[0] >= second[0] or first[1].parent_id != second[1].parent_id:
                continue
            a, b = first[1], second[1]
            if a.end == 'west' and b.end == 'east':
                east_vectors.append((second[2] - first[2], second[3] - first[3]))
            elif a.end == 'east' and b.end == 'west':
                east_vectors.append((first[2] - second[2], first[3] - second[3]))
            if a.side_world == 'north' and b.side_world == 'south':
                south_vectors.append((second[2] - first[2], second[3] - first[3]))
            elif a.side_world == 'south' and b.side_world == 'north':
                south_vectors.append((first[2] - second[2], first[3] - second[3]))
    east = _normalise((_median([item[0] for item in east_vectors]) or 0.0,
                       _median([item[1] for item in east_vectors]) or 0.0)) if east_vectors else None
    south = _normalise((_median([item[0] for item in south_vectors]) or 0.0,
                        _median([item[1] for item in south_vectors]) or 0.0)) if south_vectors else None
    return _Frame(east, south)


def _footprint_corners(entity):
    if None in (entity.x_m, entity.z_m):
        return None
    yaw = math.radians(float(entity.yaw_deg or 0.0))
    right = (math.cos(yaw), -math.sin(yaw))
    forward = (math.sin(yaw), math.cos(yaw))
    half_x = float(entity.width_m or 0.0) / 2.0
    half_z = float(entity.depth_m or 0.0) / 2.0
    centre = (float(entity.x_m), float(entity.z_m))
    return [(centre[0] + sx * half_x * right[0] + sz * half_z * forward[0],
             centre[1] + sx * half_x * right[1] + sz * half_z * forward[1])
            for sx, sz in ((-1, -1), (-1, 1), (1, 1), (1, -1))]


def _axis_word(entity, frame) -> str:
    """The footprint's long axis in world terms, when the frame is resolved."""
    if entity.width_m is None or entity.depth_m is None:
        return 'along its footprint'
    long_axis = 'width' if float(entity.width_m) >= float(entity.depth_m) else 'depth'
    yaw = math.radians(float(entity.yaw_deg or 0.0))
    if long_axis == 'width':
        vector = (math.cos(yaw), -math.sin(yaw))
    else:
        vector = (math.sin(yaw), math.cos(yaw))
    cardinal = frame.cardinal(vector[0], vector[1]) if frame else None
    if cardinal in ('east', 'west'):
        return 'east–west'
    if cardinal in ('north', 'south'):
        return 'north–south'
    return 'along its footprint'


def _offset_cardinal(frame, origin, target) -> str | None:
    if frame is None or origin is None or target is None:
        return None
    if None in (target.x_m, target.z_m):
        return None
    return frame.cardinal(float(target.x_m) - origin[0], float(target.z_m) - origin[1])


# --- world layout -------------------------------------------------------------------------------------------------

def _primary_support(registry):
    counts = Counter(fact.typed_value().parent_id for fact in registry.of(Predicate.SUPPORT))
    if not counts:
        return None
    order = sorted(counts, key=lambda key: (-counts[key], key))
    return registry.entity_map().get(order[0])


def _support_lines(registry, frame, primary, notes, facts):
    entity_map = registry.entity_map()
    parts = []
    if primary is not None:
        facts.add(_identity_fact(registry, primary.source_id))
        size = (f'{metres(primary.width_m)} by {metres(primary.depth_m)}'
                if primary.width_m is not None and primary.depth_m is not None else '')
        height = (f', its top {metres(float(primary.y_m or 0) + float(primary.height_m or 0) / 2)}'
                  ' above the floor' if primary.y_m is not None else '')
        parts.append(f'The {_display(primary, notes)}{_picture_tag(primary)}'
                     + (f' measures {size}' if size else '')
                     + f'{height}, its long axis running {_axis_word(primary, frame)}.')
        supported = set()
        for fact in registry.of(Predicate.SUPPORT):
            value = fact.typed_value()
            if value.parent_id != primary.source_id:
                continue
            child = entity_map.get(fact.subject_id)
            if child is None:
                continue
            facts.add(fact.fact_id)
            supported.add(_display(child, notes) + _picture_tag(child))
        if supported:
            parts.append(f'Its top carries {_join(sorted(supported))}.')
    for fact in registry.of(Predicate.CONTAINMENT):
        value = fact.typed_value()
        parent = entity_map.get(value.parent_id)
        child = entity_map.get(fact.subject_id)
        if parent is None or child is None:
            continue
        if not (_latin(' '.join(str(parent.label or '').split())) and
                _latin(' '.join(str(child.label or '').split()))):
            notes.add('a containment relation involves a fixture with a non-Latin name; it stays '
                      'in the contract and is not asserted in the protected text')
            continue
        facts.add(fact.fact_id)
        parts.append(f'The {_display(child, notes)} stands inside the {_display(parent, notes)}.')
    return parts


def _wall_lines(registry, frame, origin, notes, facts):
    walls = [entity for entity in registry.entities if entity.kind == 'wall']
    if not walls:
        return []
    by_axis = {'east–west': [], 'north–south': [], 'along its footprint': []}
    for entity in walls:
        by_axis.setdefault(_axis_word(entity, frame), []).append(entity)
        facts.add(_identity_fact(registry, entity.source_id))
    corners = [corner for entity in walls for corner in (_footprint_corners(entity) or [])]
    parts = []
    if corners:
        xs = [item[0] for item in corners]
        zs = [item[1] for item in corners]
        parts.append(f'The mapped space is about {metres(max(xs) - min(xs))} east–west by '
                     f'{metres(max(zs) - min(zs))} north–south and is enclosed by '
                     f'{len(walls)} wall segments.')
    runs = []
    for axis in ('east–west', 'north–south', 'along its footprint'):
        members = by_axis.get(axis) or []
        if members:
            runs.append(f'{len(members)} run {axis}' if axis != 'along its footprint'
                        else f'{len(members)} have an unresolved axis')
    if runs:
        parts.append('Of these, ' + _join(runs) + '.')
    longest = sorted(walls, key=lambda item: (-(float(item.width_m or 0) *
                                               float(item.depth_m or 0)), item.source_id))[:3]
    named = []
    for entity in longest:
        length = max(float(entity.width_m or 0), float(entity.depth_m or 0))
        named.append(f'the {_wall_name(entity, frame, origin, notes)}{_picture_tag(entity)} '
                     f'runs {metres(length)} {_axis_word(entity, frame)}')
    if named:
        parts.append('The longest segments are: ' + _join(named) + '.')
    parts.extend(_wall_relation_lines(registry, frame, origin, facts, notes))
    parts.extend(_wall_equipment_lines(registry, frame, origin, notes, facts))
    openings = [entity for entity in registry.entities if entity.kind == 'placeholder']
    for entity in openings:
        facts.add(_identity_fact(registry, entity.source_id))
        side = _offset_cardinal(frame, origin, entity)
        width = metres(entity.width_m) if entity.width_m is not None else ''
        text = f'The {_display(entity, notes)}{_picture_tag(entity)}'
        if width:
            text += f' opens the {side + " side" if side else "boundary"} as a {width} wide opening'
        elif side:
            text += f' opens the {side} side'
        parts.append(_sentence(text))
    return [part for part in parts if part]


def _identity_fact(registry, entity_id):
    for fact in registry.of(Predicate.IDENTITY):
        if fact.subject_id == entity_id:
            return fact.fact_id
    return ''


def _wall_relation_lines(registry, frame, origin, facts, notes):
    entity_map = registry.entity_map()
    parts = []
    for fact in registry.of(Predicate.DISTANCE):
        value = fact.typed_value()
        if value.measurement != 'wall_footprint_gap':
            continue
        subject = entity_map.get(fact.subject_id)
        target = entity_map.get(fact.object_id) if fact.object_id else None
        if subject is None or subject.kind != 'wall':
            continue
        if target is None or target.kind != 'wall' or target.source_id == subject.source_id:
            notes.add('a wall distance record measured a wall against itself; it is not '
                      'protected as a relation')
            continue
        if value.target == 'nearest_wall':
            notes.add('a wall distance record names no second wall; it is not protected as a '
                      'relation')
            continue
        if float(value.distance_m) <= 0:
            continue
        facts.add(fact.fact_id)
        first = _offset_cardinal(frame, origin, subject)
        second = _offset_cardinal(frame, origin, target)
        names = (f'the {first} wall and the {second} wall' if first and second
                 else f'the {_display(subject, notes)} and the {_display(target, notes)}')
        relation = 'run opposite one another' if first and second and first != second \
            else 'run parallel'
        parts.append(_sentence(f'{names} {relation} {metres(value.distance_m)} apart'))
    for fact in registry.of(Predicate.ALIGNMENT):
        value = fact.typed_value()
        if value.relation != 'perpendicular':
            continue
        subject = entity_map.get(fact.subject_id)
        if subject is None or subject.kind != 'wall':
            continue
        facts.add(fact.fact_id)
        names = [f'the {_wall_name(entity_map[item], frame, origin, notes)}'
                 for item in value.target_ids if item in entity_map]
        if names:
            angle = (f' at {degrees(value.angle_deg, 0)}' if value.angle_deg is not None else '')
            parts.append(_sentence(f'the {_wall_name(subject, frame, origin, notes)} runs '
                                   f'perpendicular to {_join(names)}{angle}'))
    return parts


def _wall_equipment_lines(registry, frame, origin, notes, facts):
    entity_map = registry.entity_map()
    rows = []
    skipped = 0
    for fact in registry.of(Predicate.RELATIVE_POSITION):
        value = fact.typed_value()
        if value.relation != 'near_wall' or value.parent_id is None:
            continue
        wall = entity_map.get(value.parent_id)
        entity = entity_map.get(fact.subject_id)
        if wall is None or entity is None or entity.kind in ('wall', 'character'):
            continue
        if value.distance_to_end_m is None:
            continue
        if not _latin(' '.join(str(entity.label or '').split())):
            skipped += 1
            continue
        facts.add(fact.fact_id)
        side = _offset_cardinal(frame, origin, wall)
        rows.append((side or '', float(value.distance_to_end_m),
                     _display(entity, notes) + _picture_tag(entity)))
    parts = []
    if rows:
        rows.sort(key=lambda item: (item[0], item[1], item[2]))
        items = []
        for side, distance, name in rows:
            if distance <= 0.005:
                items.append(f'{name} against the {side} wall' if side
                             else f'{name} against a wall')
            else:
                items.append(f'{name}, {metres(distance)} off the {side} wall' if side
                             else f'{name}, {metres(distance)} off a wall')
        parts.append(_sentence('Along the walls: ' + _join(items)))
    if skipped:
        notes.add(f'{skipped} fixtures with non-Latin names are not listed individually; their '
                  'resolved nearest-wall distance stays in the contract')
    return parts


def _world_layout(packet, registry, notes) -> tuple[str, tuple[str, ...]]:
    frame = _world_frame(registry)
    facts: set[str] = set()
    primary = _primary_support(registry)
    origin = ((float(primary.x_m), float(primary.z_m))
              if primary is not None and primary.x_m is not None else None)
    parts = []
    if packet.environment_text:
        parts.append(_sentence(packet.environment_text))
    parts.extend(_support_lines(registry, frame, primary, notes, facts))
    parts.extend(_wall_lines(registry, frame, origin, notes, facts))
    if not parts:
        parts.append('The take resolves no architecture; only the character staging and the '
                     'shots are protected.')
    return ' '.join(part for part in parts if part), tuple(sorted(facts))


# --- staging ------------------------------------------------------------------------------------------------------


def _annotate_labels(text: str, packet) -> str:
    """Give every character its canonical identity at the first mention, once."""
    for subject in sorted(packet.subjects, key=lambda item: len(item.label), reverse=True):
        pattern = re.compile(r'(?<![\w-])' + re.escape(subject.label) + r'(?![\w-])')
        annotated = _identity(packet, subject.entity_id)
        match = pattern.search(text)
        if match is None:
            continue
        text = text[:match.start()] + annotated + text[match.end():]
    return text


def _staging_text(packet) -> str:
    parts = packet.world_text.rsplit('STAGING: ', 1)
    staging = parts[-1].strip() if len(parts) > 1 else packet.world_text.strip()
    return _annotate_labels(staging, packet)


def _staging_facts(registry) -> tuple[str, ...]:
    ids = []
    for predicate in (Predicate.RELATIVE_POSITION, Predicate.ORIENTATION, Predicate.DISTANCE):
        for fact in registry.of(predicate):
            value = fact.typed_value()
            if predicate == Predicate.RELATIVE_POSITION and value.relation not in (
                    'station', 'nearest_character', 'nearest_object', 'wall_relation'):
                continue
            if predicate == Predicate.DISTANCE and value.target != 'long_edge':
                continue
            ids.append(fact.fact_id)
    return tuple(ids)


# --- camera -------------------------------------------------------------------------------------------------------


def _direction_word(direction: str | None) -> str:
    return (direction or 'an unresolved direction').replace('_', ' ')


def _elevation(pose, target) -> float:
    horizontal = math.hypot(target[0] - pose[0], target[2] - pose[2])
    if horizontal < 1e-6:
        return 0.0
    return math.degrees(math.atan2(pose[1] - target[1], horizontal))


def _camera_text(packet, registry, shot, notes) -> tuple[str, tuple[str, ...]]:
    facts = tuple(fact for fact in registry.in_shot(shot.shot_id)
                  if fact.predicate in (Predicate.CAMERA, Predicate.CAMERA_MOVE))
    entity_map = registry.entity_map()
    camera = next((fact for fact in facts if fact.predicate == Predicate.CAMERA), None)
    moves = [fact for fact in facts if fact.predicate == Predicate.CAMERA_MOVE]
    head = f'Shot {shot.shot_number} runs {_shot_interval(shot)} ' \
           f'(frames {shot.first_frame}–{shot.last_frame}).'
    if camera is None:
        notes.add(f'{shot.shot_id}: the camera relation is not resolved; the shot states only '
                  'its timing')
        return head, tuple(fact.fact_id for fact in facts)
    value = camera.typed_value()
    pose = (float(value.x_m), float(value.y_m), float(value.z_m))
    target = (float(value.target_x_m), float(value.target_y_m), float(value.target_z_m))
    anchor = entity_map.get(value.anchor_id) if value.anchor_id else None
    height = f'{metres(value.y_m)} above the floor'
    if anchor is not None and _latin(anchor.label):
        name = _display(anchor, notes)
        side = _SIDE_WORD.get((value.anchor_side or '').strip())
        end = (value.anchor_end or '').strip()
        if side and value.anchor_distance_m is not None:
            placement = f'{metres(value.anchor_distance_m)} from the {side} side of the {name}'
        elif value.anchor_distance_m is not None:
            placement = f'{metres(value.anchor_distance_m)} from the {name}'
        else:
            placement = f'beside the {name}'
        if end in ('east', 'west'):
            placement += f', near its {_END_WORD[end]} end'
        where = f'{placement}, {height}'
    else:
        where = height
    motion = ''
    if moves:
        move = moves[0].typed_value()
        motion = (f'The camera moves {metres(move.distance_m)} toward '
                  f'{_direction_word(move.toward)} between '
                  f'{format_seconds(move.at_s)} and '
                  f'{format_seconds(move.end_s or shot.end_s)} s.')
    parts = [f'{head} A {"moving" if moves else "static"} camera stands {where}, '
             f'looking {_direction_word(value.direction_world)} and '
             f'{degrees(_elevation(pose, target), 1)} downward, with a '
             f'{degrees(float(value.fov_y_deg), 0)} vertical field of view.']
    if motion:
        parts.append(motion)
    if value.axis_relation:
        parts.append(_sentence(
            f'Against that view the main furniture axis lies {value.axis_relation} in the frame, '
            f'{degrees(float(value.axis_angle_deg or 0), 0)} from the camera axis'))
    return ' '.join(parts), tuple(fact.fact_id for fact in facts)


# --- cast ---------------------------------------------------------------------------------------------------------


def _region_word(region: str | None) -> str:
    return {'left': 'the left of the frame', 'right': 'the right of the frame',
            'centre': 'the centre of the frame', 'center': 'the centre of the frame'}.get(
                region or '', 'the frame')


def _cast_text(packet, registry, shot, notes) -> tuple[str, tuple[str, ...]]:
    states = dict(shot.character_states)
    facts = tuple(fact for fact in registry.in_shot(shot.shot_id)
                  if fact.predicate in (Predicate.VISIBILITY, Predicate.SCREEN_BOUNDS,
                                        Predicate.SCREEN_AREA, Predicate.DEPTH,
                                        Predicate.CAMERA_VIEW, Predicate.OCCLUSION,
                                        Predicate.CROP))
    entity_map = registry.entity_map()
    subject_map = packet.entity_map()
    indexes = {}
    for predicate in (Predicate.VISIBILITY, Predicate.SCREEN_BOUNDS, Predicate.SCREEN_AREA,
                      Predicate.DEPTH, Predicate.CAMERA_VIEW, Predicate.OCCLUSION,
                      Predicate.CROP):
        indexes[predicate] = {fact.subject_id: fact for fact in facts
                              if fact.predicate == predicate}
    visible = []
    absent = []
    for subject in sorted(packet.subjects, key=lambda item: item.subject_number):
        state = states.get(subject.entity_id, 'N')
        if state not in ('V', 'P'):
            absent.append((subject, _PRESENCE_WORD.get(state, 'not present')))
            continue
        identity = _identity(packet, subject.entity_id)
        if state == 'P':
            visible.append(f'{identity} is present only as a reference plane.')
            continue
        bound = indexes[Predicate.SCREEN_BOUNDS].get(subject.entity_id)
        depth = indexes[Predicate.DEPTH].get(subject.entity_id)
        view = indexes[Predicate.CAMERA_VIEW].get(subject.entity_id)
        occlusion = indexes[Predicate.OCCLUSION].get(subject.entity_id)
        crop = indexes[Predicate.CROP].get(subject.entity_id)
        clauses = []
        if bound is not None:
            value = bound.typed_value()
            text = f'in {_region_word(value.region_horizontal)}'
            if value.visible_area_pct is not None:
                text += f', covering {percent(value.visible_area_pct, 1)} of the frame'
            if crop is not None and crop.typed_value().edges:
                edges = list(crop.typed_value().edges)
                text += (f', cropped at the {edges[0]} edge' if len(edges) == 1
                         else f', cropped at the {_join(edges)} edges')
            clauses.append(text)
        if view is not None:
            value = view.typed_value()
            view_word = _VIEW_WORD.get(value.view_type, 'from the rendered viewpoint')
            side = (value.camera_side or '').strip()
            text = f'seen {view_word}'
            if side and side not in ('rear', 'front', 'profile'):
                text += f' on the anatomical {side.replace("anatomical ", "")} side'
            if value.view_angle_deg is not None:
                text += f', {degrees(value.view_angle_deg, 0)} from the body axis'
            clauses.append(text)
        if depth is not None:
            value = depth.typed_value()
            clauses.append(f'in the {value.band} at {metres(value.centre_m)} from the camera')
        if view is not None and view.typed_value().body_screen_direction:
            phrase = BODY_PHRASES.get(view.typed_value().body_screen_direction)
            if phrase:
                clauses.append('the body running ' + phrase)
        if occlusion is not None:
            value = occlusion.typed_value()
            names = [entity_map[item].label for item in value.occluder_ids
                     if item in entity_map and _latin(entity_map[item].label)]
            text = ''
            if names:
                text = f'partly hidden behind the {_join(sorted(names))}'
            if value.visible_fraction_pct is not None:
                fraction = percent(value.visible_fraction_pct, 1)
                text = (text + f', with {fraction} of the body visible') if text \
                    else f'{fraction} of the body is visible'
            if text:
                clauses.append(text)
        if subject.entity_id in shot.approximate_ids:
            clauses.insert(0, 'visible through the proxy geometry')
        body = '; '.join(item for item in clauses if item)
        visible.append(_sentence(f'{identity} is {body}' if body else f'{identity} is in frame'))
    parts = [' '.join(visible)] if visible else ['No character is visible in this shot.']
    if absent:
        parts.append(_sentence('Present in the take but not visible here: ' +
                               _join(f'{subject.label}, {reason}'
                                     for subject, reason in absent)))
    return ' '.join(parts), tuple(fact.fact_id for fact in facts)


# --- composition --------------------------------------------------------------------------------------------------


def _composition_text(packet, registry, shot, notes) -> tuple[str, tuple[str, ...]]:
    facts = tuple(fact for fact in registry.in_shot(shot.shot_id)
                  if fact.predicate in (Predicate.SCREEN_BOUNDS, Predicate.DEPTH,
                                        Predicate.OCCLUSION, Predicate.CROP,
                                        Predicate.SCREEN_AXIS, Predicate.VISIBILITY,
                                        Predicate.PROJECTED_BOUNDS))
    entity_map = registry.entity_map()
    characters = {subject.entity_id for subject in packet.subjects}
    indexes = {}
    for predicate in (Predicate.SCREEN_BOUNDS, Predicate.DEPTH, Predicate.OCCLUSION,
                      Predicate.CROP, Predicate.SCREEN_AXIS, Predicate.VISIBILITY):
        indexes[predicate] = {fact.subject_id: fact for fact in facts
                              if fact.predicate == predicate}
    parts = []
    visible = []
    approximated = []
    for entity_id, bound in sorted(indexes[Predicate.SCREEN_BOUNDS].items()):
        if entity_id in characters:
            continue
        entity = entity_map.get(entity_id)
        if entity is None:
            continue
        value = bound.typed_value()
        if value.visible_area_pct is not None and float(value.visible_area_pct) < 1.0:
            continue
        if (float(value.x_max) - float(value.x_min)) * 100 < 1.0:
            continue
        depth = indexes[Predicate.DEPTH].get(entity_id)
        text = f'{_display(entity, notes)}{_picture_tag(entity)} runs from ' \
               f'{percent(value.x_min * 100)} to {percent(value.x_max * 100)} across'
        vertical = {'top': 'the upper frame', 'bottom': 'the lower frame',
                    'centre': 'the middle of the frame', 'center': 'the middle of the frame'}
        text += f' in {vertical.get(value.region_vertical, "the frame")}'
        if depth is not None:
            value_depth = depth.typed_value()
            if value_depth.near_m is not None and value_depth.far_m is not None and \
                    value_depth.near_m != value_depth.far_m:
                text += (f', its visible surface {metres(value_depth.near_m)}–'
                         f'{metres(value_depth.far_m)} from the camera')
            else:
                text += f' at {metres(value_depth.centre_m)} from the camera'
        if value.bounds_type == 'visible':
            visible.append(text)
        else:
            approx = text + ', its exact silhouette not resolved'
            approximated.append(approx)
    if visible:
        parts.append(_sentence('In frame: ' + _join(sorted(visible))))
    if approximated:
        parts.append(_sentence('Seen through approximate geometry: ' +
                               _join(sorted(approximated))))
    between = []
    for entity_id, fact in sorted(indexes[Predicate.OCCLUSION].items()):
        value = fact.typed_value()
        target = entity_map.get(entity_id)
        if target is None or entity_id in characters:
            continue
        names = [entity_map[item].label for item in value.occluder_ids
                 if item in entity_map and _latin(entity_map[item].label)]
        if names:
            between.append(f'{_display(target, notes)} is partly hidden behind '
                           f'{_join(sorted(names))}')
    if between:
        parts.append(_sentence('Occlusion: ' + _join(between)))
    axis = next(((entity_id, fact) for entity_id, fact in sorted(indexes[Predicate.SCREEN_AXIS].items())
                 if entity_id not in characters), None)
    if axis is not None:
        entity_id, fact = axis
        value = fact.typed_value()
        entity = entity_map.get(entity_id)
        if not value.entirely_off_frame:
            orientation = {'diagonal': 'diagonally', 'horizontal': 'horizontally',
                           'vertical': 'vertically'}.get(value.orientation, value.orientation)
            parts.append(_sentence(
                f'The top axis of the {_display(entity, notes)} projects {orientation} in '
                f'the frame and {value.depth_direction.replace("_", " ")} from the camera'))
    reference = [entity_map[item].label for item, fact in indexes[Predicate.VISIBILITY].items()
                 if fact.typed_value().category == 'P' and item in entity_map]
    if reference:
        parts.append(_sentence('A reference plane marks ' + _join(sorted(reference))))
    if not parts:
        parts.append('No composition detail is resolved for this shot.')
    return ' '.join(parts), tuple(fact.fact_id for fact in facts)


# --- speech -------------------------------------------------------------------------------------------------------


def _speech_text(packet, record) -> str:
    speaker = _identity(packet, record.actor_id)
    targets = record.addressee_ids or ((record.addressee,) if record.addressee else ())
    labels = {subject.entity_id: subject.label for subject in packet.subjects}
    addressee = ', '.join(labels[target] for target in targets)
    text = f'{speaker} says'
    if addressee:
        text += f' to {addressee}'
    text += (f' in {record.language}, from {format_seconds(record.start_s)} to '
             f'{format_seconds(record.end_s)} s: '
             f'<d>[{record.language}] {record.text}</d>')
    return text


# --- packet assembly ----------------------------------------------------------------------------------------------


def _record_owner(record) -> str:
    if hasattr(record, 'kind'):
        if record.kind in ('CAMERA', 'CAMERA_KEYFRAMES'):
            return 'CAMERA'
        if record.kind == 'CAST':
            return 'CAST'
        return 'COMPOSITION'
    if 'pos=' in record.text:
        return 'CAMERA'
    if '| <Subject ' in record.text:
        return 'CAST'
    return 'COMPOSITION'


def _shot_records(card, shot_id) -> dict[str, list[str]]:
    groups = {'CAMERA': [], 'CAST': [], 'COMPOSITION': []}
    for record in card.records:
        if record.shot_id != shot_id:
            continue
        groups.setdefault(_record_owner(record), []).append(record.record_id)
    return groups


def _section_records(card, section) -> list[str]:
    return [record.record_id for record in card.records if record.section == section]


def build_protected_packet(registry, card, packet, rcs_text: str) -> PlaceholderPacket:
    """Freeze the protected fragments from already resolved data."""
    from .delivery_guard import _environment_bindings, _placeholder_references
    if sha256_text(rcs_text) != packet.rcs_sha256:
        raise PlaceholderError('the RCS text changed between parsing and packet construction')
    notes: set[str] = set()
    fragments: list[ProtectedFragment] = []

    layout_text, layout_facts = _world_layout(packet, registry, notes)
    owners = [{'entity_id': entity.source_id, 'label': entity.label, 'kind': entity.kind,
               'picture': entity.picture, 'description': entity.description}
              for entity in registry.entities if entity.kind == 'placeholder' and entity.picture is not None]
    references = tuple(_placeholder_references({'transport': {}, 'reference_owners': owners}))
    if references:
        layout_text += ' ' + ' '.join(references)
    if getattr(card, 'structured', False):
        from ..semantic_v2.prompt_contract import build_prompt_contract
        semantic = build_prompt_contract(registry, card)
        staging_text = ' '.join(item.requirement for item in semantic.obligations
                                if item.shot_id is None and item.category == 'STAGING')
        staging_text = _annotate_labels(staging_text, packet)
    else:
        staging_text = _staging_text(packet)
    if not staging_text:
        staging_text = 'No character staging is resolved for this take.'
    fragments.append(_fragment(WORLD_LAYOUT, 'WORLD', None,
                               tuple(subject.entity_id for subject in packet.subjects),
                               layout_facts, _section_records(card, 'WORLD LAYOUT'), layout_text))
    fragments.append(_fragment(WORLD_STAGING, 'WORLD', None,
                               tuple(subject.entity_id for subject in packet.subjects),
                               _staging_facts(registry),
                               _section_records(card, 'CHARACTER STAGING'), staging_text))

    for shot in packet.shots:
        groups = _shot_records(card, shot.shot_id)
        camera_text, camera_facts = _camera_text(packet, registry, shot, notes)
        cast_text, cast_facts = _cast_text(packet, registry, shot, notes)
        composition_text, composition_facts = _composition_text(packet, registry, shot, notes)
        bindings = _environment_bindings(registry, shot.shot_id)
        if bindings:
            composition_text += ' ' + ' '.join(item['sentence'] for item in bindings)
            composition_facts = tuple(dict.fromkeys((*composition_facts,
                                      *(fact_id for item in bindings for fact_id in item['fact_ids']))))
        number = f'{shot.shot_number:02d}'
        fragments.append(_fragment(f'{{{{SD:SHOT_{number}:CAMERA}}}}', 'SHOT', shot.shot_id,
                                   (), camera_facts, groups.get('CAMERA', []), camera_text))
        fragments.append(_fragment(f'{{{{SD:SHOT_{number}:CAST}}}}', 'SHOT', shot.shot_id,
                                   tuple(shot.visible_ids) + tuple(shot.approximate_ids),
                                   cast_facts, groups.get('CAST', []), cast_text))
        fragments.append(_fragment(f'{{{{SD:SHOT_{number}:COMPOSITION}}}}', 'SHOT',
                                   shot.shot_id, tuple(shot.object_ids), composition_facts,
                                   groups.get('COMPOSITION', []), composition_text))

    for index, record in enumerate(packet.speech, 1):
        fragments.append(_fragment(f'{{{{SD:SPEECH:A{index}}}}}', 'SPEECH', None,
                                   (record.actor_id,) +
                                   (record.addressee_ids or ((record.addressee,) if record.addressee else ())),
                                   (), (), _speech_text(packet, record)))

    covered = {fact_id for fragment in fragments for fact_id in fragment.fact_ids}
    unprotected = Counter(fact.predicate.value for fact in registry.facts
                          if fact.fact_id not in covered)
    coverage = (
        ('fragments', len(fragments)),
        ('required_fragments', sum(1 for fragment in fragments if fragment.required)),
        ('speech_fragments', len(packet.speech)),
        ('facts_total', len(registry.facts)),
        ('facts_protected', len(covered)),
        ('records_total', len(card.records)),
        ('records_protected', sum(1 for fragment in fragments if fragment.record_ids)),
    ) + tuple((f'unprotected_{name}', count) for name, count in sorted(unprotected.items()))
    limitations = list(_limitations(registry, packet))
    diagnostics = tuple(packet.diagnostics) + tuple(registry.diagnostics)

    return PlaceholderPacket(
        schema=PLACEHOLDER_PACKET_SCHEMA,
        version=PLACEHOLDER_VERSION,
        rcs_version=card.version,
        rcs_sha256=packet.rcs_sha256,
        registry_sha256=packet.registry_sha256,
        title=card.title,
        duration_s=packet.duration_s,
        fps=packet.fps,
        aspect=packet.aspect,
        subjects=packet.subjects,
        environment_subject_number=packet.environment_subject_number,
        environment_text=packet.environment_text,
        environment_pictures=packet.environment_pictures,
        subject_definitions=_subject_definitions(packet),
        shots=tuple(PlaceholderShot(shot.shot_id, shot.shot_number, shot.start_s, shot.end_s,
                                    shot.first_frame, shot.last_frame)
                    for shot in packet.shots),
        speech=packet.speech,
        fragments=tuple(fragments),
        video_number=packet.video_number,
        diagnostics=diagnostics,
        coverage=coverage,
        limitations=tuple(sorted(notes) + limitations),
    )


def _fragment(token, section, shot_id, entity_ids, fact_ids, record_ids, text) -> ProtectedFragment:
    if not (text or '').strip():
        raise PlaceholderError(f'{token}: the protected fragment would be empty')
    entity_ids = tuple(dict.fromkeys(item for item in entity_ids if item))
    fact_ids = tuple(dict.fromkeys(item for item in fact_ids if item))
    record_ids = tuple(dict.fromkeys(item for item in record_ids if item))
    checksum = fragment_checksum(token, section, shot_id, entity_ids, fact_ids, record_ids, text)
    return ProtectedFragment(token, section, shot_id, entity_ids, fact_ids, record_ids, text,
                             True, checksum)


def _limitations(registry, packet) -> list[str]:
    """The known RCS v2.1 risks, stated where the protected data actually shows them."""
    found = []
    environment = set(packet.environment_pictures)
    character_pictures = {subject.picture_number for subject in packet.subjects
                          if subject.picture_number is not None}
    shared = sorted(environment & character_pictures)
    if shared:
        found.append('the RCS environment binding reuses Picture ' +
                     _join([str(item) for item in shared]) +
                     ' which is also a character appearance reference; the protected world '
                     'fragment does not treat those bindings as confirmed')
    uncounted = [fact for fact in registry.of(Predicate.SCREEN_AXIS)
                 if fact.typed_value().screen_direction is None]
    if uncounted:
        found.append(f'{len(uncounted)} projected furniture axes carry no resolved screen '
                     'direction; the protected composition does not invent one')
    bodies = registry.of(Predicate.IDENTITY)
    if bodies:
        found.append('visible body parts are not separate typed facts; the protected cast states '
                     'whole-entity visibility, occlusion and crop only')
    changes = registry.of(Predicate.VISIBILITY_CHANGE)
    if not changes and any(state != 'V' for shot in packet.shots
                           for _, state in shot.character_states):
        found.append('a character changes visibility without a resolved visibility-change '
                     'record; the protected cast states per-shot visibility only')
    if registry.of(Predicate.CAMERA):
        found.append('camera field of view is stored at whole degrees; the protected camera '
                     'quotes the stored value')
    return found


# --- draft --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PlaceholderDraft:
    schema: str
    packet_id: str
    summary: str
    retention_analysis: str
    world: str
    shots: tuple[tuple[str, str], ...]
    overall_soundscape: str
    non_diegetic_music: str

    def body_for(self, shot_id: str) -> str:
        for identifier, body in self.shots:
            if identifier == shot_id:
                return body
        return ''


_TOP_FIELDS = {'schema', 'packet_id', 'summary', 'retention_analysis', 'world', 'shots',
               'overall_soundscape', 'non_diegetic_music'}
_SHOT_FIELDS = {'shot_id', 'body'}


def _strip_fence(text: str) -> str:
    text = text.strip().lstrip('\ufeff')
    match = re.match(r'^```(?:json)?\s*\n(?P<body>.*?)\n?```\s*$', text, re.S | re.I)
    return match.group('body') if match else text


def parse_placeholder_draft(text: str) -> PlaceholderDraft:
    if not isinstance(text, str) or not text.strip():
        raise PlaceholderError('DIRECTOR_RESPONSE is empty')
    try:
        data = json.loads(_strip_fence(text))
    except (TypeError, json.JSONDecodeError) as exc:
        raise PlaceholderError('DIRECTOR_RESPONSE is not valid JSON') from exc
    if not isinstance(data, dict):
        raise PlaceholderError('DIRECTOR_RESPONSE must be a JSON object')
    unknown = set(data) - _TOP_FIELDS
    if unknown:
        raise PlaceholderError(f'the draft has unknown fields {sorted(unknown)}')
    if data.get('schema') != PLACEHOLDER_DRAFT_SCHEMA:
        raise PlaceholderError(f'unsupported draft schema {data.get("schema")!r}; expected '
                               f'{PLACEHOLDER_DRAFT_SCHEMA}')
    if not isinstance(data.get('packet_id'), str) or not data['packet_id']:
        raise PlaceholderError('the draft has no packet_id')
    for field in ('summary', 'retention_analysis', 'world', 'overall_soundscape'):
        if not isinstance(data.get(field), str) or not data[field].strip():
            raise PlaceholderError(f'the draft field {field!r} must be a non-empty string')
    music = data.get('non_diegetic_music')
    if music is None:
        music = 'N/A'
    if not isinstance(music, str) or not music.strip():
        raise PlaceholderError('the draft field non_diegetic_music must be a string or null')
    raw_shots = data.get('shots')
    if not isinstance(raw_shots, list):
        raise PlaceholderError('the draft field shots must be an array')
    shots = []
    for entry in raw_shots:
        if not isinstance(entry, dict) or set(entry) != _SHOT_FIELDS:
            raise PlaceholderError(f'every draft shot must carry exactly {sorted(_SHOT_FIELDS)}')
        if not isinstance(entry['shot_id'], str) or not isinstance(entry['body'], str):
            raise PlaceholderError('draft shot_id and body must be strings')
        shots.append((entry['shot_id'], entry['body']))
    return PlaceholderDraft(PLACEHOLDER_DRAFT_SCHEMA, data['packet_id'], data['summary'].strip(),
                            data['retention_analysis'].strip(), data['world'].strip(),
                            tuple(shots), data['overall_soundscape'].strip(), music.strip())


# --- validation ---------------------------------------------------------------------------------------------------


def _token_counts(text: str) -> Counter:
    return Counter('{{SD:' + match.group('body') + '}}' for match in _TOKENS.finditer(text))


def _draft_text_problems(text, packet, where, errors, spatial=True):
    if not text.strip():
        errors.append(f'{where}: text is empty')
        return
    if _STRAY.search(_TOKENS.sub('', text)):
        errors.append(f'{where}: unbalanced braces; a placeholder must be written exactly as '
                      'supplied')
    if _RECORD_ID.search(text):
        errors.append(f'{where}: text contains a record id')
    if _FACT_ID.search(text):
        errors.append(f'{where}: text contains a fact id')
    if 'LOCK' in text:
        errors.append(f'{where}: text contains the LOCK marker')
    if _REFERENCE.search(text):
        errors.append(f'{where}: text introduces a Picture, Subject or Video reference; those are '
                      'assigned programmatically')
    if _QUOTES.search(text):
        errors.append(f'{where}: text must not contain quoted dialogue')
    if any(f'{heading}:' in text.casefold() for heading in _HEADINGS_TEXT):
        errors.append(f'{where}: text contains an H3 section heading')
    if spatial:
        if _MEASUREMENT.search(text):
            errors.append(f'{where}: text states a measurement; measurements are protected')
        if _MOTION.search(text):
            errors.append(f'{where}: text moves or re-stations a character')
        if _BODY.search(text):
            errors.append(f'{where}: text changes body orientation')
        elif _TURNS_SIDE.search(text) and not _HEAD_OR_FACE.search(text):
            errors.append(f'{where}: text turns a body to a side')
        if _RELATIONS.search(text):
            errors.append(f'{where}: text introduces a spatial relation')
    lowered = ' '.join(re.findall(r"[A-Za-z']+", text.casefold()))
    for record in packet.speech:
        words = re.findall(r"[A-Za-z']+", str(record.text).casefold())
        if len(words) >= 3 and ' '.join(words) in lowered:
            errors.append(f'{where}: text reproduces authored dialogue')
            break
    for subject in packet.subjects:
        if re.search(r'(?<!\w)' + re.escape(subject.label) + r'(?!\w)', text, re.I):
            errors.append(f'{where}: text uses the character name {subject.label!r}; the '
                          'protected cast fragment carries identity')


def validate_placeholder_usage(packet: PlaceholderPacket, draft: PlaceholderDraft) -> tuple[str, ...]:
    """Structural token accounting. Returns the recovered placeholders, if any, or raises."""
    errors: list[str] = []
    expected_id = placeholder_packet_id(packet)
    if draft.packet_id != expected_id:
        errors.append('packet_id does not match the supplied DIRECTOR_PACKET')

    fragments = packet.fragment_map()
    shot_order = [shot.shot_id for shot in packet.shots]
    identifiers = [identifier for identifier, _ in draft.shots]
    if identifiers != shot_order:
        errors.append(f'the draft shots must be exactly {shot_order} in order; found '
                      f'{identifiers}')

    _draft_text_problems(draft.summary, packet, 'summary', errors, spatial=False)
    _draft_text_problems(draft.retention_analysis, packet, 'retention_analysis', errors,
                         spatial=False)
    _draft_text_problems(draft.overall_soundscape, packet, 'overall_soundscape', errors,
                         spatial=False)
    _draft_text_problems(draft.non_diegetic_music, packet, 'non_diegetic_music', errors,
                         spatial=False)
    _draft_text_problems(draft.world, packet, 'world', errors, spatial=False)
    for shot_id, body in draft.shots:
        _draft_text_problems(body, packet, shot_id, errors)

    counted: dict[str, int] = {}
    allowed: dict[str, set[str]] = {}
    for token in packet.world_tokens():
        allowed.setdefault('world', set()).add(token)
    for shot_id in shot_order:
        for token in packet.shot_tokens(shot_id):
            allowed.setdefault(shot_id, set()).add(token)
    for token in packet.speech_tokens():
        start = packet.speech_start_shot(token)
        if start is not None:
            allowed.setdefault(start, set()).add(token)

    containers = {'world': draft.world}
    containers.update({shot_id: body for shot_id, body in draft.shots})
    for container, text in containers.items():
        for token, count in _token_counts(text).items():
            if token not in fragments:
                errors.append(f'{container}: unknown placeholder {token}')
                continue
            if token not in allowed.get(container, set()):
                errors.append(f'{container}: placeholder {token} does not belong to this part of '
                              'the draft')
                continue
            counted[token] = counted.get(token, 0) + count
            if count > 1:
                errors.append(f'{container}: placeholder {token} appears {count} times; it is '
                              'placed exactly once')

    for token in packet.required_tokens():
        if counted.get(token):
            continue
        if token in packet.world_tokens():
            continue  # unambiguous canonical position: appended by expand_placeholders
        errors.append(f'required placeholder {token} is missing')

    if errors:
        raise PlaceholderError('DIRECTOR_RESPONSE rejected: ' + '; '.join(dict.fromkeys(errors)))
    return tuple(token for token in packet.world_tokens() if not counted.get(token))


# --- expansion ----------------------------------------------------------------------------------------------------


def _substitute(text: str, packet, scope: str) -> str:
    """One pass over the recognised tokens; no sequential global replacement."""
    fragments = packet.fragment_map()

    def replace(match):
        token = '{{SD:' + match.group('body') + '}}'
        fragment = fragments.get(token)
        if fragment is None:
            raise PlaceholderError(f'{scope}: unknown placeholder {token}')
        if fragment.section == 'WORLD' and scope != 'world':
            raise PlaceholderError(f'{scope}: {token} belongs to the world section')
        if fragment.section == 'SHOT' and fragment.shot_id != scope:
            raise PlaceholderError(f'{scope}: {token} belongs to {fragment.shot_id}')
        if fragment.section == 'SPEECH' and packet.speech_start_shot(token) != scope:
            raise PlaceholderError(f'{scope}: {token} belongs to the shot where the line starts')
        return fragment.text
    return _TOKENS.sub(replace, text)


def _continuation(packet, shot) -> str:
    lines = []
    for index, record in enumerate(packet.speech, 1):
        if record.start_s < shot.start_s and record.end_s > shot.start_s:
            speaker = None
            for subject in packet.subjects:
                if subject.entity_id == record.actor_id:
                    speaker = subject.label
            lines.append(_sentence(
                f'{speaker or "the speaker"} continues the {record.language} line A{index} to '
                f'{format_seconds(record.end_s)} s without repeating the words'))
    return ' '.join(lines)


def expand_placeholders(packet: PlaceholderPacket, draft: PlaceholderDraft,
                        recovered=()) -> tuple[str, tuple[str, ...]]:
    """Insert the canonical fragments and assemble the six H3 fields."""
    fragments = packet.fragment_map()
    notes = []
    world = draft.world
    for token in packet.world_tokens():
        if token in recovered:
            world = (world.rstrip() + ' ' + fragments[token].text).strip()
            notes.append(f'{token} was missing from the draft and was placed in its canonical '
                         'world position')
    world = _substitute(world, packet, 'world')

    blocks = []
    for shot in packet.shots:
        body = draft.body_for(shot.shot_id)
        body = _substitute(body, packet, shot.shot_id)
        continuation = _continuation(packet, shot)
        if continuation:
            body = (body.rstrip() + ' ' + continuation).strip()
        header = f'[Shot {shot.shot_number}]'
        blocks.append(f'{header}\n{body}')
    detailed = '[World] ' + world + '\n\n' + '\n\n'.join(blocks)

    sections = (
        ('subject_definitions', packet.subject_definitions),
        ('summary', draft.summary),
        ('retention_analysis', draft.retention_analysis),
        ('detailed_description', detailed),
        ('overall_soundscape', draft.overall_soundscape),
        ('non_diegetic_music', draft.non_diegetic_music or 'N/A'),
    )
    prompt = '\n\n'.join(f'{name}:\n{body}' for name, body in sections)
    failures = validate_expanded_prompt(packet, prompt)
    if failures:
        raise PlaceholderError('expanded prompt failed its protected check: ' +
                               '; '.join(failures))
    return prompt, tuple(notes)


def validate_expanded_prompt(packet: PlaceholderPacket, prompt: str) -> tuple[str, ...]:
    failures = []
    if _TOKENS.search(prompt) or _STRAY.search(prompt):
        failures.append('a placeholder survived into the final prompt')
    if _RECORD_ID.search(prompt):
        failures.append('a record id survived into the final prompt')
    if _FACT_ID.search(prompt):
        failures.append('a fact id survived into the final prompt')
    for marker in ('LOCK', 'SCREEN MAP', 'ENTITY REGISTRY', 'CONTEXT HEADER', 'RELATION GRAPH'):
        if marker in prompt:
            failures.append(f'the final prompt contains {marker!r}')
    for heading in HEADINGS:
        pattern = re.compile(rf'(?m)^{re.escape(heading)}:$')
        if len(pattern.findall(prompt)) != 1:
            failures.append(f'{heading}: must appear exactly once as a top-level field')
    expected = Counter(fragment.text for fragment in packet.fragments)
    for text, count in expected.items():
        if prompt.count(text) < count:
            failures.append(f'protected text appears {prompt.count(text)} times and must appear '
                            f'{count} times')
    tags = Counter(f'<d>[{record.language}] {record.text}</d>' for record in packet.speech)
    for tag, count in tags.items():
        if prompt.count(tag) != count:
            failures.append(f'exact dialogue must be written {count} times: '
                            f'{prompt.count(tag)} found')
    allowed_subjects = {subject.subject_number for subject in packet.subjects}
    allowed_pictures = ({subject.picture_number for subject in packet.subjects
                        if subject.picture_number is not None} |
                        set(packet.environment_pictures))
    for number in re.findall(r'<Subject\s+(\d+)>', prompt):
        if int(number) not in allowed_subjects | {packet.environment_subject_number}:
            failures.append(f'<Subject {number}> is not an assigned subject number')
    for number in re.findall(r'<Picture\s+(\d+)>', prompt):
        if int(number) not in allowed_pictures:
            failures.append(f'<Picture {number}> is not an assigned appearance reference')
    for subject in packet.subjects:
        line = (f'<Subject {subject.subject_number}> is {subject.label}')
        if line not in prompt:
            failures.append(f'<Subject {subject.subject_number}> does not define '
                            f'{subject.label!r} as supplied')
    return tuple(failures)


# --- diagnostics --------------------------------------------------------------------------------------------------


def coverage_report(packet: PlaceholderPacket) -> dict:
    counts = dict(packet.coverage)
    facts_total = counts.get('facts_total', 0)
    facts_protected = counts.get('facts_protected', 0)
    unprotected = {key[len('unprotected_'):]: value for key, value in counts.items()
                   if key.startswith('unprotected_')}
    return {
        'fragments': counts.get('fragments', len(packet.fragments)),
        'required_fragments': counts.get('required_fragments', len(packet.fragments)),
        'speech_fragments': counts.get('speech_fragments', len(packet.speech)),
        'facts_total': facts_total,
        'facts_protected': facts_protected,
        'facts_unprotected': max(facts_total - facts_protected, 0),
        'facts_coverage_pct': (round(100.0 * facts_protected / facts_total, 1)
                               if facts_total else 0.0),
        'unprotected_by_predicate': unprotected,
        'records_total': counts.get('records_total', 0),
        'records_with_fragment': counts.get('records_protected', 0),
        'tokens': [fragment.token for fragment in packet.fragments],
        'limitations': list(packet.limitations),
    }


def packet_trace(packet: PlaceholderPacket) -> list[dict]:
    return [{'token': fragment.token, 'section': fragment.section,
             'shot_id': fragment.shot_id, 'entity_ids': list(fragment.entity_ids),
             'fact_ids': list(fragment.fact_ids), 'record_ids': list(fragment.record_ids),
             'checksum': fragment.checksum} for fragment in packet.fragments]
