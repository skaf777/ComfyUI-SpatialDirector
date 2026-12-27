"""Resolved Cinematic Scene v2.1 — compact Context-IR.

One canonical record per resolved fact group, written once and addressable by
``record_id`` / ``fact_id`` / ``shot_id`` / ``entity_id``.

This module is a formatter plus an index. It reads the already resolved analysis, the
structured fact registry, the stored frame states and the shared V4 sections. It never
projects geometry, renders a frame, re-decides visibility or parses prose back into
geometry. ``PROMPT`` keeps its published V4 form; only ``RESOLVED_CINEMATIC_SCENE``
uses the compact representation.

Four identifier spaces stay separate and are never substituted for one another:

``CODE``
    the SymbolRegistry map code (``P1``, ``O4``, ``W3``).
``SUBJECT``
    the prompt subject number (``<Subject 1>``).
``PICTURE``
    the appearance reference (``<Picture 2>``).
``SOURCE_ID``
    the canonical entity identity in the source scene.

Nothing here is scene-specific.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass, fields, is_dataclass
from decimal import Decimal
from enum import Enum
import hashlib
import json
import math
import re

from .ascii_map import (build_symbol_registry, serialize_relation_graph,
                        serialize_registry, serialize_screen_map, serialize_world_map)
from .orientation import _link
from .semantic_v2.ontology import Predicate
from .spatial_facts import (_frame_states, _has_duplicate_ids, _peripheral_timeline,
                            _shot_furniture, _shot_interval, _staging_facts, _relationships,
                            _visible_parts, _wall_descriptors, _world_axes,
                            names_scope, pose_key)
from .text_numbers import number as _num, percent as _pct_text
from .unified_spatial_facts import (anatomical_footprint, anatomical_offset,
                                    architecture_relations, background_relations,
                                    directional_box_distance, footprint_position,
                                    opening_wall_candidates, wall_extent)

RCS_VERSION = '2.1'
CONTEXT_SCHEMA = 'rcs-context-ir/1'
PROTECTED_MARK = 'LOCK'

DIRECT = 'DIRECT'
EQUIVALENT = 'EQUIVALENT'
DUPLICATE = 'DUPLICATE'
UNAVAILABLE = 'UNAVAILABLE'
UNRESOLVED = 'UNRESOLVED'
NOT_MAPPED = 'NOT_MAPPED'

_VISIBILITY_WORD = {'V': 'raster', 'P': 'reference', 'E': 'peripheral', 'H': 'occluded',
                    'B': 'behind_camera', 'O': 'outside_view', 'U': 'unresolved',
                    'N': 'absent'}
_SCREEN_WORD = {'screen-left': 'screen_left', 'screen-right': 'screen_right',
                'toward camera': 'toward_camera', 'away from camera': 'away_from_camera'}
_SIDE_WORD = {'left': 'anatomical_left', 'right': 'anatomical_right',
              'behind': 'rear', 'the front': 'front', 'front': 'front'}
_VIEW_WORD = {'front': 'frontal', 'front three-quarter': 'front_three_quarter',
              'profile': 'profile', 'rear three-quarter': 'rear_three_quarter',
              'rear': 'rear'}
_PART_ORDER = ('head', 'neck and shoulders', 'chest', 'abdomen and waist', 'pelvis',
               'thighs', 'knees', 'lower legs', 'feet')
_PART_CODE = {'head': 'HEAD', 'neck and shoulders': 'NECK_SHOULDERS', 'chest': 'CHEST',
              'abdomen and waist': 'ABDOMEN_WAIST', 'pelvis': 'PELVIS', 'thighs': 'THIGHS',
              'knees': 'KNEES', 'lower legs': 'LOWER_LEGS', 'feet': 'FEET'}


# --- record index ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextRecord:
    """An addressable representation of already resolved data.

    It is an index over existing facts and measurements, never a second fact registry
    and never a new geometry store.
    """

    record_id: str
    section: str
    entity_ids: tuple[str, ...]
    shot_id: str | None
    fact_ids: tuple[str, ...]
    protected: bool
    payload: object = None
    kind: str = ''
    status: str = DIRECT


class _Index:
    """Assigns deterministic record ids and tracks which facts each record expresses."""

    def __init__(self):
        self.records: list[ContextRecord] = []
        self.status: dict[str, str] = {}
        self.lines: OrderedDict[str, list[str]] = OrderedDict()
        self._count = 0

    def text(self, section):
        return self.lines.setdefault(section, [])

    def note(self, section, line):
        """A section line that carries no addressable record."""
        self.lines.setdefault(section, []).append(line)

    def add(self, section, body, *, entity_ids=(), shot_id=None, fact_ids=(),
            protected=True, payload=None, status=DIRECT, mark='prefix', label=None, kind=''):
        self._count += 1
        record_id = f'R{self._count:03d}'
        fact_ids = tuple(dict.fromkeys(str(item) for item in fact_ids if item))
        for fact_id in fact_ids:
            self.status.setdefault(fact_id, status)
        self.records.append(ContextRecord(record_id, section, tuple(entity_ids), shot_id,
                                          fact_ids, protected,
                                          payload if payload is not None else {'fact_ids': fact_ids}, kind, status))
        suffix = f' {PROTECTED_MARK}' if protected else ''
        body = body.rstrip(' |')
        if fact_ids:
            # The exact fact list is written with the record itself: a consumer must never
            # reconstruct provenance by matching a name, a category or a shot number.
            body = f'{body} | F=' + ','.join(fact_ids)
        if mark == 'prefix':
            text = f'{record_id}{suffix} | {body}'
        else:
            text = f'{body} | {record_id}{suffix}'
        if label:
            text = f'{label}: {text}'
        self.lines.setdefault(section, []).append(text.rstrip(' |'))
        return record_id


# --- numeric text ----------------------------------------------------------------------------------------------


def _m(value, digits=2):
    return _num(value, digits)


def _pct(value, digits=0):
    return _pct_text(value, digits)


def _pair(first, second, digits=2):
    return f'{_num(first, digits)}–{_num(second, digits)}'


def _clock(value):
    return f'{Decimal(value):.3f}'


def _precise(value):
    """Authored time at its own precision: never coarser than the source quote."""
    value = Decimal(value)
    return f'{value:.{max(3, -value.as_tuple().exponent)}f}'


def _vector(values, digits=3):
    return ','.join(_num(item, digits) for item in values)


_COMPASS = ('north', 'south', 'east', 'west')


def _direction_word(value, cardinal):
    """A compass word where the resolved vector is cardinal, the raw token otherwise."""
    if not value:
        return 'unresolved'
    text = str(value).strip().lower().replace('world', '').strip()
    for name in _COMPASS:
        if name in text:
            return name
    if text.startswith('+') or text.startswith('-'):
        axis = text[-1].upper()
        sign = text[0]
        field = ('positive_' if sign == '+' else 'negative_') + ('x' if axis == 'X' else 'z')
        name = (cardinal or {}).get(field)
        if name:
            return name.replace(' ', '_')
        return sign + axis
    return text.replace(' ', '_').replace('-', '_') or 'unresolved'


def _picture_tag(entity):
    label = _picture_label(entity)
    return label if label == 'Picture unassigned' else '<' + label + '>'


def _picture_label(entity):
    value = getattr(entity, 'picture', None)
    if value is None:
        return 'Picture unassigned'
    found = re.search(r'(\d+)', str(value))
    return f'Picture {found.group(1)}' if found else 'Picture unassigned'


def _bbox(bounds, digits=0):
    if not bounds:
        return None
    return (f'X{_pct(bounds[0] * 100, digits)}–{_pct(bounds[2] * 100, digits)},'
            f'Y{_pct(bounds[1] * 100, digits)}–{_pct(bounds[3] * 100, digits)}')


def _join(fields):
    return ' | '.join(str(item) for item in fields if item not in (None, '', (), []))


def _state_word(state):
    return _VISIBILITY_WORD.get(state.get('category'), str(state.get('category')))


def _canonical(payload):
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def _context_digest(payload):
    """sha256 of the normalised Context-IR; the hash field itself is never an input."""
    body = dict(payload)
    body.pop('context_sha256', None)
    return hashlib.sha256(_canonical(body).encode('utf-8')).hexdigest()


def _surface(state):
    surface = state.get('surface_depth') or {}
    if surface.get('near_m') is None or surface.get('far_m') is None:
        return None
    return _pair(surface['near_m'], surface['far_m'])


def _occluders(state, symbols):
    ids = [item for item in (state.get('occluders') or ()) if item]
    if not ids:
        return None
    codes = ','.join(symbols.code(item) or item for item in ids[:4])
    if len(ids) > 4:
        codes += ',…'
    fraction = state.get('visible_fraction')
    return f'{codes}({_pct(fraction)}% visible)' if fraction is not None else codes


def _parts(state):
    coverage = (state.get('raw') or {}).get('body_coverage')
    if not coverage:
        return None
    visible, clipped, hidden, outside, unresolved = _visible_parts(coverage)
    groups = []
    for label, items in (('', visible), ('+edge', clipped), ('-hidden', hidden),
                         ('-outside', outside), ('?', unresolved)):
        if items:
            codes = ','.join(_PART_CODE.get(item, item.upper().replace(' ', '_'))
                             for item in items)
            groups.append(f'{codes}{label}' if label else codes)
    return ';'.join(groups) if groups else None


def _zone_text(zones):
    return ','.join(zones)


# --- shared scene context --------------------------------------------------------------------------------------


@dataclass
class _Scene:
    """Everything the compact sections read; resolved once per export."""

    prep: object
    analysis: object
    compact: dict
    peripheral: dict
    spatial_context: object
    ids: set
    entities: dict
    names: dict
    symbols: object
    cardinal: dict
    edits: dict
    views: dict
    report_object_occlusion: bool
    peripheral_enabled: bool
    raws: tuple
    registry_snapshot: dict
    _relations: object = None

    def relations(self):
        if self._relations is None:
            self._relations = _relationships(self.analysis, self.ids, self.names,
                                             self.entities)
        return self._relations

    @property
    def registry(self):
        return self.prep.registry

    def code(self, key):
        return self.symbols.code(key) if key is not None else '-'

    def name(self, key):
        return self.names.get(key, key) if key is not None else '-'

    def entity(self, key):
        return self.entities.get(key)

    def shot_facts(self, shot_id):
        return tuple(fact for fact in self.registry.facts if fact.shot_id == shot_id)

    def take_facts(self, predicate):
        return tuple(fact for fact in self.registry.facts if fact.predicate == predicate)

    def facts_about(self, subject_id, predicate=None):
        return tuple(fact for fact in self.registry.facts
                     if fact.subject_id == subject_id
                     and (predicate is None or fact.predicate == predicate))


# --- reference manifest ----------------------------------------------------------------------------------------


def _manifest(scene, index):
    registry = scene.registry
    prep = scene.prep
    section = 'REFERENCE MANIFEST'
    index.note(section, 'BINDING | SOURCE_ID | CODE | NAME | SUBJECT | PICTURE | PROXY | '
                        'APPEARANCE_REF | STATUS')
    colors = {}
    try:
        from .compiler import rendered_edit
        colors = {item['char_id']: item['color_name']
                  for item in rendered_edit(scene.analysis)['proxy_map']}
    except (KeyError, TypeError, ValueError, AttributeError):
        colors = {}
    for entity in prep.characters:
        ref = next((fact for fact in scene.facts_about(entity.source_id, Predicate.REFERENCE)), None)
        proxy = ref.typed_value().proxy_color if ref else None
        proxy = proxy or colors.get(entity.source_id)
        picture = f'Picture {entity.picture}' if entity.picture is not None else 'unassigned'
        appearance = ('IDENTITY:' + entity.source_id
                      if entity.source_id in prep.appearances else 'unassigned')
        index.add(section,
                  _join(['CHARACTER', entity.source_id, scene.code(entity.source_id),
                         entity.label, f'S{prep.numbers[entity.source_id]}', picture,
                         proxy or '-', appearance,
                         'declared' if entity.picture is not None else 'unassigned']),
                  entity_ids=(entity.source_id,), kind='CHARACTER',
                  payload={'subject_number': prep.numbers[entity.source_id],
                           'picture_number': entity.picture, 'proxy': proxy,
                           'appearance_source': appearance},
                  fact_ids=tuple(fact.fact_id for fact in registry.facts
                                 if fact.subject_id == entity.source_id
                                 and fact.predicate in (Predicate.IDENTITY, Predicate.REFERENCE)))
    for entity in registry.entities:
        if entity.is_character or entity.picture is None:
            continue
        index.add(section,
                  _join(['OBJECT', entity.source_id, scene.code(entity.source_id),
                         entity.label, '-', f'Picture {entity.picture}', '-',
                         'ENTITY_REGISTRY', 'declared']),
                  entity_ids=(entity.source_id,), kind='OBJECT',
                  payload={'picture_number': entity.picture},
                  fact_ids=tuple(fact.fact_id for fact in scene.facts_about(entity.source_id,
                                                                           Predicate.REFERENCE)))
    environment_pictures = sorted({int(item) for item in
                                   re.findall(r'<Picture\s+(\d+)>', prep.scene)})
    if environment_pictures:
        index.note(section, _join(['ENVIRONMENT', 'environment', '-', prep.title,
                                   f'S{len(prep.characters) + 1}',
                                   ', '.join(f'Picture {item}' for item in environment_pictures),
                                   '-', 'AUTHOR:SCENE LOCK', 'declared']))
    if prep.video.get('number'):
        index.note(section, _join(['VIDEO', 'video', 'C', 'resolved previs', '-',
                                   f'<Video {prep.video["number"]}>', '-',
                                   'RENDER:PREVIS', 'declared']))
    else:
        index.note(section, 'VIDEO | unassigned | no reference video number is supplied')
    if prep.audio.get('number'):
        speaker = next((entity for entity in prep.characters
                        if entity.source_id == prep.audio.get('speaker_id')), None)
        index.note(section, _join(['AUDIO', 'audio', scene.code(speaker.source_id) if speaker else '-',
                                   'voice_timbre',
                                   f'S{prep.numbers[speaker.source_id]}' if speaker else '-',
                                   f'<Audio {prep.audio["number"]}>', '-',
                                   prep.audio.get('voice_id') or 'declared', 'declared']))
    else:
        index.note(section, 'AUDIO | unassigned | no reference audio number is supplied')
    missing = [entity.label for entity in prep.characters if entity.picture is None]
    if missing:
        index.note(section, 'NO_PICTURE | ' + ', '.join(missing)
                   + ' | appearance has no declared picture binding')
    index.note(section, 'TRANSPORT | declared bindings above are the authoritative assignment for '
                        'this export; the node supplies no verified multimodal transport order, so '
                        'none is asserted.')


# --- world layout ----------------------------------------------------------------------------------------------


def _world_layout(scene, index):
    section = 'WORLD LAYOUT'
    cardinal, axes_text = _world_axes(scene.analysis)
    relations = scene.relations()
    walls = sorted(relations['walls'], key=lambda item: scene.code(item.key))
    descriptors = _wall_descriptors(walls, cardinal)
    index.note(section, 'AXES | ' + axes_text)
    extent = wall_extent(walls)
    if extent:
        value = extent.value
        index.note(section, f'MAPPED_EXTENT | X {_m(value["x_min"])}..{_m(value["x_max"])} m | '
                            f'Z {_m(value["z_min"])}..{_m(value["z_max"])} m | mapped walls only; '
                            'not a room-area claim')
    index.note(section, 'PLACEMENT | above/inside describe bounding volumes, not proven contact or '
                        'containment; wall proximity is geometric, not an authored attachment')
    if _has_duplicate_ids(scene.analysis):
        index.note(section, 'WARNING | duplicate source IDs prevent unambiguous identity')
    for wall in walls:
        data = descriptors[wall.key]
        picture = f'Picture {wall.picture}' if wall.picture else None
        index.add(section,
                  _join(['WALL', scene.code(wall.key),
                         _normal_axis(data['orientation'], scene.cardinal),
                         data['role'].replace(' ', '_'),
                         picture.replace('<', '').replace('>', '') if picture else '-']),
                  entity_ids=(wall.key,), kind='WALL',
                  payload={'orientation': data['orientation'], 'role': data['role'],
                           'picture': wall.picture},
                  fact_ids=tuple(fact.fact_id for fact in scene.facts_about(wall.key)
                                 if fact.predicate in (Predicate.POSITION, Predicate.ORIENTATION)))
    topology = []
    topology_data = []
    by_id = {wall.key: wall for wall in walls}
    for fact in architecture_relations(walls, descriptors):
        topology_data.append({'relation': fact.relation, 'participants': fact.participants,
                              'value': fact.value})
        codes = [scene.code(key) for key in fact.participants]
        if fact.relation == 'parallel wall axes':
            topology.append('PARALLEL(' + ','.join(codes) + ')')
        elif fact.relation == 'perpendicular wall axes':
            topology.append(f'PERPENDICULAR({",".join(codes)},{_num(fact.value, 0)}deg)')
        elif fact.relation == 'nearest wall footprint gap':
            topology.append(f'WALL_GAP({",".join(codes)},{_m(fact.value)})')
        elif fact.relation == 'short wall nearest boundaries':
            topology.append(f'SHORT_WALL({codes[0]},near={",".join(codes[1:])},'
                            f'gap={_m(fact.value["distance_m"])})')
    if topology:
        index.add(section, ' | '.join(topology), entity_ids=tuple(by_id), protected=True,
                  fact_ids=[fact.fact_id for fact in scene.registry.facts
                            if fact.predicate == Predicate.ALIGNMENT],
                  payload={'relations': topology_data}, kind='ARCHITECTURE_RELATIONS')
    for opening in (entity for entity in scene.entities.values()
                    if entity.key in scene.ids and entity.kind == 'opening'):
        for wall_key, distance in opening_wall_candidates(opening, walls).value:
            index.add(section,
                      _join(['OPENING_IN_WALL', scene.code(opening.key),
                             scene.code(wall_key), f'gap={_m(distance)}',
                             'bounding geometry, not a proven cut']),
                      entity_ids=(opening.key, wall_key), kind='OPENING_IN_WALL',
                      payload={'distance_m': distance},
                      fact_ids=[fact.fact_id for fact in scene.registry.facts
                                if fact.subject_id == opening.key
                                and fact.predicate == Predicate.RELATIVE_POSITION])
    for key, wall in sorted(relations['wall_of'].items(), key=lambda item: scene.code(item[0])):
        if key not in scene.ids or wall not in scene.entities:
            continue
        entity = scene.entities[key]
        if entity.is_character:
            continue
        contact = next((fact for fact in scene.facts_about(key, Predicate.CONTACT)
                        if fact.object_id == wall), None)
        index.add(section,
                  _join(['NEAR_WALL', scene.code(key), scene.code(wall),
                         f'gap={_m(relations["wall_gap"].get(key))}',
                         'contact=plan_footprints' if contact else None]),
                  entity_ids=(key, wall), kind='NEAR_WALL',
                  payload={'gap_m': relations['wall_gap'].get(key), 'contact': bool(contact)},
                  fact_ids=[fact.fact_id for fact in scene.facts_about(key)
                            if fact.predicate == Predicate.RELATIVE_POSITION]
                  + ([contact.fact_id] if contact else []))
    # One placement record per entity with a resolved geometric parent.
    for key, (parent_key, kind) in sorted(relations['primary'].items(),
                                          key=lambda item: scene.code(item[0])):
        if key not in scene.ids or parent_key not in scene.entities:
            continue
        parent = scene.entities[parent_key]
        child = scene.entities.get(key)
        if child is None or child.is_character:
            continue
        fields = ['PLACEMENT', scene.code(key), kind, scene.code(parent_key)]
        data = next((value for owner, value in relations['above'].get(key, ())
                     if owner.key == parent_key), None) if kind == 'above' else None
        if data:
            cross = data['cross_offset_m']
            cross_text = ('centreline' if abs(cross) < .02 else
                          f'{_m(abs(cross))}{"toward_" + _axis_letter(parent.forward, cardinal) if cross >= 0 else "away_" + _axis_letter(parent.forward, cardinal)}')
            fields.append(f'u={_pct(data["u_from_negative_end"] * 100, 1)}')
            fields.append(f'cross={cross_text}')
        index.add(section, _join(fields), entity_ids=(key, parent_key), kind='PLACEMENT',
                  payload={'relation': kind, 'placement': data},
                  fact_ids=[fact.fact_id for fact in scene.registry.facts
                            if (fact.subject_id == key and fact.object_id == parent_key
                                and fact.predicate in (Predicate.SUPPORT, Predicate.CONTAINMENT,
                                                       Predicate.ATTACHMENT, Predicate.CONTACT))])
    # Adjacent equipment centre distances, not a full matrix.
    parents = {}
    for key, (parent_key, kind) in relations['primary'].items():
        if kind == 'above':
            parents.setdefault(parent_key, []).append(key)

    def along(key, parent_key):
        data = next((value for owner, value in relations['above'].get(key, ())
                     if owner.key == parent_key), None)
        return (data['u_from_negative_end'] if data else 0.0, scene.code(key))

    for parent_key, children in sorted(parents.items(), key=lambda item: scene.code(item[0])):
        if parent_key not in scene.entities or len(children) < 2:
            continue
        ordered = sorted((key for key in children if key in scene.entities),
                         key=lambda key: along(key, parent_key))
        if len(ordered) < 2:
            continue
        pairs = []
        distances = []
        for first, second in zip(ordered, ordered[1:]):
            centre = _link(scene.entities[first], {'state': 'behind'}, scene.entities[second],
                           {'state': 'behind'}, 'start of take')
            pairs.append(f'{scene.code(first)}>{scene.code(second)} '
                         f'{_m(centre["character_distance_m"])}')
            distances.append({'first_id': first, 'second_id': second,
                              'distance_m': centre['character_distance_m']})
        index.add(section,
                  _join(['ADJACENT_CENTRES', scene.code(parent_key),
                         ';'.join(pairs), 'centre to centre']),
                  entity_ids=(parent_key, *ordered), kind='ADJACENT_CENTRES',
                  payload={'pairs': distances},
                  fact_ids=[fact.fact_id for fact in scene.registry.facts
                            if fact.predicate == Predicate.DISTANCE
                            and fact.subject_id in ordered], status=EQUIVALENT)
    for key, (kind, candidates) in sorted(relations['ambiguous'].items(),
                                          key=lambda item: scene.code(item[0])):
        if key not in scene.ids:
            continue
        index.add(section,
                  _join(['AMBIGUOUS_PARENT', scene.code(key), kind,
                         ','.join(scene.code(item) for item in candidates),
                         'no parent selected']),
                  entity_ids=(key, *candidates), protected=False, kind='AMBIGUOUS_PARENT',
                  payload={'relation': kind, 'candidates': candidates},
                  fact_ids=[fact.fact_id for fact in scene.facts_about(key)
                            if fact.predicate in (Predicate.SUPPORT, Predicate.CONTAINMENT)],
                  status=UNRESOLVED)
    unresolved = [entity.key for entity in scene.entities.values()
                  if entity.key in scene.ids and not _has_geometry(entity)]
    for _kind, _raw, key in prep_registered(scene):
        if not key or key in scene.entities or key not in scene.ids:
            continue
        if key not in unresolved:
            unresolved.append(key)
    for key in sorted(set(unresolved), key=scene.code):
        index.add(section,
                  _join(['UNRESOLVED_GEOMETRY', scene.code(key),
                         'position and size are not usable for visibility']),
                  entity_ids=(key,), protected=False, payload={'reason': 'no geometry'}, kind='UNRESOLVED_GEOMETRY',
                  fact_ids=[fact.fact_id for fact in scene.facts_about(key)
                            if fact.predicate in (Predicate.POSITION, Predicate.IDENTITY)],
                  status=UNRESOLVED)
    wall_pairs = {(key, wall) for key, wall in relations['wall_of'].items()}
    for fact in (item for item in scene.registry.facts if item.predicate == Predicate.CONTACT):
        value = fact.typed_value()
        if (fact.subject_id, value.target_id) in wall_pairs:
            index.status[fact.fact_id] = EQUIVALENT
            continue
        index.add(section,
                  _join(['CONTACT', scene.code(fact.subject_id), scene.code(value.target_id),
                         value.relation]),
                  entity_ids=(fact.subject_id, value.target_id), fact_ids=(fact.fact_id,), kind='CONTACT')
    attachments = [fact for fact in scene.registry.facts
                   if fact.predicate == Predicate.ATTACHMENT]
    for fact in attachments:
        value = fact.typed_value()
        index.add(section,
                  _join(['ATTACHMENT', scene.code(fact.subject_id), scene.code(value.parent_id),
                         value.relation, value.evidence]),
                  entity_ids=(fact.subject_id, value.parent_id), fact_ids=(fact.fact_id,), kind='ATTACHMENT')
    grouped_distances = OrderedDict()
    for fact in scene.registry.facts:
        if fact.predicate != Predicate.DISTANCE or fact.shot_id is not None:
            continue
        if fact.fact_id in index.status:
            continue
        if fact.typed_value().measurement in ('footprint_gap', 'nearby_wall_gap'):
            index.status[fact.fact_id] = EQUIVALENT
            continue
        key = (fact.subject_id, fact.typed_value().measurement)
        grouped_distances.setdefault(key, []).append(fact)
    for (subject_id, measurement), facts in sorted(grouped_distances.items(),
                                                   key=lambda item: (scene.code(item[0][0]),
                                                                     item[0][1])):
        pairs = ';'.join(
            f'{scene.code(fact.object_id)}={_m(fact.typed_value().distance_m)}'
            for fact in facts if fact.object_id)
        if not pairs:
            pairs = ';'.join(f'{fact.subject_id}={_m(fact.typed_value().distance_m)}'
                             for fact in facts)
        index.add(section,
                  _join(['DISTANCE', scene.code(subject_id), measurement, pairs, 'metres']),
                  entity_ids=(subject_id, *[fact.object_id for fact in facts if fact.object_id]), kind='DISTANCE',
                  fact_ids=[fact.fact_id for fact in facts])
    limitations = scene.analysis['scene'].get('limitations')
    if isinstance(limitations, list):
        other = [str(item) for item in limitations if 'coordinate_frame_unverified' not in str(item)]
        if other:
            index.note(section, 'SCENE_LIMITATIONS | ' + '; '.join(other))


def _axis_letter(vector, cardinal):
    for field in ('positive_x', 'negative_x', 'positive_z', 'negative_z'):
        name = (cardinal or {}).get(field)
        if name and abs(vector[0] if 'x' in field else vector[2]) >= 0.5:
            return name.replace(' ', '_')
    return 'axis'


def _normal_axis(text, cardinal):
    """Compact normal-axis label from the shared wall descriptor text."""
    found = re.match(r'^(.*?)\s*normal-axis$', str(text).strip())
    if not found:
        return str(text).replace(' ', '_')
    body = found.group(1)
    parts = [part.strip() for part in re.split(r'[–—-]', body)]
    words = [_direction_word(part, cardinal) for part in parts if part.strip()]
    return '–'.join(words) + '_normal_axis' if words else 'normal_axis'


def _has_geometry(entity):
    if entity is None:
        return False
    values = (*entity.center, *entity.half)
    return all(value is not None and math.isfinite(float(value)) for value in values)


def prep_registered(scene):
    from .scene_projection import _registered
    return _registered(scene.analysis['scene'])


# --- character staging -----------------------------------------------------------------------------------------


def _staging(scene, index):
    prep = scene.prep
    section = 'CHARACTER STAGING'
    cardinal = scene.cardinal
    present = [entity for entity in scene.entities.values()
               if entity.key in scene.ids and entity.is_character and entity.present]
    people = sorted(
        present,
        key=lambda entity: (scene.code(entity.key), entity.key)
    )
    if not people:
        index.note(section, 'No present character is registered in this scene.')
        return
    relations = scene.relations()
    staging = _staging_facts(people, scene.entities, cardinal)
    walls = relations['walls']
    descriptors = _wall_descriptors(walls, cardinal)
    index.note(section, 'Start-of-take staging. Distances are centre-to-centre unless stated as a '
                        'footprint or edge distance. Body direction is resolved geometry; the '
                        'previs models no head turn or gaze.')
    for person in people:
        state = staging[person.key]
        parent, facts, relation = state['parent'], state['orientation'], state['station']
        entity_ids = [person.key]
        fact_ids = [fact.fact_id for fact in scene.facts_about(person.key, Predicate.ORIENTATION)]
        fields = ['PERSON', scene.code(person.key), person.key, person.label]
        fields.append(f'body={_axis_word(person.forward, cardinal)}')
        parent_code = scene.code(parent.key) if parent is not None else '-'
        if facts.get('target') is not None:
            target = facts['target']
            entity_ids.append(target.key)
            relation_word = ('away_from' if facts['relative'] == 'away' else
                             'across' if facts['separated'] else
                             'along' if facts['relative'] == 'along' else 'toward')
            fields.append(f'faces={scene.code(target.key)}({relation_word}'
                          + (f'_{parent_code}' if parent is not None else '') + ')')
        elif facts['relative'] in ('worktop', 'away', 'along', 'oblique') and parent is not None:
            fields.append(f'faces={parent_code}.{facts["relative"]}')
        else:
            fields.append('faces=unresolved')
        if relation is not None and parent is not None:
            entity_ids.append(parent.key)
            positive, negative = _axis_names(relation['long_axis_world'], cardinal)
            side = _axis_word(relation['side_world_vector'], cardinal)
            nearest = positive if relation['u_from_negative_end'] >= .5 else negative
            distance = (relation['distance_along_axis_to_positive_end_m']
                        if relation['u_from_negative_end'] >= .5
                        else relation['distance_along_axis_to_negative_end_m'])
            fields.extend([f'station={parent_code}.{side}_long_side',
                           f'u={_pct(relation["u_from_negative_end"] * 100, 1)}',
                           f'end={nearest}:{_m(distance)}',
                           f'edge_gap={_m(relation["base_point_to_edge_m"])}(base_point)'])
            fact_ids.extend(fact.fact_id for fact in
                            scene.facts_about(person.key, Predicate.RELATIVE_POSITION)
                            if fact.typed_value().relation == 'station')
            furniture = anatomical_footprint(person, parent).value
            if furniture['inside_footprint']:
                fields.append('footprint_edge=inside')
            else:
                side_word = ('centreline' if furniture['left_relation'] == 'level' else
                             f'anatomical_{"left" if furniture["anatomical_left_m"] > 0 else "right"}')
                depth_word = ('level' if furniture['forward_relation'] == 'level' else
                              'ahead' if furniture['ahead_m'] > 0 else 'behind')
                fields.extend([f'footprint_edge={side_word},{depth_word}',
                               f'footprint_distance={_m(furniture["footprint_distance_m"])}(bounds)'])
                fact_ids.append(next((fact.fact_id for fact in scene.facts_about(person.key)
                                      if fact.predicate == Predicate.DISTANCE
                                      and fact.typed_value().measurement in
                                      ('nearest_object_gap', 'footprint_distance')), None))
        else:
            fields.append(f'position={_vector((person.center[0], person.center[2]))}')
        walls_text = _wall_distances(person, walls, descriptors, scene)
        if walls_text:
            fields.append('walls=' + walls_text)
        nearest = _nearest_character(person, people, scene)
        if nearest:
            fields.append(nearest[0])
            entity_ids.append(nearest[1])
            fact_ids.append(nearest[2])
        folded = [fact.fact_id for fact in
                  scene.facts_about(person.key, Predicate.RELATIVE_POSITION)
                  if fact.fact_id not in fact_ids]
        index.add(section, _join(fields),
                  entity_ids=tuple(dict.fromkeys(entity_ids)),
                  fact_ids=tuple(item for item in fact_ids if item), payload=state, kind='PERSON')
        for fact_id in folded:
            index.status[fact_id] = EQUIVALENT
        equipment = _equipment_offsets(person, parent, scene)
        if equipment:
            index.add(section,
                      _join(['EQUIPMENT_FROM_PERSON',
                             ';'.join(item[0] for item in equipment)]),
                      entity_ids=(person.key, *[item[1] for item in equipment]),
                      fact_ids=[item[2] for item in equipment], status=EQUIVALENT, kind='EQUIPMENT_FROM_PERSON',
                      payload={'offsets': [item[3] for item in equipment]})
        note = _sync_note(scene, person)
        if note:
            index.note(section, 'SYNC | ' + note)
    _staging_groups(scene, index, people, staging)
    absent = [entity for entity in scene.entities.values()
              if entity.key in scene.ids and entity.is_character and not entity.present]
    if absent:
        index.note(section, 'NOT_PRESENT | ' + ', '.join(
            f'{scene.code(entity.key)}={entity.label}' for entity in sorted(absent, key=scene.code)))
    moving = [entity for entity in prep.characters if entity.source_id in prep.moving_ids]
    if moving:
        for entity in moving:
            index.note(section, f'STATION_CHANGE | {scene.code(entity.source_id)} | resolved inside '
                                'the shot where it happens')
    else:
        index.note(section, 'No character walks or changes station during the take.')
    for reason, affected in _motion_reasons(scene):
        index.note(section, f'MOTION_NOT_APPLIED | {affected} | {reason} | Blocking Map state used')


def _staging_groups(scene, index, people, staging):
    """Start-of-take side groups and their shared body relation, stated once."""
    groups = OrderedDict()
    for person in people:
        state = staging[person.key]
        parent, relation = state['parent'], state['station']
        if parent is None or relation is None:
            continue
        groups.setdefault((parent.key, _axis_word(relation['side_world_vector'],
                                                  scene.cardinal)), []).append(person)
    order = sorted(groups.items(), key=lambda item: (scene.code(item[0][0]), item[0][1]))
    for (parent_key, side), members in order:
        members = sorted(members, key=lambda item: (
            staging[item.key]['station']['u_from_negative_end'], scene.code(item.key)))
        if len(members) < 2:
            continue
        relations = {staging[item.key]['orientation'].get('relative') for item in members}
        if relations == {'worktop'}:
            facing = 'worktop'
        elif relations == {'away'}:
            facing = 'away'
        elif all(staging[item.key]['orientation'].get('target') is not None
                 for item in members):
            facing = 'mutual_along_axis'
        else:
            facing = 'mixed'
        gaps = []
        for first, second in zip(members, members[1:]):
            link = _link(first, {'state': 'behind'}, second, {'state': 'behind'}, 'start of take')
            gaps.append(link['character_distance_m'])
        index.add('CHARACTER STAGING',
                  _join(['SIDE_GROUP', scene.code(parent_key), side,
                         'members=' + ','.join(scene.code(item.key) for item in members),
                         'adjacent_centre=' + (f'{_m(gaps[0])}' if len(set(gaps)) == 1
                                               else _pair(min(gaps), max(gaps)))
                         if gaps else None,
                         'facing=' + facing]),
                  entity_ids=tuple(item.key for item in members) + (parent_key,), kind='SIDE_GROUP',
                  payload={'parent_id': parent_key, 'side': side, 'members': [item.key for item in members],
                           'adjacent_distances_m': gaps, 'facing': facing},
                  fact_ids=tuple(fact.fact_id for item in members
                                 for fact in scene.facts_about(item.key, Predicate.RELATIVE_POSITION)
                                 if fact.typed_value().relation == 'station'),
                  status=EQUIVALENT)
    by_parent = OrderedDict()
    for (parent_key, side), _members in order:
        by_parent.setdefault(parent_key, []).append(side)
    for parent_key, sides in by_parent.items():
        if len(sides) != 2 or len(set(sides)) != 2 or parent_key not in scene.entities:
            continue
        index.add('CHARACTER STAGING',
                  _join(['SIDE_PAIR', scene.code(parent_key), 'opposite_long_sides',
                         'north_south' if {'north', 'south'} <= set(sides) else
                         'east_west' if {'east', 'west'} <= set(sides) else
                         '/'.join(str(side) for side in sides)]),
                  entity_ids=(parent_key,), status=EQUIVALENT, kind='SIDE_PAIR',
                  payload={'parent_id': parent_key, 'sides': list(sides)})


def _axis_names(vector, cardinal):
    positive = _axis_word(vector, cardinal)
    negative = _axis_word((-vector[0], 0.0, -vector[2]), cardinal)
    return positive, negative


def _axis_word(vector, cardinal):
    cardinal = cardinal or {}
    dx, dz = float(vector[0]), float(vector[-1])
    if abs(dx) >= abs(dz):
        return (cardinal.get('positive_x') if dx >= 0 else cardinal.get('negative_x')) or (
            'east' if dx >= 0 else 'west')
    return (cardinal.get('positive_z') if dz >= 0 else cardinal.get('negative_z')) or (
        'south' if dz >= 0 else 'north')


def _wall_distances(person, walls, descriptors, scene):
    directions = (('ahead', person.forward),
                  ('behind', (-person.forward[0], 0.0, -person.forward[2])),
                  ('anatomical_left', person.right),
                  ('anatomical_right', (-person.right[0], 0.0, -person.right[2])))
    best = OrderedDict()
    for label, direction in directions:
        nearest = None
        for wall in walls:
            fact = directional_box_distance(person, wall, direction, 'start of take')
            if fact is None:
                continue
            if nearest is None or fact.value < nearest[1]:
                nearest = (wall, fact.value)
        if nearest is None:
            continue
        wall, distance = nearest
        previous = best.get(wall.key)
        if previous is None or distance < previous[0]:
            best[wall.key] = (distance, wall, label)
    if not best:
        return None
    parts = [f'{scene.code(wall.key)}={label}:{_m(distance)}'
             for distance, wall, label in sorted(best.values(), key=lambda value: value[0])]
    return ';'.join(parts)


def _nearest_character(person, people, scene):
    others = [other for other in people if other.key != person.key]
    if not others:
        return None
    other = min(others, key=lambda item: (anatomical_offset(person, item, 'start of take').value['distance_m'],
                                          item.key))
    link = _link(person, {'state': 'behind'}, other, {'state': 'behind'}, 'start of take')
    side = ('centreline' if link['character_side'] == 'level' else
            f'anatomical_{"left" if link["character_left_m"] > 0 else "right"}')
    depth = ('level' if link['character_depth'] == 'level' else
             'ahead' if link['character_forward_m'] > 0 else 'behind')
    distance = link['character_distance_m']
    fact_id = next((fact.fact_id for fact in scene.facts_about(person.key)
                    if fact.predicate == Predicate.DISTANCE
                    and fact.object_id == other.key), None)
    return (f'nearest={scene.code(other.key)}({_m(distance)},{side},{depth})', other.key, fact_id)


def _equipment_offsets(person, parent, scene):
    if parent is None:
        return []
    relations = scene.relations()
    children = [key for key, (parent_key, _kind) in relations['primary'].items()
                if parent_key == parent.key and key in scene.entities]
    result = []
    for key in sorted(children, key=scene.code):
        child = scene.entities[key]
        if child.is_character:
            continue
        link = _link(person, {'state': 'behind'}, child, {'state': 'behind'}, 'start of take')
        side = ('centreline' if link['character_side'] == 'level' else
                f'anatomical_{"left" if link["character_left_m"] > 0 else "right"}')
        depth = ('level' if link['character_depth'] == 'level' else
                 'ahead' if link['character_forward_m'] > 0 else 'behind')
        result.append((f'{scene.code(key)}:{_m(abs(link["character_forward_m"]))}{depth},'
                       f'{_m(abs(link["character_left_m"]))}{side},'
                       f'centre={_m(link["character_distance_m"])}', key, None,
                       {'entity_id': key, 'forward_m': link['character_forward_m'],
                        'left_m': link['character_left_m'], 'distance_m': link['character_distance_m']}))
    return result


def _sync_note(scene, person):
    """The resolved reason a Storyboard change was not applied, if any."""
    raw = next((value for _kind, value, key in scene.raws if key == person.key), {})
    sync = raw.get('sync') if isinstance(raw.get('sync'), dict) else None
    if not sync or (sync.get('applied') is not False
                    and sync.get('orientation_applied') is not False):
        return None
    reasons = [str(value) for value in sync.get('reasons') or [] if value]
    if 'coordinate_frame_unverified' in reasons:
        return 'coordinate_frame_unverified; Blocking Map state used'
    if reasons:
        return '; '.join(reasons) + '; Blocking Map state used'
    return str(sync.get('fallback') or 'not applied') + '; Blocking Map state used'


def _motion_reasons(scene):
    grouped = OrderedDict()
    for action in scene.analysis.get('character_motion') or []:
        if action.get('status') == 'completed':
            continue
        reason = action.get('reason') or action.get('status') or 'not applied'
        grouped.setdefault(reason, []).append(scene.code(str(action.get('char_id'))))
    return [(reason, ','.join(items)) for reason, items in grouped.items()]


# --- shots -----------------------------------------------------------------------------------------------------


def _shot_timeline(scene, shot):
    view = scene.views.get(shot.shot_id) or {}
    frames = view.get('frames') or ()
    if not frames:
        return view, frames, [], {}
    peripheral_shot = next((item for item in (scene.peripheral or {}).get('shots', ())
                            if item.get('shot_id') == shot.shot_id), None)
    peripheral_frames = _peripheral_timeline(peripheral_shot, frames)
    timeline = []
    for frame in frames:
        raw = scene.compact['states'].get(pose_key(frame))
        if raw is None:
            states = _frame_states(frame, {}, {}, scene.ids, scene.names,
                                   scene.report_object_occlusion, scene.analysis['entities'])
        else:
            states = _frame_states(frame, raw,
                                   peripheral_frames.get(frame['frame_index'], {}),
                                   scene.ids, scene.names, scene.report_object_occlusion,
                                   scene.analysis['entities'])
        timeline.append((frame, states))
    initial = timeline[0][1]
    stored = scene.compact['facts'].for_frame(frames[0]['frame_index'])
    for key, fact in (stored.get('depth') or {}).items():
        if key in initial:
            initial[key]['depth_fact'] = fact
            if fact.value.get('visible_surface'):
                initial[key]['surface_depth'] = fact.value['visible_surface']
    for key, fact in (stored.get('visible_centre') or {}).items():
        if key in initial:
            initial[key]['visible_centre'] = fact
    extras = (scene.compact.get('extras') or {}).get(pose_key(frames[0])) or {}
    return view, frames, timeline, extras


def _camera_record(scene, index, shot, view, frames):
    registry = scene.registry
    camera_fact = next((fact for fact in registry.facts
                        if fact.shot_id == shot.shot_id
                        and fact.predicate == Predicate.CAMERA), None)
    record = scene.edits.get(shot.shot_id) or {}
    moves = [fact for fact in registry.facts
             if fact.shot_id == shot.shot_id and fact.predicate == Predicate.CAMERA_MOVE]
    fields = [shot.shot_id]
    if camera_fact is None:
        fields.append('camera state unresolved' if record.get('status') != 'rendered'
                      else 'camera relation unavailable')
        index.note('SHOTS', 'CAMERA: ' + _join(fields))
        return
    value = camera_fact.typed_value()
    fields.extend([
        f'pos={_vector((value.x_m, value.y_m, value.z_m))}',
        f'look={_vector((value.target_x_m, value.target_y_m, value.target_z_m))}',
        f'fov_y={_num(value.fov_y_deg, 2)}',
        f'mode={value.kind}',
        'motion=' + ('static' if not moves else f'moving(kf={len(record.get("keyframes") or ())})'),
        'dir=' + _direction_word(value.direction_world, scene.cardinal),
    ])
    placed = None
    if value.anchor_id and value.anchor_id in scene.entities:
        anchor = scene.entities[value.anchor_id]
        position = footprint_position((float(value.x_m), float(value.y_m), float(value.z_m)),
                                      anchor, 'camera', 'shot initial frame')
        if position is not None:
            placed = position.value
        fields.extend([
            f'anchor={scene.code(value.anchor_id)}',
            f'anchor_side={str(value.anchor_side or "-").replace(" ", "_")}',
            f'anchor_end={str(value.anchor_end or "-").replace(" ", "_")}',
            f'anchor_gap={_m(value.anchor_distance_m)}',
        ])
        if placed is not None:
            fields.append(f'anchor_centre={_m(placed["centre_distance_m"])}')
        if value.above_top_m is not None:
            fields.append(f'above_anchor_top={_m(value.above_top_m)}')
    if value.axis_relation:
        fields.append(f'axis_rel={value.axis_relation},{_num(value.axis_angle_deg, 0)}deg')
    if value.subject_id and value.subject_id in scene.entities:
        fields.append(f'subject={scene.code(value.subject_id)}')
        if value.subject_side:
            fields.append(f'subject_side={_SIDE_WORD.get(value.subject_side, value.subject_side)}')
        if value.subject_angle:
            fields.append('subject_view=' + value.subject_angle.replace(' ', '_'))
        if value.eye_distance_m is not None:
            fields.append(f'eye_distance={_m(value.eye_distance_m)}')
        if value.eye_offset_m is not None:
            fields.append(f'eye_offset={_m(value.eye_offset_m)}({"below" if float(value.eye_offset_m) < 0 else "above"})')
    if value.correction_m is not None:
        fields.append(f'correction={_m(value.correction_m)}')
    if frames:
        visible = [entity for entity in scene.entities.values()
                   if entity.is_character
                   and (next((item for item in frames[0].get('scene_entities') or ()
                              if item.key == entity.key), None) is not None)]
        from .unified_spatial_facts import horizontal_distance
        distances = []
        for entity in visible:
            fact = horizontal_distance((float(value.x_m), float(value.y_m), float(value.z_m)),
                                       entity.center, ('camera', entity.key),
                                       ('camera', 'character centre'), 'shot initial frame')
            if fact is not None:
                distances.append(float(fact.value))
        if distances:
            fields.append(f'char_dist={_pair(min(distances), max(distances))}')
    index.add('SHOTS', _join(fields), entity_ids=(value.anchor_id, value.subject_id),
              shot_id=shot.shot_id, fact_ids=(camera_fact.fact_id,),
              payload={'camera': value, 'keyframes': record.get('keyframes') or []},
              protected=True, label='CAMERA', kind='CAMERA')


def _camera_keyframes(scene, index, shot, view):
    record = scene.edits.get(shot.shot_id) or {}
    keys = [key for key in (record.get('keyframes') or ())
            if key.get('position_m') is not None and key.get('look_at_m') is not None]
    if record.get('status') != 'rendered' or len(keys) < 2:
        return
    first = keys[0]
    static = all(tuple(key['position_m']) == tuple(first['position_m'])
                 and tuple(key['look_at_m']) == tuple(first['look_at_m'])
                 and key.get('fov_y_deg') == first.get('fov_y_deg') for key in keys)
    if static:
        return
    parts = []
    for key in keys:
        parts.append(f'{_clock(key["time_s"])}:pos={_vector(key["position_m"])},'
                     f'look={_vector(key["look_at_m"])},fov={_num(key.get("fov_y_deg"), 2)}')
    moves = [fact for fact in scene.registry.facts
             if fact.shot_id == shot.shot_id and fact.predicate == Predicate.CAMERA_MOVE]
    index.add('SHOTS', _join(['CAMERA_KEYFRAMES', shot.shot_id, ';'.join(parts),
                              'resolved control times; interpolation is the rendered edit']),
              shot_id=shot.shot_id, fact_ids=tuple(fact.fact_id for fact in moves),
              payload={'keyframes': keys}, protected=True, kind='CAMERA_KEYFRAMES')


def _cast(scene, index, shot):
    number = scene.prep.numbers
    shot_facts = scene.shot_facts(shot.shot_id)
    visibility = OrderedDict()
    for fact in shot_facts:
        if fact.predicate != Predicate.VISIBILITY:
            continue
        entity = scene.entities.get(fact.subject_id)
        if entity is None or not entity.is_character or fact.subject_id not in number:
            continue
        visibility[fact.subject_id] = fact
    if not visibility:
        index.note('SHOTS', 'CAST: Not established.')
        return [], {}
    bounds = {}
    for fact in shot_facts:
        if fact.predicate == Predicate.SCREEN_BOUNDS and fact.subject_id not in bounds:
            bounds[fact.subject_id] = fact
    views = {fact.subject_id: fact for fact in shot_facts
             if fact.predicate == Predicate.CAMERA_VIEW}
    areas = {fact.subject_id: fact for fact in shot_facts if fact.predicate == Predicate.SCREEN_AREA}
    depths = {fact.subject_id: fact for fact in shot_facts if fact.predicate == Predicate.DEPTH}
    occlusions = {fact.subject_id: fact for fact in shot_facts
                  if fact.predicate == Predicate.OCCLUSION}
    crops = {fact.subject_id: fact for fact in shot_facts if fact.predicate == Predicate.CROP}
    states = {fact.subject_id: fact.typed_value() for fact in views.values()}
    confirmed = [key for key, fact in bounds.items()
                 if fact.typed_value().bounds_type == 'visible'
                 and key in visibility]
    order = sorted(visibility, key=lambda key: (
        key not in bounds, (bounds[key].typed_value().x_min if key in bounds else 0), key))
    header = 'CAST (opening frame; ' + f'{len(confirmed)} confirmed visible character'
    header += '):' if len(confirmed) == 1 else 's):'
    index.note('SHOTS', header)
    for key in order:
        entity = scene.entities[key]
        fact = visibility[key]
        value = fact.typed_value()
        lines = [entity.label,
                 f'<Subject {number[key]}>',
                 _picture_label(entity)]
        fields = []
        fields.append(scene.code(key))
        fields.append(f'vis={_VISIBILITY_WORD.get(value.category, value.category)}')
        if key in bounds:
            bounds_value = bounds[key].typed_value()
            fields.append(f'bbox={_bbox((bounds_value.x_min, bounds_value.y_min, bounds_value.x_max, bounds_value.y_max))}')
            fields.append(f'h={_pct((bounds_value.y_max - bounds_value.y_min) * 100)}')
            if bounds_value.bounds_type != 'visible':
                fields.append('bounds=proxy')
        if key in areas:
            fields.append(f'area={_pct(areas[key].typed_value().visible_area_pct, 1)}')
        if key in depths:
            depth_value = depths[key].typed_value()
            fields.append(f'cdepth={_m(depth_value.centre_m)}')
            if depth_value.near_m is not None and depth_value.far_m is not None:
                fields.append(f'sdepth={_pair(depth_value.near_m, depth_value.far_m)}')
            fields.append(f'band={depth_value.band}')
        if key in views:
            view_value = views[key].typed_value()
            fields.append('view=' + _VIEW_WORD.get(view_value.view_type,
                                                   str(view_value.view_type).replace(' ', '_')))
            fields.append('side=' + _SIDE_WORD.get(view_value.camera_side,
                                                   str(view_value.camera_side or '-').replace(' ', '_')))
            if view_value.view_angle_deg is not None:
                fields.append(f'angle={_num(view_value.view_angle_deg, 0)}deg')
            if view_value.body_world_direction:
                fields.append('body_world=' + _direction_word(view_value.body_world_direction,
                                                              scene.cardinal))
            if view_value.body_screen_direction:
                fields.append('body_screen=' + _SCREEN_WORD.get(view_value.body_screen_direction,
                                                               str(view_value.body_screen_direction).replace(' ', '_')))
            if view_value.camera_distance_m is not None:
                fields.append(f'camera_distance={_m(view_value.camera_distance_m)}')
            if view_value.camera_rise_m is not None:
                fields.append(f'camera_rise={_m(view_value.camera_rise_m)}')
        if key in occlusions:
            occlusion = occlusions[key].typed_value()
            if occlusion.occluder_ids:
                fields.append('occluded_by=' + ','.join(scene.code(item)
                                                       for item in occlusion.occluder_ids))
            if occlusion.visible_fraction_pct is not None and occlusion.visible_fraction_pct < 99:
                fields.append(f'visible_fraction={_pct(occlusion.visible_fraction_pct)}')
        if key in crops:
            fields.append('crop=' + ','.join(crops[key].typed_value().edges))
        fact_ids = [fact.fact_id]
        for table in (bounds, areas, depths, views, occlusions, crops):
            if key in table:
                fact_ids.append(table[key].fact_id)
        index.add('SHOTS', _join(lines + fields), entity_ids=(key,), shot_id=shot.shot_id,
                  fact_ids=tuple(fact_ids), payload={'states': states}, mark='suffix', kind='CAST')
    return [key for key in order if key in confirmed], visibility


def _objects(scene, index, shot, initial, symbols):
    shot_facts = scene.shot_facts(shot.shot_id)
    semantic = {fact.subject_id: fact.fact_id for fact in shot_facts
                if fact.predicate == Predicate.VISIBILITY}
    bounds = {}
    for fact in shot_facts:
        if fact.predicate == Predicate.SCREEN_BOUNDS and fact.subject_id not in bounds:
            bounds[fact.subject_id] = fact
    areas = {fact.subject_id: fact for fact in shot_facts if fact.predicate == Predicate.SCREEN_AREA}
    depths = {fact.subject_id: fact for fact in shot_facts if fact.predicate == Predicate.DEPTH}
    occlusions = {fact.subject_id: fact for fact in shot_facts
                  if fact.predicate == Predicate.OCCLUSION}
    crops = {fact.subject_id: fact for fact in shot_facts if fact.predicate == Predicate.CROP}
    zones = {}
    for key, state in initial.items():
        if state.get('category') != 'V' or key not in scene.entities:
            continue
        entity = scene.entities[key]
        if entity.is_character or entity.kind in ('opening', 'placeholder'):
            continue
        from .unified_spatial_facts import depth_zones
        band = depth_zones(state.get('depth_fact')) or ('unconfirmed',)
        zones[key] = band
    for key in sorted(bounds, key=scene.code):
        entity = scene.entities.get(key)
        if entity is None or entity.is_character:
            continue
        value = bounds[key].typed_value()
        fields = [scene.code(key),
                  'vis=' + ('raster' if value.bounds_type == 'visible' else 'proxy'),
                  f'bbox={_bbox((value.x_min, value.y_min, value.x_max, value.y_max))}']
        fact_ids = [bounds[key].fact_id, semantic.get(key)]
        if key in depths:
            depth_value = depths[key].typed_value()
            if depth_value.near_m is not None and depth_value.far_m is not None:
                fields.append(f'sdepth={_pair(depth_value.near_m, depth_value.far_m)}')
            else:
                fields.append(f'cdepth={_m(depth_value.centre_m)}')
            fact_ids.append(depths[key].fact_id)
        if key in areas:
            fields.append(f'area={_pct(areas[key].typed_value().visible_area_pct, 1)}')
            fact_ids.append(areas[key].fact_id)
        if key in crops:
            fields.append('crop=' + ','.join(crops[key].typed_value().edges))
            fact_ids.append(crops[key].fact_id)
        if key in occlusions:
            occlusion = occlusions[key].typed_value()
            if occlusion.occluder_ids:
                fields.append('occluded_by=' + ','.join(scene.code(item)
                                                       for item in occlusion.occluder_ids))
            if occlusion.visible_fraction_pct is not None and occlusion.visible_fraction_pct < 99:
                fields.append(f'visible_fraction={_pct(occlusion.visible_fraction_pct)}')
            fact_ids.append(occlusions[key].fact_id)
        band = zones.get(key)
        if band:
            if len(band) > 1:
                fields.append('span=' + '+'.join(band))
            else:
                fields.append(f'zone={band[0]}')
        if entity.kind == 'wall':
            fields.insert(1, 'kind=wall')
        index.add('SHOTS', _join(fields), entity_ids=(key,), shot_id=shot.shot_id,
                  fact_ids=tuple(fact_ids), payload={'bounds': value}, kind='COMPOSITION')


def _projected(scene, index, shot):
    facts = [fact for fact in scene.shot_facts(shot.shot_id)
             if fact.predicate == Predicate.PROJECTED_BOUNDS]
    if not facts:
        return
    visible = {fact.subject_id for fact in scene.shot_facts(shot.shot_id)
               if fact.predicate == Predicate.SCREEN_BOUNDS}
    inside, outside, clipped = [], [], []
    for fact in facts:
        value = fact.typed_value()
        code = scene.code(fact.subject_id)
        edges = ','.join(value.clipped_edges)
        if value.fully_inside:
            inside.append(code)
        elif value.fully_outside:
            outside.append(code)
        elif fact.subject_id in visible and scene.entities.get(fact.subject_id) is not None \
                and scene.entities[fact.subject_id].is_character:
            clipped.append(f'{code}:{_bbox((value.x_min, value.y_min, value.x_max, value.y_max), 1)}'
                           f'({edges})')
        else:
            clipped.append(f'{code}({edges})')
    body = _join(['PROJECTED_BOUNDS',
                  'fully_inside ' + (','.join(inside) if inside else 'none'),
                  'clipped ' + (';'.join(clipped) if clipped else 'none'),
                  'fully_outside ' + (','.join(outside) if outside else 'none'),
                  'unmasked projection, not confirmed visible pixels'])
    index.add('SHOTS', body, shot_id=shot.shot_id,
              fact_ids=tuple(fact.fact_id for fact in facts),
              entity_ids=tuple(fact.subject_id for fact in facts),
              payload={'projected': [fact.fact_id for fact in facts]},
              status=EQUIVALENT, kind='PROJECTED_BOUNDS')


def _screen_relations(scene, index, shot):
    facts = [fact for fact in scene.shot_facts(shot.shot_id)
             if fact.predicate in (Predicate.SCREEN_ORDER, Predicate.SCREEN_OVERLAP)]
    if not facts:
        return
    orders, overlaps = [], []
    for fact in facts:
        value = fact.typed_value()
        first = scene.code(fact.subject_id)
        second = scene.code(value.other_id) if fact.object_id else '?'
        if fact.predicate == Predicate.SCREEN_ORDER:
            symbol = {'left_of': '<', 'right_of': '>', 'above': '^', 'below': 'v'}.get(
                value.relation, value.relation)
            orders.append(f'{first}{symbol}{second}' if symbol in '<>^v'
                          else f'{value.relation}({first},{second})')
        else:
            overlaps.append(f'{first}~{second}({value.relation})')
    body = _join(['SCREEN_RELATIONS',
                  'order ' + (','.join(orders) if orders else 'none'),
                  'overlap ' + (','.join(overlaps) if overlaps else 'none'),
                  'axis-aligned intervals'])
    index.add('SHOTS', body, shot_id=shot.shot_id,
              fact_ids=tuple(fact.fact_id for fact in facts),
              entity_ids=tuple(sorted({fact.subject_id for fact in facts} |
                                      {fact.object_id for fact in facts if fact.object_id})),
              payload={'relations': len(facts)}, status=EQUIVALENT, kind='SCREEN_RELATIONS')


def _screen_axis(scene, index, shot):
    facts = [fact for fact in scene.shot_facts(shot.shot_id)
             if fact.predicate == Predicate.SCREEN_AXIS]
    for fact in facts:
        value = fact.typed_value()
        fields = ['PROJECTED_AXIS', scene.code(fact.subject_id),
                  'state=' + value.axis_kind,
                  'orientation=' + value.orientation]
        if value.axis_kind == 'inside' and value.near_x is not None:
            fields.append(f'near=X{_pct(value.near_x * 100)},Y{_pct(value.near_y * 100)}')
            fields.append(f'far=X{_pct(value.far_x * 100)},Y{_pct(value.far_y * 100)}')
        if value.screen_direction:
            fields.append('screen=' + value.screen_direction)
        if value.depth_direction:
            fields.append('depth=' + value.depth_direction)
        fields.append('sampled projection, not a confirmed edge')
        index.add('SHOTS', _join(fields), entity_ids=(fact.subject_id,),
                  shot_id=shot.shot_id, fact_ids=(fact.fact_id,), payload={'axis': value}, kind='PROJECTED_AXIS')


def _furniture_sides(scene, index, shot, initial, edit, cardinal):
    """Camera/footprint side relations read from the stored V4 measurements."""
    frames = (scene.views.get(shot.shot_id) or {}).get('frames') or ()
    store = scene.compact.get('facts')
    if not frames or store is None or frames[0].get('position') is None:
        return
    frame = frames[0]
    current = {entity.key: entity for entity in
               (frame.get('scene_entities') or scene.analysis.get('entities', ()))}
    camera_fact = next((fact for fact in scene.registry.facts
                        if fact.shot_id == shot.shot_id
                        and fact.predicate == Predicate.CAMERA), None)
    positions = [(key, fact) for key, fact in store.memo.items()
                 if key[0] == 'footprint_position'
                 and key[-1] == 'shot initial frame' and fact is not None]
    grouped = OrderedDict()
    for key, camera_side in positions:
        anchor_id = camera_side.participants[1]
        if key[3] != 'camera' or key[1] != tuple(frame['position']):
            continue
        if anchor_id not in scene.entities:
            continue
        if camera_fact and anchor_id == camera_fact.typed_value().anchor_id:
            continue
        side = camera_side.value['side']
        if side not in ('long_side_positive', 'long_side_negative'):
            continue
        same, opposite = grouped.setdefault(anchor_id, ([], []))
        for entity in scene.prep.characters:
            actual = current.get(entity.source_id)
            if actual is None:
                continue
            person = next((fact for pkey, fact in positions
                           if pkey[3] == entity.source_id
                           and pkey[1] == tuple(actual.center)
                           and fact.participants[1] == anchor_id), None)
            if person is None or person.value['side'] not in ('long_side_positive',
                                                              'long_side_negative'):
                continue
            target = same if person.value['side'] == side else opposite
            if entity.source_id not in target:
                target.append(entity.source_id)
    for anchor_id, (same, opposite) in sorted(grouped.items(), key=lambda item: scene.code(item[0])):
        same = sorted(set(same), key=scene.code)
        opposite = sorted(set(opposite), key=scene.code)
        if not same and not opposite:
            continue
        fields = ['ANCHOR_SIDES', scene.code(anchor_id)]
        if same:
            fields.append('camera_side=' + ','.join(scene.code(item) for item in same))
        if opposite:
            fields.append('far_side=' + ','.join(scene.code(item) for item in opposite))
        fields.append('both groups on opposite long sides of the same footprint')
        index.add('SHOTS', _join(fields), entity_ids=(anchor_id, *same, *opposite),
                  shot_id=shot.shot_id, fact_ids=(),
                  payload={'anchor': anchor_id, 'camera_side': same, 'far_side': opposite}, kind='ANCHOR_SIDES')


def _background(scene, index, shot, initial, extras, descriptors, furniture):
    frames = (scene.views.get(shot.shot_id) or {}).get('frames') or ()
    if not frames:
        return
    from .projection import pose_from_frame
    pose = pose_from_frame(frames[0])
    for person in sorted((scene.entities[key] for key, state in initial.items()
                          if state.get('category') == 'V' and key in scene.entities
                          and scene.entities[key].is_character),
                         key=lambda item: scene.code(item.key)):
        state = initial[person.key]
        samples = (extras.get('background') or {}).get(person.key) or {}
        facts = background_relations(person, pose, scene.entities, samples,
                                     state.get('depth_fact'), furniture, 'shot initial frame')
        if not facts:
            continue
        ray = None
        ray_key = None
        around = []
        for fact in facts:
            key = fact.participants[1]
            if fact.relation == 'camera-subject ray wall':
                ray = f'{scene.code(key)} at {_m(fact.value)} beyond the body centre'
                ray_key = key
            else:
                around.append((fact.value['pixels'], key, fact.value))
        around.sort(key=lambda item: -item[0])
        fields = ['BACKGROUND', scene.code(person.key)]
        if ray:
            fields.append('ray_hits=' + ray)
        if around:
            fields.append('around=' + ';'.join(
                f'{scene.code(key)}'
                f'({_pair(value["near_m"], value["far_m"])})'
                for _, key, value in around[:3]))
        fields.append('ray hit is bounding geometry')
        background_ids = tuple(dict.fromkeys((person.key,) + ((ray_key,) if ray_key else ())
                                             + tuple(item[1] for item in around[:3])))
        index.add('SHOTS', _join(fields), entity_ids=background_ids,
                  shot_id=shot.shot_id, fact_ids=(), kind='BACKGROUND',
                  payload={'relations': [{'entity_id': f.participants[1], 'relation': f.relation,
                                          'value': f.value} for f in facts]})


_PERIPHERAL_TITLE = {
    'E': 'PERIPHERAL', 'H': 'OCCLUDED', 'B': 'BEHIND_CAMERA', 'O': 'OUTSIDE_VIEW',
    'U': 'UNRESOLVED', 'N': 'NOT_PRESENT', 'P': 'REFERENCE_PLANE',
}


def _offscreen(scene, index, shot, initial):
    from .unified_spatial_facts import horizontal_distance
    pose_position = None
    frames = (scene.views.get(shot.shot_id) or {}).get('frames') or ()
    if frames:
        pose_position = frames[0].get('position')
    semantic = {fact.subject_id: fact for fact in scene.shot_facts(shot.shot_id)
                if fact.predicate == Predicate.VISIBILITY}
    groups = {key: [] for key in _PERIPHERAL_TITLE}
    omitted = []
    for key, fact in semantic.items():
        entity = scene.entities.get(key)
        if entity is None:
            continue
        category = fact.typed_value().category
        if entity.is_character and category != 'E':
            continue
        if category not in groups:
            continue
        if category in ('B', 'O') and pose_position is not None:
            if entity.kind not in ('opening', 'placeholder'):
                distance = horizontal_distance(entity.center, pose_position,
                                               (entity.key, 'camera'), ('entity centre', 'camera'),
                                               'shot initial frame')
                if distance is not None and distance.value > 3.5:
                    omitted.append((key, category))
                    continue
        groups[category].append(key)
    for category in ('P', 'E', 'U'):
        for key in sorted(groups[category], key=scene.code):
            state = initial.get(key) or {}
            fields = [_PERIPHERAL_TITLE[category], scene.code(key)]
            if category == 'P':
                coverage = state.get('opening') or {}
                bounds = coverage.get('bounds') or state.get('bounds')
                fields.append('plane=approximate')
                if scene.entities[key].kind == 'placeholder':
                    fields.extend([scene.names.get(key), _picture_label(scene.entities[key]),
                                   'visibility=' + semantic[key].typed_value().basis])
                    if state.get('occluders'):
                        fields.append('occluded_by=' + ','.join(scene.code(k) for k in state['occluders']))
                if bounds and all(0 <= float(item) <= 1 for item in bounds):
                    fields.append(f'bbox={_bbox(bounds)}')
                else:
                    fields.append('bbox=off_frame')
                observed = []
                for item, depths in (coverage.get('observed') or {}).items():
                    text = scene.code(item)
                    if isinstance(depths, (list, tuple)) and len(depths) >= 2:
                        text += f'({_pair(depths[0], depths[1])})'
                    observed.append(text)
                fields.append('beyond_plane=' + (';'.join(observed) if observed else 'none'))
            elif category == 'E':
                bounds = (state.get('peripheral') or {}).get('bbox') or state.get('bounds')
                fields.append('position=' + _outside_word(bounds))
                if state.get('depth') is not None:
                    fields.append(f'cdepth={_m(state["depth"])}')
            else:
                reason = (state.get('peripheral') or {}).get('reason')
                fact = state.get('visibility_fact')
                if reason == 'missing_geometry':
                    fields.append('reason=geometry_missing')
                elif fact is not None and fact.value.get('near_clip_or_unresolved'):
                    fields.append('reason=not_projectable_beyond_near_plane')
                else:
                    fields.append('reason=not_resolved')
            index.add('SHOTS', _join(fields), entity_ids=(key,), shot_id=shot.shot_id,
                      fact_ids=(semantic[key].fact_id,), payload={'category': category}, kind=_PERIPHERAL_TITLE[category])
    summary = ['OFFSCREEN']
    for category in ('H', 'B', 'O', 'N'):
        if groups[category]:
            summary.append(f'{_PERIPHERAL_TITLE[category]}=' +
                           ','.join(scene.code(key) for key in sorted(groups[category],
                                                                      key=scene.code)))
    for category in ('P', 'E', 'H', 'B', 'O', 'U', 'N'):
        if not groups[category]:
            summary.append(f'{_PERIPHERAL_TITLE[category]}=none')
    if omitted:
        for label, category in (('FAR_OUTSIDE_VIEW', 'O'), ('FAR_BEHIND_CAMERA', 'B')):
            keys = [key for key, kind in omitted if kind == category]
            if keys:
                summary.append(label + '=' + ','.join(scene.code(key)
                                                      for key in sorted(keys, key=scene.code)))
        summary.append('these stay in WORLD LAYOUT')
    fact_ids = [semantic[key].fact_id for group in groups.values() for key in group]
    fact_ids.extend(semantic[key].fact_id for key, _ in omitted)
    index.add('SHOTS', _join(summary), shot_id=shot.shot_id, fact_ids=tuple(fact_ids),
              entity_ids=tuple(key for group in groups.values() for key in group)
              + tuple(key for key, _ in omitted),
              payload={'groups': {key: tuple(value) for key, value in groups.items()}},
              status=EQUIVALENT, kind='OFFSCREEN')


def _outside_word(bounds):
    if not bounds:
        return 'outside_frame'
    left, top, right, bottom = bounds
    if right < 0:
        return 'beyond_screen_left'
    if left > 1:
        return 'beyond_screen_right'
    if bottom < 0:
        return 'beyond_screen_top'
    if top > 1:
        return 'beyond_screen_bottom'
    return 'outside_frame'


def _residual_visibility(scene, index, shot, initial):
    """Express any visibility fact no earlier record covered; never drop one silently."""
    missing = [fact for fact in scene.shot_facts(shot.shot_id)
               if fact.predicate == Predicate.VISIBILITY and fact.fact_id not in index.status]
    for fact in missing:
        entity = scene.entities.get(fact.subject_id)
        value = fact.typed_value()
        fields = ['ENTITY_STATE', scene.code(fact.subject_id), fact.subject_id,
                  'vis=' + _VISIBILITY_WORD.get(value.category, value.category),
                  'basis=' + str(value.basis).replace(' ', '_')]
        state = initial.get(fact.subject_id) or {}
        if state.get('bounds') and value.category in ('V', 'E'):
            fields.append(f'bbox={_bbox(state["bounds"])}')
        if state.get('depth') is not None:
            fields.append(f'cdepth={_m(state["depth"])}')
        if entity is not None and entity.kind in ('opening', 'placeholder'):
            fields.append('kind=' + entity.kind)
        if value.projection_status:
            fields.append('projection=' + str(value.projection_status).replace(' ', '_'))
        if value.peripheral_category:
            fields.append('peripheral=' + str(value.peripheral_category).replace(' ', '_'))
        index.add('SHOTS', _join(fields), entity_ids=(fact.subject_id,), shot_id=shot.shot_id,
                  fact_ids=(fact.fact_id,), payload={'visibility': value}, kind='ENTITY_STATE')


def _visibility_scope(scene, index, shot, initial):
    frames = (scene.views.get(shot.shot_id) or {}).get('frames') or ()
    states = scene.compact.get('states') or {}
    characters = {entity.source_id for entity in scene.prep.characters}
    if not frames or not states:
        index.note('SHOTS', 'VISIBILITY_SCOPE | frame states unavailable; no exclusive-visibility '
                            'or unchanging-order claim is made.')
        return
    per_frame = []
    for frame in frames:
        state = states.get(pose_key(frame))
        if state is None:
            continue
        per_frame.append({key for key, value in state.items()
                          if value.get('raster_visible') and key in characters})
    if not per_frame:
        index.note('SHOTS', 'VISIBILITY_SCOPE | no sampled frame state; claim withheld.')
        return
    common = set.intersection(*per_frame)
    union = set().union(*per_frame)
    missing = len(frames) - len(per_frame)
    parts = ['VISIBILITY_SCOPE', f'frames={len(frames)}']
    if len(union) == 1 and union == common and not missing:
        parts.append('confirmed=' + ','.join(scene.code(key) for key in sorted(union))
                     + ' in every sampled frame')
    elif common:
        parts.append(('present_in_all_available_frames=' if missing else 'present_in_all_frames=')
                     + ','.join(scene.code(key) for key in sorted(common)))
        partial = sorted(union - common)
        if partial:
            counts = {key: sum(key in item for item in per_frame) for key in partial}
            parts.append('appears_in_some_frames=' + ','.join(
                f'{scene.code(key)}:{counts[key]}/{len(per_frame)}' for key in partial))
    else:
        parts.append('no character is present in every sampled frame')
        parts.append('union=' + ','.join(scene.code(key) for key in sorted(union)))
    if missing:
        parts.append(f'sampled_states_missing={missing}')
    index.add('SHOTS', _join(parts), shot_id=shot.shot_id,
              entity_ids=tuple(sorted(union)),
              fact_ids=tuple(fact.fact_id for fact in scene.shot_facts(shot.shot_id)
                             if fact.predicate == Predicate.VISIBILITY
                             and fact.subject_id in characters),
              payload={'common': tuple(sorted(common)), 'union': tuple(sorted(union)),
                       'frame_count': len(frames), 'missing': missing},
              status=EQUIVALENT, kind='VISIBILITY_SCOPE')


def _changes(scene, index, shot, start, end):
    facts = [fact for fact in scene.shot_facts(shot.shot_id)
             if fact.predicate in (Predicate.CAMERA_MOVE, Predicate.CHARACTER_MOVE,
                                   Predicate.VISIBILITY_CHANGE, Predicate.SCALE_CHANGE)]
    if not facts:
        boundary = 'the cut at ' + _clock(end) + ' s'
        index.note('SHOTS', 'CHANGES: No camera or resolved character-composition change is '
                            'recorded before ' + boundary + ' (SAMPLED).')
        return
    kinds = Counter(fact.predicate.value for fact in facts)
    index.note('SHOTS', 'CHANGES: ' + ', '.join(f'{name}={count}' for name, count in
                                                sorted(kinds.items()))
               + ' resolved change records below; every record is one resolved change.')
    for fact in sorted(facts, key=lambda item: (item.start_s or 0, item.fact_id)):
        value = fact.typed_value()
        fields = ['CHANGE', value.kind, _clock(value.at_s) if value.at_s is not None else '-']
        if value.end_s is not None and value.end_s != value.at_s:
            fields.append(_clock(value.end_s))
        if value.kind == 'camera_move':
            fields.append('camera')
            if value.distance_m:
                fields.append(f'plan_distance={_m(value.distance_m)}')
            if value.toward:
                fields.append('toward=' + str(value.toward).replace(' ', '_'))
            if value.detail:
                fields.append(str(value.detail).replace(' ', '_'))
        elif value.kind == 'character_move':
            fields.extend([scene.code(fact.subject_id),
                           f'plan_distance={_m(value.distance_m)}'])
            if value.toward:
                fields.append('toward=' + str(value.toward).replace(' ', '_'))
        elif value.kind == 'visibility_change':
            if fact.subject_id in scene.entities and scene.entities[fact.subject_id].kind == 'placeholder':
                fields.extend([scene.code(fact.subject_id), _picture_label(scene.entities[fact.subject_id])])
                if fact.object_id in scene.entities:
                    fields.append('occluded_by=' + scene.names[fact.object_id])
            fields.extend(['screen_category', f'{value.before}→{value.after}'])
            if value.cause:
                fields.append('cause=' + str(value.cause).replace(' ', '_'))
            if value.detail:
                fields.append('exit=' + str(value.detail))
        elif value.kind == 'scale_change':
            fields.extend(['apparent_height', f'{value.before}→{value.after}',
                           'screen coverage, not physical size'])
            if value.cause:
                fields.append('cause=' + str(value.cause).replace(' ', '_'))
        fields.append('rendered frame' if value.kind in ('visibility_change', 'scale_change')
                      else 'resolved interval')
        index.add('SHOTS', _join(fields), entity_ids=(fact.subject_id,)
                  if fact.subject_id not in ('camera',) else (),
                  shot_id=shot.shot_id, fact_ids=(fact.fact_id,), payload={'change': value}, kind='CHANGE')
    # A last-frame coverage note when a character is nearly out of frame.
    frames = (scene.views.get(shot.shot_id) or {}).get('frames') or ()
    states = scene.compact.get('states') or {}
    if frames and states:
        last = states.get(pose_key(frames[-1])) or {}
        for key, state in sorted(last.items()):
            if key not in {entity.source_id for entity in scene.prep.characters}:
                continue
            if state.get('raster_visible') and state.get('bounds'):
                height = (state['bounds'][3] - state['bounds'][1]) * 100
                if height < 10:
                    index.note('SHOTS', f'CHANGES: {scene.code(key)} remains partly inside the frame '
                                        f'at the last rendered frame ({_pct(height)}% visible '
                                        'height); no exit is asserted.')


def _performance(scene, index, shot, start, end, confirmed, visibility):
    pending = []
    _performance_into(scene, index, shot, start, end, confirmed, visibility, pending)
    for body, kwargs in pending:
        index.add('SHOTS', body, **kwargs)


def _performance_into(scene, index, shot, start, end, confirmed, visibility, pending):
    prep = scene.prep
    registry = scene.registry
    entries = []
    speech_ids = []
    for speech_index, speech in enumerate(registry.speech, 1):
        if speech.start_s < end and speech.end_s > start:
            if speech.actor_id not in scene.entities:
                scene.prep.diagnostics.append(f'{speech.event_id}: speaker identity is unresolved.')
                continue
            entries.append(f'SPEECH A{speech_index} active '
                           f'({_clock(max(start, speech.start_s))}–'
                           f'{_clock(min(end, speech.end_s))} s; event in AUDIO)')
            speech_ids.append(f'structured_speech:{speech.event_id}')
    for when, text in prep.events:
        if start <= when < end:
            entries.append(f'{_clock(when)} {text}')
    grouped = OrderedDict()
    ordered = []
    for direction in prep.directions:
        direction_start, direction_end = direction.start, direction.end
        if not direction.timed and prep.fps and prep.fps > 0:
            direction_start = Decimal(math.ceil(direction_start * prep.fps)) / prep.fps
            direction_end = Decimal(math.ceil(direction_end * prep.fps)) / prep.fps
        instant = direction_start == direction_end and direction.timed
        inside = (start <= direction_start < end) if instant else (
            direction_start < end and direction_end > start)
        if not inside:
            continue
        key = (max(start, direction_start), min(end, direction_end), direction.shot,
               direction.timed, direction.text)
        if key not in grouped:
            grouped[key] = direction
            ordered.append(key)
    for key in ordered:
        direction = grouped[key]
        timing = (f'{_clock(key[0])}' if key[0] == key[1]
                  else f'{_clock(key[0])}–{_clock(key[1])}')
        entries.append(f'AUTHOR {timing} s: {direction.text}')
        mentioned = _mentioned_characters(direction.text, scene)
        extra = [item for item in mentioned if item not in confirmed]
        pending.append((_join(['PERFORMANCE_EVENT', f'shot_{direction.shot:02d}', timing,
                               'author_text', 'UNRESOLVED AUTHOR INTENT, not a resolved spatial '
                               'instruction', 'text_in=PERFORMANCE',
                               'mentions=' + (','.join(scene.code(item) for item in mentioned)
                                              or 'none')]),
                        {'entity_ids': tuple(item for item in mentioned),
                         'shot_id': shot.shot_id, 'fact_ids': (), 'protected': False,
                         'payload': {'author_text': direction.text, 'mentioned': mentioned,
                                     'start_s': key[0], 'end_s': key[1], 'timed': direction.timed,
                                     'resolved_confirmed': tuple(confirmed)},
                         'status': UNRESOLVED, 'kind': 'PERFORMANCE_EVENT'}))
        if extra:
            pending.append((_join(['AUTHOR_CONFLICT', timing,
                                   'author_requires=' + ','.join(scene.code(item) for item in extra),
                                   'resolved_confirmed=' + (','.join(scene.code(item) for item in confirmed)
                                                            or 'none'),
                                   'resolved geometry wins; the author sentence is retained verbatim']),
                            {'entity_ids': tuple(dict.fromkeys(extra + list(confirmed))), 'shot_id': shot.shot_id,
                             'fact_ids': (), 'protected': False,
                             'payload': {'conflict': tuple(extra), 'author_text': direction.text,
                                         'start_s': key[0], 'end_s': key[1],
                                         'resolved_confirmed': tuple(confirmed)}, 'status': UNRESOLVED,
                             'kind': 'AUTHOR_CONFLICT'}))
    gesture_by_actor = OrderedDict()
    for picture, gesture in prep.gestures:
        matches = [entity for entity in prep.characters if entity.picture == picture]
        if len(matches) != 1:
            continue
        gesture_by_actor.setdefault(matches[0].source_id, []).append(gesture)
    if shot.index == 0 and gesture_by_actor:
        for source_id, gestures in gesture_by_actor.items():
            unique = list(dict.fromkeys(gestures))
            entries.append(f'At take start {scene.code(source_id)}: ' + '; '.join(unique))
            pending.append((_join(['PERFORMANCE_EVENT', 'take_start', scene.code(source_id),
                                   f'gestures={len(unique)}', 'text_in=PERFORMANCE']),
                            {'entity_ids': (source_id,), 'shot_id': shot.shot_id,
                             'fact_ids': (), 'protected': False,
                             'payload': {'gestures': unique}, 'kind': 'PERFORMANCE_EVENT'}))
    if entries:
        index.note('SHOTS', 'PERFORMANCE: ' + ' '.join(entries))
    else:
        index.note('SHOTS', 'PERFORMANCE: no timed authored performance in this interval.')


def _mentioned_characters(text, scene):
    found = []
    for entity in scene.prep.characters:
        if re.search(r'<Picture\s+' + str(entity.picture) + r'>', text) or \
                re.search(r'\b' + re.escape(entity.label) + r'\b', text):
            found.append(entity.source_id)
    return found


def _shots(scene, index):
    registry = scene.registry
    shots = sorted(registry.shots, key=lambda item: item.index)
    edits = scene.edits
    rendered = [shot for shot in shots if edits.get(shot.shot_id, {}).get('status') == 'rendered']
    if rendered:
        parts = []
        for shot in rendered:
            start, end = _shot_interval(scene.analysis, scene.views[shot.shot_id])
            parts.append(f'{shot.shot_id} {_clock(start)}–{_clock(end)} s')
        index.note('SHOTS', 'EDIT | ' + '; '.join(parts)
                   + '. Cuts are hard and instantaneous.')
    else:
        index.note('SHOTS', 'EDIT | no shot was rendered.')
    from .compiler import rendered_edit
    projection = rendered_edit(scene.analysis).get('projection') or {}
    if projection:
        parts = []
        if projection.get('fov_limit_deg') is not None:
            parts.append(f'fov_cap={_num(projection["fov_limit_deg"], 2)}deg')
        if projection.get('fov_tangent_scale') is not None:
            parts.append(f'tangent_scale={_num(projection["fov_tangent_scale"], 2)}')
        if projection.get('barrel_distortion') is not None:
            parts.append(f'barrel={_num(projection["barrel_distortion"], 3)}')
        if parts:
            index.note('SHOTS', 'PROJECTION | ' + ' | '.join(parts)
                       + ' | applied by the renderer to every shot')
    for shot in shots:
        start, end = (_shot_interval(scene.analysis, scene.views[shot.shot_id])
                      if shot.shot_id in scene.views else (shot.start_s, shot.end_s))
        if not shot.frame_indices:
            scene.prep.diagnostics.append(f'{shot.shot_id}: actual frame membership unavailable.')
        elif tuple(shot.frame_indices) != tuple(range(shot.frame_indices[0],
                                                     shot.frame_indices[-1] + 1)):
            scene.prep.diagnostics.append(f'{shot.shot_id}: frame membership is not contiguous.')
        frames_text = (f'frames {shot.frame_indices[0]}–{shot.frame_indices[-1]}'
                       if shot.frame_indices else 'frames unavailable')
        index.note('SHOTS', f'SHOT {shot.index + 1:02d} | {_clock(start)}–{_clock(end)} s | '
                            f'{frames_text}')
        view, frames, timeline, extras = _shot_timeline(scene, shot)
        _camera_record(scene, index, shot, view, frames)
        _camera_keyframes(scene, index, shot, view)
        if not frames:
            index.note('SHOTS', 'CAST: no rendered frame; cast and composition unavailable.')
            index.note('SHOTS', 'COMPOSITION: no rendered frame state for this shot.')
            index.note('SHOTS', 'CHANGES: no rendered frame state for this shot.')
            scene.prep.diagnostics.append(f'{shot.shot_id}: no rendered frame state; composition '
                                          'and cast are marked unavailable.')
            continue
        initial = timeline[0][1]
        confirmed, visibility = _cast(scene, index, shot)
        index.note('SHOTS', 'COMPOSITION:')
        _objects(scene, index, shot, initial, scene.symbols)
        _projected(scene, index, shot)
        _screen_axis(scene, index, shot)
        _screen_relations(scene, index, shot)
        visible_characters = [scene.entities[key] for key, state in initial.items()
                             if state.get('category') == 'V' and key in scene.entities
                             and scene.entities[key].is_character]
        furniture = _shot_furniture(visible_characters, scene.entities)
        cardinal = scene.cardinal
        walls = [entity for entity in scene.entities.values() if entity.kind == 'wall']
        descriptors = _wall_descriptors(walls, cardinal)
        _furniture_sides(scene, index, shot, initial, edits.get(shot.shot_id) or {}, cardinal)
        _background(scene, index, shot, initial, extras, descriptors, furniture)
        _offscreen(scene, index, shot, initial)
        _residual_visibility(scene, index, shot, initial)
        _visibility_scope(scene, index, shot, initial)
        if scene.spatial_context is not None and getattr(scene.spatial_context, 'symbolic_map', None):
            for line in serialize_screen_map(frames[0], initial, scene.symbols,
                                             aspect=scene.analysis.get('aspect') or 16 / 9,
                                             aspect_text=scene.analysis.get('aspect_text'),
                                             compact=True):
                if line.strip() in ('SCREEN MAP', '[SCREEN MAP]', '[/SCREEN MAP]'):
                    continue
                index.note('SHOTS', line if line.strip() != 'SHOT=' + shot.shot_id
                           else 'SCREEN MAP | ' + shot.shot_id)
        _performance(scene, index, shot, start, end, confirmed, visibility)
        _changes(scene, index, shot, start, end)


# --- audio -----------------------------------------------------------------------------------------------------


def _audio(scene, index):
    registry = scene.registry
    prep = scene.prep
    section = 'AUDIO'
    if not registry.speech_complete:
        index.note(section, 'Structured speech unavailable or incomplete: '
                   + ('; '.join(registry.speech_unresolved) or 'contract marked incomplete') + '.')
    elif not registry.speech:
        index.note(section, 'No structured speech events supplied.')
    if prep.sound:
        index.note(section, 'SOUND_ENVIRONMENT | ' + ' '.join(prep.sound))
    shots = sorted(registry.shots, key=lambda item: item.index)
    for number, speech in enumerate(registry.speech, 1):
        actor = scene.entities.get(speech.actor_id)
        if actor is None:
            prep.diagnostics.append(f'{speech.event_id}: speaker identity is unresolved.')
            continue
        addressee = prep.speech_addressees.get(speech.event_id)
        addressee_ids = speech.addressee_ids
        voice = ''
        if prep.audio.get('speaker_id') == actor.key and prep.audio.get('voice_id'):
            voice = ' | voice=' + str(prep.audio['voice_id'])
        index.note(section, f'A{number} | Speaker: {actor.label} | '
                            f'<Subject {prep.numbers[actor.key]}> | '
                            f'{_picture_tag(actor)} | {PROTECTED_MARK} | '
                            f'CODE={scene.code(actor.key)}{voice}')
        index.note(section, 'Addressee: ' + (addressee or 'not specified')
                   + (f" | CODE={','.join(scene.code(item) for item in addressee_ids)}"
                      if addressee_ids else ''))
        index.note(section, f'Start: {_precise(speech.start_s)} s | End: '
                            f'{_precise(speech.end_s)} s | Language: {speech.language}')
        index.note(section, 'Exact dialogue: ' + speech.text)
        index.add(section, _join(['SPEECH_EVENT', f'A{number}', speech.event_id,
                                  f'speaker={scene.code(actor.key)}',
                                  f'subject=S{prep.numbers[actor.key]}',
                                  f'picture={_picture_label(actor)}',
                                  'addressee=' + (','.join(scene.code(item) for item in addressee_ids)
                                                  if addressee_ids else 'unassigned'),
                                  f'language={speech.language}',
                                  f'{_precise(speech.start_s)}–{_precise(speech.end_s)}',
                                  'status=' + ('complete' if registry.speech_complete
                                               else 'incomplete'),
                                  'voice_ref=' + (str(prep.audio.get('voice_id'))
                                                  if prep.audio.get('speaker_id') == actor.key
                                                  and prep.audio.get('voice_id') else 'unassigned')]),
                  entity_ids=(actor.key,) + tuple(addressee_ids), fact_ids=(),
                  payload={'speech': speech, 'addressee_ids': addressee_ids}, kind='SPEECH_EVENT',
                  status=DIRECT)
        crossing = []
        for shot in shots[1:]:
            when = (Decimal(shot.frame_indices[0]) / prep.fps
                    if shot.frame_indices and prep.fps > 0 else shot.start_s)
            if speech.start_s < when < speech.end_s:
                crossing.append(when)
        if crossing:
            index.note(section, 'CUT_CROSSING | one continuous event across '
                       + ', '.join(f'{_clock(value)} s' for value in crossing)
                       + ' | not split into separate utterances')
        if speech.start_s == 0:
            index.note(section, 'FIRST_FRAME | audible from the first frame; no duplicate utterance')
        if registry.speech_complete and len(registry.speech) == 1:
            index.note(section, 'NO_OTHER_LINE')
    if prep.original_take and not re.search(r'\b(?:music|score)\b', prep.original_take, re.I):
        index.note(section, 'MUSIC | none authored')


# --- data limitations ------------------------------------------------------------------------------------------


def _limitations(scene, index):
    section = 'DATA LIMITATIONS'
    seen = []
    for item in scene.prep.diagnostics:
        text = str(item).strip()
        if text and text not in seen:
            seen.append(text)
    for item in seen:
        index.note(section, 'DIAGNOSTIC | ' + item)
    index.note(section, 'VISIBILITY | raster-confirmed pixels, depth-tested proxy bounds and '
                        'mathematical projections are three different evidence classes and are '
                        'labelled as such; none is promoted to another.')
    index.note(section, 'DEPTH | cdepth is signed centre depth along the optical axis '
                        '(negative is behind the camera plane); sdepth is the visible surface range; '
                        'neither is a lens distance.')
    index.note(section, 'SAMPLING | composition facts describe the opening rendered frame; later '
                        'states appear only as resolved change records.')
    index.note(section, 'MAP | grid cells are quantized; exact records override grid '
                        'approximations; shared cells do not establish contact or occlusion.')
    index.note(section, 'AUTHOR | authored performance is retained verbatim and never used as '
                        'resolved geometry. Sentences that state a camera or a position are '
                        'carried as author intent, not as instructions.')
    index.note(section, 'TRANSPORT | declared reference bindings are authoritative; no verified '
                        'multimodal slot order is asserted without a transport record.')
    if not scene.peripheral_enabled:
        index.note(section, 'PERIPHERAL | peripheral vision is off; positions beyond the real '
                            'frame were not classified.')
    if not scene.report_object_occlusion:
        index.note(section, 'OCCLUSION | object occlusion reporting is off; occluder lists are '
                            'limited to the resolved records.')


# --- header and coverage ---------------------------------------------------------------------------------------


def _coverage(scene, index):
    registry = scene.registry
    counts = Counter()
    unmapped = []
    rendered = {shot.shot_id for shot in registry.shots
                if (scene.edits.get(shot.shot_id) or {}).get('status') == 'rendered'}
    for fact in registry.facts:
        status = index.status.get(fact.fact_id)
        if status is None:
            if fact.shot_id is not None and fact.shot_id not in rendered:
                status = UNAVAILABLE
            elif fact.certainty.value in ('unresolved', 'unknown'):
                status = UNRESOLVED
            else:
                status = NOT_MAPPED
                unmapped.append(fact)
        counts[status] += 1
    return counts, unmapped


def _header(scene, index, coverage, unmapped):
    section = 'CONTEXT HEADER'
    from .semantic_v2.registry_digest import payload_sha256
    # The header declares the digest of the canonical source snapshot that SPATIAL_FACTS_JSON
    # carries, never the digest of this card's relabeled copy of the registry.
    registry_sha = payload_sha256(scene.registry_snapshot)
    index.lines.pop(section, None)
    body = {
        'schema': CONTEXT_SCHEMA,
        'registry_sha256': registry_sha,
        'sections': {name: list(lines) for name, lines in index.lines.items()},
        'records': [{'record_id': record.record_id, 'section': record.section,
                     'entity_ids': list(record.entity_ids), 'shot_id': record.shot_id,
                     'fact_ids': list(record.fact_ids), 'protected': record.protected}
                    for record in index.records],
    }
    context_sha = _context_digest(body)
    total = sum(coverage.values())
    lines = [
        f'SCHEMA={CONTEXT_SCHEMA}',
        f'RCS_VERSION={RCS_VERSION}',
        f'REGISTRY_SHA256={registry_sha}',
        f'CONTEXT_SHA256={context_sha}',
        'CONTEXT STATUS: COMPLETE',
        _join(['SCENE', f'entities={len(scene.registry.entities)}',
               f'characters={len(scene.prep.characters)}',
               f'shots={len(scene.registry.shots)}',
               f'facts={total}',
               f'records={len(index.records)}',
               f'protected={sum(1 for record in index.records if record.protected)}',
               f'speech_events={len(scene.registry.speech)}']),
        'COVERAGE | ' + ' '.join(f'{name}={coverage.get(name, 0)}' for name in
                                 (DIRECT, EQUIVALENT, DUPLICATE, UNAVAILABLE, UNRESOLVED,
                                  NOT_MAPPED)),
        'AUTHORITY | LOCK marks a resolved fact that must not be changed arbitrarily. It does not '
        'mean the fact must be repeated verbatim in a final H3 prompt. Resolved geometry wins over '
        'authored wording.',
        'IDENTITY SPACES | CODE is the map symbol, SUBJECT the prompt subject, PICTURE the '
        'appearance reference, SOURCE_ID the canonical entity identity.',
        'UNITS | metres, seconds, degrees; screen percentages are measured from the left/top of '
        'the frame.',
    ]
    if unmapped:
        kinds = Counter((fact.predicate.value, fact.shot_id is not None, fact.object_id is not None)
                        for fact in unmapped)
        lines.append('UNMAPPED | ' + str(len(unmapped)) + ' facts are not expressed by any record | '
                     + '; '.join(f'{name}{"/shot" if shot else "/take"}'
                                 f'{"/object" if has_object else ""}={count}'
                                 for (name, shot, has_object), count in sorted(kinds.items())))
        lines.append('UNMAPPED_IDS | ' + ','.join(fact.fact_id for fact in unmapped[:24]))
    index.lines[section] = lines
    return context_sha, registry_sha


# --- identity --------------------------------------------------------------------------------------------------


def _identity(scene, index):
    from .resolved_cinematic_scene import (_environment_identity, _task_line)
    prep = scene.prep
    section = 'IDENTITY'
    for entity in prep.characters:
        description = (prep.appearances.get(entity.source_id) or {}).get('description') \
            or 'Appearance not supplied.'
        if description and not description.rstrip().endswith('.'):
            description += '.'
        picture = (f'<Picture {entity.picture}>' if entity.picture is not None
                   else 'Picture unassigned')
        index.note(section, f'{entity.label} | {picture} | '
                            f'<Subject {prep.numbers[entity.source_id]}> | {description}')
    pictures = [entity.picture for entity in prep.characters if entity.picture is not None]
    environment_pictures = sorted({int(item) for item in
                                   re.findall(r'<Picture\s+(\d+)>', prep.scene)} - set(pictures))
    if environment_pictures:
        index.note(section, _environment_identity(prep.scene, environment_pictures,
                                                  prep.title, len(prep.characters) + 1))
    if prep.video.get('number'):
        role = (prep.video.get('role') if isinstance(prep.video.get('role'), str)
                and prep.video['role'].strip() else
                'Structure reference only: retain camera, cuts, body orientation, blocking, screen '
                'positions, relative scale, framing and represented occlusions. Replace the proxy '
                'appearance with the assigned Pictures. Mannequin colours and box shapes are not '
                'real materials, costumes or character features.')
        index.note(section, f'<Video {prep.video["number"]}> | {role.strip().rstrip(".")}.')
    if prep.audio.get('number'):
        role = (prep.audio.get('role') if isinstance(prep.audio.get('role'), str)
                and prep.audio['role'].strip() else 'Voice-timbre reference')
        index.note(section, f'<Audio {prep.audio["number"]}> | {role.strip().rstrip(".")}.')


# --- entity sections -------------------------------------------------------------------------------------------


def _entity_sections(scene, index):
    registry = scene.symbols
    lines = serialize_registry(scene.analysis, registry, scene.ids)
    fact_map = {}
    for fact in scene.registry.facts:
        if fact.predicate in (Predicate.IDENTITY, Predicate.POSITION, Predicate.REFERENCE,
                             Predicate.ORIENTATION):
            fact_map.setdefault(fact.subject_id, []).append(fact.fact_id)
    decorated = []
    for line in lines:
        text = line.strip()
        if text in ('[ENTITY REGISTRY]', '[/ENTITY REGISTRY]'):
            continue
        if text and '|' in text and not text.startswith(('CODE', 'CAMERAS', 'UNRESOLVED',
                                                        '[', 'WARNING')):
            parts = [part.strip() for part in text.split('|')]
            source_id = parts[1] if len(parts) > 1 else ''
            ids = fact_map.get(source_id) or []
            if ids:
                line = text + ' | F=' + ','.join(ids)
        decorated.append(line)
    index.lines['ENTITY REGISTRY'] = decorated
    for key in fact_map:
        index.status.setdefault(fact_map[key][0], DIRECT)
    for fact_ids in fact_map.values():
        for fact_id in fact_ids:
            index.status.setdefault(fact_id, DIRECT)
    cardinal = scene.cardinal
    world = [line for line in
             serialize_world_map(scene.analysis, registry, scene.ids, cardinal, compact=True)
             if line.strip() not in ('[WORLD MAP]', '[/WORLD MAP]', 'WORLD MAP')]
    index.lines['WORLD MAP'] = world
    relations = scene.relations()
    present = [entity for entity in scene.entities.values()
               if entity.key in scene.ids and entity.is_character and entity.present]
    staging = _staging_facts(present, scene.entities, cardinal)
    graph = [line for line in
             serialize_relation_graph(relations, staging, registry, cardinal,
                                      entities=scene.entities, ids=scene.ids)
             if line.strip() not in ('[RELATION GRAPH]', '[/RELATION GRAPH]')]
    index.lines['RELATION GRAPH'] = graph
    for fact in scene.registry.facts:
        if fact.predicate == Predicate.ALIGNMENT:
            index.status.setdefault(fact.fact_id, EQUIVALENT)


# --- entry point -----------------------------------------------------------------------------------------------


def _scene(prep, analysis, compact, peripheral, spatial_context, report_object_occlusion,
           peripheral_enabled):
    from .spatial_facts import _registry as _v4_registry
    ids, raws, entities, names = _v4_registry(analysis, True, peripheral)
    symbols = build_symbol_registry(analysis)
    from .compiler import rendered_edit
    edits = {item['shot_id']: item for item in rendered_edit(analysis)['shots']}
    views = {view['shot'].shot_id: view for view in analysis.get('shots', ())}
    cardinal = (analysis['scene'].get('coordinate_system') or {}).get('cardinal_directions') or {}
    return _Scene(prep=prep, analysis=analysis, compact=compact, peripheral=peripheral or {},
                  spatial_context=spatial_context, ids=set(ids), entities=entities, names=names,
                  symbols=symbols, cardinal=cardinal, edits=edits, views=views,
                  report_object_occlusion=report_object_occlusion,
                  peripheral_enabled=peripheral_enabled, raws=tuple(raws),
                  registry_snapshot=prep.registry_snapshot)


SECTION_ORDER = ('CONTEXT HEADER', 'IDENTITY', 'REFERENCE MANIFEST', 'ENTITY REGISTRY',
                 'WORLD MAP', 'RELATION GRAPH', 'WORLD LAYOUT', 'CHARACTER STAGING', 'SHOTS',
                 'AUDIO', 'DATA LIMITATIONS')


def _json_value(value):
    from .projection import Entity
    if isinstance(value, Entity):
        return {'entity_id': value.key}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Decimal):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if is_dataclass(value):
        return {field.name: _json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return [_json_value(item) for item in sorted(value, key=str)]
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if hasattr(value, 'tolist'):
        return _json_value(value.tolist())
    raise TypeError(f'Context-IR contains unsupported {type(value).__name__}')


def _structured_context(scene, index, coverage, unmapped):
    from .semantic_v2.registry_digest import payload_sha256
    prep = scene.prep
    pictures = sorted({int(item) for item in re.findall(r'<Picture\s+(\d+)>', prep.scene)})
    character_pictures = {entity.picture for entity in prep.characters if entity.picture is not None}
    return {
        'schema': 'spatialdirector.resolved_context/1', 'version': 1,
        'registry_sha256': payload_sha256(scene.registry_snapshot),
        'title': prep.title,
        'identities': [{'entity_id': entity.source_id, 'label': entity.label,
                        'subject_number': prep.numbers[entity.source_id],
                        'picture_number': entity.picture,
                        'appearance': (prep.appearances.get(entity.source_id) or {}).get('description') or ''}
                       for entity in prep.characters],
        'environment': {'subject_number': len(prep.characters) + 1,
                        'label': prep.title if prep.title != 'Resolved take' else 'Environment', 'pictures': pictures,
                        'identity_pictures': [item for item in pictures if item not in character_pictures],
                        'author_text': prep.scene, 'description': prep.environment},
        'video': _json_value(prep.video), 'audio': _json_value(prep.audio),
        'references': {'video': _json_value(prep.video), 'audio': _json_value(prep.audio),
                       'environment_pictures': pictures},
        'performance': {'events': _json_value(prep.events), 'directions': _json_value(prep.directions),
                        'gestures': _json_value(prep.gestures), 'sound': _json_value(prep.sound)},
        'speech': {'event_ids': [event.event_id for event in scene.registry.speech]},
        'staging': {'support_ids': list(prep.support_ids), 'support_id': prep.support_id,
                    'support_label': prep.support_label, 'support_axis': prep.support_axis},
        'shots': [_json_value(shot) for shot in scene.registry.shots],
        'symbols': {entry.code: entry.id for entry in scene.symbols.entries
                    if entry.id in scene.registry.entity_map()},
        'unresolved_entities': [{'entity_id': entry.id, 'code': entry.code,
                                 'label': entry.label, 'kind': entry.kind}
                                for entry in scene.symbols.entries
                                if entry.id not in scene.registry.entity_map()],
        'records': [{'record_id': record.record_id, 'section': record.section,
                     'kind': record.kind, 'entity_ids': list(record.entity_ids),
                     'shot_id': record.shot_id, 'fact_ids': list(record.fact_ids),
                     'protected': record.protected, 'status': record.status,
                     'data': _json_value(record.payload)}
                    for record in index.records],
        'coverage': dict(coverage), 'unmapped_fact_ids': [fact.fact_id for fact in unmapped],
        'metadata': {'entity_count': len(scene.registry.entities),
                     'character_count': len(prep.characters), 'shot_count': len(scene.registry.shots),
                     'fact_count': len(scene.registry.facts), 'speech_count': len(scene.registry.speech),
                     'record_count': len(index.records)},
        'diagnostics': list(prep.diagnostics),
        'original_take': prep.original_take,
    }


def render(prep, *, analysis=None, compact=None, spatial_context=None, peripheral=None,
           report_object_occlusion=False, peripheral_enabled=True):
    """Render the compact Context-IR card for one resolved take."""
    from .resolved_cinematic_scene import ResolvedScene, _fps_text, _time
    if analysis is None or compact is None or spatial_context is None:
        return _incomplete(prep)
    scene = _scene(prep, analysis, compact, peripheral, spatial_context,
                   report_object_occlusion, peripheral_enabled)
    index = _Index()
    with names_scope(scene.names):
        _identity(scene, index)
        _manifest(scene, index)
        _entity_sections(scene, index)
        _world_layout(scene, index)
        _staging(scene, index)
        _shots(scene, index)
        _audio(scene, index)
        _limitations(scene, index)
        coverage, unmapped = _coverage(scene, index)
        _header(scene, index, coverage, unmapped)
    from .resolved_cinematic_scene import _task_line
    lines = ['RESOLVED CINEMATIC SCENE v' + RCS_VERSION,
             f'Take: {prep.title} / {_time(prep.registry.duration_s)} s / '
             f'{prep.registry.aspect} / {_fps_text(prep.fps)} fps',
             _task_line(prep.video, bool(prep.audio.get('number')), bool(prep.original_take)),
             '']
    for name in SECTION_ORDER:
        body = index.lines.get(name)
        if not body:
            continue
        lines.append(f'[{name}]')
        lines.extend(body)
        lines.append(f'[/{name}]')
        lines.append('')
    trace = [(f'{record.section}:{record.record_id}', record.fact_ids)
             for record in index.records]
    diagnostics = list(prep.diagnostics)
    if unmapped:
        diagnostics.append(f'{len(unmapped)} resolved facts are not expressed by any compact '
                           'record; see CONTEXT HEADER UNMAPPED.')
    return ResolvedScene('\n'.join(lines).rstrip() + '\n', tuple(trace), tuple(diagnostics),
                         context_status='COMPLETE',
                         structured_context=_structured_context(scene, index, coverage, unmapped))


class _Bare:
    """Minimal scene view for the incomplete fallback: the registry only."""

    def __init__(self, prep):
        self.prep = prep
        self.registry = prep.registry
        self.analysis = None
        self.names = {}
        self.entities = prep.entities

    def code(self, key):
        return '-'

    def facts_about(self, subject_id, predicate=None):
        return tuple(fact for fact in self.registry.facts
                     if fact.subject_id == subject_id
                     and (predicate is None or fact.predicate == predicate))


def _incomplete(prep):
    """A registry-only card that is explicitly marked and never cached as complete."""
    from .resolved_cinematic_scene import ResolvedScene, _environment_identity, _fps_text, _time
    index = _Index()
    bare = _Bare(prep)
    _identity(bare, index)
    _manifest(bare, index)
    lines = ['RESOLVED CINEMATIC SCENE v' + RCS_VERSION,
             f'Take: {prep.title} / {_time(prep.registry.duration_s)} s / '
             f'{prep.registry.aspect} / {_fps_text(prep.fps)} fps',
             '',
             '[CONTEXT HEADER]',
             f'SCHEMA={CONTEXT_SCHEMA}',
             f'RCS_VERSION={RCS_VERSION}',
             'CONTEXT STATUS: INCOMPLETE',
             'This export has no rendered frame states, screen maps or resolved world layout. '
             'It carries the structured fact registry only and must not be treated as a full '
             'RCS v2.1 spatial export.',
             'Sections unavailable: ENTITY REGISTRY, WORLD MAP, RELATION GRAPH, WORLD LAYOUT, '
             'CHARACTER STAGING, SHOTS, AUDIO and DATA LIMITATIONS.',
             '[/CONTEXT HEADER]',
             '']
    for name in ('IDENTITY', 'REFERENCE MANIFEST'):
        body = index.lines.get(name)
        if body:
            lines.append(f'[{name}]')
            lines.extend(body)
            lines.append(f'[/{name}]')
            lines.append('')
    diagnostics = list(prep.diagnostics)
    diagnostics.append('Detailed spatial context is unavailable; CONTEXT STATUS: INCOMPLETE.')
    return ResolvedScene('\n'.join(lines).rstrip() + '\n', (), tuple(diagnostics),
                         context_status='INCOMPLETE')
