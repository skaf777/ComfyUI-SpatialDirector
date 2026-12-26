"""Build the typed fact registry from the resolved SpatialDirector Render analysis.

This module measures nothing new on its own: it reads the analysis, the compact
per-pose frame states already calculated for V4 and the shared unified-spatial
fact functions.  It never parses a rendered sentence and never re-projects a
frame that Render already resolved.
"""
from __future__ import annotations

import math
import re
from dataclasses import replace
from decimal import Decimal

from ..compiler import rendered_edit
from ..projection import pose_from_frame
from ..scene_projection import _registered
from ..spatial_facts import (_axis_name, _axis_pair, _character_parent, _orientation_facts,
                             _orientation_shape, _relationships, _staging_facts, _world_axes,
                             pose_key)
from ..spatial_relationships import axis_relation, footprint_axes, local_station, screen_relationship
from ..speech_events import CONTRACT_OPEN, build_speech_block
from ..unified_spatial_facts import (anatomical_offset, architecture_relations,
                                     directional_box_distance, footprint_distance,
                                     footprint_position, projected_axis, screen_region_axes,
                                     visibility_state, wall_descriptors)
from .facts import (AlignmentValue, CameraRelationValue, CameraViewValue, ContactValue,
                    ContainmentValue, CropValue, DepthValue, DistanceValue, EntityRecord,
                    EventValue, Fact, FactRegistry, IdentityValue, OcclusionValue,
                    OrientationValue, PositionValue, ProjectedBoundsValue, ReferenceValue,
                    RelativePositionValue, ScreenAreaValue, ScreenAxisValue, ScreenBoundsValue,
                    ScreenOrderValue, ScreenOverlapValue, ShotRecord, SpeechRecord,
                    SupportValue, VisibilityValue, d, frame_intersection)
from .ontology import Certainty, CoordinateFrame, Predicate, Source, TemporalScope

_EPS = Decimal('0.000001')


def _speech_addressee_ids(event, names):
    if 'addressee_ids' in event:
        return tuple(event['addressee_ids'])
    text = event.get('addressee')
    if not text or not text.strip():
        return ()
    # Import the explicitly authored list only when every item identifies one entity.
    lookup = {}
    for entity_id, name in names.items():
        for label in {entity_id.casefold(), str(name).casefold()}:
            lookup.setdefault(label, set()).add(entity_id)
    whole = lookup.get(text.strip().casefold(), set())
    parts = ([text.strip()] if len(whole) == 1 else
             re.split(r'\s*,\s*(?:and\s+)?|\s+and\s+', text.strip(), flags=re.I))
    ids = []
    for part in parts:
        matches = lookup.get(part.strip().casefold(), set())
        if len(matches) != 1:
            raise ValueError(f"{event['event_id']}: unknown or ambiguous addressee {part!r} in {text!r}")
        ids.append(next(iter(matches)))
    if len(ids) != len(set(ids)) or event['actor_id'] in ids:
        raise ValueError(f"{event['event_id']}: duplicate or self addressee in {text!r}")
    return tuple(ids)


def _picture(value) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value if value > 0 else None
    found = re.search(r'(\d+)', str(value))
    return int(found.group(1)) if found else None


def _certainty(basis: str) -> Certainty:
    basis = (basis or '').lower()
    if 'raster' in basis:
        return Certainty.RASTER_CONFIRMED
    if 'proxy' in basis:
        return Certainty.PROXY_CONFIRMED
    if 'projected' in basis or 'geometry' in basis:
        return Certainty.PROJECTED
    if 'unresolved' in basis or 'unknown' in basis:
        return Certainty.UNRESOLVED
    return Certainty.SAMPLED


class _Builder:
    def __init__(self):
        self.facts: list[Fact] = []

    def add(self, predicate: Predicate, subject_id: str, value, *, frame: CoordinateFrame,
            scope: TemporalScope, source: Source, certainty: Certainty,
            object_id: str | None = None, unit: str | None = None, shot_id: str | None = None,
            start_s: Decimal | None = None, end_s: Decimal | None = None,
            measurement: str = '', uncertainty: str | None = None,
            evidence: tuple[str, ...] = ()) -> Fact:
        fact = Fact(f'f_{len(self.facts) + 1:04d}', predicate, subject_id, object_id, value,
                    frame, scope, source, certainty, unit, shot_id, start_s, end_s,
                    measurement, uncertainty, evidence)
        self.facts.append(fact)
        return fact


def _shot_states(analysis, storage):
    states = (storage or {}).get('states') or {}
    return {pose_key(frame): states.get(pose_key(frame)) for frame in analysis['frames']}


def _pose_frame(view):
    frames = view.get('frames') or ()
    return frames[0] if frames else None


def _last_frame(view):
    frames = view.get('frames') or ()
    return frames[-1] if frames else None


def _entity_position(entity) -> PositionValue:
    half = entity.half
    yaw = None
    if entity.key:
        yaw = d(entity.orientation_deg % 360 if entity.is_rigid else
                math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360)
    return PositionValue(d(entity.center[0]), d(entity.center[1]), d(entity.center[2]),
                         d(2 * half[0]), d(2 * half[2]), d(2 * half[1]), yaw,
                         entity.primitive or entity.kind)


def _world_side(entity, point, cardinal):
    """World side and local end of a point around an oriented footprint."""
    axes = footprint_axes(entity)
    station_value = local_station(point, entity)
    if axes is None or station_value is None:
        return None, None
    along, lateral = station_value
    long_axis, short_axis = axes['long_axis'], axes['short_axis']
    half = axes['half_length'] or 1.0
    end = None
    if abs(along) > half * 0.2:
        end = _axis_name((float(long_axis[0]) * (1 if along > 0 else -1), 0.0,
                          float(long_axis[1]) * (1 if along > 0 else -1)), cardinal)
    side = None
    if abs(lateral) > 1e-6:
        side = _axis_name((float(short_axis[0]) * (1 if lateral > 0 else -1), 0.0,
                           float(short_axis[1]) * (1 if lateral > 0 else -1)), cardinal)
    return side, end


def _screen_category(record) -> str:
    state = (record or {}).get('state')
    if state == 'visible' and (record or {}).get('fully_occluded'):
        return 'OCCLUDED'
    if state == 'visible':
        return 'VISIBLE'
    if state == 'occluded':
        return 'OCCLUDED'
    if state == 'outside':
        return 'OUTSIDE'
    if state == 'behind':
        return 'BEHIND'
    if state == 'near_clip':
        return 'NEAR_CLIP'
    return 'UNRESOLVED'


def _plane_category(raw):
    """Visibility of a reference plane, distinct from physical/cast visibility."""
    if not raw:
        return 'UNRESOLVED'
    if raw.get('status') != 'in_frame':
        return raw.get('status', 'unresolved').upper()
    state = raw.get('reference_visibility')
    return ('PLANE_' + state.removesuffix('_sampled').upper()
            if state and state != 'unknown' else 'PLANE_PROJECTED')


def _moved_cause(previous, current, entities_before, entities_after) -> str:
    pose_before = (previous.get('position'), previous.get('target'), previous.get('fov_y_deg'))
    pose_after = (current.get('position'), current.get('target'), current.get('fov_y_deg'))
    camera = pose_before != pose_after
    motion = False
    def pose(entity):
        return (*entity.center, *((entity.orientation_deg, entity.pitch_deg, entity.roll_deg)
                                  if entity.is_rigid else ()))
    before = {entity.key: pose(entity) for entity in entities_before or ()}
    after = {entity.key: pose(entity) for entity in entities_after or ()}
    for key in set(before) | set(after):
        a, b = before.get(key), after.get(key)
        if a is None or b is None or any(abs(x - y) > 1e-4 for x, y in zip(a, b)):
            motion = True
            break
    if camera and motion:
        return 'camera_and_character'
    if camera:
        return 'camera'
    if motion:
        return 'character'
    return 'state_change'


def _exit_direction(record):
    box = (record or {}).get('bbox')
    if not box:
        return None
    x = (box[0] + box[2]) / 2
    y = (box[1] + box[3]) / 2
    vertical = 'upper' if y < 0 else 'lower' if y > 1 else ''
    horizontal = 'left' if x < 0 else 'right' if x > 1 else ''
    return '-'.join(part for part in (vertical, horizontal) if part) or None


def _screen_interval_facts(builder, shot_id: str, scope: TemporalScope, start_s: Decimal,
                           bounds_by_id: dict, entities: dict) -> None:
    keys = sorted(bounds_by_id)
    for index, first in enumerate(keys):
        first_bounds = bounds_by_id[first]
        for second in keys[index + 1:]:
            second_bounds = bounds_by_id[second]
            relation = screen_relationship(first_bounds, second_bounds)
            horizontal, h_value = relation['horizontal']
            vertical, v_value = relation['vertical']
            nested_h = (first_bounds[0] <= second_bounds[0] and first_bounds[2] >= second_bounds[2])
            nested_v = (first_bounds[1] <= second_bounds[1] and first_bounds[3] >= second_bounds[3])
            reverse_h = (second_bounds[0] <= first_bounds[0] and second_bounds[2] >= first_bounds[2])
            reverse_v = (second_bounds[1] <= first_bounds[1] and second_bounds[3] >= first_bounds[3])
            if horizontal == 'before' or vertical == 'before' or horizontal == 'after' or vertical == 'after':
                if horizontal in ('before', 'after'):
                    axis = 'horizontal'
                    order = 'left_of' if horizontal == 'before' else 'right_of'
                else:
                    axis = 'vertical'
                    order = 'above' if vertical == 'before' else 'below'
                builder.add(Predicate.SCREEN_ORDER, first,
                            ScreenOrderValue(order, second, axis),
                            object_id=second, frame=CoordinateFrame.SCREEN, scope=scope,
                            source=Source.RENDERED, certainty=Certainty.SAMPLED,
                            shot_id=shot_id, start_s=start_s, end_s=start_s,
                            measurement='axis-aligned screen intervals',
                            uncertainty='bounding intervals, not visible-mass centroids')
                continue
            if horizontal == 'overlap' and vertical == 'overlap':
                if nested_h and nested_v:
                    kind = 'contains'
                elif reverse_h and reverse_v:
                    kind = 'contained'
                else:
                    kind = 'partial'
                builder.add(Predicate.SCREEN_OVERLAP, first,
                            ScreenOverlapValue(kind, second, d(min(h_value, v_value)),
                                               horizontal, vertical),
                            object_id=second, frame=CoordinateFrame.SCREEN, scope=scope,
                            source=Source.RENDERED, certainty=Certainty.SAMPLED,
                            shot_id=shot_id, start_s=start_s, end_s=start_s,
                            measurement='axis-aligned screen intervals',
                            uncertainty='screen overlap is not physical occlusion')
                continue
            builder.add(Predicate.SCREEN_OVERLAP, first,
                        ScreenOverlapValue('indeterminate', second, None, horizontal, vertical),
                        object_id=second, frame=CoordinateFrame.SCREEN, scope=scope,
                        source=Source.RENDERED, certainty=Certainty.UNRESOLVED,
                        shot_id=shot_id, start_s=start_s, end_s=start_s,
                        measurement='touching or unresolved screen intervals',
                        uncertainty='touching intervals do not establish an order')


def build_registry(analysis, storage=None, peripheral=None, prompt='', context=None,
                   report_object_occlusion=False) -> FactRegistry:
    """Create the typed registry for one resolved Render execution."""
    builder = _Builder()
    diagnostics: list[str] = []
    cardinal, _axes_text = _world_axes(analysis)
    registry = analysis.get('entity_registry')
    names = registry.label_map() if registry is not None else {}
    for entity in analysis['entities']:
        names.setdefault(entity.key, entity.label or entity.name or entity.key)
    by_key = {entity.key: entity for entity in analysis['entities']}
    ordered = sorted(analysis['entities'], key=lambda entity: (entity.key,))
    proxies = {item['char_id']: item for item in rendered_edit(analysis)['proxy_map']}
    states_by_pose = _shot_states(analysis, storage)
    aspect = analysis.get('aspect') or 1.6
    shots = rendered_edit(analysis)['shots']
    edits = {item['shot_id']: item for item in shots}

    records: list[EntityRecord] = []
    for entity in ordered:
        picture = _picture(entity.picture)
        records.append(EntityRecord(
            source_id=entity.key, label=names.get(entity.key, entity.label or entity.key),
            name=entity.name or entity.key, kind='object' if entity.is_rigid else (entity.kind or 'object'), picture=picture,
            present=bool(entity.present), x_m=d(entity.center[0]), y_m=d(entity.center[1]),
            z_m=d(entity.center[2]), width_m=d(2 * entity.half[0]),
            depth_m=d(2 * entity.half[2]), height_m=d(2 * entity.half[1]),
            yaw_deg=d(entity.orientation_deg % 360 if entity.is_rigid else
                      math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360),
            shape=entity.primitive or entity.kind, description=getattr(entity, 'description', ''),
            pitch_deg=d(entity.pitch_deg) if entity.is_rigid else None,
            roll_deg=d(entity.roll_deg) if entity.is_rigid else None))

    # Identity, reference and physical position.
    for entity in ordered:
        label = names.get(entity.key, entity.label or entity.key)
        picture = _picture(entity.picture)
        builder.add(Predicate.IDENTITY, entity.key,
                    IdentityValue(label, entity.name or entity.key, 'object' if entity.is_rigid else (entity.kind or 'object'),
                                  picture, bool(entity.present)),
                    frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                    source=Source.REFERENCE, certainty=Certainty.REPORTED,
                    measurement='scene registry')
        if picture is not None:
            proxy = proxies.get(entity.key) or {}
            builder.add(Predicate.REFERENCE, entity.key,
                        ReferenceValue(picture, proxy.get('color_name'), 'appearance'),
                        frame=CoordinateFrame.CATEGORICAL, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.REFERENCE, certainty=Certainty.REPORTED,
                        measurement='declared reference binding')
        builder.add(Predicate.POSITION, entity.key, _entity_position(entity),
                    frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                    source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                    measurement='resolved bounding volume')
        if not entity.is_human and entity.kind != 'wall':
            axis = entity.right if entity.half[0] >= entity.half[2] else entity.forward
            builder.add(Predicate.ORIENTATION, entity.key,
                        OrientationValue(_axis_name(axis, cardinal),
                                         d(entity.orientation_deg % 360 if entity.is_rigid else
                                           math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360),
                                         None, None, None, False),
                        frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                        measurement='long footprint axis')

    present_people = [entity for entity in ordered if entity.is_human and entity.present]
    relations = _relationships(analysis, set(by_key), names, by_key)
    staging = _staging_facts(present_people, by_key, cardinal)

    # Start-of-take orientation and anchored station for every present character.
    for person in present_people:
        parent = _character_parent(person, by_key)
        orientation = _orientation_facts(person, by_key, parent, cardinal)
        builder.add(Predicate.ORIENTATION, person.key,
                    OrientationValue(
                        body_direction=orientation.get('world'),
                        yaw_deg=d(math.degrees(math.atan2(person.forward[0], person.forward[2])) % 360),
                        facing_id=orientation.get('target').key if orientation.get('target') else None,
                        relation=orientation.get('relative'),
                        along_sign=('positive' if (orientation.get('along') or 0) > 0 else
                                    'negative' if (orientation.get('along') or 0) < 0 else None),
                        separated=bool(orientation.get('separated'))),
                    frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                    source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                    measurement='resolved body forward and footprint axes')
        data = staging.get(person.key, {})
        station_value = data.get('station')
        if station_value:
            parent_entity = data.get('parent')
            side = _axis_name(station_value['side_world_vector'], cardinal)
            u = station_value['u_from_negative_end']
            if u >= .5:
                end = _axis_name(station_value['long_axis_world'], cardinal)
                distance = station_value['distance_along_axis_to_positive_end_m']
            else:
                end = _axis_name((-station_value['long_axis_world'][0], 0.0,
                                  -station_value['long_axis_world'][2]), cardinal)
                distance = station_value['distance_along_axis_to_negative_end_m']
            builder.add(Predicate.RELATIVE_POSITION, person.key,
                        RelativePositionValue('station', parent_entity.key if parent_entity else None,
                                              side, station_value['side_local'], d(u),
                                              d(distance), end, None,
                                              'base point to long footprint edge',
                                              negative_end=_axis_name(
                                                  (-station_value['long_axis_world'][0], 0.0,
                                                   -station_value['long_axis_world'][2]), cardinal),
                                              positive_end=_axis_name(
                                                  station_value['long_axis_world'], cardinal)),
                        object_id=parent_entity.key if parent_entity else None,
                        frame=CoordinateFrame.ENTITY_LOCAL, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                        measurement='oriented footprint')
            builder.add(Predicate.DISTANCE, person.key,
                        DistanceValue(d(station_value['base_point_to_edge_m']),
                                      'base_point_to_footprint', 'long_edge', None),
                        object_id=parent_entity.key if parent_entity else None,
                        frame=CoordinateFrame.ENTITY_LOCAL, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                        unit='m', measurement='point to footprint')
        others = [other for other in present_people if other.key != person.key]
        if others:
            nearest = min(others, key=lambda other: anatomical_offset(person, other).value['distance_m'])
            offset = anatomical_offset(person, nearest).value
            builder.add(Predicate.RELATIVE_POSITION, person.key,
                        RelativePositionValue(
                            'nearest_character', nearest.key, None,
                            ('left' if offset['left_m'] > 1e-9 else 'right'
                             if offset['left_m'] < -1e-9 else 'level'),
                            None, None, None, None, 'anatomical centre offset',
                            local_forward=('ahead' if offset['forward_m'] > 1e-9 else 'behind'
                                           if offset['forward_m'] < -1e-9 else 'level'),
                            local_left_m=d(offset['left_m']),
                            local_forward_m=d(offset['forward_m'])),
                        object_id=nearest.key, frame=CoordinateFrame.ANATOMICAL,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, measurement='centre to centre')
            builder.add(Predicate.DISTANCE, person.key,
                        DistanceValue(d(offset['distance_m']), 'centre_to_centre',
                                      'nearest_character', None),
                        object_id=nearest.key, frame=CoordinateFrame.ANATOMICAL,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, unit='m', measurement='centre to centre')
        # Nearest other physical object, when it helps anchor the station.
        candidates = []
        for other in ordered:
            if other.key == person.key or other.kind not in ('object', 'opening'):
                continue
            if parent is not None and other.key == parent.key:
                continue
            fact = footprint_distance(person, other)
            if fact is None:
                continue
            candidates.append((fact.value['distance_m'], other))
        if candidates:
            distance, other = min(candidates, key=lambda item: (item[0], item[1].key))
            builder.add(Predicate.RELATIVE_POSITION, person.key,
                        RelativePositionValue('nearest_object', other.key, None, None, None,
                                              d(distance), None, None,
                                              'nearest other object footprint'),
                        object_id=other.key, frame=CoordinateFrame.WORLD,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, unit='m')
            builder.add(Predicate.DISTANCE, person.key,
                        DistanceValue(d(distance), 'nearest_object_gap', 'object', None),
                        object_id=other.key, frame=CoordinateFrame.WORLD,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, unit='m', measurement='nearest object footprint')
        # Nearest wall in the character's body frame.
        walls = [entity for entity in ordered if entity.kind == 'wall']
        for label, direction in (('ahead', person.forward),
                                 ('behind', (-person.forward[0], 0.0, -person.forward[2])),
                                 ('anatomical_left', person.right),
                                 ('anatomical_right', (-person.right[0], 0.0, -person.right[2]))):
            nearest_wall = None
            for wall in walls:
                fact = directional_box_distance(person, wall, direction)
                if fact is None:
                    continue
                distance = fact.value
                if nearest_wall is None or distance < nearest_wall[0]:
                    nearest_wall = (distance, wall)
            if nearest_wall is None:
                continue
            distance, wall = nearest_wall
            builder.add(Predicate.RELATIVE_POSITION, person.key,
                        RelativePositionValue('wall_relation', wall.key, None, None, None,
                                              d(distance), None, label, 'body frame wall distance'),
                        object_id=wall.key, frame=CoordinateFrame.ANATOMICAL,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, measurement='body-direction distance')

    # Wall proximity for every item, without asserting contact.
    for key in sorted(relations.get('wall_of', {})):
        wall = relations['wall_of'][key]
        gap = relations.get('wall_gap', {}).get(key)
        if wall is None:
            continue
        builder.add(Predicate.RELATIVE_POSITION, key,
                    RelativePositionValue('near_wall', wall, None, None, None,
                                          d(gap) if gap is not None else None,
                                          None, None, 'nearest wall footprint'),
                    object_id=wall, frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                    source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                    measurement='footprint distance')
        if gap is not None:
            builder.add(Predicate.DISTANCE, key,
                        DistanceValue(d(gap), 'footprint_gap', 'wall', None),
                        object_id=wall, frame=CoordinateFrame.WORLD,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, unit='m', measurement='footprint distance')
            if gap <= 1e-6:
                builder.add(Predicate.CONTACT, key,
                            ContactValue(wall, 'plan_footprints_touch_or_overlap',
                                         'oriented bounding footprints in plan'),
                            object_id=wall, frame=CoordinateFrame.WORLD,
                            scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                            certainty=Certainty.RESOLVED,
                            measurement='plan footprint distance is zero')

    # Support and containment only for an unambiguous chosen parent.
    primary = relations.get('primary', {})
    for key in sorted(primary):
        parent_id, kind = primary[key]
        if kind == 'above':
            relation = (relations.get('above', {}).get(key) or [])
            height = None
            for parent, value in relation:
                if parent.key == parent_id:
                    height = d(value.get('base_to_top_m'))
                    break
            builder.add(Predicate.SUPPORT, key,
                        SupportValue(parent_id, 'supported_on_top', height),
                        object_id=parent_id, frame=CoordinateFrame.WORLD,
                        scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                        certainty=Certainty.RESOLVED, measurement='footprint intersection and vertical gap')
        elif kind == 'inside':
            builder.add(Predicate.CONTAINMENT, key,
                        ContainmentValue(parent_id, 'inside_bounds'), object_id=parent_id,
                        frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                        measurement='volume containment')
    for key, candidates in sorted(relations.get('ambiguous', {}).items()):
        diagnostics.append(f'Ambiguous parent for {names.get(key, key)}; candidates are not '
                           f'reduced to one: {", ".join(str(item) for item in candidates)}')

    # Walls: descriptors and alignment.
    walls = [entity for entity in ordered if entity.kind == 'wall']
    wall_facts = wall_descriptors(walls)
    descriptors = {key: {'long': fact.value['long'], 'axis': fact.value['long_axis']}
                   for key, fact in wall_facts.items()}
    for wall in walls:
        value = wall_facts[wall.key].value
        builder.add(Predicate.ORIENTATION, wall.key,
                    OrientationValue(_axis_name(value['long_axis'], cardinal),
                                     d(math.degrees(math.atan2(wall.forward[0], wall.forward[2])) % 360),
                                     None, None, None, False),
                    frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                    source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                    measurement='wall long axis')
    for fact in architecture_relations(walls, descriptors):
        participants = list(fact.participants)
        if fact.relation == 'parallel wall axes' and len(participants) >= 2:
            builder.add(Predicate.ALIGNMENT, participants[0],
                        AlignmentValue('parallel', tuple(participants[1:]), None),
                        frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                        measurement='wall axes within 10 degrees')
        elif fact.relation == 'perpendicular wall axes' and len(participants) >= 2:
            builder.add(Predicate.ALIGNMENT, participants[0],
                        AlignmentValue('perpendicular', tuple(participants[1:]),
                                       d(fact.value) if isinstance(fact.value, (int, float)) else None),
                        frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                        source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                        measurement='undirected wall axis angle')
        elif fact.relation == 'nearest wall footprint gap' and len(participants) >= 2:
            value = fact.value if isinstance(fact.value, (int, float)) else None
            if value is not None:
                builder.add(Predicate.DISTANCE, participants[0],
                            DistanceValue(d(value), 'wall_footprint_gap', 'wall', None),
                            object_id=participants[1], frame=CoordinateFrame.WORLD,
                            scope=TemporalScope.WHOLE_TAKE, source=Source.GEOMETRY,
                            certainty=Certainty.RESOLVED, unit='m',
                            measurement='footprint distance')
        elif fact.relation == 'short wall nearest boundaries' and participants:
            value = fact.value or {}
            distance = value.get('distance_m')
            if distance is not None:
                builder.add(Predicate.DISTANCE, participants[0],
                            DistanceValue(d(distance), 'wall_footprint_gap', 'nearest_wall', None),
                            frame=CoordinateFrame.WORLD, scope=TemporalScope.WHOLE_TAKE,
                            source=Source.GEOMETRY, certainty=Certainty.RESOLVED,
                            unit='m', measurement='footprint distance')

    peripheral_by_shot = {shot.get('shot_id'): shot for shot in (peripheral or {}).get('shots', [])}
    shot_records: list[ShotRecord] = []

    for index, view in enumerate(analysis['shots']):
        shot = view['shot']
        edit = edits.get(shot.shot_id, {})
        first = _pose_frame(view)
        last = _last_frame(view)
        camera = None
        fov = None
        if first is not None and first.get('position') is not None:
            pose = pose_from_frame(first)
            camera = pose
            fov = d(first['fov_y_deg'])
        shot_records.append(ShotRecord(
            shot_id=shot.shot_id, index=index, start_s=d(shot.start_s), end_s=d(shot.end_s),
            mode=shot.mode, status=edit.get('status', 'unknown'),
            camera_x_m=d(camera.position[0]) if camera else None,
            camera_y_m=d(camera.position[1]) if camera else None,
            camera_z_m=d(camera.position[2]) if camera else None,
            target_x_m=d(camera.target[0]) if camera else None,
            target_y_m=d(camera.target[1]) if camera else None,
            target_z_m=d(camera.target[2]) if camera else None,
            fov_y_deg=fov,
            frame_indices=tuple(frame['frame_index'] for frame in view.get('frames') or ())))

        if camera is None or first is None:
            diagnostics.append(f'{shot.shot_id}: no evaluated camera position; shot facts are unavailable.')
            continue
        shot_fact_start = len(builder.facts)
        first_time = d(first['time_s'])
        projection_records = first.get('entities') or {}

        state = states_by_pose.get(pose_key(first))
        if state is None and context is not None:
            with_state = None
            try:
                with_state = context.composition_state(first)
            except Exception:
                with_state = None
            state = with_state
        state = state or {}
        peripheral_shot = peripheral_by_shot.get(shot.shot_id) or {}
        peripheral_initial = peripheral_shot.get('initial') or {}

        # Camera relation.
        anchor = None
        for entity in ordered:
            if entity.kind not in ('object', 'wall', 'opening', 'placeholder'):
                continue
            item = state.get(entity.key) or {}
            if item.get('status') not in ('visible', 'partly_occluded', 'in_frame'):
                continue
            if entity.kind not in ('opening', 'placeholder') and not (
                    item.get('raster_visible') or item.get('camera_visible')):
                continue
            ahead = ((entity.center[0] - camera.position[0]) * camera.forward[0] +
                     (entity.center[2] - camera.position[2]) * camera.forward[2])
            if ahead <= 0:
                continue
            position = footprint_position(camera.position, entity, 'camera')
            if position is None:
                continue
            distance = position.value['distance_m']
            if distance <= 3.5 and (anchor is None or distance < anchor[0]):
                anchor = (distance, entity, position.value)
        anchor_id = anchor[1].key if anchor else None
        anchor_side = anchor_end = None
        anchor_distance = anchor_above = None
        if anchor:
            distance, entity, value = anchor
            anchor_distance = d(distance)
            anchor_side, anchor_end = _world_side(entity, camera.position, cardinal)
            rise = camera.position[1] - entity.center[1] - entity.half[1]
            if value.get('side') == 'inside_footprint' and rise > 0:
                anchor_above = d(rise)
                anchor_side = anchor_end = None
        subject = None
        placement = view.get('placement') or {}
        for candidate in (placement.get('target_id'), placement.get('foreground_id')):
            if candidate and candidate in by_key:
                subject = by_key[candidate]
                break
        if subject is None:
            visible = [key for key, item in state.items()
                       if item.get('category') not in ('O', 'U')
                       and item.get('bounds') and by_key.get(key) is not None
                       and by_key[key].is_character]
            if len(visible) == 1:
                subject = by_key[visible[0]]
        subject_side = subject_angle = subject_offset = None
        eye_distance = eye_offset = None
        if subject is not None and subject.is_human:
            shape = _orientation_shape(subject, camera, cardinal, 'shot initial frame')
            subject_side = shape['side']
            subject_angle = shape['view']
            subject_offset = d(abs(shape['angle']) if shape['angle'] is not None else None)
            eye_distance = d(shape['distance'])
            eye_offset = d(shape['rise'])
        axis_relation_value = axis_angle = None
        if anchor:
            axes = footprint_axes(anchor[1])
            if axes is not None:
                relation, angle = axis_relation((camera.forward[0], camera.forward[2]),
                                                axes['long_axis'])
                axis_relation_value = ('along' if relation == 'parallel' else
                                       'across' if relation == 'perpendicular' else
                                       'diagonal' if relation else None)
                axis_angle = d(angle)
        correction = (placement.get('corrected_distance_m') or
                      placement.get('correction_m'))
        builder.add(Predicate.CAMERA, 'camera',
                    CameraRelationValue(shot.shot_id, d(camera.position[0]), d(camera.position[1]),
                                        d(camera.position[2]), d(camera.target[0]),
                                        d(camera.target[1]), d(camera.target[2]),
                                        _axis_name(camera.forward, cardinal), fov or Decimal('0'),
                                        shot.mode,
                                        anchor_id, anchor_side, anchor_end, anchor_distance,
                                        anchor_above,
                                        subject.key if subject else None, subject_side,
                                        subject_angle, subject_offset, eye_distance, eye_offset,
                                        axis_relation_value, axis_angle,
                                        d(correction) if correction is not None else None),
                    object_id=anchor_id, frame=CoordinateFrame.CAMERA,
                    scope=TemporalScope.SHOT, source=Source.GEOMETRY,
                    certainty=Certainty.RESOLVED, shot_id=shot.shot_id,
                    start_s=d(shot.start_s), end_s=d(shot.end_s),
                    measurement='resolved camera pose and placement')

        # The complete mathematical projection is one fact.  It is not a visible
        # screen bound: it may be larger than the frame and it is never clipped in
        # place.  Its intersection with the frame is derived separately.
        for key in sorted(by_key):
            box = (projection_records.get(key) or {}).get('bbox')
            if box is None:
                continue
            x_min, y_min, x_max, y_max = (d(box[0]), d(box[1]), d(box[2]), d(box[3]))
            if any(value is None for value in (x_min, y_min, x_max, y_max)):
                diagnostics.append(f'{shot.shot_id} {key}: non-finite projected bounds; '
                                   'no projected-bounds fact is emitted.')
                continue
            intersection = frame_intersection(x_min, x_max, y_min, y_max)
            builder.add(Predicate.PROJECTED_BOUNDS, key,
                        ProjectedBoundsValue(
                            x_min, x_max, y_min, y_max,
                            intersection.clipped_x_min, intersection.clipped_x_max,
                            intersection.clipped_y_min, intersection.clipped_y_max,
                            intersection.intersects, intersection.fully_inside,
                            intersection.fully_outside, intersection.edges,
                            'mathematical_projection'),
                        frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                        source=Source.RENDERED, certainty=Certainty.PROJECTED,
                        shot_id=shot.shot_id, start_s=d(shot.start_s),
                        end_s=d(shot.end_s),
                        measurement='full mathematical projection; frame intersection is separate',
                        uncertainty='a frame intersection is not proof of visible pixels')

        bounds_by_id = {}
        for key in sorted(state):
            item = state[key]
            entity = by_key.get(key)
            if entity is None:
                continue
            peripheral_entry = (peripheral_initial.get('characters' if entity.is_character else 'entities') or {}).get(key) or {}
            raw = dict(item)
            if 'camera_visible' not in raw:
                raw['camera_visible'] = bool(raw.get('raster_visible'))
            visibility = visibility_state(entity, raw, peripheral_entry,
                                          report_object_occlusion, 'shot initial frame').value
            certainty = _certainty(visibility.get('basis'))
            builder.add(Predicate.VISIBILITY, key,
                        VisibilityValue(visibility.get('category'), visibility.get('basis'),
                                        visibility.get('projection_status'),
                                        visibility.get('peripheral_category')),
                        frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                        source=Source.RENDERED, certainty=certainty, shot_id=shot.shot_id,
                        start_s=d(shot.start_s), end_s=d(shot.start_s) if last is first else d(shot.end_s),
                        measurement='presence, projection and observation')
            bounds_type = item.get('bounds_type')
            raster_visible = bool(item.get('raster_visible'))
            proxy_visible = bool(item.get('camera_visible'))
            confirmed = bounds_type == 'visible' and raster_visible
            approximate = bounds_type == 'approximate-visible' and proxy_visible
            if not (confirmed or approximate) or 'bounds' not in item:
                continue
            bounds = tuple(d(value) for value in item['bounds'])
            if any(value is None or value < 0 or value > 1 for value in bounds):
                diagnostics.append(
                    f'{shot.shot_id} {key}: visible bounds are outside [0,1]; only the '
                    'separate projected-bounds fact is kept.')
                continue
            region = screen_region_axes(bounds, 'shot initial frame', (key,)).value
            area = item.get('visible_frame_area_pct')
            builder.add(Predicate.SCREEN_BOUNDS, key,
                        ScreenBoundsValue(bounds[0], bounds[2], bounds[1], bounds[3],
                                          'visible' if confirmed else 'approximate-visible',
                                          d(area), region['horizontal'], region['vertical']),
                        frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                        source=Source.RENDERED,
                        certainty=(Certainty.RASTER_CONFIRMED if confirmed
                                   else Certainty.PROXY_CONFIRMED),
                        shot_id=shot.shot_id, start_s=d(shot.start_s),
                        end_s=d(shot.start_s) if last is first else d(shot.end_s),
                        measurement=('confirmed visible mask bounds' if confirmed
                                     else 'depth-tested approximate visible bounds'))
            # Interval relations use float arithmetic; the typed fact keeps Decimal.
            bounds_by_id[key] = tuple(float(value) for value in bounds)
            if area is not None:
                builder.add(Predicate.SCREEN_AREA, key,
                            ScreenAreaValue(d(area), d(item.get('visible_fraction_pct')),
                                            'raster_pixels' if confirmed else 'proxy_bounds'),
                            frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                            source=Source.RENDERED,
                            certainty=(Certainty.RASTER_CONFIRMED if confirmed
                                       else Certainty.PROXY_CONFIRMED),
                            shot_id=shot.shot_id, start_s=d(shot.start_s),
                            end_s=d(shot.start_s) if last is first else d(shot.end_s),
                            unit='% of frame area',
                            measurement='confirmed visible frame area' if confirmed
                            else 'approximate visible frame area')
            if item.get('depth_m') is not None:
                measurement = item.get('surface_depth_measurement') or {}
                surface = measurement.get('visible_surface') or {}
                builder.add(Predicate.DEPTH, key,
                            DepthValue(d(item['depth_m']), d(surface.get('near_m')),
                                       d(surface.get('far_m')), item.get('band') or 'unknown'),
                            frame=CoordinateFrame.CAMERA, scope=TemporalScope.SHOT,
                            source=Source.RENDERED,
                            certainty=(Certainty.RASTER_CONFIRMED if confirmed and surface
                                       else Certainty.PROXY_CONFIRMED if approximate
                                       else Certainty.PROJECTED),
                            shot_id=shot.shot_id, start_s=d(shot.start_s),
                            end_s=d(shot.start_s) if last is first else d(shot.end_s),
                            unit='m',
                            measurement='camera-space centre depth and confirmed visible surface range'
                            if confirmed and surface else
                            'camera-space centre depth and approximate visible range')
            occluders = tuple(str(value) for value in item.get('occluders') or ())
            status = item.get('status')
            fraction = item.get('visible_fraction_pct')
            significant = status == 'fully_occluded' or fraction is None or fraction < 99
            if (occluders or status in ('partly_occluded', 'fully_occluded')) and significant:
                builder.add(Predicate.OCCLUSION, key,
                            OcclusionValue(occluders,
                                           'fully_occluded' if status == 'fully_occluded' else 'partly_occluded',
                                           d(item.get('visible_fraction_pct'))),
                            frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                            source=Source.RENDERED,
                            certainty=(Certainty.RASTER_CONFIRMED if confirmed
                                       else Certainty.PROXY_CONFIRMED),
                            shot_id=shot.shot_id, start_s=d(shot.start_s),
                            end_s=d(shot.start_s) if last is first else d(shot.end_s),
                            measurement='occluding ID pixels' if confirmed
                            else 'depth-tested proxy occlusion')
            if confirmed:
                edges = tuple(str(edge) for edge in item.get('frame_edges') or ())
                if edges:
                    builder.add(Predicate.CROP, key, CropValue(edges, 'raster_mask'),
                                frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                                source=Source.RENDERED, certainty=Certainty.RASTER_CONFIRMED,
                                shot_id=shot.shot_id, start_s=d(shot.start_s),
                                end_s=d(shot.start_s) if last is first else d(shot.end_s),
                                measurement='visible mask touching a frame edge')
            if entity.is_human:
                shape = _orientation_shape(entity, camera, cardinal, 'shot initial frame')
                orientation = _orientation_facts(entity, by_key,
                                                 _character_parent(entity, by_key), cardinal,
                                                 'shot initial frame')
                builder.add(Predicate.CAMERA_VIEW, key,
                            CameraViewValue(shot.shot_id, key, shape['side'], shape['view'],
                                            d(abs(shape['angle']) if shape['angle'] is not None else None),
                                            shape['body'], orientation.get('world'),
                                            d(shape['distance']), d(shape['rise'])),
                            frame=CoordinateFrame.CAMERA, scope=TemporalScope.SHOT,
                            source=Source.RENDERED, certainty=Certainty.RESOLVED,
                            shot_id=shot.shot_id, start_s=d(shot.start_s),
                            end_s=d(shot.start_s) if last is first else d(shot.end_s),
                            measurement='resolved camera and body vectors')

        if bounds_by_id:
            order_bounds = {key: value for key, value in bounds_by_id.items()
                            if by_key.get(key) is not None
                            and (by_key[key].is_character
                                 or (anchor and key == anchor[1].key))}
            _screen_interval_facts(builder, shot.shot_id, TemporalScope.SHOT, d(shot.start_s),
                                   order_bounds, by_key)

        # Projected long axis of the anchor object.
        if anchor:
            axis = projected_axis(camera, anchor[1], aspect, 'shot initial frame')
            if axis is not None:
                value = axis.value
                near, far = value['near'], value['far']
                dx, dy = value['screen_dx'], value['screen_dy']
                if not value.get('frame_runs'):
                    kind = 'outside'
                elif value.get('near_plane_clipped'):
                    kind = 'clipped'
                elif value['polyline'][0][0] < 0 or value['polyline'][0][0] > 1 or \
                        value['polyline'][0][1] < 0 or value['polyline'][0][1] > 1:
                    kind = 'enters'
                elif value['polyline'][-1][0] < 0 or value['polyline'][-1][0] > 1 or \
                        value['polyline'][-1][1] < 0 or value['polyline'][-1][1] > 1:
                    kind = 'leaves'
                else:
                    kind = 'inside'
                orientation = ('horizontal' if abs(dy) <= 0.25 * abs(dx) else
                               'vertical' if abs(dx) <= 0.25 * abs(dy) else 'diagonal')
                screen_direction = ('screen_right' if dx > 0 else 'screen_left') if abs(dx) > 0.02 else None
                depth_direction = ('recedes' if value['depth_delta_m'] > 0 else
                                   'approaches' if value['depth_delta_m'] < 0 else 'level')
                builder.add(Predicate.SCREEN_AXIS, anchor[1].key,
                            ScreenAxisValue(kind, d(near[0]), d(near[1]), d(far[0]), d(far[1]),
                                            orientation, screen_direction, depth_direction,
                                            not bool(value.get('frame_runs'))),
                            frame=CoordinateFrame.SCREEN, scope=TemporalScope.SHOT,
                            source=Source.RENDERED, certainty=Certainty.PROJECTED,
                            shot_id=shot.shot_id, start_s=d(shot.start_s),
                            end_s=d(shot.start_s) if last is first else d(shot.end_s),
                            measurement='near-clipped projected top axis',
                            uncertainty='sampled polyline; screen orientation and depth are independent')

        # Camera movement between keyframes. Automatic cinematic trajectories are
        # reported once as an aggregate displacement, including vertical travel.
        keyframes = edit.get('keyframes') or []
        motion_meta = edit.get('cinematic_motion')
        if motion_meta and len(keyframes) >= 2:
            first_key, last_key = keyframes[0], keyframes[-1]
            start = d(first_key['time_s'])
            end = d(last_key['time_s'])
            a, b = first_key['position_m'], last_key['position_m']
            dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            horizontal = math.hypot(dx, dz)
            distance = math.sqrt(dx * dx + dy * dy + dz * dz)
            if horizontal > 1e-6:
                toward = _axis_name((dx, 0.0, dz), cardinal)
            elif abs(dy) > 1e-6:
                toward = 'up' if dy > 0 else 'down'
            else:
                toward = None
            details = []
            label = motion_meta.get('label')
            if label:
                details.append(str(label))
            if abs(dy) > 1e-6:
                details.append(f'vertical displacement {dy:+.3f} m')
            fov_change = last_key['fov_y_deg'] - first_key['fov_y_deg']
            if abs(fov_change) > 1e-6:
                details.append(f'FOV {first_key["fov_y_deg"]:.3f} to {last_key["fov_y_deg"]:.3f} degrees')
            detail = '; '.join(details) or None
            if distance > 1e-6 or detail:
                builder.add(Predicate.CAMERA_MOVE, 'camera',
                            EventValue('camera_move', start, end, None, None, 'camera',
                                       d(distance), toward, detail),
                            frame=CoordinateFrame.CAMERA, scope=TemporalScope.INTERVAL,
                            source=Source.RENDERED, certainty=Certainty.RESOLVED,
                            shot_id=shot.shot_id, start_s=start, end_s=end,
                            unit='m', measurement='aggregated automatic cinematic trajectory')
        else:
            for first_key, second_key in zip(keyframes, keyframes[1:]):
                start = d(first_key['time_s'])
                end = d(second_key['time_s'])
                a, b = first_key['position_m'], second_key['position_m']
                dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                horizontal = math.hypot(dx, dz)
                distance = math.sqrt(dx * dx + dy * dy + dz * dz)
                if horizontal > 1e-6:
                    toward = _axis_name((dx, 0.0, dz), cardinal)
                elif abs(dy) > 1e-6:
                    toward = 'up' if dy > 0 else 'down'
                else:
                    toward = None
                detail = None
                if abs(second_key['fov_y_deg'] - first_key['fov_y_deg']) > 1e-6:
                    detail = (f'FOV {first_key["fov_y_deg"]:.3f} to {second_key["fov_y_deg"]:.3f} degrees')
                if distance > 1e-6 or detail:
                    builder.add(Predicate.CAMERA_MOVE, 'camera',
                                EventValue('camera_move', start, end, None, None, 'camera',
                                           d(distance), toward, detail),
                                frame=CoordinateFrame.CAMERA, scope=TemporalScope.INTERVAL,
                                source=Source.RENDERED, certainty=Certainty.RESOLVED,
                                shot_id=shot.shot_id, start_s=start, end_s=end,
                                unit='m', measurement='interpolated camera keyframes')

        # Per-frame visibility transitions and character motion.
        previous_records = None
        previous_entities = None
        previous = first
        moving: dict[str, tuple[Decimal, tuple]] = {}
        for frame in view.get('frames') or ():
            current_records = frame.get('entities') or {}
            current_entities = frame.get('scene_entities')
            when = d(frame['time_s'])
            if previous_records is not None:
                for key in sorted(set(previous_records) | set(current_records)):
                    entity = by_key.get(key)
                    if entity is None:
                        continue
                    blocker = None
                    if entity.kind == 'placeholder':
                        before = _plane_category((states_by_pose.get(pose_key(previous)) or {}).get(key))
                        current = (states_by_pose.get(pose_key(frame)) or {}).get(key) or {}
                        after = _plane_category(current)
                        blockers = current.get('occluders', ())
                        if len(blockers) == 1:
                            blocker = blockers[0]
                    elif entity.is_character:
                        before = _screen_category(previous_records.get(key))
                        after = _screen_category(current_records.get(key))
                    else:
                        continue
                    if before == after:
                        continue
                    cause = _moved_cause(previous, frame, previous_entities, current_entities)
                    detail = _exit_direction(current_records.get(key)) if entity.is_character else None
                    builder.add(Predicate.VISIBILITY_CHANGE, key,
                                EventValue('visibility_change', when, None, before, after,
                                           cause, None, None, detail),
                                frame=CoordinateFrame.SCREEN, scope=TemporalScope.INSTANT,
                                source=Source.RENDERED, object_id=blocker,
                                certainty=(Certainty.RASTER_CONFIRMED if 'VISIBLE' in (before, after)
                                           else Certainty.SAMPLED if entity.kind == 'placeholder'
                                           else Certainty.PROJECTED),
                                shot_id=shot.shot_id, start_s=when, end_s=when,
                                measurement='frame-by-frame projection and occlusion state')
            # Character movement segments from resolved per-frame entities.
            positions = {entity.key: entity.center
                         for entity in (current_entities or analysis['entities'])}
            for entity in present_people:
                center = positions.get(entity.key)
                if center is None:
                    continue
                start = moving.get(entity.key)
                if previous_entities is not None:
                    previous_center = {item.key: item.center
                                       for item in (previous_entities or ())}.get(entity.key)
                    changed = previous_center is not None and any(
                        abs(a - b) > 1e-4 for a, b in zip(previous_center, center))
                    if changed and start is None:
                        moving[entity.key] = (when, center)
                    elif not changed and start is not None:
                        begin, origin = moving.pop(entity.key)
                        dx, dz = center[0] - origin[0], center[2] - origin[2]
                        distance = math.hypot(dx, dz)
                        if distance > 1e-4:
                            builder.add(Predicate.CHARACTER_MOVE, entity.key,
                                        EventValue('character_move', begin, when, None, None,
                                                   'resolved_motion', d(distance),
                                                   _axis_name((dx, 0.0, dz), cardinal), None),
                                        frame=CoordinateFrame.WORLD,
                                        scope=TemporalScope.INTERVAL, source=Source.MOTION,
                                        certainty=Certainty.RESOLVED, shot_id=shot.shot_id,
                                        start_s=begin, end_s=when, unit='m',
                                        measurement='resolved character positions')
            previous = frame
            previous_records = current_records
            previous_entities = current_entities

        if moving and last is not None:
            end_time = d(last['time_s'])
            for key, (begin, origin) in sorted(moving.items()):
                current = {entity.key: entity.center
                           for entity in (last.get('scene_entities') or analysis['entities'])}
                center = current.get(key)
                if center is None:
                    continue
                dx, dz = center[0] - origin[0], center[2] - origin[2]
                distance = math.hypot(dx, dz)
                if distance > 1e-4:
                    builder.add(Predicate.CHARACTER_MOVE, key,
                                EventValue('character_move', begin, end_time, None, None,
                                           'resolved_motion', d(distance),
                                           _axis_name((dx, 0.0, dz), cardinal), None),
                                frame=CoordinateFrame.WORLD, scope=TemporalScope.INTERVAL,
                                source=Source.MOTION, certainty=Certainty.RESOLVED,
                                shot_id=shot.shot_id, start_s=begin, end_s=end_time,
                                unit='m', measurement='resolved character positions')

        # Apparent scale change across the shot (only when the shot is longer than one pose).
        if last is not None and first is not last:
            first_state = state
            last_state = states_by_pose.get(pose_key(last)) or {}
            for key in sorted(first_state):
                a = (first_state.get(key) or {}).get('bounds')
                b = (last_state.get(key) or {}).get('bounds')
                entity = by_key.get(key)
                if not a or not b or entity is None or not entity.is_character:
                    continue
                before_height, after_height = a[3] - a[1], b[3] - b[1]
                if abs(after_height - before_height) >= 0.05:
                    builder.add(Predicate.SCALE_CHANGE, key,
                                EventValue('scale_change', d(last['time_s']), None,
                                           f'{before_height * 100:.1f}%', f'{after_height * 100:.1f}%',
                                           'camera', None, None,
                                           'apparent height of the visible bounds'),
                                frame=CoordinateFrame.SCREEN, scope=TemporalScope.INTERVAL,
                                source=Source.RENDERED, certainty=Certainty.SAMPLED,
                                shot_id=shot.shot_id, start_s=d(shot.start_s),
                                end_s=d(last['time_s']),
                                measurement='visible bounds height')

        # Composition, camera, distance, depth and visibility facts above describe one
        # sampled frame.  They must not claim to hold for the whole shot; only the
        # explicit camera/character/visibility events carry later states.
        for index in range(shot_fact_start, len(builder.facts)):
            fact = builder.facts[index]
            if fact.shot_id == shot.shot_id and fact.temporal_scope == TemporalScope.SHOT:
                builder.facts[index] = replace(fact, temporal_scope=TemporalScope.FRAME,
                                               start_s=first_time, end_s=first_time)

    # Structured speech: the authored performance source, never spatial geometry.
    # The upstream contract declaration means the structured block is required; a
    # storyboard that declares it and then omits it fails closed instead of being
    # imported by the legacy prose scanner.
    speech_block = build_speech_block(prompt, names,
                                      {entity.key: _picture(entity.picture)
                                       for entity in ordered if entity.is_human},
                                      {entity.key for entity in ordered if entity.is_human},
                                      take_start_s=Decimal('0'),
                                      take_end_s=d(analysis.get('duration_s')),
                                      require_structured=CONTRACT_OPEN in (prompt or ''))
    speech = []
    address_errors = []
    character_names = {entity.key: names.get(entity.key, entity.name)
                       for entity in ordered if entity.is_human}
    for event in speech_block.get('events', []):
        try:
            addressee_ids = _speech_addressee_ids(event, character_names)
        except ValueError as exc:
            address_errors.append(str(exc))
            addressee_ids = ()
        speech.append(SpeechRecord(
            event['event_id'], event['actor_id'], int(event['picture']), event['language'],
            event['text'], Decimal(str(event['start_s'])), Decimal(str(event['end_s'])),
            event.get('source_quote'), addressee_ids))
    speech = tuple(speech)
    unresolved = tuple(str(item) for item in speech_block.get('unresolved') or ()) + tuple(address_errors)
    complete = bool(speech_block.get('complete', True)) and not address_errors
    if not complete:
        diagnostics.append('Structured speech block is incomplete: ' +
                           ('; '.join(unresolved) if unresolved else 'unresolved speech lines'))

    return FactRegistry(
        entities=tuple(records), shots=tuple(shot_records), facts=tuple(builder.facts),
        speech=speech, author_text=prompt or '',
        duration_s=d(analysis.get('duration_s')) or Decimal('0'),
        fps=d(analysis.get('fps')) or Decimal('24'),
        aspect=str(analysis.get('aspect_text') or '16:9'),
        diagnostics=tuple(diagnostics),
        provenance=(('generator', 'SpatialDirector Render analysis'),
                    ('render_schema', str(analysis.get('scene_schema') or ''))),
        speech_complete=complete, speech_unresolved=unresolved,
        scene_type=str((analysis.get('scene') or {}).get('scene_type') or 'INTERIOR'),
        object_tracks=tuple(item for item in (analysis.get('camera_document') or {}).get('object_tracks', ())
                            if isinstance(item, dict) and item.get('char_id') in analysis.get('animated_object_ids', ())))
