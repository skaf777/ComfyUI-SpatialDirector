"""Semantic Compiler Input V4.

The mathematical scene, camera and visibility analysis is already complete. This module only
turns those resolved values into a compact, readable description for the prompt compiler: world
layout, character staging and the actual shot compositions. It never re-projects the scene, never
uses the old V3 text as input, and never invents an alternative spatial solution.
"""
import contextvars
import copy
import math
import re
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

from .compiler import compiler_scene, rendered_edit
from .orientation import BODY_PHRASES, _link, _orientation
from .peripheral_context import _apply_patch, _cardinal
from .projection import pose_from_frame
from .render import HEIGHT, WIDTH
from .scene_projection import _registered
from .text_numbers import (degrees as _angle_text, metre_range as _metre_range,
                           metres as _metres, number as _num, percent as _pct)
from .speech_events import build_speech_block, render_speech_block
from .spatial_relationships import (
    furniture_axes,
    screen_axis_direction,
    surface_samples_around,
)
from .unified_spatial_facts import (anatomical_footprint, anatomical_offset, architecture_relations, background_relations, body_orientation, bounds_above,
                                    camera_above_footprint, camera_furniture_alignment, camera_track_change, camera_world_axis,
                                    common_station, horizontal_distance,
                                    bounds_containment, depth_measurement, footprint_distance,
                                    depth_order, depth_zones, directional_box_distance,
                                    footprint_position, footprint_separation, nearby_wall_candidates,
                                    opening_wall_candidates, parent_candidates, projected_axis,
                                    screen_interval_groups, screen_intervals, station, visibility_state,
                                    wall_descriptors, wall_extent, wall_position,
                                    visible_pixel_centre)

SCHEMA = 'spatialdirector.semantic_compiler_input/4'

_CARDINAL_WORDS = {'N': 'north', 'NE': 'north-east', 'E': 'east', 'SE': 'south-east',
                   'S': 'south', 'SW': 'south-west', 'W': 'west', 'NW': 'north-west'}
_BODY_PHRASES = BODY_PHRASES

_DISPLAY_NAMES = contextvars.ContextVar('spatial_display_names', default=None)


@contextmanager
def names_scope(names):
    """Expose one registry of display names for the duration of a serialization."""
    token = _DISPLAY_NAMES.set(names)
    try:
        yield names
    finally:
        _DISPLAY_NAMES.reset(token)


def pose_key(frame):
    return (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))


def collector(storage):
    def observe(frame, composition, shot_state, extras=None):
        # The reports already calculated these states with the actual ID/depth buffers.
        storage['states'][pose_key(frame)] = copy.deepcopy(composition)
        if extras is not None and 'extras' in storage:
            storage['facts'].record(pose_key(frame), frame['frame_index'],
                                    extras['depth_facts'], extras['visible_centres'])
            if extras.get('screen_facts'):
                storage['facts'].record_facts(
                    pose_key(frame), frame['frame_index'],
                    {(name, key): fact for key, values in extras['screen_facts'].items()
                     for name, fact in values.items()})
            storage['extras'][pose_key(frame)] = {'background': extras['background']}
    return observe


def collect_frame_extras(frame, entities, physical, buffers, composition, shot_state, depth_facts=None):
    """Compact buffer-derived values, extracted while the raster is still in memory.

    Only depth ranges and nearby surface IDs are kept. Full ID and depth buffers are
    never stored in the compact frame collection.
    """
    from .unified_spatial_facts import frame_edges, screen_region
    ids, depth = buffers
    extras = {'depth_facts': {}, 'visible_centres': {}, 'background': {}, 'screen_facts': {}}
    pose = pose_from_frame(frame)
    scope = 'sampled pose; frame membership stored separately'
    index_of = {}
    for index, entity in enumerate(physical):
        index_of[entity.key] = index
        fact = (depth_facts[entity.key] if depth_facts is not None else
                depth_measurement(pose, entity, ids, depth, index, scope))
        extras['depth_facts'][entity.key] = fact
        centre = visible_pixel_centre(entity, ids, index, scope)
        if centre:
            extras['visible_centres'][entity.key] = centre
        bounds = (composition.get(entity.key) or {}).get('bounds')
        if bounds:
            extras['screen_facts'][entity.key] = {
                'screen_region': screen_region(bounds, scope, (entity.key,)),
                'frame_edges': frame_edges(bounds, scope, (entity.key,)),
            }
    for entity in physical:
        if not entity.is_human:
            continue
        state = composition.get(entity.key, {})
        bounds = state.get('bounds')
        if not bounds or not (state.get('raster_visible') or state.get('camera_visible')):
            continue
        samples = surface_samples_around(ids, depth, bounds, index_of[entity.key])
        by_key = {}
        for index, values in samples.items():
            if not 0 <= index < len(physical):
                continue
            key = physical[index].key
            if key != entity.key:
                by_key[key] = values
        if by_key:
            extras['background'][entity.key] = by_key
    return extras



# --- small value helpers --------------------------------------------------------------------------------------------

def _angle(value):
    return _angle_text(value)


def _range_text(first, second):
    return _metre_range(first, second)


def _time(value):
    return f'{value:.3f}'


def _sentence_case(text):
    return text[:1].upper() + text[1:] if text else text


def _picture(raw):
    value = raw.get('picture')
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().strip('<>').strip()
    return text or None


def _length2(vector):
    return math.hypot(vector[0], vector[2])


def _unit2(vector):
    length = _length2(vector)
    if length < 1e-9:
        return None
    return (vector[0] / length, vector[2] / length)


def _axis_name(vector, cardinal_directions):
    """A world direction in confirmed compass terms, or an explicit world-axis expression."""
    direction = _unit2(vector)
    if direction is None:
        return 'vertical'
    compass = _cardinal([direction[0], 0.0, direction[1]], cardinal_directions)
    if compass:
        return _CARDINAL_WORDS[compass]
    x, z = direction
    if abs(x) >= .95 and abs(z) < .1:
        return 'world +X' if x > 0 else 'world -X'
    if abs(z) >= .95 and abs(x) < .1:
        return 'world +Z' if z > 0 else 'world -Z'
    if abs(z) < .1:
        return 'world +X' if x > 0 else 'world -X'
    if abs(x) < .1:
        return 'world +Z' if z > 0 else 'world -Z'
    return f'world ({_num(x)} X, {_num(z)} Z)'


def _axis_pair(vector, cardinal_directions):
    """Positive/negative names for an undirected axis along a local box side."""
    compass = _cardinal([vector[0], 0.0, vector[2]], cardinal_directions)
    if compass:
        opposite = {'N': 'south', 'S': 'north', 'E': 'west', 'W': 'east',
                    'NE': 'south-west', 'SW': 'north-east', 'NW': 'south-east', 'SE': 'north-west'}[compass]
        return _CARDINAL_WORDS[compass], opposite
    if abs(vector[0]) >= abs(vector[2]):
        return ('world +X', 'world -X') if vector[0] >= 0 else ('world -X', 'world +X')
    return ('world +Z', 'world -Z') if vector[2] >= 0 else ('world -Z', 'world +Z')


def _local_end_text(u, positive, negative):
    if u < .34:
        return f'toward the {negative} end ({_pct(u * 100)} from that end)'
    if u > .66:
        return f'toward the {positive} end ({_pct((1 - u) * 100)} from that end)'
    return f'near its middle ({_pct(u * 100)} from the {negative} end)'


def _screen_span(bounds):
    if not bounds:
        return None
    left, right = bounds[0] * 100, bounds[2] * 100
    digits = 1 if right - left < 1 else 0
    return f'horizontal {_pct(left, digits)}–{_pct(right, digits)} of frame width'


def _screen_centre_x(bounds):
    return (bounds[0] + bounds[2]) / 2 if bounds else None


def _screen_vertical(bounds):
    if not bounds:
        return None
    top, bottom = bounds[1] * 100, bounds[3] * 100
    digits = 1 if bottom - top < 1 else 0
    return f'vertical {_pct(top, digits)}–{_pct(bottom, digits)} of frame height'


def _screen_extent(bounds):
    horizontal = _screen_span(bounds)
    vertical = _screen_vertical(bounds)
    if horizontal and vertical:
        return horizontal + '; ' + vertical
    return horizontal or vertical


def _screen_point(point):
    return f'X {_pct(point[0] * 100)}, Y {_pct(point[1] * 100)}'


def _screen_region_word(bounds):
    if not bounds:
        return 'outside the frame'
    width = bounds[2] - bounds[0]
    centre = (bounds[0] + bounds[2]) / 2
    if width >= .6:
        return 'across most of the frame width'
    if centre < 1 / 3:
        return 'the left portion of the frame'
    if centre > 2 / 3:
        return 'the right portion of the frame'
    return 'the central portion of the frame'


def _furniture_position_label(furniture, point, cardinal):
    axes = furniture_axes(furniture)
    fact = footprint_position(point, furniture)
    station = (fact.value['along_m'], fact.value['lateral_m']) if fact else None
    side = fact.value['side'] if fact else None
    if axes is None or station is None or side is None:
        return 'an unclassified position'
    if side == 'inside_footprint':
        return 'inside its footprint'
    if side.startswith('long_side_'):
        sign = 1 if side.endswith('positive') else -1
        direction = (axes['short_axis'][0] * sign, 0.0, axes['short_axis'][1] * sign)
        return f'{_axis_name(direction, cardinal)} long side'
    if side.startswith('short_end_'):
        sign = 1 if side.endswith('positive') else -1
        direction = (axes['long_axis'][0] * sign, 0.0, axes['long_axis'][1] * sign)
        return f'{_axis_name(direction, cardinal)} end'
    along, lateral = station
    long_sign = 1 if along > 0 else -1
    short_sign = 1 if lateral > 0 else -1
    long_direction = (axes['long_axis'][0] * long_sign, 0.0, axes['long_axis'][1] * long_sign)
    short_direction = (axes['short_axis'][0] * short_sign, 0.0, axes['short_axis'][1] * short_sign)
    return (f'corner sector toward the {_axis_name(long_direction, cardinal)} end '
            f'and the {_axis_name(short_direction, cardinal)} side')


def _edge_text(edges):
    if not edges:
        return ''
    names = {'left': 'left', 'right': 'right', 'top': 'top', 'bottom': 'bottom'}
    return 'continues beyond the ' + ', '.join(names.get(edge, edge) for edge in edges) + ' edge' + ('s' if len(edges) > 1 else '')


def _outside_text(bounds):
    if not bounds:
        return 'outside the frame'
    left, top, right, bottom = bounds
    horizontal = 'left' if right < 0 else 'right' if left > 1 else ''
    vertical = 'top' if bottom < 0 else 'bottom' if top > 1 else ''
    if horizontal and vertical:
        return f'beyond the {vertical}-{horizontal} corner of the frame'
    if horizontal:
        return f'beyond the screen-{horizontal} edge'
    if vertical:
        return f'beyond the {vertical} edge'
    if left < 0 and right > 1 and top > 1:
        return 'below the frame, across its width'
    if left < 0 and right > 1 and bottom < 0:
        return 'above the frame, across its width'
    return 'outside the frame'


def _camera_axis_phrase(pose, cardinal_directions):
    def describe(vector, label):
        fact = camera_world_axis(pose, vector, label, 'shot initial frame')
        if fact is None:
            return f'{label} has no horizontal screen direction'
        lateral = fact.value['camera_right']
        depth = fact.value['camera_forward']
        if lateral >= .35:
            return f'{label} has a screen-right camera-basis component ({_num(lateral)})'
        if lateral <= -.35:
            return f'{label} has a screen-left camera-basis component ({_num(lateral)})'
        if depth >= .35:
            return f'{label} points into the screen, away from the camera'
        if depth <= -.35:
            return f'{label} points out of the screen, toward the camera'
        return f'{label} is close to the view axis'

    x_label = 'world +X'
    z_label = 'world +Z'
    compass_x = _cardinal([1.0, 0.0, 0.0], cardinal_directions)
    compass_z = _cardinal([0.0, 0.0, 1.0], cardinal_directions)
    if compass_x:
        x_label += f' ({_CARDINAL_WORDS[compass_x]})'
    if compass_z:
        z_label += f' ({_CARDINAL_WORDS[compass_z]})'
    return f'{describe((1.0, 0.0, 0.0), x_label)}; {describe((0.0, 0.0, 1.0), z_label)}'


def _view_text(pose, cardinal_directions):
    return 'Camera looks toward ' + _axis_name(pose.forward, cardinal_directions)


def _body_text(entity, cardinal_directions):
    return 'Body faces ' + _axis_name(entity.forward, cardinal_directions)


def _orientation_shape(entity, pose, cardinal_directions, time_scope='shot initial frame'):
    info = _orientation(pose, entity, time_scope)
    side = info['anatomical_side']
    if side == 'front':
        relation = 'front'
    elif side == 'rear':
        relation = 'rear'
    elif side == 'unresolved':
        relation = 'unresolved'
    else:
        relation = 'anatomical ' + side
    return {'side': relation, 'view': info['view_type'], 'angle': info['signed_view_angle_deg'],
            'distance': info['camera_distance_m'], 'rise': info['camera_rise_m'],
             'body': info['body_screen_direction']}


def parent_name(entity):
    """Canonical identity from the one scene registry, or the entity's own label."""
    names = _DISPLAY_NAMES.get()
    if names and entity.key in names:
        return names[entity.key]
    return entity.label or entity.name or entity.key


def _visible_parts(coverage):
    visible, clipped, hidden, outside, unresolved = [], [], [], [], []
    for part, status in coverage.items():
        if status.startswith('visible'):
            (clipped if 'boundary' in status else visible).append(part)
        elif status.startswith('partially occluded'):
            hidden.append(part)
        elif status.startswith('occluded'):
            hidden.append(part)
        elif status.startswith('outside frame'):
            outside.append(part)
        else:
            unresolved.append(part)
    return visible, clipped, hidden, outside, unresolved


def _parts_sentence(coverage):
    visible, clipped, hidden, outside, unresolved = _visible_parts(coverage)
    chunks = []
    if visible:
        chunks.append(', '.join(visible) + ' visible')
    if clipped:
        chunks.append(', '.join(clipped) + ' visible to the frame boundary')
    if hidden:
        chunks.append(', '.join(hidden) + ' partly or fully hidden')
    if unresolved:
        chunks.append(', '.join(unresolved) + ' unresolved at the raster crop')
    if outside:
        chunks.append(', '.join(outside) + ' beyond the frame')
    text = '; '.join(chunks)
    return text[:1].upper() + text[1:] if text else text


# --- registry and permanent geometry ---------------------------------------------------------------------------------

def _relevant_ids(analysis, full, peripheral):
    scene = compiler_scene(analysis, full)
    ids = {key for _, _, key in _registered(scene) if key}
    if full:
        return ids, list(_registered(analysis['scene']))
    # The filtered scene drops every object with no intersection of the real frame. Peripheral
    # objects still need an entry because the extended view deliberately describes them.
    originals = list(_registered(analysis['scene']))
    relevant = set()
    for shot in peripheral['shots']:
        states = [shot.get('initial') or {}]
        states.extend(shot.get('changes', []))
        for state in states:
            for key, value in state.get('entities', {}).items():
                if key != '$remove' and isinstance(value, dict) and value.get('category') == 'PERIPHERAL':
                    relevant.add(key)
    ids.update(key for _, _, key in originals if key in relevant)
    # Retain explicit parents, including parents of filtered equipment.
    raw_by_id = {key: raw for _, raw, key in originals if key}
    while True:
        parents = set()
        for key in ids:
            raw = raw_by_id.get(key, {})
            for field in ('parent_id', 'parent_object_id', 'wall_id', 'parent_wall_id', 'host_wall_id'):
                if raw.get(field) is not None:
                    parents.add(str(raw[field]))
        add = parents - ids
        if not add:
            break
        ids.update(add)
    # An unresolved map entry has no geometry but is still author data; keep it in filtered mode.
    ids.update(key for _, _, key in originals if key and key not in ids and _entity_missing(analysis, key))
    return ids, originals


def _entity_missing(analysis, key):
    return next((entity for entity in analysis['entities'] if entity.key == key), None) is None


def _registry(analysis, full, peripheral):
    """Select the relevant entities; names come only from the scene registry."""
    ids, raws = _relevant_ids(analysis, full, peripheral)
    entities = {entity.key: entity for entity in analysis['entities']}
    registry = analysis.get('entity_registry')
    if registry is None:
        from .display_names import EntityRegistry
        scene = analysis.get('scene')
        registry = EntityRegistry.from_scene(scene if isinstance(scene, dict) else {})
    names = registry.label_map()
    # A projected entity must keep a readable identity even when it is not part of the
    # source scene (for example a synthetic test entity).
    for entity in analysis['entities']:
        names.setdefault(entity.key, entity.label or entity.name or entity.key)
    return ids, raws, entities, names


def _size_text(entity):
    if entity.is_human:
        return (f'{_num(2 * entity.half[0])} m wide × {_num(2 * entity.half[2])} m deep, '
                f'{_num(2 * entity.half[1])} m tall')
    long_axis = max(entity.half[0], entity.half[2])
    short_axis = min(entity.half[0], entity.half[2])
    height = 2 * entity.half[1]
    return (f'{_num(2 * long_axis)} m × {_num(2 * short_axis)} m footprint, {_num(height)} m high')


def _centre_text(entity):
    return f'centre X {_num(entity.center[0])}, Z {_num(entity.center[2])} m'


def _long_axis_text(entity, cardinal_directions):
    axis = entity.right if entity.half[0] >= entity.half[2] else entity.forward
    positive, negative = _axis_pair(axis, cardinal_directions)
    return positive, negative


def _wall_gap(item, wall):
    fact = footprint_distance(item, wall, 'start of take')
    return fact.value['distance_m'] if fact else None


def _wall_position(item, wall, cardinal_directions):
    fact = wall_position(item, wall, 'start of take')
    positive, negative = _axis_pair(fact.value['long_axis'], cardinal_directions)
    u = fact.value['along_fraction']
    gap = fact.value['distance_m']
    if gap <= 1e-9:
        contact = 'footprints touch or overlap in plan'
    else:
        contact = f'{_metres(gap)} from the wall footprint'
    return f'{_local_end_text(u, positive, negative)}, {contact} (plan bounds)'


def _relationships(analysis, ids, names, entities):
    """Bounds and authored parent relations, plus wall proximity, without asserting contact."""
    items = [entity for entity in analysis['entities'] if entity.key in ids]
    raw_by_id = {key: raw for _, raw, key in _registered(analysis['scene']) if key}
    walls = [entity for entity in items if entity.kind == 'wall']
    wall_of, wall_gap = {}, {}
    for entity in items:
        if entity.kind not in ('object', 'opening') and not entity.is_human:
            continue
        nearby = nearby_wall_candidates(entity, walls, 'start of take').value
        if len(nearby) == 1:
            wall, distance = nearby[0]
            wall_of[entity.key] = wall
            wall_gap[entity.key] = distance
            continue
        raw = raw_by_id.get(entity.key, {})
        for field in ('wall_id', 'parent_wall_id', 'host_wall_id'):
            value = raw.get(field)
            if value is not None and str(value) in {item.key for item in walls}:
                wall = next(item for item in walls if item.key == str(value))
                fact = footprint_distance(entity, wall, 'start of take')
                if fact and fact.value['vertical_overlap'] and fact.value['distance_m'] <= 1.0:
                    wall_of[entity.key] = wall.key
                    wall_gap[entity.key] = _wall_gap(entity, wall)
                    break
    parents = [entity for entity in items if entity.kind == 'object' and entity.primitive == 'box']
    above, inside = {}, {}
    for parent in parents:
        if min(parent.half[0], parent.half[2]) < .3:
            continue
        for item in items:
            if item.key == parent.key or item.kind not in ('object', 'opening'):
                continue
            relation = _bounds_above(item, parent)
            if relation:
                above.setdefault(item.key, []).append((parent, relation))
    for parent in parents:
        for item in items:
            if item.key == parent.key or item.kind != 'object':
                continue
            relation = _bounds_inside(item, parent)
            if relation:
                inside.setdefault(item.key, []).append((parent, relation))
    authored = {}
    for key in ids:
        raw = raw_by_id.get(key, {})
        for field in ('parent_object_id', 'parent_id'):
            value = raw.get(field)
            if value is not None and str(value) in ids and str(value) != key:
                authored[key] = str(value)
                break
    selection = parent_candidates(above, inside, authored)
    primary = {key: fact.value['chosen'] for key, fact in selection.items() if fact.value['chosen']}
    ambiguous = {key: fact.value['ambiguous'] for key, fact in selection.items() if fact.value['ambiguous']}
    return {'wall_of': wall_of, 'wall_gap': wall_gap, 'above': above, 'inside': inside,
            'authored_parent': authored, 'primary': primary, 'ambiguous': ambiguous, 'walls': walls}


def _bounds_above(item, parent):
    fact = bounds_above(item, parent)
    return fact.value if fact else None


def _bounds_inside(item, parent):
    fact = bounds_containment(item, parent)
    return fact.value if fact else None


def _station(person, parent):
    fact = station(person, parent)
    return fact.value if fact else None


def _station_text(parent, relation, cardinal_directions):
    positive, negative = _axis_pair(relation['long_axis_world'], cardinal_directions)
    side = _axis_name(relation['side_world_vector'], cardinal_directions)
    u = relation['u_from_negative_end']
    nearest = positive if u >= .5 else negative
    distance = (relation['distance_along_axis_to_positive_end_m'] if u >= .5
                else relation['distance_along_axis_to_negative_end_m'])
    return (f'Station: long side of {parent_name(parent)} toward {side}; '
            f'{_pct(u * 100)} from the {negative} end; {_metres(distance)} from the {nearest} end; '
            f'base point to the long edge {_metres(relation["base_point_to_edge_m"])} '
            f'(base point, not body surface).')


def _world_axes(analysis):
    coordinate = analysis['scene'].get('coordinate_system') or {}
    cardinal = coordinate.get('cardinal_directions') or {}
    if cardinal:
        parts = []
        for sign, axis in (('positive_x', '+X'), ('negative_x', '-X'),
                           ('positive_z', '+Z'), ('negative_z', '-Z')):
            value = cardinal.get(sign)
            if value:
                parts.append(f'{axis} = {value}')
        text = 'World axes: ' + ('; '.join(parts) if parts else 'declared without named compass points') + '.'
    else:
        text = 'World axes: no cardinal directions are declared; directions below use explicit world axes (+X, +Z) and local axes.'
    return cardinal, text


# --- architecture topology ------------------------------------------------------------------------------------------

def _wall_descriptors(walls, cardinal):
    """Format undirected wall normals without inferring an interior or outward face."""
    result = {}
    facts = wall_descriptors(walls)
    for wall in walls:
        value = facts[wall.key].value
        normal = value['normal_axis']
        positive = _axis_name(normal, cardinal)
        negative = _axis_name((-normal[0], 0, -normal[2]), cardinal)
        orientation = f'{positive}–{negative} normal-axis'
        long = value['long']
        role = 'long wall segment' if long else 'short wall segment'
        descriptor = f'{orientation} {role}'
        result[wall.key] = {'text': descriptor, 'orientation': orientation, 'role': role,
                            'room': None, 'long': long, 'axis': value['long_axis']}
    return result


def _wall_group_text(group, names, descriptors):
    return ', '.join(f'{descriptors[wall.key]["text"]} ({names.get(wall.key, wall.key)})' for wall in group)


def _architecture_topology(walls, descriptors, names, cardinal):
    """Format the shared wall-axis and footprint facts."""
    lines = []
    by_id = {wall.key: wall for wall in walls}
    for fact in architecture_relations(walls, descriptors):
        group = [by_id[key] for key in fact.participants]
        if fact.relation == 'parallel wall axes':
            lines.append(f'{_wall_group_text(group, names, descriptors)} are parallel within 10° '
                         'of the first-listed wall axis.')
        elif fact.relation == 'perpendicular wall axes':
            lines.append(f'The axes of {_wall_group_text(group[:1], names, descriptors)} '
                         f'and {_wall_group_text(group[1:], names, descriptors)} '
                         f'are perpendicular within 10° ({_angle(fact.value)}).')
        elif fact.relation == 'nearest wall footprint gap':
            first, second = group
            lines.append(f'The nearest footprint gap between {descriptors[first.key]["text"]} '
                         f'({names.get(first.key, first.key)}) and {descriptors[second.key]["text"]} '
                         f'({names.get(second.key, second.key)}) is {_metres(fact.value)}.')
        elif fact.relation == 'short wall nearest boundaries':
            wall = group[0]
            positive, negative = _axis_pair(fact.value['axis'], cardinal)
            matches = ', '.join(names.get(other.key, other.key) for other in group[1:])
            distance = fact.value['distance_m']
            contact = (f'its footprint touches or overlaps the nearest wall footprint ({matches})'
                       if distance <= 1e-6 else
                       f'{_metres(distance)} from the nearest wall footprint ({matches})')
            lines.append(f'{descriptors[wall.key]["text"]} ({names.get(wall.key, wall.key)}) '
                         f'runs {positive}–{negative}; {contact}.')
    return lines


def _opening_architecture(entities, ids, walls, descriptors, names):
    lines = []
    for entity in entities.values():
        if entity.key not in ids or entity.kind != 'opening':
            continue
        candidates = opening_wall_candidates(entity, walls).value
        for key, distance in candidates:
            lines.append(f'{names.get(entity.key, entity.key)} footprint lies within the length of '
                         f'{descriptors[key]["text"]} ({names.get(key, key)}); its plan footprint distance '
                         f'is {_metres(distance)} (bounding geometry, not a proven cut).')
    return lines


def _world_layout(analysis, ids, raws, entities, names, report_object_occlusion, relations=None):
    cardinal, axes = _world_axes(analysis)
    lines = ['[WORLD LAYOUT]', axes]
    scene_type = (analysis.get('scene') or {}).get('scene_type', 'INTERIOR')
    if scene_type == 'SPACE':
        lines.append('SCENE TYPE: SPACE. Coordinates use the world origin.')
    elif scene_type == 'SURFACE':
        lines.append('SCENE TYPE: SURFACE. The surface plane is Y=0 m.')
    raw_by_id = {key: raw for _, raw, key in raws if key}
    relations = relations if relations is not None else _relationships(analysis, ids, names, entities)
    walls = sorted(relations['walls'], key=lambda item: (names.get(item.key, item.key)))
    descriptors = _wall_descriptors(walls, cardinal)
    # Room extent from the mapped walls only; this is an extent, not a claim about a closed room.
    extent = wall_extent(walls)
    if extent:
        value = extent.value
        lines.append(f'Mapped wall extent: X {_num(value["x_min"])} to {_num(value["x_max"])} m; '
                     f'Z {_num(value["z_min"])} to {_num(value["z_max"])} m. The extent is not a room-area claim.')
    if scene_type == 'INTERIOR':
        lines.append('Placement notes: "above" and "inside" describe bounding volumes, not proven contact or containment; '
                     'wall proximity is geometric, not an authored attachment.')
    else:
        lines.append('Placement notes: "above" and "inside" describe bounding volumes, not proven contact or containment.')
    if _has_duplicate_ids(analysis):
        lines.append('WARNING: duplicate source IDs prevent unambiguous identity and visibility.')
    topology = _architecture_topology(walls, descriptors, names, cardinal)
    if topology:
        lines.append('Architecture:')
        lines.extend('- ' + line for line in topology)
    for line in _opening_architecture(entities, ids, walls, descriptors, names):
        lines.append(line)
    for key, (kind, candidates) in sorted(relations['ambiguous'].items()):
        lines.append(f'{names.get(key, key)}: equally ranked {kind} candidates: '
                     + ', '.join(names.get(candidate, candidate) for candidate in candidates) +
                     '; no parent selected.')

    # Objects are listed once, either with their wall, with their furniture, or in the remaining group.
    covered = set()
    raw_of = {key: raw for _, raw, key in raws if key}

    def item_line(entity, prefix='', headline=None):
        name = headline or names.get(entity.key, entity.key)
        if headline is None:
            if entity.kind == 'opening':
                name += ' (opening)'
            elif entity.kind == 'placeholder':
                name += ' (reference landmark)'
        picture = _picture(raw_of.get(entity.key, {}))
        ref = f'; {picture}.' if picture and headline is None else '.'
        parts = [f'{prefix}{name}: {_size_text(entity)}; {_centre_text(entity)}']
        long_half = max(entity.half[0], entity.half[2])
        short_half = min(entity.half[0], entity.half[2])
        if entity.kind == 'wall' or (long_half >= .5 and long_half > short_half * 1.15):
            positive, negative = _long_axis_text(entity, cardinal)
            parts.append(f'long axis along {positive}–{negative}')
        if entity.kind == 'object' or entity.is_rigid:
            top = entity.center[1] + (sum(abs(axis[1]) * half for axis, half in
                                         zip((entity.right, entity.up, entity.forward), entity.half))
                                      if entity.is_rigid else entity.half[1])
            if scene_type == 'SPACE':
                parts.append(f'top Y {_num(top)} m in world coordinates')
            elif scene_type == 'SURFACE':
                parts.append(f'top Y {_num(top)} m relative to surface Y=0')
            else:
                parts.append(f'top at {_num(top)} m above the floor')
            if entity.is_rigid:
                parts.append(f'centre Y {_num(entity.center[1])} m')
                parts.append(f'orientation yaw {_num(entity.orientation_deg)}°, pitch {_num(entity.pitch_deg)}°, roll {_num(entity.roll_deg)}°')
        parts.append(_body_text(entity, cardinal) if entity.is_human else '')
        text = '; '.join(part for part in parts if part)
        return text + ref

    # Walls and anything placed against them.
    for wall in walls:
        data = descriptors[wall.key]
        wall_name = names.get(wall.key, wall.key)
        picture = _picture(raw_of.get(wall.key, {}))
        headline = f'{_sentence_case(data["text"])} ({wall_name}{", " + picture if picture else ""})'
        lines.append(item_line(wall, headline=headline))
        for entity in sorted((item for item in entities.values()
                              if item.key in ids and relations['wall_of'].get(item.key) == wall.key
                              and (relations['primary'].get(item.key, (None,))[0] not in ids
                                   or relations['primary'].get(item.key, (None,))[0] == wall.key)),
                             key=lambda item: names.get(item.key, item.key)):
            if entity.key in covered or entity.is_human:
                continue
            lines.append('  ' + item_line(entity))
            lines.append('    Near the wall: ' + _wall_position(entity, wall, cardinal) + '.')
            covered.add(entity.key)
            for child in sorted((item for item in entities.values()
                                 if item.key in ids and relations['primary'].get(item.key, (None,))[0] == entity.key),
                                key=lambda item: names.get(item.key, item.key)):
                if child.key in covered:
                    continue
                relation = relations['primary'].get(child.key)
                relation_text = ('inside the bounds of' if relation and relation[1] == 'inside'
                                 else 'above the footprint of')
                lines.append(f'    - {names.get(child.key, child.key)}: {relation_text} '
                             f'{names.get(entity.key, entity.key)} (geometric placement); '
                             f'{_size_text(child)}; {_centre_text(child)}.')
                covered.add(child.key)

    # Furniture and nested equipment. A parent is a box with children.
    parent_keys = {parent for parent, _ in relations['primary'].values()}
    parents = [item for item in entities.values() if item.key in parent_keys and item.key in ids]
    for parent in sorted(parents, key=lambda item: (-item.half[0] * item.half[1] * item.half[2], names.get(item.key, item.key))):
        if parent.key in covered:
            continue
        lines.append(item_line(parent))
        covered.add(parent.key)
        children = [item for item in entities.values()
                    if item.key in ids and relations['primary'].get(item.key, (None,))[0] == parent.key]
        if children:
            positive, negative = _long_axis_text(parent, cardinal)
            ordered = sorted(children, key=lambda item: relations['primary'].get(item.key, (None,))[1] == 'above'
                             and _child_u(item, parent) or 0.0)
            lines.append(f'  Items above/inside {parent_name(parent)}, in order from the {negative} end to the {positive} end:')
            for child in ordered:
                covered.add(child.key)
                relation = relations['primary'].get(child.key)
                kind = relation[1] if relation else 'geometric'
                if kind == 'above' or (child.key in {key for key, values in relations['above'].items()}):
                    data = next((value for owner, value in relations['above'].get(child.key, []) if owner.key == parent.key), None)
                    if data:
                        cross = data['cross_offset_m']
                        if abs(cross) < .02:
                            cross_text = 'on the centreline'
                        else:
                            side = 'toward ' + (_axis_name((parent.forward[0], 0, parent.forward[2]), cardinal) if cross >= 0
                                                else _axis_name((-parent.forward[0], 0, -parent.forward[2]), cardinal))
                            cross_text = f'{_metres(abs(cross))} {side} of the centreline'
                        lines.append(f'  - {names.get(child.key, child.key)}: {_pct(data["u_from_negative_end"] * 100)} '
                                     f'along; {cross_text}; '
                                     f'{_size_text(child)}; {_centre_text(child)}.')
                    else:
                        lines.append(f'  - {names.get(child.key, child.key)}: {_size_text(child)}; {_centre_text(child)}.')
                elif child.key in {key for key, values in relations['inside'].items()}:
                    lines.append(f'  - {names.get(child.key, child.key)}: inside the bounds of {parent_name(parent)} '
                                 f'(geometric containment); {_size_text(child)}; {_centre_text(child)}.')
                else:
                    lines.append(f'  - {names.get(child.key, child.key)}: {_size_text(child)}; {_centre_text(child)}.')
                for inner in sorted((item for item in entities.values()
                                     if item.key in ids and relations['primary'].get(item.key, (None,))[0] == child.key),
                                    key=lambda item: names.get(item.key, item.key)):
                    if inner.key in covered:
                        continue
                    relation = relations['primary'].get(inner.key)
                    if relation and relation[1] == 'inside':
                        lines.append(f'    - {names.get(inner.key, inner.key)}: inside the bounds of '
                                     f'{names.get(child.key, child.key)} (geometric containment); '
                                     f'{_size_text(inner)}; {_centre_text(inner)}.')
                    else:
                        lines.append(f'    - {names.get(inner.key, inner.key)}: above the footprint of '
                                     f'{names.get(child.key, child.key)} (geometric placement, not contact); '
                                     f'{_size_text(inner)}; {_centre_text(inner)}.')
                    covered.add(inner.key)
            # Distances between adjacent children that sit above the same parent, not a full matrix.
            above_children = [child for child in ordered if child.key in relations['above']]
            if len(above_children) > 1:
                pairs = []
                for first, second in zip(above_children, above_children[1:]):
                    distance = horizontal_distance(first.center, second.center, (first.key, second.key),
                                                   ('first centre', 'second centre'), 'start of take').value
                    pairs.append(f'{names.get(first.key, first.key)} to {names.get(second.key, second.key)} '
                                 f'{_metres(distance)}')
                lines.append('  Adjacent equipment centres: ' + '; '.join(pairs) + '.')

    # Remaining objects, including objects with no parent relation.
    for entity in sorted((item for item in entities.values()
                          if item.key in ids and (item.kind in ('object', 'opening', 'placeholder') or item.is_rigid)
                          and item.key not in covered and not item.is_human),
                         key=lambda item: names.get(item.key, item.key)):
        lines.append(item_line(entity))
        covered.add(entity.key)

    # Unresolved map entries: author data, no geometry.
    for kind, raw, key in raws:
        if not key or key in entities or key not in ids:
            continue
        name = names.get(key, key)
        lines.append(f'{name}: {kind}; geometry unresolved; position and size are not usable for visibility.')

    _authored_relations(lines, analysis, names)
    limitations = analysis['scene'].get('limitations')
    if isinstance(limitations, list) and limitations:
        # Coordinate-frame sync is stated once, compactly, in CHARACTER STAGING.
        other = [str(item) for item in limitations if 'coordinate_frame_unverified' not in str(item)]
        if other:
            lines.append('Scene limitations: ' + '; '.join(other) + '.' )
    lines.append('[/WORLD LAYOUT]')
    return lines


def _child_u(item, parent):
    data = _bounds_above(item, parent)
    return data['u_from_negative_end'] if data else .5


def _has_duplicate_ids(analysis):
    keys = [entity.key for entity in analysis['entities']]
    return len(set(keys)) != len(keys)


def _ref_label(names, value):
    if value is None:
        return 'an unspecified object'
    return names.get(str(value), 'a referenced object')


def _authored_relations(lines, analysis, names):
    scene = analysis['scene']
    for field, value in scene.items():
        if 'relation' not in field.lower() or not value:
            continue
        if isinstance(value, list):
            rendered = []
            for item in value:
                if isinstance(item, dict):
                    subject = item.get('subject', item.get('from'))
                    relation = item.get('relation')
                    target = item.get('object', item.get('to'))
                    if subject is not None and relation is not None and target is not None:
                        rendered.append(f'{_ref_label(names, subject)} — {relation} — {_ref_label(names, target)}')
                    else:
                        rendered.append(', '.join(f'{key}={value}' for key, value in item.items()))
                else:
                    rendered.append(str(item))
            if rendered:
                lines.append('Authored relations: ' + '; '.join(rendered) + '.')
        elif isinstance(value, dict):
            lines.append('Authored relations: ' + ', '.join(f'{key}={value}' for key, value in value.items()) + '.')
        else:
            lines.append(f'Authored relations: {field} = {value}.')


# --- character staging ------------------------------------------------------------------------------------------------

def _character_parent(person, scene):
    candidates = [(relation, entity) for entity in scene.values()
                  if entity.kind == 'object' for relation in [_station(person, entity)] if relation]
    if not candidates:
        return None
    return min(candidates, key=lambda value: value[0]['base_point_to_edge_m'])[1]


def _orientation_facts(person, scene, parent, cardinal_directions, time_scope='start of take'):
    fact = body_orientation(person, scene, parent, time_scope).value
    return {**fact, 'parent': scene.get(fact['parent_id']), 'target': scene.get(fact['target_id']),
            'world': _axis_name(person.forward, cardinal_directions)}


def _orientation_phrase(facts, cardinal_directions):
    parent = facts['parent']
    target = facts['target']
    world = facts['world']
    if target is not None:
        if parent is not None and facts['relative'] == 'along':
            return f'Body: {world}, facing {parent_name(target)} along the {parent_name(parent)}'
        if parent is not None and facts['separated']:
            return f'Body: {world}, facing {parent_name(target)} across the {parent_name(parent)}'
        return f'Body: {world}, facing {parent_name(target)}'
    if parent is not None and facts['relative'] == 'worktop':
        return f'Body: {world}, facing the worktop of {parent_name(parent)}'
    if parent is not None and facts['relative'] == 'away':
        return f'Body: {world}, facing away from the {parent_name(parent)}'
    if parent is not None and facts['relative'] == 'along':
        positive, negative = _axis_pair(facts['relation']['long_axis_world'], cardinal_directions)
        end = positive if facts['along'] >= 0 else negative
        return f'Body: {world}, facing along the {parent_name(parent)} toward the {end} end'
    if parent is not None and facts['relative'] == 'oblique':
        return f'Body: {world}, oblique to the {parent_name(parent)}'
    return f'Body: {world}'


def _sync_note(raw):
    sync = raw.get('sync') if isinstance(raw.get('sync'), dict) else None
    if not sync or (sync.get('applied') is not False and sync.get('orientation_applied') is not False):
        return None
    reasons = [str(value) for value in sync.get('reasons') or [] if value]
    if 'coordinate_frame_unverified' in reasons:
        reason = 'coordinate frame unverified'
    elif reasons:
        reason = '; '.join(reasons)
    else:
        reason = sync.get('fallback') or 'not applied'
    return f'Sync: Storyboard change not applied ({reason}); the Blocking Map state above is used.'


def _sync_notes_lines(notes):
    grouped = OrderedDict()
    for name, note in notes:
        grouped.setdefault(note, []).append(name)
    lines = []
    for note, affected in grouped.items():
        if len(affected) == 1:
            lines.append(note)
        else:
            body = note[len('Sync: Storyboard change not applied '):] if note.startswith('Sync: Storyboard change not applied ') else note
            lines.append(f'Sync: Storyboard changes were not applied for {", ".join(affected)} {body}')
    return lines


def _body_surface_lines(person, walls, descriptors, cardinal, names):
    directions = (
        ('ahead of them', person.forward),
        ('behind them', (-person.forward[0], 0.0, -person.forward[2])),
        ('to their anatomical left', person.right),
        ('to their anatomical right', (-person.right[0], 0.0, -person.right[2])),
    )
    best = OrderedDict()
    for label, direction in directions:
        nearest = None
        for wall in walls:
            fact = directional_box_distance(person, wall, direction, 'start of take')
            if fact is None:
                continue
            distance = fact.value
            if nearest is None or distance < nearest[1]:
                nearest = (wall, distance)
        if nearest is None:
            continue
        wall, distance = nearest
        previous = best.get(wall.key)
        if previous is None or distance < previous[0]:
            best[wall.key] = (distance, wall, label)
    lines = []
    for distance, wall, label in sorted(best.values(), key=lambda value: value[0]):
        name = descriptors.get(wall.key, {}).get('text', 'wall')
        lines.append(f'The {name} ({names.get(wall.key, wall.key)}) lies {label}, '
                     f'{_metres(distance)} from their centre.')
    return lines


def _furniture_body_line(person, parent):
    fact = anatomical_footprint(person, parent)
    if fact is None:
        return None
    relation = fact.value
    if relation['inside_footprint']:
        return f'The {parent_name(parent)} footprint contains their standing position; distances to its edges are not surface distances.'
    side = ('on their centreline' if relation['left_relation'] == 'level' else
            f'{_metres(abs(relation["anatomical_left_m"]))} to their anatomical '
            f'{"left" if relation["anatomical_left_m"] > 0 else "right"}')
    depth = ('level with their body' if relation['forward_relation'] == 'level' else
             f'{_metres(abs(relation["ahead_m"]))} {"ahead" if relation["ahead_m"] > 0 else "behind"}')
    return (f'The nearest footprint edge of the {parent_name(parent)} is {side}, {depth}; '
            f'nearest footprint distance {_metres(relation["footprint_distance_m"])} (bounds, not the visible surface).')


def _nearby_character_line(person, people, names, cardinal):
    others = [other for other in people if other.key != person.key]
    if not others:
        return None
    other = min(others, key=lambda item: anatomical_offset(person, item, 'start of take').value['distance_m'])
    link = _link(person, {'state': 'behind'}, other, {'state': 'behind'}, 'start of take')
    side = ('level with them on their centreline' if link['character_side'] == 'level' else
            f'{_metres(abs(link["character_left_m"]))} to their anatomical '
            f'{"left" if link["character_left_m"] > 0 else "right"}')
    depth = ('level with their body' if link['character_depth'] == 'level' else
             f'{_metres(abs(link["character_forward_m"]))} {"ahead" if link["character_forward_m"] > 0 else "behind"}')
    body = _axis_name(other.forward, cardinal)
    return (f'{parent_name(other)} is the nearest other character: centre distance '
            f'{_metres(link["character_distance_m"])}, {side}, {depth}; {parent_name(other)} body faces {body}.')


def _opening_body_line(person, entities, ids, names):
    candidates = []
    for entity in entities.values():
        if entity.key not in ids or entity.kind != 'opening':
            continue
        fact = anatomical_footprint(person, entity)
        if fact is None or fact.value['footprint_distance_m'] > 6:
            continue
        relation = fact.value
        candidates.append((relation['footprint_distance_m'], entity, relation))
    if not candidates:
        return None
    distance, opening, relation = min(candidates, key=lambda value: value[0])
    if relation['inside_footprint']:
        return f'The {parent_name(opening)} contains their footprint; passage distance is not a surface distance.'
    depth = ('level with their body' if relation['forward_relation'] == 'level' else
             f'{_metres(abs(relation["ahead_m"]))} {"ahead" if relation["ahead_m"] > 0 else "behind"}')
    side = ('on their centreline' if relation['left_relation'] == 'level' else
            f'{_metres(abs(relation["anatomical_left_m"]))} to their anatomical '
            f'{"left" if relation["anatomical_left_m"] > 0 else "right"}')
    return (f'The {parent_name(opening)} is the nearest passage: {depth}, {side}, '
             f'{_metres(distance)} from their centre to the passage footprint in plan.')


def _staging_facts(people, entities, cardinal):
    """One resolved staging structure shared by CHARACTER STAGING and the symbolic map."""
    result = {}
    for person in people:
        parent = _character_parent(person, entities)
        result[person.key] = {
            'person': person,
            'parent': parent,
            'orientation': _orientation_facts(person, entities, parent, cardinal),
            'station': _station(person, parent) if parent is not None else None,
        }
    return result


def _character_staging(analysis, ids, raws, entities, names, cardinal,
                       relations=None, staging=None):
    lines = ['[CHARACTER STAGING]']
    people = [entity for entity in analysis['entities'] if entity.is_human and entity.key in ids]
    if not people:
        lines.append('No present character is registered in this scene.')
        lines.append('[/CHARACTER STAGING]')
        return lines
    present = [entity for entity in people if entity.present]
    absent = [entity for entity in people if not entity.present]
    raw_by_id = {key: raw for _, raw, key in raws if key}
    relations = relations if relations is not None else _relationships(analysis, ids, names, entities)
    staging = staging if staging is not None else _staging_facts(present, entities, cardinal)
    parents = [entity for entity in entities.values() if entity.key in ids and entity.kind == 'object']
    walls = relations['walls']
    descriptors = _wall_descriptors(walls, cardinal)
    if present:
        lines.append('Start-of-take staging; later orientation changes are in SHOT COMPOSITIONS.')
        lines.append('Distances are centre-to-centre, not surface distances. Body direction is resolved geometry; '
                     'the previs models no head turn or gaze.')
    sync_notes = []
    for person in sorted(present, key=lambda item: names.get(item.key, item.key)):
        lines.append(f'{parent_name(person)}:')
        state = staging[person.key]
        parent, facts, relation = state['parent'], state['orientation'], state['station']
        if parent is not None:
            lines.append(_station_text(parent, relation, cardinal))
            lines.append(f'Position: X {_num(person.center[0])}, Z {_num(person.center[2])} m.')
            lines.append(_orientation_phrase(facts, cardinal) + '.')
            furniture_line = _furniture_body_line(person, parent)
            if furniture_line:
                lines.append(furniture_line)
            children = [item for item in entities.values()
                        if item.key in ids and relations['primary'].get(item.key, (None,))[0] == parent.key]
            if children:
                lines.append('Relative to ' + parent_name(person) + ':')
                for child in sorted(children, key=lambda item: names.get(item.key, item.key)):
                    link = _link(person, {'state': 'behind'}, child, {'state': 'behind'}, 'start of take')
                    side = ('their anatomical left' if link['character_side'] == 'left'
                            else 'their anatomical right' if link['character_side'] == 'right' else 'their centreline')
                    forward = ('ahead' if link['character_depth'] == 'front'
                               else 'behind' if link['character_depth'] == 'behind' else 'level')
                    lines.append(f'- {names.get(child.key, child.key)}: {_metres(abs(link["character_forward_m"]))} '
                                 f'{forward}, {_metres(abs(link["character_left_m"]))} to {side}; '
                                 f'centre distance {_metres(link["character_distance_m"])}.')
        else:
            lines.append(f'Position: X {_num(person.center[0])}, Z {_num(person.center[2])} m; '
                         f'body centre at Y {_num(person.center[1])} m.')
            lines.append(_orientation_phrase(facts, cardinal) + '.')
            nearest = _nearest_objects(person, entities, ids, names)
            if nearest:
                lines.append('Nearest objects at the start of the take: ' + '; '.join(nearest) + '.')
        for line in _body_surface_lines(person, walls, descriptors, cardinal, names):
            lines.append(line)
        passage = _opening_body_line(person, entities, ids, names)
        if passage:
            lines.append(passage)
        nearest_person = _nearby_character_line(person, present, names, cardinal)
        if nearest_person:
            lines.append(nearest_person)
        note = _sync_note(raw_by_id.get(person.key, {}))
        if note:
            sync_notes.append((parent_name(person), note))
    lines.extend(_sync_notes_lines(sync_notes))
    if absent:
        lines.append('Not present in the take: ' + ', '.join(parent_name(entity) for entity in absent) + '.')
    _character_groups(lines, present, entities, ids, names, cardinal, parents)
    _motion_lines(lines, analysis, names)
    lines.append('[/CHARACTER STAGING]')
    return lines


def _nearest_objects(person, entities, ids, names):
    result = []
    for entity in entities.values():
        if entity.key not in ids or entity is person or entity.kind == 'wall' or entity.is_human:
            continue
        distance = anatomical_offset(person, entity, 'start of take').value['distance_m']
        result.append((distance, entity))
    result.sort(key=lambda pair: (pair[0], pair[1].key))
    return [f'{names.get(entity.key, entity.key)} {_metres(distance)}' for distance, entity in result[:3]]


def _group_orientation_summary(members, facts, names):
    if len(members) == 2:
        first, second = members[0][0], members[1][0]
        if (facts[first.key]['target'] is second and facts[second.key]['target'] is first
                and facts[first.key]['relative'] == 'along' and facts[second.key]['relative'] == 'along'):
            return 'They face each other along the longitudinal axis.'
    relatives = [facts[person.key]['relative'] for person, _, _ in members]
    if all(value == 'worktop' for value in relatives):
        return 'Both face the worktop.' if len(members) == 2 else 'All face the worktop.'
    if all(value == 'away' for value in relatives):
        return 'Both face away from the worktop.' if len(members) == 2 else 'All face away from the worktop.'
    targets = [facts[person.key]['target'] for person, _, _ in members]
    if targets and all(target is not None and target is targets[0] for target in targets):
        target = targets[0]
        if all(person.key != target.key for person, _, _ in members):
            return f'Both face {parent_name(target)}.' if len(members) == 2 else f'All face {parent_name(target)}.'
    return 'Body directions are stated individually above.'


def _character_groups(lines, people, entities, ids, names, cardinal, parents):
    groups = OrderedDict()
    for person in people:
        for parent in parents:
            relation = _station(person, parent)
            if relation:
                key = (parent.key, relation['side_local'])
                groups.setdefault(key, []).append((person, parent, relation))
    for (parent_key, side), members in groups.items():
        if len(members) < 2:
            continue
        parent = next(entity for entity in parents if entity.key == parent_key)
        facts = {person.key: _orientation_facts(person, entities, parent, cardinal)
                 for person, _, _ in members}
        positive, negative = _axis_pair(members[0][2]['long_axis_world'], cardinal)
        members.sort(key=lambda value: value[2]['u_from_negative_end'])
        text = [parent_name(person) for person, _, _ in members]
        distances = []
        for first, second in zip(members, members[1:]):
            distance = anatomical_offset(first[0], second[0], 'start of take').value['distance_m']
            distances.append(_metres(distance))
        side_text = _axis_name(members[0][2]['side_world_vector'], cardinal)
        line = (f'On the long side of {parent_name(parent)} toward {side_text}: ' + ', '.join(text) +
                (f'; adjacent centres {", ".join(distances)} apart' if distances else '') + '.')
        line += ' ' + _group_orientation_summary(members, facts, names)
        lines.append(line)
    by_parent = OrderedDict()
    for (parent_key, side), members in groups.items():
        by_parent.setdefault(parent_key, []).append((side, members))
    for parent_key, sides in by_parent.items():
        if len(sides) < 2:
            continue
        parent = sides[0][1][0][1]
        lines.append(f'The two groups occupy opposite long sides of {parent_name(parent)}.')
        all_worktop = all(_orientation_facts(person, entities, parent, cardinal)['relative'] == 'worktop'
                          for _, members in sides for person, _, _ in members)
        if all_worktop:
            lines.append('Both groups face the worktop from opposite sides.')


def _motion_lines(lines, analysis, names):
    grouped = OrderedDict()
    for action in analysis.get('character_motion') or []:
        if action.get('status') == 'completed':
            continue
        key = str(action.get('char_id'))
        name = names.get(key, key)
        reason = action.get('reason') or action.get('status') or 'not applied'
        grouped.setdefault(reason, []).append(name)
    for reason, affected in grouped.items():
        who = ', '.join(affected)
        if len(affected) == 1:
            lines.append(f'{who}: authored motion was not applied ({reason}); '
                         f'the Blocking Map state is used.')
        else:
            lines.append(f'{who}: authored motion was not applied for all listed characters ({reason}); '
                         f'the Blocking Map state is used.')


# --- shot composition -------------------------------------------------------------------------------------------------

def _peripheral_timeline(shot, frames):
    if not shot or not shot.get('initial'):
        return {}
    current = copy.deepcopy(shot['initial'])
    changes = iter(shot.get('changes', []))
    next_change = next(changes, None)
    result = {}
    for frame in frames:
        while next_change is not None and next_change['frame_index'] <= frame['frame_index']:
            _apply_patch(current, next_change)
            next_change = next(changes, None)
        result[frame['frame_index']] = copy.deepcopy(current)
    return result


def _frame_states(frame, raw_states, peripheral_states, ids, names, report_object_occlusion, all_entities=()):
    result = {}
    for entity in frame.get('scene_entities') or all_entities:
        if entity.key not in ids:
            continue
        raw = raw_states.get(entity.key, {})
        peripheral = (peripheral_states.get('entities' if not entity.is_character else 'characters', {}) or {}).get(entity.key, {})
        fact = visibility_state(entity, raw, peripheral, report_object_occlusion,
                                f'frame {frame["frame_index"]} at {frame["time_s"]} s')
        category = fact.value['category']
        state = {'category': category, 'raw': raw, 'peripheral': peripheral,
                 'basis': fact.value['basis'], 'visibility_fact': fact,
                 'bounds': raw.get('bounds'), 'depth': raw.get('depth_m'),
                 'band': raw.get('band'), 'occluders': raw.get('occluders') or [],
                 'frame_edges': raw.get('frame_edges') or peripheral.get('frame_edges') or [],
                 'visible_fraction': raw.get('visible_fraction_pct'),
                 'opening': raw.get('opening_coverage')}
        if category == 'E' and not state['bounds']:
            state['bounds'] = peripheral.get('bbox')
        if not state['depth']:
            state['depth'] = peripheral.get('depth_m')
        if not state['band']:
            state['band'] = peripheral.get('depth_band')
        result[entity.key] = state
    for key in ids - result.keys():
        result[key] = {'category': 'U', 'raw': {}, 'peripheral': {}, 'bounds': None,
                       'depth': None, 'band': None, 'occluders': [], 'frame_edges': []}
    return result


def _shot_interval(analysis, view):
    frames = view['frames']
    start = round(frames[0]['time_s'], 3)
    end = round((frames[-1]['frame_index'] + 1) / analysis['fps'], 3)
    return start, end


def _shot_furniture(people, entities):
    counts = OrderedDict()
    for person in people:
        parent = _character_parent(person, entities)
        if parent is not None and furniture_axes(parent) is not None:
            counts[parent.key] = counts.get(parent.key, 0) + 1
    if counts:
        ordered = sorted(counts, key=lambda key: (-counts[key], key))
        return [entities[key] for key in ordered[:2]]
    boxes = [entity for entity in entities.values()
             if entity.kind == 'object' and entity.primitive == 'box'
             and max(entity.half[0], entity.half[2]) >= .5 and furniture_axes(entity) is not None]
    return [max(boxes, key=lambda entity: max(entity.half[0], entity.half[2]))] if boxes else []


def _camera_furniture_lines(pose, furniture, people, entities, cardinal):
    lines = []
    for parent in furniture:
        axes = furniture_axes(parent)
        if axes is None:
            continue
        camera_side = footprint_position(pose.position, parent, 'camera', 'shot initial frame').value['side']
        camera_label = _furniture_position_label(parent, pose.position, cardinal)
        camera_inside = camera_side == 'inside_footprint'
        camera_stated = False
        same_side, across = [], []
        for person in people:
            person_side = footprint_position(person.center, parent, person.key, 'shot initial frame').value['side']
            person_label = _furniture_position_label(parent, person.center, cardinal)
            separation = footprint_separation(pose.position, person.center, parent, 'camera', person.key)
            crosses = bool(separation and separation.value)
            if camera_inside:
                if _camera_footprint(pose, entities.values()) is None:
                    lines.append(f'The camera stands within the {parent_name(parent)} footprint.')
                lines.append(f'{parent_name(person)} is at the {parent_name(parent)}\'s {person_label}.')
                continue
            if (camera_side in ('long_side_positive', 'long_side_negative')
                    and person_side == camera_side):
                same_side.append(person)
            elif (camera_side in ('long_side_positive', 'long_side_negative')
                  and person_side in ('long_side_positive', 'long_side_negative') and crosses):
                across.append(person)
            else:
                if not camera_stated:
                    lines.append(f'The camera is at the {parent_name(parent)}\'s {camera_label}.')
                    camera_stated = True
                lines.append(f'{parent_name(person)} is at the {parent_name(parent)}\'s {person_label}.')
            if crosses:
                lines.append(f'The horizontal line from the camera to {parent_name(person)} crosses the '
                             f'{parent_name(parent)} footprint; this is plan geometry, not proof of occlusion.')
            elif person_side == camera_side and person_side.startswith('long_side_'):
                lines.append(f'The {parent_name(parent)} does not stand between the camera and {parent_name(person)}.')
        if same_side:
            lines.append(f'Camera and {", ".join(parent_name(person) for person in same_side)} are on the same long side '
                         f'of the {parent_name(parent)} ({camera_label}).')
        for person in across:
            lines.append(f'Camera views {parent_name(person)} across the {parent_name(parent)} ({camera_label}).')
        fact = camera_furniture_alignment(pose, parent, 'shot initial frame')
        relation, angle = fact.value['relation'], fact.value['angle_deg']
        if relation == 'parallel':
            lines.append(f'The camera looks along the {parent_name(parent)} long axis.')
        elif relation == 'perpendicular':
            lines.append(f'The camera looks across the {parent_name(parent)} long axis.')
        elif relation == 'oblique':
            lines.append(f'The camera looks diagonally to the {parent_name(parent)} long axis ({_angle(angle)}).')
    return lines


def _projected_furniture_lines(pose, furniture, people, states, aspect, names):
    lines = []
    for parent in furniture:
        fact = projected_axis(pose, parent, aspect, 'shot initial frame')
        if fact is None:
            continue
        projection = fact.value
        near, far = projection['near'], projection['far']
        runs = projection['frame_runs']
        if not runs:
            lines.append(f'The {parent_name(parent)} projected top-surface axis lies entirely outside the real frame; '
                         f'it is off-frame geometry, not a visible screen edge.')
            continue
        if len(runs) > 1:
            lines.append(f'The {parent_name(parent)} projected top-surface axis has {len(runs)} separate portions in the real frame; '
                         'this is projected geometry, not a confirmed visible edge.')
            continue
        start, end = runs[0][0], runs[0][-1]
        dx, dy = end[0] - start[0], end[1] - start[1]
        direction = screen_axis_direction(dx, dy)
        near_inside = 0 <= near[0] <= 1 and 0 <= near[1] <= 1
        far_inside = 0 <= far[0] <= 1 and 0 <= far[1] <= 1
        clipped_start = not near_inside
        clipped_end = not far_inside
        if not clipped_start and not clipped_end:
            line = (f'The {parent_name(parent)} top-surface axis lies within the real frame from '
                    f'{_screen_point(near)} (nearer) to {_screen_point(far)} (farther), running {direction}; '
                    f'this is a sampled projected axis, not a confirmed visible edge; its deviation bound applies to the sampled points.')
        elif clipped_start and clipped_end:
            line = (f'The {parent_name(parent)} top-surface axis crosses the real frame from '
                    f'{_screen_point(start)} to {_screen_point(end)}, running {direction}; '
                    f'this is a sampled projected axis, not a confirmed visible edge; its deviation bound applies to the sampled points.')
        elif clipped_start:
            line = (f'The {parent_name(parent)} top-surface axis enters the real frame at {_screen_point(start)} '
                    f'and runs {direction} to {_screen_point(end)} (farther end); '
                    f'this is a sampled projected axis, not a confirmed visible edge; its deviation bound applies to the sampled points.')
        else:
            line = (f'The {parent_name(parent)} top-surface axis starts at {_screen_point(start)} (nearer end) '
                    f'and leaves the real frame at {_screen_point(end)}, running {direction}; '
                    f'this is a sampled projected axis, not a confirmed visible edge; its deviation bound applies to the sampled points.')
        if not near_inside:
            line += ' Its nearer end lies outside the frame.'
        if not far_inside:
            line += ' Its farther end lies outside the frame.'
        if projection['near_plane_clipped']:
            line += ' Its nearer endpoint is clipped at the camera near plane.'
        lines.append(line)
        parent_centre = states.get(parent.key, {}).get('visible_centre')
        for person in people:
            fact = anatomical_footprint(person, parent, 'shot initial frame')
            relation = fact.value if fact else None
            person_centre = states.get(person.key, {}).get('visible_centre')
            if relation is None or person_centre is None or parent_centre is None:
                continue
            visible_x = parent_centre.value[0]
            person_x = person_centre.value[0]
            screen_side = 'screen-left' if visible_x < person_x - .02 else 'screen-right' if visible_x > person_x + .02 else 'centred'
            body_side = ('on ' + parent_name(person) + '\'s centreline' if relation['left_relation'] == 'level' else
                         'to ' + parent_name(person) + '\'s anatomical left' if relation['anatomical_left_m'] > 0 else
                         'to ' + parent_name(person) + '\'s anatomical right')
            screen_text = ('centred on ' + parent_name(person) + '\'s visible pixel centroid' if screen_side == 'centred'
                           else screen_side + ' of ' + parent_name(person) + '\'s visible pixel centroid')
            lines.append(f'The nearest {parent_name(parent)} footprint point lies {body_side}, while its visible pixel centroid is {screen_text}.')
    return lines


def _screen_relation_lines(states, people, furniture, entities):
    """Screen intervals of the main composition chain, not a full pair matrix."""
    main_keys = OrderedDict()
    for person in people:
        main_keys[person.key] = person
    for parent in furniture:
        for child in entities.values():
            if child.key in main_keys or child.kind != 'object' or child is parent:
                continue
            relation = _bounds_above(child, parent)
            if relation:
                main_keys[child.key] = child
    items = []
    for key, entity in main_keys.items():
        state = states.get(key)
        if not state or state['category'] != 'V' or not state['bounds']:
            continue
        items.append((state['bounds'][0], state['bounds'][2], key, entity, state))
    items.sort(key=lambda value: (value[0], value[2]))
    lines = []
    overlap_seen = False
    for first, second in zip(items, items[1:]):
        first_key, second_key = first[2], second[2]
        relation = screen_intervals(first_key, first[4]['bounds'], second_key, second[4]['bounds'],
                                    'shot initial frame').value
        horizontal = relation['horizontal'][0]
        if horizontal == 'before':
            lines.append(f'{parent_name(second[3])}\'s screen bounds are entirely to screen-right of {parent_name(first[3])}\'s screen bounds.')
        elif horizontal == 'after':
            lines.append(f'{parent_name(second[3])}\'s screen bounds are entirely to screen-left of {parent_name(first[3])}\'s screen bounds.')
        elif horizontal == 'overlap':
            overlap_seen = True
            portion = relation['second_overlap_portion']
            lines.append(f'{parent_name(first[3])}\'s horizontal range overlaps {portion} of '
                         f'{parent_name(second[3])}\'s horizontal range.')
    # Depth comparison only for a visible character against visible equipment on the same furniture.
    equipment = []
    for parent in furniture:
        for child in entities.values():
            if child.kind == 'object' and child is not parent and _bounds_above(child, parent):
                equipment.append(child)
    for person in people:
        person_state = states.get(person.key)
        if not person_state or person_state['category'] != 'V' or not person_state['bounds']:
            continue
        comparisons = 0
        vertical_notes = 0
        for entity in equipment:
            if comparisons >= 2 and vertical_notes >= 2:
                break
            state = states.get(entity.key)
            if not state or state['category'] != 'V' or not state['bounds']:
                continue
            relation = screen_intervals(person.key, person_state['bounds'], entity.key, state['bounds'],
                                        'shot initial frame').value
            horizontal = relation['horizontal'][0]
            gap = relation['horizontal_gap']
            if horizontal == 'overlap' or gap <= .12:
                if vertical_notes < 2 and relation['vertical'][0] == 'overlap':
                    equipment_top = state['bounds'][1] * 100
                    person_top = person_state['bounds'][1] * 100
                    if equipment_top < person_top - 2:
                        lines.append(f'The {parent_name(entity)}\'s screen-bounds top reaches Y {_pct(equipment_top)}, '
                                     f'above the screen-bounds top of {parent_name(person)} '
                                     f'(Y {_pct(person_top)}).')
                        vertical_notes += 1
                order = depth_order(person_state.get('depth_fact'), state.get('depth_fact'))
                if comparisons < 2 and order in ('first_nearer', 'second_nearer'):
                    nearer = parent_name(person) if order == 'first_nearer' else parent_name(entity)
                    farther = parent_name(entity) if order == 'first_nearer' else parent_name(person)
                    lines.append(f'{nearer}\'s visible surface is nearer in camera-space depth than {farther}\'s visible surface.')
                    comparisons += 1
    if overlap_seen:
        lines.insert(0, 'Horizontal screen overlap is a screen relationship, not physical occlusion.')
    return _collapse_events(lines)


def _architecture_background_lines(person, state, extras, entities, pose, names, descriptors, furniture):
    lines = []
    samples = (extras.get('background') or {}).get(person.key) or {}
    facts = background_relations(person, pose, entities, samples, state.get('depth_fact'), furniture,
                                 'shot initial frame')
    visible = []
    for fact in facts:
        key = fact.participants[1]
        entity = entities[key]
        identity = names.get(key, parent_name(entity))
        descriptor = descriptors.get(key, {}).get('text') if entity.kind == 'wall' else None
        # The registry name is the identity. Wall orientation is a property, never a substitute name.
        name = f'{identity} ({descriptor})' if descriptor else identity
        if fact.relation == 'camera-subject ray wall':
            lines.append(f'The ray from the camera through {parent_name(person)}\'s body centre meets '
                         f'{name} bounding geometry {_metres(fact.value)} beyond that centre.')
        else:
            visible.append((fact.value['pixels'], name, fact.value))
    if visible:
        visible.sort(key=lambda value: -value[0])
        parts = [f'{name} ({_range_text(value["near_m"], value["far_m"])} camera-space depth)'
                 for _, name, value in visible[:3]]
        lines.append(f'Around {parent_name(person)}\'s visible position, the background contains ' + ', '.join(parts) + '.')
    return lines


def _camera_lines(analysis, view, edit, states, names, entities, cardinal):
    frames = view['frames']
    first, last = frames[0], frames[-1]
    pose_first = pose_from_frame(first)
    pose_last = pose_from_frame(last)
    placement = view.get('placement') or edit.get('camera_placement') or {}
    visible = [key for key, state in states.items() if state['category'] == 'V']
    people = [entities[key] for key in visible if key in entities and entities[key].is_human]
    composition = placement.get('actual_composition')
    if composition is None:
        if len(people) == 1:
            composition = 'single-character view'
        elif len(people) > 1:
            composition = 'group view'
        else:
            composition = 'no visible character'
    else:
        foreground = entities.get(placement.get('foreground_id'))
        if composition == 'ots' and foreground is not None and foreground.is_rigid:
            composition = 'object view'
        else:
            composition = 'over-the-shoulder' if composition == 'ots' else str(composition).replace('_', ' ')
    subject = (view.get('shot').subject or {}) if view.get('shot') else {}
    subject_entity = entities.get(subject.get('char_id')) if subject else None
    scene_type = (analysis.get('scene') or {}).get('scene_type', 'INTERIOR')
    height_reference = ('in world coordinates (Y)' if scene_type == 'SPACE' else
                        'relative to surface Y=0' if scene_type == 'SURFACE' else 'above the floor')
    lines = ['CAMERA']
    lines.append(f'Composition: {composition}.')
    lines.append(_view_text(pose_first, cardinal) + '; ' + _camera_axis_phrase(pose_first, cardinal) + '.')
    if subject_entity is not None and subject_entity.is_human:
        shape = _orientation_shape(subject_entity, pose_first, cardinal)
        if shape['angle'] is None:
            lines.append(f'Camera side relative to {parent_name(subject_entity)} is unresolved: '
                         'camera and eye have the same horizontal position.')
        else:
            lines.append(f'Views {parent_name(subject_entity)} from their {shape["side"]} side, '
                     f'{shape["view"]} ({_angle(abs(shape["angle"]))} from their facing); '
                     f'camera {_metres(shape["distance"])} from their eye, '
                     f'{_metres(abs(shape["rise"]))} {"above" if shape["rise"] >= 0 else "below"} eye level; '
                     f'camera height {_metres(pose_first.position[1])} {height_reference}.')
    elif len(people) == 1:
        person = people[0]
        shape = _orientation_shape(person, pose_first, cardinal)
        if shape['angle'] is None:
            lines.append(f'Camera side relative to {parent_name(person)} is unresolved: '
                         'camera and eye have the same horizontal position.')
        else:
            lines.append(f'Views {parent_name(person)} from the character\'s {shape["side"]} side, '
                     f'{shape["view"]} ({_angle(abs(shape["angle"]))} from their facing); '
                     f'camera {_metres(shape["distance"])} from their eye, '
                     f'{_metres(abs(shape["rise"]))} {"above" if shape["rise"] >= 0 else "below"} eye level; '
                     f'camera height {_metres(pose_first.position[1])} {height_reference}.')
    elif people:
        lines.append(_group_camera_text(pose_first, people, entities.values(), cardinal, scene_type))
    else:
        lines.append(f'Camera height {_metres(pose_first.position[1])} {height_reference}.')
    footprint = _camera_footprint(pose_first, entities.values())
    if footprint:
        entity, rise = footprint
        lines.append(f'Camera stands above the {parent_name(entity)} footprint, {_metres(rise)} above its top surface.')
    fov_first, fov_last = first['fov_y_deg'], last['fov_y_deg']
    if abs(fov_last - fov_first) >= .2:
        lines.append(f'Vertical field of view: {_angle(fov_first)} to {_angle(fov_last)}.')
    else:
        lines.append(f'Vertical field of view: {_angle(fov_first)}.')
    correction = _correction_text(placement, subject_entity, people, cardinal, edit.get('keyframes') or [],
                                  names, entities)
    if correction:
        lines.append(correction)
    return lines


def _camera_footprint(pose, all_entities):
    for entity in all_entities:
        if entity.kind != 'object' or entity.primitive != 'box':
            continue
        fact = camera_above_footprint(pose, entity, 'shot initial frame')
        if fact:
            return entity, fact.value
    return None


def _group_camera_text(pose, people, all_entities, cardinal, scene_type='INTERIOR'):
    height_reference = ('in world coordinates (Y)' if scene_type == 'SPACE' else
                        'relative to surface Y=0' if scene_type == 'SURFACE' else 'above the floor')
    projection = 'ground projection' if scene_type == 'INTERIOR' else 'horizontal projection'
    parent = _common_parent(people, all_entities)
    if parent:
        fact = footprint_position(pose.position, parent, 'camera', 'shot initial frame')
        side = _furniture_position_label(parent, pose.position, cardinal)
        distances = [horizontal_distance(pose.position, person.center, ('camera', person.key),
                                         ('camera', 'character centre'), 'shot initial frame').value for person in people]
        position = (f'inside the {parent_name(parent)} footprint' if fact.value['side'] == 'inside_footprint'
                    else f'at the {parent_name(parent)}\'s {side}, '
                         f'{_metres(fact.value["distance_m"])} from its footprint')
        return (f'Camera {projection} is {position}, '
                f'{_metres(fact.value["centre_distance_m"])} from its centre in plan; '
                f'{_metres(pose.position[1])} {height_reference}. '
                f'Horizontal camera-to-character centre distances: {_range_text(min(distances), max(distances))}.')
    distances = [horizontal_distance(pose.position, person.center, ('camera', person.key),
                                     ('camera', 'character centre'), 'shot initial frame').value for person in people]
    return (f'Camera is {_metres(pose.position[1])} {height_reference}; character distances '
            f'{_range_text(min(distances), max(distances))}.')


def _common_parent(people, all_entities):
    entities = list(all_entities)
    candidates = common_station(people, entities, 'shot initial frame').value
    return next((entity for entity in entities if entity.key == candidates[0]), None) if len(candidates) == 1 else None


def _camera_movement_lines(analysis, keyframes, subject, cardinal, start, end, view=None):
    if len(keyframes) < 2:
        return [f'{_time(start)}–{_time(end)}: camera remains static.']
    motion_meta = ((view or {}).get('placement') or {}).get('cinematic_motion')
    if motion_meta:
        first, last = keyframes[0], keyframes[-1]
        delta = [last['position_m'][i] - first['position_m'][i] for i in range(3)]
        horizontal = math.hypot(delta[0], delta[2])
        vertical = delta[1]
        fov_change = last['fov_y_deg'] - first['fov_y_deg']
        parts = []
        if horizontal > 1e-6:
            parts.append(f'camera moves {_metres(horizontal)} toward {_axis_name(delta, cardinal)} '
                         f'from X {_num(first["position_m"][0])}, Z {_num(first["position_m"][2])} '
                         f'to X {_num(last["position_m"][0])}, Z {_num(last["position_m"][2])} m')
        if abs(vertical) > 1e-6:
            verb = 'rises' if vertical > 0 else 'descends'
            parts.append(f'camera {verb} {_metres(abs(vertical))} vertically from '
                         f'Y {_num(first["position_m"][1])} to Y {_num(last["position_m"][1])} m')
        if abs(fov_change) >= .2:
            parts.append(f'FOV {"narrows" if fov_change < 0 else "widens"} from '
                         f'{_angle(first["fov_y_deg"])} to {_angle(last["fov_y_deg"])}')
        if not parts:
            return [f'{_time(first["time_s"])}–{_time(last["time_s"])}: camera remains static.']
        label = motion_meta.get('label') or 'AUTOMATIC'
        return [f'{_time(first["time_s"])}–{_time(last["time_s"])}: {label} automatic camera '
                'movement: ' + '; '.join(parts) + '.']
    lines = []
    moved = False
    for first, last in zip(keyframes, keyframes[1:]):
        if first['time_s'] >= last['time_s']:
            continue
        fact = camera_track_change(first, last, analysis.get('projection'))
        delta, distance = fact.value['delta'], fact.value['distance_m']
        fov_change, aim_change = fact.value['fov_change_deg'], fact.value['aim_change_deg']
        if distance < .02 and abs(fov_change) < .2 and aim_change < 2:
            continue
        moved = True
        parts = []
        if distance >= .02:
            parts.append(f'camera moves {_metres(distance)} toward {_axis_name(delta, cardinal)} '
                         f'from X {_num(first["position_m"][0])}, Z {_num(first["position_m"][2])} '
                         f'to X {_num(last["position_m"][0])}, Z {_num(last["position_m"][2])} m')
        if aim_change >= 2:
            parts.append(f'view direction turns {_angle(aim_change)} toward '
                         f'{_axis_name(fact.value["final_forward"], cardinal)}')
        if abs(fov_change) >= .2:
            parts.append(f'FOV {"narrows" if fov_change < 0 else "widens"} from {_angle(first["fov_y_deg"])} '
                         f'to {_angle(last["fov_y_deg"])}')
        if subject is not None:
            pose_before = pose_from_frame({'position': first['position_m'], 'target': first['look_at_m'],
                                           'fov_y_deg': first['fov_y_deg'], 'projection': analysis.get('projection')})
            pose_after = pose_from_frame({'position': last['position_m'], 'target': last['look_at_m'],
                                          'fov_y_deg': last['fov_y_deg'], 'projection': analysis.get('projection')})
            subject_before = _scene_at(view, analysis, first['time_s']).get(subject.key, subject) if view else subject
            subject_after = _scene_at(view, analysis, last['time_s']).get(subject.key, subject) if view else subject
            before = _orientation_shape(subject_before, pose_before, cardinal,
                                        f'rendered frame at or before {first["time_s"]} s')['distance']
            after = _orientation_shape(subject_after, pose_after, cardinal,
                                       f'rendered frame at or before {last["time_s"]} s')['distance']
            if abs(after - before) >= .02:
                parts.append(f'camera-to-{parent_name(subject)} distance {_metres(before)} to {_metres(after)}')
        lines.append(f'{_time(first["time_s"])}–{_time(last["time_s"])}: ' + '; '.join(parts) + '.')
    if not moved:
        return [f'{_time(start)}–{_time(end)}: camera remains static.']
    return lines


def _correction_text(placement, subject, people, cardinal, final_keyframes, names=None, entities=None):
    names = names or {}
    entities = entities or {}

    def label(value):
        entity = entities.get(value)
        if entity is not None:
            return parent_name(entity)
        return names.get(value, 'the requested subject')

    status = placement.get('status')
    actual = placement.get('actual_composition')
    authored = placement.get('authored') or []
    if actual and actual != 'ots' and status == 'fallback':
        target = placement.get('target_id')
        name = parent_name(subject) if subject else label(target)
        actual = str(actual).replace('_', ' ')
        return f'The requested over-the-shoulder composition was unavailable; the rendered shot is a {actual} of {name}.'
    if actual == 'ots':
        foreground = placement.get('foreground_id')
        if foreground in entities and entities[foreground].is_rigid:
            return ''
        target = placement.get('target_id')
        side = placement.get('side')
        if foreground and target:
            return (f'Over-the-shoulder composition over the {side} shoulder of {label(foreground)}, '
                    f'looking at {label(target)}.')
    if status == 'corrected' and authored and final_keyframes and not placement.get('wide_dolly'):
        first_authored = authored[0]
        position = getattr(first_authored, 'position_m', None)
        fov = getattr(first_authored, 'fov_y_deg', None)
        new_position = final_keyframes[0].get('position_m')
        new_fov = final_keyframes[0].get('fov_y_deg')
        if position and new_position:
            shift = horizontal_distance(new_position, position, ('camera', 'camera'),
                                        ('corrected camera', 'authored camera'), 'shot initial frame').value
            bits = []
            if shift >= .02:
                bits.append(f'moved {_metres(shift)}')
            if fov is not None and new_fov is not None and abs(new_fov - fov) >= .2:
                bits.append(f'FOV changed from {_angle(fov)} to {_angle(new_fov)}')
            if bits:
                return ('The authored camera was corrected to keep the subject visible: ' +
                        ' and '.join(bits) + '. Only the corrected camera is described.')
    return ''


def _character_lines(states, names, entities, pose, cardinal):
    visible = [(key, state) for key, state in states.items()
               if state['category'] == 'V' and key in entities and entities[key].is_human]
    if not visible:
        return ['CHARACTERS', 'Visible characters: none.']
    visible.sort(key=lambda pair: _screen_centre_x(pair[1]['bounds']) or 0)
    lines = ['CHARACTERS', f'Visible characters: {len(visible)}.']
    for key, state in visible:
        entity = entities[key]
        shape = _orientation_shape(entity, pose, cardinal)
        bounds = state['bounds']
        span = _screen_span(bounds)
        vertical = _screen_vertical(bounds)
        height = (bounds[3] - bounds[1]) * 100 if bounds else None
        depth = state['depth']
        picture = _picture({'picture': entity.picture})
        label = parent_name(entity) + (f' ({picture})' if picture else '')
        line = (f'{label}: {span}; {vertical}; apparent height {_pct(height)} of frame; '
                f'camera centre depth {_metres(depth)}.')
        surface = state.get('surface_depth')
        if surface:
            line += f' Visible body surface depth {_range_text(surface["near_m"], surface["far_m"])}.'
        if shape['angle'] is None:
            line += ' Camera side relative to the character is unresolved.'
        else:
            line += (f' Camera sees the character\'s {shape["side"]} side, {shape["view"]}, '
                     f'{_angle(abs(shape["angle"]))} from their facing; body screen direction: '
                     f'{_BODY_PHRASES.get(shape["body"], shape["body"])}.')
        parent = _character_parent(entity, entities)
        facts = _orientation_facts(entity, entities, parent, cardinal, 'shot initial frame')
        line += ' ' + _orientation_phrase(facts, cardinal) + '.'
        coverage = state['raw'].get('body_coverage')
        if coverage:
            line += ' ' + _parts_sentence(coverage) + '.'
        edges = state['frame_edges']
        if edges:
            line += ' The body ' + _edge_text(edges) + '.'
        if state['occluders']:
            occluders = ', '.join(names.get(item, item) for item in state['occluders'][:4])
            if len(state['occluders']) > 4:
                occluders += ', and others'
            line += f' Partly hidden by {occluders}.'
        fraction = state['visible_fraction']
        if fraction is not None and fraction < 99:
            line += f' About {_pct(fraction)} of the projected area is visible.'
        lines.append(line)
    scales = []
    for key, state in visible:
        bounds = state['bounds']
        if bounds:
            scales.append((parent_name(entities[key]), (bounds[3] - bounds[1]) * 100))
    if len(scales) > 1:
        lines.append('Relative scale: ' + '; '.join(f'{name} {_pct(value)}' for name, value in scales) + ' of frame height.')
    return lines


def _span_range(bounds):
    if not bounds:
        return 'outside frame'
    left, right = bounds[0] * 100, bounds[2] * 100
    digits = 1 if right - left < 1 else 0
    return f'{_pct(left, digits)}–{_pct(right, digits)}'


def _equipment_order_lines(states, names, entities):
    lines = []
    for parent_key, parent_state in states.items():
        parent = entities.get(parent_key)
        if (not parent or parent_state['category'] != 'V' or parent.kind != 'object'
                or parent.primitive != 'box' or max(parent.half[0], parent.half[2]) < .5):
            continue
        children = []
        for child_key, child_state in states.items():
            child = entities.get(child_key)
            if not child or child_state['category'] != 'V' or child.kind != 'object' or child is parent:
                continue
            relation = _bounds_above(child, parent)
            if relation and child_state['bounds']:
                children.append((relation['u_from_negative_end'], child_key, child_state))
        if len(children) < 2:
            continue
        children.sort(key=lambda value: (value[0], value[1]))
        components = screen_interval_groups(children, 'shot initial frame').value
        by_key = {item[1]: item for item in children}
        groups = [{'items': [by_key[key] for key in component]} for component in components]
        labels = []
        overlap = False
        for group in groups:
            names_in_group = [f'{names.get(key, key)} (screen {_span_range(state["bounds"])})'
                              for _, key, state in group['items']]
            if len(names_in_group) > 1:
                overlap = True
                labels.append('[' + ' and '.join(names_in_group) + ' are connected by overlapping intervals; no total left-right order inside this group]')
            else:
                labels.append('[' + names_in_group[0] + ']')
        if overlap:
            lines.append('  Screen groups from left to right; overlap connections do not imply every pair overlaps: ' +
                         '; '.join(labels) + '.')
        else:
            lines.append('  Screen order left to right: ' + '; '.join(labels) + '.')
        world_keys = [key for _, key, _ in children]
        group_first = [group['items'][0][1] for group in groups]
        if not overlap and group_first != world_keys:
            lines.append('  Screen order differs from the world order.')
    return lines


def _join_phrases(values):
    values = list(values)
    if not values:
        return ''
    if len(values) == 1:
        return values[0]
    return ', '.join(values[:-1]) + ' and ' + values[-1]


def _layer_measurements(state, names, report_object_occlusion):
    """Every measurement of one entity, without repeating the entity entry itself."""
    parts = []
    extent = _screen_extent(state.get('bounds'))
    if extent:
        parts.append(extent)
    surface = state.get('surface_depth')
    if surface:
        parts.append(f'visible surface camera-space depth {_range_text(surface["near_m"], surface["far_m"])}')
    elif state.get('depth') is not None:
        parts.append(f'camera centre depth {_metres(state["depth"])}')
    if state.get('basis') == 'proxy_visible':
        parts.append('visible only as a depth-tested bounds proxy')
    elif state.get('basis') == 'projected_unconfirmed':
        parts.append('projected, not confirmed visible')
    area = state['raw'].get('visible_frame_area_pct')
    if area is not None:
        parts.append(f'visible area {_pct(area, 1)} of frame')
    edges = state.get('frame_edges') or []
    if edges:
        parts.append(_edge_text(edges))
    if report_object_occlusion and state.get('occluders'):
        occluders = ', '.join(names.get(item, item) for item in state['occluders'][:4])
        if len(state['occluders']) > 4:
            occluders += ', and others'
        parts.append(f'partly hidden by {occluders}')
    fraction = state.get('visible_fraction')
    if report_object_occlusion and fraction is not None and fraction < 99:
        parts.append(f'{_pct(fraction)} of projected area visible')
    return '; '.join(parts)


def _layer_lines(states, names, entities, report_object_occlusion):
    zones_order = ('foreground', 'midground', 'background', 'unconfirmed')
    layers = {band: [] for band in zones_order}
    characters = {band: [] for band in zones_order}
    spanning_objects, spanning_characters = [], []
    for key, state in states.items():
        if state['category'] != 'V' or key not in entities:
            continue
        entity = entities[key]
        zones = depth_zones(state.get('depth_fact')) or ('unconfirmed',)
        if entity.is_human:
            if len(zones) > 1:
                spanning_characters.append((key, zones))
            else:
                characters[zones[0]].append(names.get(key, key))
            continue
        if entity.kind in ('opening', 'placeholder'):
            continue
        if len(zones) > 1:
            spanning_objects.append((state.get('depth') or 0, key, state, zones))
        else:
            layers[zones[0]].append((state.get('depth') or 0, key, state))
    lines = []
    if spanning_objects or spanning_characters:
        lines.append('SPANS MULTIPLE DEPTH ZONES:')
        for _, key, state, zones in sorted(spanning_objects, key=lambda value: (value[0], value[1])):
            measurements = _layer_measurements(state, names, report_object_occlusion)
            line = f'- {names.get(key, key)} — spans {_join_phrases(zones)}'
            lines.append(line + (f'; {measurements}.' if measurements else '.'))
        for key, zones in sorted(spanning_characters, key=lambda value: names.get(value[0], value[0])):
            lines.append(f'- {names.get(key, key)} — spans {_join_phrases(zones)}.')
    for band in zones_order:
        if band == 'unconfirmed' and not layers[band] and not characters[band]:
            continue
        lines.append(('UNCONFIRMED SURFACE DEPTH' if band == 'unconfirmed' else band.upper()) + ':')
        if characters.get(band):
            description = ('characters without raster-confirmed surface depth: ' if band == 'unconfirmed'
                           else 'characters whose visible depth range intersects this zone: ')
            lines.append('- ' + description + ', '.join(characters[band]) + '.')
        items = sorted(layers.get(band, []), key=lambda value: value[0])
        if not items:
            lines.append('- no non-character object confined to this layer.')
            continue
        for _, key, state in items:
            measurements = _layer_measurements(state, names, report_object_occlusion)
            lines.append(f'- {names.get(key, key)}: {measurements}.')
    order = _equipment_order_lines(states, names, entities)
    if order:
        lines.append('EQUIPMENT ORDER IN THIS SHOT:')
        lines.extend(order)
    openings = [(key, state) for key, state in states.items()
                if state['category'] == 'P' and key in entities and entities[key].kind in ('opening', 'placeholder')]
    if openings:
        lines.append('SPATIAL OPENINGS / REFERENCE PLANES:')
        for key, state in openings:
            name = names.get(key, key)
            coverage = state['opening']
            if not coverage:
                lines.append(f'- {name}: projected reference plane; visibility is approximate.')
                continue
            observed = coverage.get('observed') or {}
            span = _screen_extent(coverage.get('bounds')) or 'an approximate rectangular area'
            region = _screen_region_word(coverage.get('bounds'))
            opening_line = (f'- {name}: approximate projected plane occupying {region} '
                            f'({span}).')
            lines.append(opening_line)
            if observed:
                groups = {'wall': [], 'other': []}
                for item, depths in observed.items():
                    if item not in names:
                        continue
                    entity = entities.get(item)
                    bucket = 'wall' if entity is not None and entity.kind == 'wall' else 'other'
                    depth_text = ''
                    if isinstance(depths, (list, tuple)) and len(depths) >= 2:
                        depth_text = (f' ({_range_text(depths[0], depths[1])} deeper than the opening '
                                      f'plane in camera-space Z)')
                    groups[bucket].append(f'{names[item]}{depth_text}')
                labels = []
                if groups['wall']:
                    labels.append('wall surface ' + ', '.join(groups['wall']))
                if groups['other']:
                    labels.append('objects ' + ', '.join(groups['other']))
                if labels:
                    lines.append(f'  Surfaces observed beyond the plane through this opening: ' + '; '.join(labels) + '.')
                else:
                    lines.append('  No registered surface is observed beyond the plane.')
            else:
                lines.append('  No registered surface is observed beyond the plane.')
    return lines


def _offscreen_lines(states, names, entities, peripheral_enabled, report_object_occlusion, pose, visible_keys):
    lines = ['OFFSCREEN']
    groups = {'E': [], 'H': [], 'B': [], 'O': [], 'U': [], 'N': []}
    omitted = 0
    for key, state in states.items():
        if state['category'] not in groups:
            continue
        entity = entities.get(key)
        category = state['category']
        if category in ('B', 'O') and entity is not None and not entity.is_human:
            distance = horizontal_distance(entity.center, pose.position, (entity.key, 'camera'),
                                           ('entity centre', 'camera'), 'shot initial frame').value
            if distance > 3.5 and entity.kind not in ('opening', 'placeholder') and key not in visible_keys:
                omitted += 1
                continue
        groups[category].append((key, state))
    for category, title in (('E', 'Peripheral (outside the real frame, inside the extended view)'),
                            ('H', 'Occluded'), ('B', 'Placement bounds behind the camera'),
                            ('O', 'Outside the analyzed view'), ('U', 'Visibility unresolved'),
                            ('N', 'Not present in the take')):
        items = sorted(groups[category], key=lambda value: names.get(value[0], value[0]))
        if not items:
            continue
        lines.append(title + ':')
        for key, state in items:
            entity = entities.get(key)
            name = names.get(key, key)
            if category == 'N':
                lines.append(f'- {name}: not present in the take.')
            elif category == 'E':
                position = _outside_text(state['peripheral'].get('bbox') or state['bounds'])
                depth = state['depth']
                text = f'- {name}: {position}'
                if depth is not None and depth >= 0:
                    text += f'; camera centre depth {_metres(depth)}'
                elif depth is not None:
                    text += '; its centre is behind the camera, while its near bounds continue outside the frame'
                lines.append(text + '.')
            elif category == 'H':
                occluders = state['occluders']
                hidden = ', '.join(names.get(item, item) for item in occluders) if occluders else 'the resolved geometry'
                lines.append(f'- {name}: fully hidden behind {hidden}.')
            elif category == 'B':
                lines.append(f'- {name}: its placement bounds are wholly behind the camera.')
            elif category == 'O':
                lines.append(f'- {name}: outside the frame or the analyzed extended view.')
            else:
                reason = state['peripheral'].get('reason')
                if reason == 'missing_geometry':
                    lines.append(f'- {name}: geometry missing; visibility unresolved.')
                elif state.get('visibility_fact') and state['visibility_fact'].value['near_clip_or_unresolved']:
                    lines.append(f'- {name}: geometry is not projectable beyond the camera near plane; '
                                 'its position behind the camera is not established.')
                else:
                    lines.append(f'- {name}: visibility unresolved by the render analysis.')
    if not any(groups.values()):
        lines.append('- none.')
    if omitted:
        lines.append(f'- {omitted} other static objects outside this composition remain in WORLD LAYOUT.')
    if not peripheral_enabled:
        lines.append('Peripheral vision is off; offscreen positions beyond the frame were not analyzed.')
    if not report_object_occlusion:
        lines.append('Object occlusion reporting is off. Objects with confirmed raster pixels are listed as visible; '
                     'proxy objects are confirmed only by depth-tested bounds; projections without pixels are marked '
                     'projected, not confirmed visible.')
    return lines


def _hidden(state):
    return (state['raw'].get('status') in ('partly_occluded', 'fully_occluded')
            or bool(state['occluders']))


def _category_event(before, after, name):
    old, new = before['category'], after['category']
    if old == 'V' and new != 'V':
        return {'H': f'{name} becomes fully hidden',
                'E': f'{name} leaves the real frame but remains in the peripheral view',
                'B': f'{name} moves behind the camera',
                'U': f'{name} visibility becomes unresolved',
                'O': f'{name} leaves the frame'}.get(new, f'{name} is no longer visible')
    if old != 'V' and new == 'V':
        return {'H': f'{name} becomes visible from behind the occluding geometry',
                'E': f'{name} enters the real frame from the periphery',
                'B': f'{name} comes into view from behind the camera',
                'U': f'{name} visibility becomes resolved and visible',
                'O': f'{name} enters the frame'}.get(old, f'{name} becomes visible')
    return f'{name} changes visibility from {old} to {new}'


def _event_lines(analysis, view, timeline, names, entities, cardinal, report_object_occlusion):
    events = []
    previous = None
    previous_order = None
    previous_shapes = {}
    previous_visible = None
    for frame, states in timeline:
        pose_now = pose_from_frame(frame)
        when = _time(frame['time_s']) + ' s'
        visible = sorted(key for key, state in states.items()
                         if state['category'] == 'V' and key in entities and entities[key].is_human)
        if previous is not None:
            for key in sorted(states.keys() | previous.keys()):
                before, after = previous.get(key), states.get(key)
                if before is None or after is None:
                    continue
                name = names.get(key, key)
                if before['category'] != after['category']:
                    if 'V' in (before['category'], after['category']) or 'H' in (before['category'], after['category']):
                        events.append(f'{when}: ' + _category_event(before, after, name) + '.')
                elif after['category'] == 'V' and _hidden(before) != _hidden(after) and (
                        report_object_occlusion or (key in entities and entities[key].is_human)):
                    events.append(f'{when}: {name} '
                                  + ('begins to be partly hidden' if _hidden(after) else 'is no longer partly hidden')
                                  + '.')
            if previous_order is not None and visible and tuple(visible) != previous_order:
                events.append(f'{when}: visible character screen order becomes '
                              + ' -> '.join(names.get(key, key) for key in visible) + '.')
        previous_order = tuple(visible)
        previous_visible = visible
        for key in visible:
            actual = next((entity for entity in frame.get('scene_entities', ()) if entity.key == key), entities[key])
            shape = _safe_shape(actual, pose_now, cardinal, f'frame {frame["frame_index"]} at {frame["time_s"]} s')
            if shape is None:
                continue
            old = previous_shapes.get(key)
            if old and (old['view'] != shape['view'] or old['side'] != shape['side']):
                if shape['angle'] is None:
                    events.append(f'{when}: camera side relative to {names.get(key, key)} is unresolved.')
                else:
                    events.append(f'{when}: camera now sees {names.get(key, key)} from their '
                                  f'{shape["side"]} side, {shape["view"]}.')
            previous_shapes[key] = shape
        previous = states
    return _collapse_events(events)


def _safe_shape(entity, pose, cardinal, time_scope='sampled state'):
    try:
        return _orientation_shape(entity, pose, cardinal, time_scope)
    except Exception:
        return None


def _collapse_events(events):
    """Drop duplicate text and repeated transitions to the same state."""
    result = []
    for event in events:
        if not result or result[-1] != event:
            result.append(event)
    return result


def _scene_at(view, analysis, time_s):
    chosen = view['frames'][0]
    for frame in view['frames']:
        if frame['time_s'] <= time_s + 1e-9:
            chosen = frame
        else:
            break
    return {entity.key: entity for entity in chosen.get('scene_entities', analysis['entities'])}


def _motion_interval_lines(analysis, view, names, entities, cardinal):
    start, end = _shot_interval(analysis, view)
    lines = []
    for action in analysis.get('character_motion') or []:
        if action.get('status') != 'completed':
            continue
        key = str(action.get('char_id'))
        name = names.get(key, key)
        kind = action.get('action')
        action_start = action.get('start_s')
        action_end = action.get('end_s')
        if action_start is None or action_end is None or action_end <= action_start:
            continue
        clip_start, clip_end = max(start, action_start), min(end, action_end)
        if clip_start >= clip_end - 1e-9:
            continue
        initial_angle = action.get('initial_orientation_deg')
        final_angle = action.get('final_orientation_deg')
        if kind in ('turn', 'face_target'):
            if initial_angle is None or final_angle is None:
                continue
            if abs((final_angle - initial_angle + 180) % 360 - 180) < 1:
                continue
            before_scene = _scene_at(view, analysis, clip_start)
            after_scene = _scene_at(view, analysis, clip_end)
            before = before_scene.get(key, entities.get(key))
            after = after_scene.get(key, entities.get(key))
            if before is None or after is None:
                continue
            before_parent = _character_parent(before, before_scene)
            after_parent = _character_parent(after, after_scene)
            before_phrase = _orientation_phrase(
                _orientation_facts(before, before_scene, before_parent, cardinal,
                                   f'rendered frame at or before {clip_start} s'), cardinal)[len('Body: '):]
            after_phrase = _orientation_phrase(
                _orientation_facts(after, after_scene, after_parent, cardinal,
                                   f'rendered frame at or before {clip_end} s'), cardinal)[len('Body: '):]
            if start < clip_start - 1e-9:
                lines.append(f'{_time(start)}–{_time(clip_start)}: {name} {before_phrase}.')
            lines.append(f'{_time(clip_start)}–{_time(clip_end)}: {name} turns from '
                         f'{before_phrase} to {after_phrase}.')
            if clip_end < end - 1e-9:
                lines.append(f'{_time(clip_end)}–{_time(end)}: {name} {after_phrase}.')
        elif kind in ('move_to', 'move'):
            before_scene = _scene_at(view, analysis, clip_start)
            after_scene = _scene_at(view, analysis, clip_end)
            before = before_scene.get(key, entities.get(key))
            after = after_scene.get(key, entities.get(key))
            if before is None or after is None:
                continue
            distance = horizontal_distance(after.center, before.center, (key, key),
                                           ('later centre', 'earlier centre'), f'{clip_start}–{clip_end} s').value
            if distance < .02:
                continue
            line = (f'{_time(clip_start)}–{_time(clip_end)}: {name} moves {_metres(distance)} from '
                    f'X {_num(before.center[0])}, Z {_num(before.center[2])} '
                    f'to X {_num(after.center[0])}, Z {_num(after.center[2])} m')
            if initial_angle is not None and final_angle is not None and abs(
                    (final_angle - initial_angle + 180) % 360 - 180) >= 1:
                before_parent = _character_parent(before, before_scene)
                after_parent = _character_parent(after, after_scene)
                before_phrase = _orientation_phrase(
                    _orientation_facts(before, before_scene, before_parent, cardinal,
                                       f'rendered frame at or before {clip_start} s'), cardinal)[len('Body: '):]
                after_phrase = _orientation_phrase(
                    _orientation_facts(after, after_scene, after_parent, cardinal,
                                       f'rendered frame at or before {clip_end} s'), cardinal)[len('Body: '):]
                line += f'; body turns from {before_phrase} to {after_phrase}'
            lines.append(line + '.')
    return lines


def _movement_lines(analysis, view, edit, timeline, names, entities, cardinal, report_object_occlusion):
    initial, final = timeline[0][1], timeline[-1][1]
    start, end = _shot_interval(analysis, view)
    subject_id = ((view.get('shot').subject or {}) if view.get('shot') else {}).get('char_id')
    subject = entities.get(subject_id) if subject_id else None
    lines = ['MOVEMENT AND CHANGES']
    lines.extend(_camera_movement_lines(analysis, edit.get('keyframes') or [], subject, cardinal, start, end, view))
    lines.extend(_motion_interval_lines(analysis, view, names, entities, cardinal))
    if analysis.get('animated_object_ids') and view.get('frames'):
        first_entities = {e.key: e for e in view['frames'][0].get('scene_entities', analysis['entities'])}
        last_entities = {e.key: e for e in view['frames'][-1].get('scene_entities', analysis['entities'])}
        for key in analysis['animated_object_ids']:
            first, last = first_entities.get(key), last_entities.get(key)
            if first is None or last is None:
                continue
            before = (*first.center, first.orientation_deg, first.pitch_deg, first.roll_deg)
            after = (*last.center, last.orientation_deg, last.pitch_deg, last.roll_deg)
            if any(abs(a - b) > 1e-4 for a, b in zip(before, after)):
                lines.append(f'- {names.get(key, key)} rigid pose at {_time(start)} s: '
                             f'centre X {_num(before[0])}, Y {_num(before[1])}, Z {_num(before[2])} m; '
                             f'yaw {_num(before[3])}°, pitch {_num(before[4])}°, roll {_num(before[5])}°. '
                             f'At {_time(end)} s: centre X {_num(after[0])}, Y {_num(after[1])}, '
                             f'Z {_num(after[2])} m; yaw {_num(after[3])}°, '
                             f'pitch {_num(after[4])}°, roll {_num(after[5])}°.')
    for track in (analysis.get('camera_document') or {}).get('object_tracks', ()):
        key = track.get('char_id')
        if key not in analysis.get('animated_object_ids', ()):
            continue
        for pose in track.get('keyframes', ()):
            when = pose.get('time_s')
            centre = pose.get('center_m') or ()
            if when is None or not start <= when <= end or len(centre) != 3:
                continue
            lines.append(f'- {names.get(key, key)} rigid pose at {_time(when)} s: '
                         f'centre X {_num(centre[0])}, Y {_num(centre[1])}, Z {_num(centre[2])} m; '
                         f'yaw {_num(pose["yaw_deg"])}°, pitch {_num(pose["pitch_deg"])}°, '
                         f'roll {_num(pose["roll_deg"])}°.')
    events = _event_lines(analysis, view, timeline, names, entities, cardinal, report_object_occlusion)
    if events:
        lines.extend('- ' + event for event in events)
    else:
        lines.append('- No resolved character entries, exits, occlusion changes or screen-order changes.')
    # Apparent size range for visible characters, aggregated rather than per frame.
    for key, state in initial.items():
        if state['category'] != 'V' or key not in entities or not entities[key].is_human:
            continue
        final_state = final.get(key)
        if not final_state or final_state['category'] != 'V':
            continue
        first_bounds, last_bounds = state['bounds'], final_state['bounds']
        if first_bounds and last_bounds:
            first_height = (first_bounds[3] - first_bounds[1]) * 100
            last_height = (last_bounds[3] - last_bounds[1]) * 100
            if abs(last_height - first_height) >= 2:
                lines.append(f'- {names.get(key, key)} apparent height {_pct(first_height)} to '
                             f'{_pct(last_height)} of frame.')
    if not report_object_occlusion:
        lines.append('- Object occlusion is not reported in this package.')
    return lines


def _shot_block(analysis, view, edit, storage, peripheral_shot, ids, names, entities, report_object_occlusion, peripheral_enabled,
                ascii_spatial_map=False, symbols=None):
    frames = view['frames']
    start, end = _shot_interval(analysis, view)
    peripheral_frames = _peripheral_timeline(peripheral_shot, frames)
    timeline = []
    for frame in frames:
        raw = storage['states'].get(pose_key(frame))
        if raw is None:
            timeline.append((frame, _frame_states(frame, {}, {}, ids, names, report_object_occlusion,
                                                  analysis['entities'])))
        else:
            timeline.append((frame, _frame_states(frame, raw, peripheral_frames.get(frame['frame_index'], {}),
                                                  ids, names, report_object_occlusion, analysis['entities'])))
    initial = timeline[0][1]
    initial_entities = {entity.key: entity for entity in frames[0].get('scene_entities', analysis['entities'])}
    extras = (storage.get('extras') or {}).get(pose_key(frames[0])) or {}
    stored = storage['facts'].for_frame(frames[0]['frame_index'])
    for key, fact in (stored.get('depth') or {}).items():
        if key in initial:
            initial[key]['depth_fact'] = fact
            if fact.value['visible_surface']:
                initial[key]['surface_depth'] = fact.value['visible_surface']
    for key, fact in (stored.get('visible_centre') or {}).items():
        if key in initial:
            initial[key]['visible_centre'] = fact
    pose = pose_from_frame(frames[0])
    cardinal = (analysis['scene'].get('coordinate_system') or {}).get('cardinal_directions') or {}
    visible_people = [initial_entities[key] for key, state in initial.items()
                      if state['category'] == 'V' and key in initial_entities and initial_entities[key].is_human]
    visible_people.sort(key=lambda entity: _screen_centre_x(initial[entity.key]['bounds']) or 0)
    furniture = _shot_furniture(visible_people, initial_entities)
    walls = [entity for entity in initial_entities.values() if entity.kind == 'wall']
    descriptors = _wall_descriptors(walls, cardinal)
    lines = [f'SHOT {edit["shot_id"]} | {_time(start)}–{_time(end)} s',
             f'Rendered interval: frames {frames[0]["frame_index"]}–{frames[-1]["frame_index"]} at {analysis["fps"]} fps.',
             f'Composition facts describe frame {frames[0]["frame_index"]} at {_time(frames[0]["time_s"])} s; '
             'later changes are stated with their times.']
    lines.extend(_camera_lines(analysis, view, edit, initial, names, initial_entities, cardinal))
    lines.extend(_camera_furniture_lines(pose, furniture, visible_people, initial_entities, cardinal))
    lines.extend(_projected_furniture_lines(pose, furniture, visible_people, initial, WIDTH / HEIGHT, names))
    lines.extend(_character_lines(initial, names, initial_entities, pose, cardinal))
    lines.extend(_layer_lines(initial, names, entities, report_object_occlusion))
    lines.extend(_screen_relation_lines(initial, visible_people, furniture, initial_entities))
    for person in visible_people:
        lines.extend(_architecture_background_lines(person, initial[person.key], extras, initial_entities,
                                                    pose, names, descriptors, furniture))
    lines.extend(_offscreen_lines(initial, names, entities, peripheral_enabled, report_object_occlusion,
                                  pose, {key for key, state in initial.items() if state['category'] == 'V'}))
    lines.extend(_movement_lines(analysis, view, edit, timeline, names, entities, cardinal, report_object_occlusion))
    if ascii_spatial_map:
        from .ascii_map import build_symbol_registry, serialize_screen_map
        symbols = symbols or build_symbol_registry(analysis)
        lines.extend(serialize_screen_map(frames[0], initial, symbols,
                                          aspect=analysis.get('aspect') or WIDTH / HEIGHT,
                                          aspect_text=analysis.get('aspect_text')))
    return lines


def _edit_line(analysis, edits):
    rendered = [edit for edit in edits if edit['status'] == 'rendered']
    if not rendered:
        return 'EDIT | No shot was rendered.'
    parts = []
    for edit in rendered:
        view = next(view for view in analysis['shots'] if view['shot'].shot_id == edit['shot_id'])
        start, end = _shot_interval(analysis, view)
        parts.append(f'{edit["shot_id"]} {_time(start)}–{_time(end)} s')
    return 'EDIT | ' + '; '.join(parts) + '. Cuts are hard and instantaneous.'


# --- performance -----------------------------------------------------------------------------------------------------

def _performance_source(prompt):
    """Remove only the two generated sections whose structure and provenance are explicit."""
    marker = '[SCENE LOCK]'
    if not prompt.startswith(marker):
        return prompt
    rest = prompt[len(marker):]
    lead = rest[:len(rest) - len(rest.lstrip('\r\n'))]
    body = rest[len(lead):]
    original = body
    if body.startswith('SOURCE AUTHORITY:'):
        end = body.find('\n')
        body = '' if end < 0 else body[end:]
    # The generated block is a labelled SCENE LOCK subsection followed by its fixed preamble.
    pattern = re.compile(r'(?m)^WORLD SPATIAL RELATIONS\s*$')
    match = pattern.search(body)
    if match:
        after = body[match.end():]
        nonempty = len(after) - len(after.lstrip('\r\n \t'))
        preamble = after[nonempty:]
        if preamble.startswith('Computed from the saved Blocking Map and the resolved state at the start of the take;'):
            take = body.find('[TAKE PROMPT]', match.end())
            if take >= 0:
                before = body[:match.start()].rstrip()
                body = before + '\n\n' + body[take:]
    if body != original:
        body = body.lstrip('\r\n')
    body = re.sub(r'(?ms)^\[SPEECH EVENTS\]\s*$.*?^\[/SPEECH EVENTS\]\s*$', '', body)
    return marker + lead + body


def serialize(prompt, analysis, storage, peripheral, full=True, peripheral_enabled=True, report_object_occlusion=False,
              ascii_spatial_map=False):
    """Serialize from one fact scope: every relation below is measured through the shared store."""
    from .unified_spatial_facts import facts_scope
    with facts_scope(storage['facts']):
        return _serialize(prompt, analysis, storage, peripheral, full, peripheral_enabled,
                          report_object_occlusion, ascii_spatial_map)


def _serialize(prompt, analysis, storage, peripheral, full, peripheral_enabled, report_object_occlusion,
               ascii_spatial_map=False):
    ids, raws, entities, names = _registry(analysis, full, peripheral)
    with names_scope(names):
        return _serialize_named(prompt, analysis, storage, peripheral, full, peripheral_enabled,
                                report_object_occlusion, ids, raws, entities, names, ascii_spatial_map)


@dataclass(frozen=True)
class SpatialContextBlocks:
    """The five resolved spatial sections of V4, reusable outside the full prompt.

    ``PROMPT`` joins these sections with the speech and appearance material. The
    resolved cinematic scene reuses the same sections as its detailed reconstruction
    layer, so both outputs come from one serialization and one spatial fact scope.
    Empty sections mean the forming data was unavailable, never that geometry was
    re-estimated elsewhere.
    """

    reference_bindings: tuple[str, ...]
    world_layout: tuple[str, ...]
    character_staging: tuple[str, ...]
    symbolic_map: tuple[str, ...]
    shot_compositions: tuple[str, ...]

    def lines(self):
        """Every detailed section in the order used by ``PROMPT``."""
        return [*self.reference_bindings, *self.world_layout, *self.character_staging,
                *self.symbolic_map, *self.shot_compositions]


def _reference_bindings_lines(analysis, ids, raws, names):
    lines = ['[REFERENCE BINDINGS]']
    lines.append('AUTHORITY | WORLD LAYOUT is the resolved physical scene; CHARACTER STAGING is the resolved start-of-take '
                 'staging; SHOT COMPOSITIONS are the rendered edit and visibility. The author text supplies appearance, '
                 'performance and dialogue only; it does not change the resolved geometry.')
    colors = {item['char_id']: item['color_name'] for item in rendered_edit(analysis)['proxy_map']}
    picture_rows = []
    if (analysis.get('scene') or {}).get('scene_type', 'INTERIOR') != 'INTERIOR' or any(e.is_rigid for e in analysis['entities']):
        import json
        by_key = {entity.key: entity for entity in analysis['entities']}
        for kind, raw, key in raws:
            if key not in ids or key not in by_key:
                continue
            entity = by_key[key]
            picture_text = _picture(raw) or ''
            match = re.search(r'(\d+)', picture_text)
            row = {'id': key, 'name': names.get(key, key),
                   'kind': 'object' if entity.is_rigid else entity.kind,
                   'picture': int(match.group(1)) if match else None}
            lines.append('ENTITY JSON | ' + json.dumps(row, ensure_ascii=False))
    object_pictures = 0
    for kind, raw, key in raws:
        if not key or key not in ids:
            continue
        picture = _picture(raw)
        if not picture:
            continue
        name = names.get(key, key)
        if kind == 'character' and raw.get('subject_type', 'HUMAN') == 'HUMAN':
            color = colors.get(key)
            suffix = f'; {color} mannequin' if color else ''
        else:
            object_pictures += 1
            suffix = ''
        picture_rows.append(f'{name}: {picture}{suffix}.')
    if picture_rows:
        lines.extend(picture_rows)
    if not object_pictures:
        lines.append('No architecture or object picture binding is declared in SCENE_JSON; '
                     'only the character bindings above are assigned.')
    missing = [names.get(key, key) for kind, raw, key in raws
               if key in ids and kind == 'character' and raw.get('subject_type', 'HUMAN') == 'HUMAN' and not _picture(raw)]
    if missing:
        lines.append('Characters without a declared picture binding: ' + ', '.join(missing) + '.')
    lines.append('Video 1: resolved camera, framing, blocking and shot continuity.')
    lines.append('[/REFERENCE BINDINGS]')
    return tuple(lines)


def _shot_compositions_lines(analysis, storage, peripheral, ids, names, entities,
                             report_object_occlusion, peripheral_enabled, ascii_spatial_map,
                             symbols):
    lines = ['[SHOT COMPOSITIONS]']
    edits = rendered_edit(analysis)
    lines.append(_edit_line(analysis, edits['shots']))
    if peripheral_enabled:
        lines.append(f'PERIPHERAL VIEW | left {_angle(peripheral.get("peripheral_left_deg", 0))}, '
                     f'right {_angle(peripheral.get("peripheral_right_deg", 0))}, '
                     f'vertical {_angle(peripheral.get("peripheral_vertical_deg", 0))} beyond the real frame; '
                     'the extended view does not make peripheral objects visible in the image.')
    else:
        lines.append('PERIPHERAL VIEW | off; object positions beyond the real frame are not classified.')
    peripheral_by_shot = {shot['shot_id']: shot for shot in peripheral['shots']}
    for view, edit in zip(analysis['shots'], edits['shots']):
        if edit['status'] != 'rendered':
            lines.append(f'SHOT {edit["shot_id"]} | not rendered ({edit["status"]}).')
            continue
        if _has_duplicate_ids(analysis):
            lines.append(f'SHOT {edit["shot_id"]} | visibility not evaluated because scene IDs are not unique.')
            continue
        if view['frames'][0].get('position') is None:
            lines.append(f'SHOT {edit["shot_id"]} | no evaluated camera position.')
            continue
        lines.extend(_shot_block(analysis, view, edit, storage, peripheral_by_shot.get(edit['shot_id']),
                                 ids, names, entities, report_object_occlusion, peripheral_enabled,
                                 ascii_spatial_map=ascii_spatial_map, symbols=symbols))
        lines.append('')
    lines.append('[/SHOT COMPOSITIONS]')
    return tuple(lines)


def _context_blocks_named(analysis, storage, peripheral, report_object_occlusion,
                          peripheral_enabled, ids, raws, entities, names, ascii_spatial_map):
    """Form the reusable V4 sections once inside the active fact and name scopes."""
    cardinal, _axes = _world_axes(analysis)
    relations = _relationships(analysis, ids, names, entities)
    present_people = [entity for entity in analysis['entities']
                      if entity.is_human and entity.present and entity.key in ids]
    staging = _staging_facts(present_people, entities, cardinal)
    symbols = None
    if ascii_spatial_map:
        from .ascii_map import build_symbol_registry, serialize as serialize_symbolic_map
        symbols = build_symbol_registry(analysis)
    symbolic = ()
    if ascii_spatial_map:
        symbolic = tuple(serialize_symbolic_map(analysis, ids, entities, cardinal,
                                                relations, staging, symbols=symbols))
    return SpatialContextBlocks(
        reference_bindings=_reference_bindings_lines(analysis, ids, raws, names),
        world_layout=tuple(_world_layout(analysis, ids, raws, entities, names,
                                         report_object_occlusion, relations=relations)),
        character_staging=tuple(_character_staging(analysis, ids, raws, entities, names,
                                                   cardinal, relations=relations,
                                                   staging=staging)),
        symbolic_map=symbolic,
        shot_compositions=_shot_compositions_lines(
            analysis, storage, peripheral, ids, names, entities, report_object_occlusion,
            peripheral_enabled, ascii_spatial_map, symbols))


def _prompt_lines(blocks, prompt, names, raws, ids, entities):
    """Join the shared sections with the speech and appearance material."""
    character_keys = {key for key, entity in entities.items()
                      if key in ids and entity.is_human}
    speech_pictures = {}
    for kind, raw, key in raws:
        if kind != 'character' or key not in character_keys:
            continue
        found = re.search(r'(\d+)', _picture(raw) or '')
        if found:
            speech_pictures[key] = int(found.group(1))
    lines = blocks.lines()
    lines.extend(render_speech_block(
        build_speech_block(prompt, names, speech_pictures, character_keys)))
    lines.extend(['[APPEARANCE AND PERFORMANCE]',
                  'The author text below is preserved verbatim. Generated geometry that duplicates the resolved layout '
                  'is omitted. Authored shot headings, actions and dialogue do not override the rendered edit or resolved placement.',
                  _performance_source(prompt), '[/APPEARANCE AND PERFORMANCE]'])
    return lines


def _serialize_named(prompt, analysis, storage, peripheral, full, peripheral_enabled,
                     report_object_occlusion, ids, raws, entities, names, ascii_spatial_map=False):
    blocks = _context_blocks_named(analysis, storage, peripheral, report_object_occlusion,
                                   peripheral_enabled, ids, raws, entities, names,
                                   ascii_spatial_map)
    lines = _prompt_lines(blocks, prompt, names, raws, ids, entities)
    return '\n'.join(lines).rstrip() + '\n'


def spatial_context_blocks(analysis, storage, peripheral, full=True, peripheral_enabled=True,
                           report_object_occlusion=False, ascii_spatial_map=True):
    """Build the five detailed sections without formatting the complete prompt.

    This is the same formation ``serialize`` uses; it is not a second spatial engine.
    Every measurement stays inside one shared ``SpatialFactStore`` scope.
    """
    from .unified_spatial_facts import facts_scope
    with facts_scope(storage['facts']):
        ids, raws, entities, names = _registry(analysis, full, peripheral)
        with names_scope(names):
            return _context_blocks_named(analysis, storage, peripheral,
                                         report_object_occlusion, peripheral_enabled,
                                         ids, raws, entities, names, ascii_spatial_map)


def serialize_with_blocks(prompt, analysis, storage, peripheral, full=True,
                          peripheral_enabled=True, report_object_occlusion=False,
                          ascii_spatial_map=False):
    """Serialize ``PROMPT`` and return the sections it was assembled from."""
    from .unified_spatial_facts import facts_scope
    with facts_scope(storage['facts']):
        ids, raws, entities, names = _registry(analysis, full, peripheral)
        with names_scope(names):
            blocks = _context_blocks_named(analysis, storage, peripheral,
                                           report_object_occlusion, peripheral_enabled,
                                           ids, raws, entities, names, ascii_spatial_map)
            lines = _prompt_lines(blocks, prompt, names, raws, ids, entities)
            return '\n'.join(lines).rstrip() + '\n', blocks
