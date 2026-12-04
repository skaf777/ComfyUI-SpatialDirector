"""Semantic Compiler Input V4.

The mathematical scene, camera and visibility analysis is already complete. This module only
turns those resolved values into a compact, readable description for the prompt compiler: world
layout, character staging and the actual shot compositions. It never re-projects the scene, never
uses the old V3 text as input, and never invents an alternative spatial solution.
"""
import copy
import math
import re
from collections import OrderedDict

from .compiler import compiler_scene, rendered_edit
from .orientation import body_direction, _link, _orientation
from .peripheral_context import _apply_patch, _cardinal, _nearby_wall
from .projection import CameraPose, pose_from_frame, _corners, _ray_box
from .render import HEIGHT, WIDTH
from .scene_projection import _registered
from .spatial_relationships import (
    axis_relation, body_surface_relation, clip_segment_to_frame, furniture_axes,
    footprint_side, local_station, overlap_fraction_of, project_worktop_axis,
    ray_distance, rect_distance_xz, screen_axis_direction, screen_relationship,
    segment_crosses_footprint, surface_samples_around, visible_surface_depth,
)

SCHEMA = 'spatialdirector.semantic_compiler_input/4'

_CARDINAL_WORDS = {'N': 'north', 'NE': 'north-east', 'E': 'east', 'SE': 'south-east',
                   'S': 'south', 'SW': 'south-west', 'W': 'west', 'NW': 'north-west'}
_BODY_PHRASES = {'screen-left': 'screen-left', 'screen-right': 'screen-right',
                 'toward camera': 'toward the camera', 'away from camera': 'away from the camera'}


def pose_key(frame):
    return (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))


def _round(value):
    if isinstance(value, float):
        return round(value, 3) + 0.0
    if isinstance(value, list):
        return [_round(v) for v in value]
    if isinstance(value, tuple):
        return [_round(v) for v in value]
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def collector(storage):
    def observe(frame, composition, shot_state, extras=None):
        # The reports already calculated these states with the actual ID/depth buffers.
        storage['states'][pose_key(frame)] = _round(composition)
        if extras is not None and 'extras' in storage:
            storage['extras'][pose_key(frame)] = _round(extras)
    return observe


def collect_frame_extras(frame, entities, physical, buffers, composition, shot_state):
    """Compact buffer-derived values, extracted while the raster is still in memory.

    Only depth ranges and nearby surface IDs are kept. Full ID and depth buffers are
    never stored in the compact frame collection.
    """
    ids, depth = buffers
    extras = {'surface_depth': {}, 'background': {}}
    index_of = {}
    for index, entity in enumerate(physical):
        index_of[entity.key] = index
        sample = visible_surface_depth(ids, depth, index)
        if sample is not None:
            extras['surface_depth'][entity.key] = sample
    for entity in physical:
        if not entity.is_character:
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

def _num(value, digits=2):
    if value is None:
        return None
    text = f'{float(value):.{digits}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    if text in ('-0', ''):
        text = '0'
    return text


def _pct(value, digits=None):
    if digits is None:
        digits = 1 if abs(value) < 1 else 0
    return _num(value, digits) + '%'


def _metres(value):
    return _num(value, 2) + ' m'


def _angle(value):
    return _num(value, 0) + '°'


def _time(value):
    return f'{value:.3f}'


def _sentence_case(text):
    return text[:1].upper() + text[1:] if text else text


def _clean_name(kind, raw, index):
    name = raw.get('name')
    if isinstance(name, str) and name.strip() and '\ufffd' not in name:
        return name.strip()
    base = {'wall': 'Wall', 'object': 'Object', 'opening': 'Opening',
            'placeholder': 'Landmark', 'character': 'Character'}.get(kind, kind.title())
    return f'{base} {index}'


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
    station = local_station(point, furniture)
    side = footprint_side(point, furniture)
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
        direction = _unit2(vector)
        if direction is None:
            return f'{label} has no horizontal screen direction'
        lateral = direction[0] * pose.right[0] + direction[1] * pose.right[2]
        depth = direction[0] * pose.forward[0] + direction[1] * pose.forward[2]
        if lateral >= .35:
            return f'{label} is screen-right'
        if lateral <= -.35:
            return f'{label} is screen-left'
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


def _orientation_shape(entity, pose, cardinal_directions):
    info = _orientation(pose, entity)
    side = info['anatomical_side']
    if side == 'front':
        relation = 'front'
    elif side == 'rear':
        relation = 'rear'
    else:
        relation = 'anatomical ' + side
    return {'side': relation, 'view': info['view_type'], 'angle': info['signed_view_angle_deg'],
            'distance': info['camera_distance_m'], 'rise': info['camera_rise_m'],
            'body': body_direction(pose, entity)[0]}


def parent_name(entity):
    return entity.name or entity.key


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
    ids, raws = _relevant_ids(analysis, full, peripheral)
    entities = {entity.key: entity for entity in analysis['entities']}
    indices = []
    by_kind = {}
    for kind, raw, key in raws:
        by_kind[kind] = by_kind.get(kind, 0) + 1
        indices.append(by_kind[kind])
    base = {}
    counts = {}
    for (kind, raw, key), index in zip(raws, indices):
        if key is None:
            continue
        name = _clean_name(kind, raw, index)
        base[key] = name
        counts[name] = counts.get(name, 0) + 1
    names, seen = {}, {}
    for (kind, raw, key), index in zip(raws, indices):
        if key is None:
            continue
        name = base[key]
        if counts[name] > 1:
            seen[name] = seen.get(name, 0) + 1
            name = f'{name} ({seen[name]})'
        names[key] = name
    return ids, raws, entities, names


def _size_text(entity):
    if entity.is_character:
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
    long_axis, normal = ((wall.right, wall.forward) if wall.half[0] >= wall.half[2]
                         else (wall.forward, wall.right))
    thickness = min(wall.half[0], wall.half[2])
    delta = [item.center[i] - wall.center[i] for i in range(3)]
    dot = lambda a, b: sum(a[i] * b[i] for i in range(3))
    extent = abs(dot(item.right, normal)) * item.half[0] + abs(dot(item.forward, normal)) * item.half[2]
    return abs(dot(delta, normal)) - thickness - extent


def _wall_position(item, wall, cardinal_directions):
    long_axis = wall.right if wall.half[0] >= wall.half[2] else wall.forward
    half = max(wall.half[0], wall.half[2])
    delta = (item.center[0] - wall.center[0], item.center[1] - wall.center[1], item.center[2] - wall.center[2])
    u = (delta[0] * long_axis[0] + delta[2] * long_axis[2] + half) / (2 * half) if half else .5
    positive, negative = _axis_pair(long_axis, cardinal_directions)
    gap = _wall_gap(item, wall)
    if gap < 0:
        contact = f'overlaps the wall bounds by {_metres(abs(gap))}'
    else:
        contact = f'{_metres(gap)} from the wall face'
    return f'{_local_end_text(u, positive, negative)}, {contact} (bounds gap)'


def _relationships(analysis, ids, names, entities):
    """Bounds and authored parent relations, plus wall proximity, without asserting contact."""
    items = [entity for entity in analysis['entities'] if entity.key in ids]
    raw_by_id = {key: raw for _, raw, key in _registered(analysis['scene']) if key}
    walls = [entity for entity in items if entity.kind == 'wall']
    wall_of, wall_gap = {}, {}
    for entity in items:
        if entity.kind not in ('object', 'opening') and not entity.is_character:
            continue
        wall = _nearby_wall(entity, walls)
        if wall:
            wall_of[entity.key] = wall
            wall_gap[entity.key] = _wall_gap(entity, next(w for w in walls if w.key == wall))
            continue
        raw = raw_by_id.get(entity.key, {})
        for field in ('wall_id', 'parent_wall_id', 'host_wall_id'):
            value = raw.get(field)
            if value is not None and str(value) in {item.key for item in walls}:
                wall = next(item for item in walls if item.key == str(value))
                if abs(_wall_gap(entity, wall)) <= 1.0:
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
    primary = {}
    for key in set(above) | set(inside) | set(authored):
        if key in authored:
            primary[key] = (authored[key], 'authored')
        elif key in inside:
            parent, _ = min(inside[key], key=lambda pair: pair[0].half[0] * pair[0].half[1] * pair[0].half[2])
            primary[key] = (parent.key, 'inside')
        elif key in above:
            parent, relation = max(above[key], key=lambda pair: pair[1]['u_from_negative_end'])
            primary[key] = (parent.key, 'above')
    return {'wall_of': wall_of, 'wall_gap': wall_gap, 'above': above, 'inside': inside,
            'authored_parent': authored, 'primary': primary, 'walls': walls}


def _bounds_above(item, parent):
    x, z = _local(parent, item.center[0], item.center[2])
    if abs(x) > parent.half[0] or abs(z) > parent.half[2]:
        return None
    base = item.center[1] - item.half[1]
    top = parent.center[1] + parent.half[1]
    gap = base - top
    if abs(gap) > .3:
        return None
    long_x = parent.half[0] >= parent.half[2]
    half = parent.half[0] if long_x else parent.half[2]
    return {'u_from_negative_end': ((x if long_x else z) + half) / (2 * half),
            'cross_offset_m': z if long_x else x, 'base_to_top_m': gap,
            'long_axis': parent.right if long_x else parent.forward}


def _bounds_inside(item, parent):
    x, z = _local(parent, item.center[0], item.center[2])
    extent_x = abs(_dot2(item.right[0], item.right[2], parent.right)) * item.half[0] + abs(_dot2(item.forward[0], item.forward[2], parent.right)) * item.half[2]
    extent_z = abs(_dot2(item.right[0], item.right[2], parent.forward)) * item.half[0] + abs(_dot2(item.forward[0], item.forward[2], parent.forward)) * item.half[2]
    if (math.prod(item.half) < math.prod(parent.half) - 1e-12
            and abs(x) + extent_x <= parent.half[0] and abs(z) + extent_z <= parent.half[2]
            and abs(item.center[1] - parent.center[1]) + item.half[1] <= parent.half[1]):
        return {'type': 'inside_bounds'}
    return None


def _dot2(x, z, axis):
    return x * axis[0] + z * axis[2]


def _local(entity, x, z):
    dx, dz = x - entity.center[0], z - entity.center[2]
    return _dot2(dx, dz, entity.right), _dot2(dx, dz, entity.forward)


def _station(person, parent):
    """Point-to-oriented-rectangle side geometry, not an assertion of physical contact."""
    if parent.kind != 'object' or parent.primitive != 'box':
        return None
    if min(parent.half[0], parent.half[2]) < .3 or max(parent.half[0], parent.half[2]) <= min(parent.half[0], parent.half[2]) * 1.05:
        return None
    x, z = _local(parent, person.center[0], person.center[2])
    long_x = parent.half[0] >= parent.half[2]
    along, cross = (x, z) if long_x else (z, x)
    long_half, short_half = (parent.half[0], parent.half[2]) if long_x else (parent.half[2], parent.half[0])
    if abs(along) > long_half or abs(cross) <= short_half:
        return None
    gap = abs(cross) - short_half
    if gap > 1.0:
        return None
    side_axis = parent.forward if long_x else parent.right
    side_sign = 1 if cross > 0 else -1
    return {'parent': parent.key, 'type': 'geometric_near_long_edge',
            'side_local': ('+z' if long_x else '+x') if side_sign > 0 else ('-z' if long_x else '-x'),
            'side_world_vector': [side_sign * side_axis[0], 0, side_sign * side_axis[2]],
            'long_axis_local': '+x' if long_x else '+z',
            'long_axis_world': parent.right if long_x else parent.forward,
            'u_from_negative_end': (along + long_half) / (2 * long_half),
            'base_point_to_edge_m': gap, 'distance_along_axis_to_negative_end_m': along + long_half,
            'distance_along_axis_to_positive_end_m': long_half - along,
            'body_forward_world': person.forward}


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

def _wall_axis(entity):
    return entity.right if entity.half[0] >= entity.half[2] else entity.forward


def _wall_descriptors(walls, cardinal):
    """Stable orientation and geometric role, without an unconfirmed room assignment."""
    if not walls:
        return {}
    centre_x = sum(wall.center[0] for wall in walls) / len(walls)
    centre_z = sum(wall.center[2] for wall in walls) / len(walls)
    lengths = {wall.key: 2 * max(wall.half[0], wall.half[2]) for wall in walls}
    longest = max(lengths.values()) if lengths else 0.0
    result = {}
    for wall in walls:
        long_x = wall.half[0] >= wall.half[2]
        normal = wall.forward if long_x else wall.right
        outward = (normal[0], 0.0, normal[2])
        if ((wall.center[0] - centre_x) * outward[0]
                + (wall.center[2] - centre_z) * outward[2]) < 0:
            outward = (-outward[0], 0.0, -outward[2])
        compass = _cardinal([outward[0], 0.0, outward[2]], cardinal)
        label = _CARDINAL_WORDS.get(compass) if compass else None
        if not label:
            axis = _axis_name(outward, cardinal)
            label = None if axis == 'vertical' else axis
        long = bool(longest) and lengths[wall.key] >= longest * .55
        orientation = f'{label}-facing' if label else 'unoriented'
        role = 'long wall segment' if long else 'short wall segment'
        descriptor = f'{orientation} {role}' if label else role
        result[wall.key] = {'text': descriptor, 'orientation': orientation, 'role': role,
                            'room': None, 'outward': outward, 'long': long,
                            'axis': _wall_axis(wall)}
    return result


def _wall_group_text(group, names, descriptors):
    return ', '.join(f'{descriptors[wall.key]["text"]} ({names.get(wall.key, wall.key)})' for wall in group)


def _architecture_topology(walls, descriptors, names, cardinal):
    """Parallel, perpendicular, face-gap and short-segment wall relations."""
    if len(walls) < 2:
        return []
    long_walls = [wall for wall in walls if descriptors.get(wall.key, {}).get('long')]
    if len(long_walls) < 2:
        long_walls = sorted(walls, key=lambda wall: -max(wall.half[0], wall.half[2]))[:4]
    groups = []
    for wall in long_walls:
        axis = descriptors[wall.key]['axis']
        for group in groups:
            relation, _ = axis_relation(axis, descriptors[group['walls'][0].key]['axis'])
            if relation == 'parallel':
                group['walls'].append(wall)
                break
        else:
            groups.append({'walls': [wall], 'axis': axis})
    lines = []
    for group in groups:
        if len(group['walls']) > 1:
            lines.append(f'{_wall_group_text(group["walls"], names, descriptors)} are parallel.')
    for index, first in enumerate(groups):
        for second in groups[index + 1:]:
            relation, angle = axis_relation(first['axis'], second['axis'])
            if relation == 'perpendicular':
                lines.append(f'{_wall_group_text(first["walls"], names, descriptors)} '
                             f'and {_wall_group_text(second["walls"], names, descriptors)} are perpendicular.')
    # Boundary-to-boundary distance for parallel long walls.
    for group in groups:
        if len(group['walls']) < 2:
            continue
        distances = []
        for wall in group['walls']:
            other, distance = min(
                ((item, rect_distance_xz(wall, item))
                 for item in group['walls'] if item is not wall),
                key=lambda value: value[1])
            distances.append((distance, wall, other))
        distance, first, second = min(distances, key=lambda value: value[0])
        if distance > 0:
            lines.append(f'The nearest face gap between {descriptors[first.key]["text"]} '
                         f'({names.get(first.key, first.key)}) and {descriptors[second.key]["text"]} '
                         f'({names.get(second.key, second.key)}) is {_metres(distance)}.')
    short_walls = [wall for wall in walls if wall.key not in {item.key for item in long_walls}]
    for wall in sorted(short_walls, key=lambda item: names.get(item.key, item.key)):
        axis = descriptors[wall.key]['axis']
        positive, negative = _axis_pair(axis, cardinal)
        nearest_wall, distance = min(
            ((item, rect_distance_xz(wall, item)) for item in walls if item is not wall),
            key=lambda value: value[1])
        if distance <= 1e-6:
            contact = f'it meets the nearest wall boundary ({names.get(nearest_wall.key, nearest_wall.key)})'
        else:
            contact = (f'{_metres(distance)} from the nearest wall boundary '
                       f'({names.get(nearest_wall.key, nearest_wall.key)})')
        lines.append(f'{descriptors[wall.key]["text"]} ({names.get(wall.key, wall.key)}) '
                     f'runs {positive}–{negative}; {contact}.')
    return lines


def _host_wall(opening, walls):
    """A wall that spans the opening and lies within a small bounds gap."""
    candidates = []
    for wall in walls:
        long_axis = _wall_axis(wall)
        normal = wall.forward if wall.half[0] >= wall.half[2] else wall.right
        delta = (opening.center[0] - wall.center[0], 0.0, opening.center[2] - wall.center[2])
        along = abs(delta[0] * long_axis[0] + delta[2] * long_axis[2])
        across = abs(delta[0] * normal[0] + delta[2] * normal[2])
        length = max(wall.half[0], wall.half[2])
        thickness = min(wall.half[0], wall.half[2])
        if along <= length and across <= thickness + opening.half[0] + opening.half[2] + .35:
            candidates.append((across, wall))
    return min(candidates, key=lambda value: value[0])[1] if len(candidates) == 1 else None


def _opening_architecture(entities, ids, walls, descriptors, names):
    lines = []
    for entity in entities.values():
        if entity.key not in ids or entity.kind != 'opening':
            continue
        wall = _host_wall(entity, walls)
        if wall is not None:
            lines.append(f'{names.get(entity.key, entity.key)} is aligned with the '
                         f'{descriptors[wall.key]["text"]} ({names.get(wall.key, wall.key)}); '
                         f'its footprint lies within that wall length (geometric proximity, not a proven cut).')
    return lines


def _world_layout(analysis, ids, raws, entities, names, report_object_occlusion):
    cardinal, axes = _world_axes(analysis)
    lines = ['[WORLD LAYOUT]', axes]
    raw_by_id = {key: raw for _, raw, key in raws if key}
    relations = _relationships(analysis, ids, names, entities)
    walls = sorted(relations['walls'], key=lambda item: (names.get(item.key, item.key)))
    descriptors = _wall_descriptors(walls, cardinal)
    # Room extent from the mapped walls only; this is an extent, not a claim about a closed room.
    if walls:
        xs, zs = [], []
        for wall in walls:
            for corner in _corners(wall):
                xs.append(corner[0])
                zs.append(corner[2])
        lines.append(f'Mapped wall extent: X {_num(min(xs))} to {_num(max(xs))} m; '
                     f'Z {_num(min(zs))} to {_num(max(zs))} m. The extent is not a room-area claim.')
    lines.append('Placement notes: "above" and "inside" describe bounding volumes, not proven contact or containment; '
                 'wall proximity is geometric, not an authored attachment.')
    if _has_duplicate_ids(analysis):
        lines.append('WARNING: duplicate source IDs prevent unambiguous identity and visibility.')
    topology = _architecture_topology(walls, descriptors, names, cardinal)
    if topology:
        lines.append('Architecture:')
        lines.extend('- ' + line for line in topology)
    for line in _opening_architecture(entities, ids, walls, descriptors, names):
        lines.append(line)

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
        if entity.kind == 'object':
            top = entity.center[1] + entity.half[1]
            parts.append(f'top at {_num(top)} m above the floor')
        parts.append(_body_text(entity, cardinal) if entity.is_character else '')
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
            if entity.key in covered or entity.is_character:
                continue
            lines.append('  ' + item_line(entity))
            lines.append('    On the wall: ' + _wall_position(entity, wall, cardinal) + '.')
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
                    distance = math.hypot(first.center[0] - second.center[0], first.center[2] - second.center[2])
                    pairs.append(f'{names.get(first.key, first.key)} to {names.get(second.key, second.key)} '
                                 f'{_metres(distance)}')
                lines.append('  Adjacent equipment centres: ' + '; '.join(pairs) + '.')

    # Remaining objects, including objects with no parent relation.
    for entity in sorted((item for item in entities.values()
                          if item.key in ids and item.kind in ('object', 'opening', 'placeholder')
                          and item.key not in covered and not item.is_character),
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


def _orientation_facts(person, scene, parent, cardinal_directions):
    relation = _station(person, parent) if parent is not None else None
    target, target_distance = None, None
    for other in scene.values():
        if not other.is_character or other.key == person.key or not other.present:
            continue
        dx, dz = other.center[0] - person.center[0], other.center[2] - person.center[2]
        distance = math.hypot(dx, dz)
        if distance < .01:
            continue
        ratio = (person.forward[0] * dx + person.forward[2] * dz) / distance
        if ratio >= .7 and (target_distance is None or distance < target_distance):
            target, target_distance = other, distance
    relative, normal_ratio, along_ratio = None, None, None
    if relation is not None:
        toward = (-relation['side_world_vector'][0], 0.0, -relation['side_world_vector'][2])
        normal_ratio = person.forward[0] * toward[0] + person.forward[2] * toward[2]
        along_axis = relation['long_axis_world']
        along_ratio = person.forward[0] * along_axis[0] + person.forward[2] * along_axis[2]
        if normal_ratio >= .7:
            relative = 'worktop'
        elif normal_ratio <= -.7:
            relative = 'away'
        elif abs(along_ratio) >= .7:
            relative = 'along'
        else:
            relative = 'oblique'
    return {'world': _axis_name(person.forward, cardinal_directions), 'target': target,
            'relative': relative, 'normal': normal_ratio, 'along': along_ratio,
            'parent': parent, 'relation': relation}


def _orientation_phrase(facts, cardinal_directions):
    parent = facts['parent']
    target = facts['target']
    world = facts['world']
    if target is not None:
        if parent is not None and facts['relative'] == 'along':
            return f'Body: {world}, facing {parent_name(target)} along the {parent_name(parent)}'
        if parent is not None and facts['relative'] in ('worktop', 'away'):
            return f'Body: {world}, facing {parent_name(target)} across the {parent_name(parent)}'
        return f'Body: {world}, facing {parent_name(target)}'
    if parent is not None and facts['relative'] == 'worktop':
        return f'Body: {world}, facing the worktop of {parent_name(parent)}'
    if parent is not None and facts['relative'] == 'away':
        return f'Body: {world}, facing away from the {parent_name(parent)}'
    if parent is not None and facts['relative'] == 'along':
        positive, _ = _axis_pair(facts['relation']['long_axis_world'], cardinal_directions)
        return f'Body: {world}, facing along the {parent_name(parent)} toward the {positive} end'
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
            distance = ray_distance(person.center, direction, wall)
            if distance is None:
                continue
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
    relation = body_surface_relation(person, parent)
    if relation is None:
        return None
    if relation['inside_footprint']:
        return f'The {parent_name(parent)} footprint contains their standing position; distances to its edges are not surface distances.'
    side = ('on their centreline' if abs(relation['anatomical_left_m']) < .12 else
            f'{_metres(abs(relation["anatomical_left_m"]))} to their anatomical '
            f'{"left" if relation["anatomical_left_m"] > 0 else "right"}')
    depth = ('level with their body' if abs(relation['ahead_m']) < .12 else
             f'{_metres(abs(relation["ahead_m"]))} {"ahead" if relation["ahead_m"] > 0 else "behind"}')
    return (f'The nearest footprint edge of the {parent_name(parent)} is {side}, {depth}; '
            f'nearest footprint distance {_metres(relation["footprint_distance_m"])} (bounds, not the visible surface).')


def _nearby_character_line(person, people, names, cardinal):
    others = [other for other in people if other.key != person.key]
    if not others:
        return None
    other = min(others, key=lambda item: math.hypot(item.center[0] - person.center[0],
                                                    item.center[2] - person.center[2]))
    link = _link(person, {'state': 'behind'}, other, {'state': 'behind'})
    side = ('level with them on their centreline' if abs(link['character_left_m']) < .12 else
            f'{_metres(abs(link["character_left_m"]))} to their anatomical '
            f'{"left" if link["character_left_m"] > 0 else "right"}')
    depth = ('level with their body' if abs(link['character_forward_m']) < .12 else
             f'{_metres(abs(link["character_forward_m"]))} {"ahead" if link["character_forward_m"] > 0 else "behind"}')
    body = _axis_name(other.forward, cardinal)
    return (f'{parent_name(other)} is the nearest other character: centre distance '
            f'{_metres(link["character_distance_m"])}, {side}, {depth}; {parent_name(other)} body faces {body}.')


def _opening_body_line(person, entities, ids, names):
    candidates = []
    for entity in entities.values():
        if entity.key not in ids or entity.kind != 'opening':
            continue
        relation = body_surface_relation(person, entity)
        if relation is None or relation['footprint_distance_m'] > 6:
            continue
        candidates.append((relation['footprint_distance_m'], entity, relation))
    if not candidates:
        return None
    distance, opening, relation = min(candidates, key=lambda value: value[0])
    if relation['inside_footprint']:
        return f'The {parent_name(opening)} contains their footprint; passage distance is not a surface distance.'
    depth = ('level with their body' if abs(relation['ahead_m']) < .12 else
             f'{_metres(abs(relation["ahead_m"]))} {"ahead" if relation["ahead_m"] > 0 else "behind"}')
    side = ('on their centreline' if abs(relation['anatomical_left_m']) < .12 else
            f'{_metres(abs(relation["anatomical_left_m"]))} to their anatomical '
            f'{"left" if relation["anatomical_left_m"] > 0 else "right"}')
    return (f'The {parent_name(opening)} is the nearest passage: {depth}, {side}, '
            f'{_metres(distance)} from their footprint.')


def _character_staging(analysis, ids, raws, entities, names, cardinal):
    lines = ['[CHARACTER STAGING]']
    people = [entity for entity in analysis['entities'] if entity.is_character and entity.key in ids]
    if not people:
        lines.append('No present character is registered in this scene.')
        lines.append('[/CHARACTER STAGING]')
        return lines
    present = [entity for entity in people if entity.present]
    absent = [entity for entity in people if not entity.present]
    raw_by_id = {key: raw for _, raw, key in raws if key}
    relations = _relationships(analysis, ids, names, entities)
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
        parent = _character_parent(person, entities)
        facts = _orientation_facts(person, entities, parent, cardinal)
        if parent is not None:
            relation = next(rel for rel in (_station(person, parent),) if rel)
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
                    link = _link(person, {'state': 'behind'}, child, {'state': 'behind'})
                    side = ('their anatomical left' if link['character_left_m'] > .02
                            else 'their anatomical right' if link['character_left_m'] < -.02 else 'their centreline')
                    forward = ('ahead' if link['character_forward_m'] > .02
                               else 'behind' if link['character_forward_m'] < -.02 else 'level')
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
        if entity.key not in ids or entity is person or entity.kind == 'wall' or entity.is_character:
            continue
        distance = math.hypot(entity.center[0] - person.center[0], entity.center[2] - person.center[2])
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
    facts = {person.key: _orientation_facts(person, entities, _character_parent(person, entities), cardinal)
             for person in people}
    for (parent_key, side), members in groups.items():
        if len(members) < 2:
            continue
        parent = next(entity for entity in parents if entity.key == parent_key)
        positive, negative = _axis_pair(members[0][2]['long_axis_world'], cardinal)
        members.sort(key=lambda value: value[2]['u_from_negative_end'])
        text = [parent_name(person) for person, _, _ in members]
        distances = []
        for first, second in zip(members, members[1:]):
            distance = math.hypot(first[0].center[0] - second[0].center[0],
                                  first[0].center[2] - second[0].center[2])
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
        all_worktop = all(facts[person.key]['relative'] == 'worktop'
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


def _status_category(entity, raw, peripheral, report_object_occlusion):
    if entity.is_character and not entity.present:
        return 'N'
    if entity.kind in ('opening', 'placeholder'):
        if raw.get('opening_coverage') or raw.get('status') == 'in_frame':
            return 'P'
        if peripheral.get('category') == 'PERIPHERAL':
            return 'E'
        if raw.get('status') == 'behind':
            return 'B'
        return 'U'
    visible = raw.get('camera_visible', raw.get('raster_visible', False))
    if visible:
        return 'V'
    category = peripheral.get('category')
    reason = peripheral.get('reason')
    if category == 'PERIPHERAL':
        return 'E'
    if (category == 'OCCLUDED' or (category == 'OFFSCREEN' and reason == 'occluded')
            or raw.get('status') == 'fully_occluded') and (report_object_occlusion or entity.is_character):
        return 'H'
    if category == 'UNKNOWN' or reason == 'not_resolved_in_id_buffer':
        return 'U'
    if raw.get('status') in ('behind', 'near_clip'):
        return 'B'
    if raw.get('status') in ('visible', 'occluded', 'fully_occluded', 'partly_occluded', 'in_frame') and not report_object_occlusion:
        return 'U'
    return 'O'


def _visibility_basis(raw):
    bounds_type = raw.get('bounds_type')
    if bounds_type == 'approximate-visible' and raw.get('camera_visible'):
        return 'proxy_visible'
    if raw.get('raster_visible'):
        return 'raster_visible'
    if raw.get('status') == 'fully_occluded':
        return 'occluded'
    if raw.get('status') == 'behind':
        return 'behind_camera'
    if raw.get('status') == 'outside':
        return 'outside_frame'
    if bounds_type in ('approximate-projected', 'isolated'):
        return 'projected_unconfirmed'
    return 'unresolved'


def _frame_states(frame, raw_states, peripheral_states, ids, names, report_object_occlusion, all_entities=()):
    result = {}
    for entity in frame.get('scene_entities') or all_entities:
        if entity.key not in ids:
            continue
        raw = raw_states.get(entity.key, {})
        peripheral = (peripheral_states.get('entities' if not entity.is_character else 'characters', {}) or {}).get(entity.key, {})
        category = _status_category(entity, raw, peripheral, report_object_occlusion)
        state = {'category': category, 'raw': raw, 'peripheral': peripheral,
                 'basis': _visibility_basis(raw),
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
        camera_side = footprint_side(pose.position, parent)
        camera_label = _furniture_position_label(parent, pose.position, cardinal)
        camera_inside = camera_side == 'inside_footprint'
        camera_stated = False
        same_side, across = [], []
        for person in people:
            person_side = footprint_side(person.center, parent)
            person_label = _furniture_position_label(parent, person.center, cardinal)
            crosses = segment_crosses_footprint(pose.position, person.center, parent)
            if camera_inside:
                if _camera_footprint(pose, entities.values()) is None:
                    lines.append(f'The camera stands within the {parent_name(parent)} footprint.')
                lines.append(f'{parent_name(person)} is at the {parent_name(parent)}\'s {person_label}.')
                continue
            if (camera_side in ('long_side_positive', 'long_side_negative')
                    and person_side == camera_side):
                same_side.append(person)
            elif (camera_side in ('long_side_positive', 'long_side_negative')
                  and person_side in ('long_side_positive', 'long_side_negative')):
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
        forward = _unit2(pose.forward)
        relation, angle = axis_relation(forward, axes['long_axis'])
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
        projection = project_worktop_axis(pose, parent, aspect)
        if projection is None:
            continue
        near, far = projection['near'], projection['far']
        clipped = clip_segment_to_frame(near, far)
        if clipped is None:
            lines.append(f'The {parent_name(parent)} projected top-surface axis lies entirely outside the real frame; '
                         f'it is off-frame geometry, not a visible screen edge.')
            continue
        start, end, start_ratio, end_ratio = clipped
        dx, dy = end[0] - start[0], end[1] - start[1]
        direction = screen_axis_direction(dx, dy)
        near_inside = 0 <= near[0] <= 1 and 0 <= near[1] <= 1
        far_inside = 0 <= far[0] <= 1 and 0 <= far[1] <= 1
        clipped_start = start_ratio > 1e-9
        clipped_end = end_ratio < 1 - 1e-9
        if not clipped_start and not clipped_end:
            line = (f'The {parent_name(parent)} top-surface axis lies within the real frame from '
                    f'{_screen_point(near)} (nearer) to {_screen_point(far)} (farther), running {direction}; '
                    f'this is a projected axis, not a confirmed visible edge.')
        elif clipped_start and clipped_end:
            line = (f'The {parent_name(parent)} top-surface axis crosses the real frame from '
                    f'{_screen_point(start)} to {_screen_point(end)}, running {direction}; '
                    f'this is a projected axis, not a confirmed visible edge.')
        elif clipped_start:
            line = (f'The {parent_name(parent)} top-surface axis enters the real frame at {_screen_point(start)} '
                    f'and runs {direction} to {_screen_point(end)} (farther end); '
                    f'this is a projected axis, not a confirmed visible edge.')
        else:
            line = (f'The {parent_name(parent)} top-surface axis starts at {_screen_point(start)} (nearer end) '
                    f'and leaves the real frame at {_screen_point(end)}, running {direction}; '
                    f'this is a projected axis, not a confirmed visible edge.')
        if not near_inside:
            line += ' Its nearer end lies outside the frame.'
        if not far_inside:
            line += ' Its farther end lies outside the frame.'
        if people and far_inside:
            def centre(person):
                bounds = states.get(person.key, {}).get('bounds')
                return _screen_centre_x(bounds) if bounds else None
            chosen = None
            for person in people:
                x = centre(person)
                if x is None:
                    continue
                distance = abs(x - far[0])
                if distance <= .35 and (chosen is None or distance < chosen[0]):
                    chosen = (distance, person)
            if chosen is not None:
                line += f' The farther end points toward {parent_name(chosen[1])}\'s station.'
        lines.append(line)
        visible_x = (start[0] + end[0]) / 2
        for person in people:
            relation = body_surface_relation(person, parent)
            bounds = states.get(person.key, {}).get('bounds')
            if relation is None or bounds is None:
                continue
            person_x = _screen_centre_x(bounds)
            screen_side = 'screen-left' if visible_x < person_x - .02 else 'screen-right' if visible_x > person_x + .02 else 'centred'
            body_side = ('on ' + parent_name(person) + '\'s centreline' if abs(relation['anatomical_left_m']) < .05 else
                         'to ' + parent_name(person) + '\'s anatomical left' if relation['anatomical_left_m'] > 0 else
                         'to ' + parent_name(person) + '\'s anatomical right')
            screen_text = ('centred on ' + parent_name(person) + '\'s screen position' if screen_side == 'centred'
                           else screen_side + ' of ' + parent_name(person) + '\'s screen position')
            lines.append(f'The {parent_name(parent)} lies {body_side}, while its visible projected mass is {screen_text}.')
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
        relation = screen_relationship(first[4]['bounds'], second[4]['bounds'])
        horizontal = relation['horizontal'][0]
        if horizontal == 'before':
            lines.append(f'{parent_name(second[3])} is entirely to screen-right of {parent_name(first[3])}.')
        elif horizontal == 'after':
            lines.append(f'{parent_name(second[3])} is entirely to screen-left of {parent_name(first[3])}.')
        elif horizontal == 'overlap':
            overlap_seen = True
            fraction = overlap_fraction_of(first[4]['bounds'], second[4]['bounds'])
            second_left, second_right = second[4]['bounds'][0], second[4]['bounds'][2]
            overlap_left = max(first[4]['bounds'][0], second_left)
            overlap_right = min(first[4]['bounds'][2], second_right)
            portion = ('most' if fraction >= .9 else
                       'the left portion' if overlap_left - second_left <= .02 else
                       'the right portion' if second_right - overlap_right <= .02 else 'a central portion')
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
            relation = screen_relationship(person_state['bounds'], state['bounds'])
            horizontal = relation['horizontal'][0]
            gap = max(0.0, max(person_state['bounds'][0], state['bounds'][0])
                      - min(person_state['bounds'][2], state['bounds'][2]))
            if horizontal == 'overlap' or gap <= .12:
                if vertical_notes < 2 and relation['vertical'][0] == 'overlap':
                    equipment_top = state['bounds'][1] * 100
                    person_top = person_state['bounds'][1] * 100
                    if equipment_top < person_top - 2:
                        lines.append(f'The {parent_name(entity)}\'s visible top reaches Y {_pct(equipment_top)}, '
                                     f'above the top of {parent_name(person)}\'s visible silhouette '
                                     f'(Y {_pct(person_top)}).')
                        vertical_notes += 1
                if comparisons < 2 and person_state['depth'] and state['depth'] and abs(person_state['depth'] - state['depth']) >= .3:
                    farther = parent_name(person) if person_state['depth'] > state['depth'] else parent_name(entity)
                    nearer = parent_name(entity) if farther == parent_name(person) else parent_name(person)
                    lines.append(f'{farther} stands farther from the camera than {nearer}.')
                    comparisons += 1
    if overlap_seen:
        lines.insert(0, 'Horizontal screen overlap is a screen relationship, not physical occlusion.')
    return _collapse_events(lines)


def _architecture_background_lines(person, state, extras, entities, pose, names, descriptors, furniture):
    lines = []
    direction = (person.center[0] - pose.position[0],
                 person.center[1] - pose.position[1],
                 person.center[2] - pose.position[2])
    length = math.sqrt(sum(value * value for value in direction))
    if length > 1e-6:
        unit = tuple(value / length for value in direction)
        best = None
        for entity in entities.values():
            if entity.kind != 'wall':
                continue
            distance = _ray_box(person.center, unit, entity)
            if distance is None or distance < .02:
                continue
            if best is None or distance < best[1]:
                best = (entity, distance)
        if best is not None:
            wall, distance = best
            name = descriptors.get(wall.key, {}).get('text', 'wall')
            lines.append(f'Along the camera\'s viewing direction, the {name} ({names.get(wall.key, wall.key)}) lies '
                         f'physically behind {parent_name(person)}, {_metres(distance)} beyond their body centre.')
    samples = (extras.get('background') or {}).get(person.key) or {}
    character_depth = ((state.get('surface_depth') or {}).get('median_m')
                       if state.get('surface_depth') else state.get('depth'))
    furniture_keys = {parent.key for parent in furniture}
    if samples and character_depth is not None:
        visible = []
        for key, values in samples.items():
            entity = entities.get(key)
            if entity is None or entity.kind not in ('wall', 'object'):
                continue
            if key in furniture_keys or any(_bounds_above(entity, parent) for parent in furniture):
                continue
            near = values[0]
            if near < character_depth + .4:
                continue
            visible.append((values[2], entity, values))
        visible.sort(key=lambda value: -value[0])
        if visible:
            parts = []
            for count, entity, values in visible[:3]:
                name = (descriptors.get(entity.key, {}).get('text', names.get(entity.key, parent_name(entity)))
                        if entity.kind == 'wall' else names.get(entity.key, parent_name(entity)))
                part = f'{name} ({_metres(values[0])}–{_metres(values[1])} camera-space depth)'
                parts.append(part)
            lines.append(f'Around {parent_name(person)}\'s visible position, the background contains '
                         + ', '.join(parts) + '.')
    return lines


def _camera_lines(analysis, view, edit, states, names, entities, cardinal):
    frames = view['frames']
    first, last = frames[0], frames[-1]
    pose_first = pose_from_frame(first)
    pose_last = pose_from_frame(last)
    placement = view.get('placement') or edit.get('camera_placement') or {}
    visible = [key for key, state in states.items() if state['category'] == 'V']
    people = [entities[key] for key in visible if key in entities and entities[key].is_character]
    composition = placement.get('actual_composition')
    if composition is None:
        if len(people) == 1:
            composition = 'single-character view'
        elif len(people) > 1:
            composition = 'group view'
        else:
            composition = 'no visible character'
    else:
        composition = 'over-the-shoulder' if composition == 'ots' else str(composition).replace('_', ' ')
    subject = (view.get('shot').subject or {}) if view.get('shot') else {}
    subject_entity = entities.get(subject.get('char_id')) if subject else None
    lines = ['CAMERA']
    lines.append(f'Composition: {composition}.')
    lines.append(_view_text(pose_first, cardinal) + '; ' + _camera_axis_phrase(pose_first, cardinal) + '.')
    if subject_entity is not None:
        shape = _orientation_shape(subject_entity, pose_first, cardinal)
        lines.append(f'Views {parent_name(subject_entity)} from her {shape["side"]} side, '
                     f'{shape["view"]} ({_angle(abs(shape["angle"]))} from her facing); '
                     f'camera {_metres(shape["distance"])} from her eye, '
                     f'{_metres(abs(shape["rise"]))} {"above" if shape["rise"] >= 0 else "below"} eye level; '
                     f'camera height {_metres(pose_first.position[1])} above the floor.')
    elif len(people) == 1:
        person = people[0]
        shape = _orientation_shape(person, pose_first, cardinal)
        lines.append(f'Views {parent_name(person)} from the character\'s {shape["side"]} side, '
                     f'{shape["view"]} ({_angle(abs(shape["angle"]))} from their facing); '
                     f'camera {_metres(shape["distance"])} from their eye, '
                     f'{_metres(abs(shape["rise"]))} {"above" if shape["rise"] >= 0 else "below"} eye level; '
                     f'camera height {_metres(pose_first.position[1])} above the floor.')
    elif people:
        lines.append(_group_camera_text(pose_first, people, entities.values(), cardinal))
    else:
        lines.append(f'Camera height {_metres(pose_first.position[1])} above the floor.')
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
        x, z = _local(entity, pose.position[0], pose.position[2])
        if abs(x) <= entity.half[0] and abs(z) <= entity.half[2]:
            top = entity.center[1] + entity.half[1]
            if pose.position[1] > top:
                return entity, pose.position[1] - top
    return None


def _group_camera_text(pose, people, all_entities, cardinal):
    parent = _common_parent(people, all_entities)
    if parent:
        local_x = _dot2(pose.position[0] - parent.center[0], pose.position[2] - parent.center[2], parent.right)
        local_z = _dot2(pose.position[0] - parent.center[0], pose.position[2] - parent.center[2], parent.forward)
        side = _side_from_local(parent, local_x, local_z, cardinal)
        edge_gap = abs(local_z) - parent.half[2] if abs(local_x) <= parent.half[0] else abs(local_x) - parent.half[0]
        distances = [math.hypot(pose.position[0] - person.center[0], pose.position[2] - person.center[2]) for person in people]
        return (f'Camera is on the {side} of {parent_name(parent)}, '
                f'{_metres(math.hypot(local_x, local_z))} from its centre and {_metres(max(0, edge_gap))} beyond its edge; '
                f'{_metres(pose.position[1])} above the floor. '
                f'Character distances: {_metres(min(distances))}–{_metres(max(distances))}.')
    distances = [math.hypot(pose.position[0] - person.center[0], pose.position[2] - person.center[2]) for person in people]
    return (f'Camera is {_metres(pose.position[1])} above the floor; character distances '
            f'{_metres(min(distances))}–{_metres(max(distances))}.')


def _common_parent(people, all_entities):
    parents = []
    for person in people:
        for entity in all_entities:
            if entity is person or entity.kind != 'object':
                continue
            relation = _station(person, entity)
            if relation:
                parents.append(entity)
    if not parents:
        return None
    counts = {}
    for parent in parents:
        counts[parent.key] = (counts.get(parent.key, (0, parent))[0] + 1, parent)
    return max(counts.values(), key=lambda value: value[0])[1]


def _side_from_local(parent, x, z, cardinal):
    if abs(z) >= abs(x):
        direction = (parent.forward[0] * (1 if z >= 0 else -1), 0, parent.forward[2] * (1 if z >= 0 else -1))
    else:
        direction = (parent.right[0] * (1 if x >= 0 else -1), 0, parent.right[2] * (1 if x >= 0 else -1))
    return _axis_name(direction, cardinal) + ' side'


def _camera_movement_lines(analysis, keyframes, subject, cardinal, start, end):
    if len(keyframes) < 2:
        return [f'{_time(start)}–{_time(end)}: camera remains static.']
    lines = []
    moved = False
    for first, last in zip(keyframes, keyframes[1:]):
        if first['time_s'] >= last['time_s']:
            continue
        delta = [last['position_m'][i] - first['position_m'][i] for i in range(3)]
        distance = math.hypot(delta[0], delta[2])
        fov_change = last['fov_y_deg'] - first['fov_y_deg']
        pose_before = CameraPose(first['position_m'], first['look_at_m'], first['fov_y_deg'])
        pose_after = CameraPose(last['position_m'], last['look_at_m'], last['fov_y_deg'])
        dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(pose_before.forward, pose_after.forward))))
        aim_change = math.degrees(math.acos(dot))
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
                         f'{_axis_name(pose_after.forward, cardinal)}')
        if abs(fov_change) >= .2:
            parts.append(f'FOV {"narrows" if fov_change < 0 else "widens"} from {_angle(first["fov_y_deg"])} '
                         f'to {_angle(last["fov_y_deg"])}')
        if subject is not None:
            before = _orientation_shape(subject, pose_before, cardinal)['distance']
            after = _orientation_shape(subject, pose_after, cardinal)['distance']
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
        name = subject.name if subject else label(target)
        actual = str(actual).replace('_', ' ')
        return f'The requested over-the-shoulder composition was unavailable; the rendered shot is a {actual} of {name}.'
    if actual == 'ots':
        foreground = placement.get('foreground_id')
        target = placement.get('target_id')
        side = placement.get('side')
        if foreground and target:
            return (f'Over-the-shoulder composition over the {side} shoulder of {label(foreground)}, '
                    f'looking at {label(target)}.')
    if status == 'corrected' and authored and final_keyframes:
        first_authored = authored[0]
        position = getattr(first_authored, 'position_m', None)
        fov = getattr(first_authored, 'fov_y_deg', None)
        new_position = final_keyframes[0].get('position_m')
        new_fov = final_keyframes[0].get('fov_y_deg')
        if position and new_position:
            shift = math.hypot(new_position[0] - position[0], new_position[2] - position[2])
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
               if state['category'] == 'V' and key in entities and entities[key].is_character]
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
            line += (f' Visible body surface depth {_metres(surface["near_m"])}–'
                     f'{_metres(surface["far_m"])}.')
        line += (f' Camera sees the character\'s {shape["side"]} side, {shape["view"]}, '
                 f'{_angle(abs(shape["angle"]))} from their facing; body screen direction: '
                 f'{_BODY_PHRASES.get(shape["body"], shape["body"])}.')
        parent = _character_parent(entity, entities)
        facts = _orientation_facts(entity, entities, parent, cardinal)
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
        projected = sorted(children, key=lambda value: (value[2]['bounds'][0], value[2]['bounds'][2], value[1]))
        groups = []
        for item in projected:
            left = item[2]['bounds'][0]
            right = item[2]['bounds'][2]
            if groups and left < groups[-1]['right'] - .001:
                groups[-1]['items'].append(item)
                groups[-1]['right'] = max(groups[-1]['right'], right)
            else:
                groups.append({'items': [item], 'right': right})
        labels = []
        overlap = False
        for group in groups:
            names_in_group = [f'{names.get(key, key)} (screen {_span_range(state["bounds"])})'
                              for _, key, state in group['items']]
            if len(names_in_group) > 1:
                overlap = True
                labels.append('[' + ' and '.join(names_in_group) + ' overlap; no left-right order inside this group]')
            else:
                labels.append('[' + names_in_group[0] + ']')
        if overlap:
            lines.append('  Screen groups from left to right; intervals inside a group overlap: ' +
                         '; '.join(labels) + '.')
        else:
            lines.append('  Screen order left to right: ' + '; '.join(labels) + '.')
        world_keys = [key for _, key, _ in children]
        group_first = [group['items'][0][1] for group in groups]
        if not overlap and group_first != world_keys:
            lines.append('  Screen order differs from the world order.')
    return lines


def _layer_lines(states, names, entities, report_object_occlusion):
    layers = {'foreground': [], 'midground': [], 'background': []}
    characters = {'foreground': [], 'midground': [], 'background': []}
    for key, state in states.items():
        if state['category'] != 'V' or key not in entities:
            continue
        entity = entities[key]
        band = state['band'] or 'midground'
        if entity.is_character:
            characters.setdefault(band, []).append(names.get(key, key))
            continue
        if entity.kind in ('opening', 'placeholder'):
            continue
        layers.setdefault(band, []).append((state['depth'] or 0, key, state))
    lines = []
    for band in ('foreground', 'midground', 'background'):
        lines.append(band.upper() + ':')
        if characters.get(band):
            lines.append('- characters in this depth layer: ' + ', '.join(characters[band]) + '.')
        items = sorted(layers.get(band, []), key=lambda value: value[0])
        if not items:
            lines.append('- no non-character object in this layer.')
            continue
        for _, key, state in items:
            entity = entities[key]
            bounds = state['bounds']
            text = f'- {names.get(key, key)}: {_screen_extent(bounds)}'
            surface = state.get('surface_depth')
            if surface:
                text += (f'; visible surface camera-space depth {_metres(surface["near_m"])}–'
                         f'{_metres(surface["far_m"])}')
            else:
                text += f'; camera centre depth {_metres(state["depth"])}'
            if state['basis'] == 'proxy_visible':
                text += '; visible only as a depth-tested bounds proxy'
            elif state['basis'] == 'projected_unconfirmed':
                text += '; projected, not confirmed visible'
            if state['raw'].get('visible_frame_area_pct') is not None:
                text += f'; visible area {_pct(state["raw"]["visible_frame_area_pct"], 1)} of frame'
            edges = state['frame_edges']
            if edges:
                text += '; ' + _edge_text(edges)
            if report_object_occlusion and state['occluders']:
                occluders = ', '.join(names.get(item, item) for item in state['occluders'][:4])
                if len(state['occluders']) > 4:
                    occluders += ', and others'
                text += f'; partly hidden by {occluders}'
            fraction = state['visible_fraction']
            if report_object_occlusion and fraction is not None and fraction < 99:
                text += f'; {_pct(fraction)} of projected area visible'
            lines.append(text + '.')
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
                        depth_text = (f' ({_metres(depths[0])}–{_metres(depths[1])} deeper than the opening '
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
        if category in ('B', 'O') and entity is not None and not entity.is_character:
            distance = math.hypot(entity.center[0] - pose.position[0], entity.center[2] - pose.position[2])
            if distance > 3.5 and entity.kind not in ('opening', 'placeholder') and key not in visible_keys:
                omitted += 1
                continue
        groups[category].append((key, state))
    for category, title in (('E', 'Peripheral (outside the real frame, inside the extended view)'),
                            ('H', 'Occluded'), ('B', 'Behind the camera'),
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
                lines.append(f'- {name}: behind the camera.')
            elif category == 'O':
                lines.append(f'- {name}: outside the frame or the analyzed extended view.')
            else:
                reason = state['peripheral'].get('reason')
                if reason == 'missing_geometry':
                    lines.append(f'- {name}: geometry missing; visibility unresolved.')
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
                         if state['category'] == 'V' and key in entities and entities[key].is_character)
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
                        report_object_occlusion or (key in entities and entities[key].is_character)):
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
            shape = _safe_shape(actual, pose_now, cardinal)
            old = previous_shapes.get(key)
            if old and (old['view'] != shape['view'] or old['side'] != shape['side']):
                events.append(f'{when}: camera now sees {names.get(key, key)} from her '
                              f'{shape["side"]} side, {shape["view"]}.')
            previous_shapes[key] = shape
        previous = states
    return _collapse_events(events)


def _safe_shape(entity, pose, cardinal):
    try:
        return _orientation_shape(entity, pose, cardinal)
    except Exception:
        return {'side': 'front', 'view': 'frontal', 'angle': 0, 'distance': 0, 'rise': 0, 'body': 'away from camera'}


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
                _orientation_facts(before, before_scene, before_parent, cardinal), cardinal)[len('Body: '):]
            after_phrase = _orientation_phrase(
                _orientation_facts(after, after_scene, after_parent, cardinal), cardinal)[len('Body: '):]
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
            distance = math.hypot(after.center[0] - before.center[0], after.center[2] - before.center[2])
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
                    _orientation_facts(before, before_scene, before_parent, cardinal), cardinal)[len('Body: '):]
                after_phrase = _orientation_phrase(
                    _orientation_facts(after, after_scene, after_parent, cardinal), cardinal)[len('Body: '):]
                line += f'; body turns from {before_phrase} to {after_phrase}'
            lines.append(line + '.')
    return lines


def _movement_lines(analysis, view, edit, timeline, names, entities, cardinal, report_object_occlusion):
    initial, final = timeline[0][1], timeline[-1][1]
    start, end = _shot_interval(analysis, view)
    subject_id = ((view.get('shot').subject or {}) if view.get('shot') else {}).get('char_id')
    subject = entities.get(subject_id) if subject_id else None
    lines = ['MOVEMENT AND CHANGES']
    lines.extend(_camera_movement_lines(analysis, edit.get('keyframes') or [], subject, cardinal, start, end))
    lines.extend(_motion_interval_lines(analysis, view, names, entities, cardinal))
    events = _event_lines(analysis, view, timeline, names, entities, cardinal, report_object_occlusion)
    if events:
        lines.extend('- ' + event for event in events)
    else:
        lines.append('- No resolved character entries, exits, occlusion changes or screen-order changes.')
    # Apparent size range for visible characters, aggregated rather than per frame.
    for key, state in initial.items():
        if state['category'] != 'V' or key not in entities or not entities[key].is_character:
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


def _shot_block(analysis, view, edit, storage, peripheral_shot, ids, names, entities, report_object_occlusion, peripheral_enabled):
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
    for key, sample in (extras.get('surface_depth') or {}).items():
        if key in initial:
            initial[key]['surface_depth'] = sample
    pose = pose_from_frame(frames[0])
    cardinal = (analysis['scene'].get('coordinate_system') or {}).get('cardinal_directions') or {}
    visible_people = [initial_entities[key] for key, state in initial.items()
                      if state['category'] == 'V' and key in initial_entities and initial_entities[key].is_character]
    visible_people.sort(key=lambda entity: _screen_centre_x(initial[entity.key]['bounds']) or 0)
    furniture = _shot_furniture(visible_people, initial_entities)
    walls = [entity for entity in initial_entities.values() if entity.kind == 'wall']
    descriptors = _wall_descriptors(walls, cardinal)
    lines = [f'SHOT {edit["shot_id"]} | {_time(start)}–{_time(end)} s',
             f'Rendered interval: frames {frames[0]["frame_index"]}–{frames[-1]["frame_index"]} at {analysis["fps"]} fps.']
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
    return marker + lead + body


def serialize(prompt, analysis, storage, peripheral, full=True, peripheral_enabled=True, report_object_occlusion=False):
    ids, raws, entities, names = _registry(analysis, full, peripheral)
    cardinal, axes = _world_axes(analysis)
    lines = ['[REFERENCE BINDINGS]']
    lines.append('AUTHORITY | WORLD LAYOUT is the resolved physical scene; CHARACTER STAGING is the resolved start-of-take '
                 'staging; SHOT COMPOSITIONS are the rendered edit and visibility. The author text supplies appearance, '
                 'performance and dialogue only; it does not change the resolved geometry.')
    colors = {item['char_id']: item['color_name'] for item in rendered_edit(analysis)['proxy_map']}
    picture_rows = []
    object_pictures = 0
    for kind, raw, key in raws:
        if not key or key not in ids:
            continue
        picture = _picture(raw)
        if not picture:
            continue
        name = names.get(key, key)
        if kind == 'character':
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
               if key in ids and kind == 'character' and not _picture(raw)]
    if missing:
        lines.append('Characters without a declared picture binding: ' + ', '.join(missing) + '.')
    lines.append('Video 1: resolved camera, framing, blocking and shot continuity.')
    lines.append('[/REFERENCE BINDINGS]')
    lines.extend(_world_layout(analysis, ids, raws, entities, names, report_object_occlusion))
    lines.extend(_character_staging(analysis, ids, raws, entities, names, cardinal))
    lines.append('[SHOT COMPOSITIONS]')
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
                                 ids, names, entities, report_object_occlusion, peripheral_enabled))
        lines.append('')
    lines.append('[/SHOT COMPOSITIONS]')
    lines.extend(['[APPEARANCE AND PERFORMANCE]',
                  'The author text below is preserved verbatim. Generated geometry that duplicates the resolved layout '
                  'is omitted. Authored shot headings, actions and dialogue do not override the rendered edit or resolved placement.',
                  _performance_source(prompt), '[/APPEARANCE AND PERFORMANCE]'])
    return '\n'.join(lines).rstrip() + '\n'
