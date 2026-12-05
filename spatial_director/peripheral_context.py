"""Virtual context built from existing projections and the actual previs ID/depth buffers."""
import math
import numpy as np

from .projection import CameraPose, _to_camera, _box_screen
from .render import character_colors, CHARACTER_PALETTE, uses_visual_proxy
from .scene_projection import _registered, BBOX_CHANGE, DEPTH_CHANGE_M
from .unified_spatial_facts import (depth_band, frame_edge_sides, intersects_virtual_frustum,
                                    nearby_wall_candidates, peripheral_character_samples, peripheral_frustum,
                                    screen_region_axes, virtual_frustum_limits, visible_wall_bounds)


def _cardinal(vector, cardinal_directions):
    """Map a world vector to compass points using only explicit map directions."""
    directions = {'east': (1, 0), 'west': (-1, 0), 'north': (0, 1), 'south': (0, -1)}
    east = north = 0.0
    for component, axis in ((vector[0], 'x'), (vector[2], 'z')):
        if abs(component) < 1e-9:
            continue
        sign = 'positive' if component > 0 else 'negative'
        opposite = 'negative' if component > 0 else 'positive'
        label = str(cardinal_directions.get(sign + '_' + axis, '')).strip().lower()
        inverse = str(cardinal_directions.get(opposite + '_' + axis, '')).strip().lower()
        direction = directions.get(label)
        reverse = directions.get(inverse)
        if direction is None and reverse is not None:
            direction = (-reverse[0], -reverse[1])
        elif direction is not None and reverse is not None and direction != (-reverse[0], -reverse[1]):
            return None
        if direction is None:
            return None
        east += abs(component) * direction[0]
        north += abs(component) * direction[1]
    if math.hypot(east, north) < 1e-9:
        return None
    names = ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')
    return names[int((math.degrees(math.atan2(east, north)) + 22.5) // 45) % 8]


def _wall_bounds(entity, pose, ids, depth, label, buffer_key=None):
    fact = visible_wall_bounds(entity, pose, ids, depth, label, buffer_key=buffer_key)
    if fact is None:
        return None
    return {**fact.value, 'horizontal_m': [round(value, 3) for value in fact.value['horizontal_m']],
            'vertical_m': [round(value, 3) for value in fact.value['vertical_m']]}


def _sides(box):
    return list(frame_edge_sides(box))


def _screen(box):
    return screen_region_axes(box).value



def _nearby_wall(entity, walls):
    """Return a wall only when the shared bounds measurement has one candidate."""
    candidates = nearby_wall_candidates(entity, walls).value
    return candidates[0][0] if len(candidates) == 1 else None


# Categorical changes are immediate; numeric values are compared to the last emitted value.
# Bounding boxes and depth use scene_projection's established thresholds.
WALL_BOUNDS_CHANGE_M = 0.1
CAMERA_POSITION_CHANGE_M = 0.1
CAMERA_FORWARD_CHANGE = 0.05


def _difference(old, new, field=''):
    """Return a sparse recursive patch relative to the last emitted state."""
    if isinstance(new, dict) and isinstance(old, dict):
        changes = {}
        removed = sorted(old.keys() - new.keys())
        if removed:
            changes['$remove'] = removed
        for key, value in new.items():
            if key not in old:
                changes[key] = value
            else:
                changed, delta = _difference(old[key], value, key)
                if changed:
                    changes[key] = delta
        return bool(changes), changes
    if isinstance(new, list) and isinstance(old, list):
        thresholds = {'bbox': BBOX_CHANGE, 'camera_space_m': DEPTH_CHANGE_M,
                      'world_delta_m': DEPTH_CHANGE_M, 'horizontal_m': WALL_BOUNDS_CHANGE_M,
                      'vertical_m': WALL_BOUNDS_CHANGE_M, 'position_m': CAMERA_POSITION_CHANGE_M,
                      'forward_world': CAMERA_FORWARD_CHANGE, 'world_center_m': CAMERA_POSITION_CHANGE_M,
                      'world_forward': CAMERA_FORWARD_CHANGE}
        threshold = thresholds.get(field)
        if threshold is not None and len(old) == len(new) and all(isinstance(v, (int, float)) for v in old + new):
            return any(abs(a - b) >= threshold for a, b in zip(old, new)), new
    if field == 'depth_m' and isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return abs(old - new) >= DEPTH_CHANGE_M, new
    return old != new, new


def _apply_patch(target, patch):
    for key in patch.get('$remove', []):
        target.pop(key, None)
    for key, value in patch.items():
        if key == '$remove':
            continue
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _apply_patch(target[key], value)
        else:
            target[key] = value


# At a calibrated 50-degree vertical FOV, these approximate the former 2x frame.
DEFAULT_PERIPHERAL_HORIZONTAL = 20
DEFAULT_PERIPHERAL_VERTICAL = 21
MAX_HALF_ANGLE = 89.5


def _virtual_limits(pose, aspect, horizontal, vertical):
    return peripheral_frustum(pose, aspect, horizontal, vertical, MAX_HALF_ANGLE).value


def _character_sample_visibility(pose, character, entities, left_limit, right_limit, vertical_limit,
                                 peripheral_only=False, aspect=16/9, enabled_edges=(True, True, True)):
    fact = peripheral_character_samples(pose, character, entities, left_limit, right_limit, vertical_limit,
                                        peripheral_only, aspect, enabled_edges)
    return fact.value['samples'], fact.value['blocked']


def peripheral_context(analysis, context, peripheral_horizontal=DEFAULT_PERIPHERAL_HORIZONTAL,
                       peripheral_vertical=DEFAULT_PERIPHERAL_VERTICAL, peripheral_left=None, peripheral_right=None,
                       character_only=False, peripheral_enabled=True, store=None):
    from .unified_spatial_facts import facts_scope
    with facts_scope(store):
        return _peripheral_context(analysis, context, peripheral_horizontal, peripheral_vertical,
                                   peripheral_left, peripheral_right, character_only, peripheral_enabled)


def _peripheral_context(analysis, context, peripheral_horizontal, peripheral_vertical, peripheral_left,
                        peripheral_right, character_only, peripheral_enabled):
    import copy
    left = min(90, peripheral_horizontal + (peripheral_left or 0))
    right = min(90, peripheral_horizontal + (peripheral_right or 0))
    source = {key: item for _, item, key in _registered(analysis['scene']) if key}
    registry = analysis.get('entity_registry')
    coordinate_system = analysis['scene'].get('coordinate_system') or {}
    axes = coordinate_system.get('axes') or {}
    cardinal = coordinate_system.get('cardinal_directions') or {}
    entities = analysis['entities']
    walls = [e for e in entities if e.kind == 'wall']
    catalog = {}
    characters_catalog = {}
    colors = character_colors(entities)
    for e in entities:
        raw = source.get(e.key, {})
        label = e.label or e.name or e.key
        if e.is_character:
            color_name, color_rgb = colors.get(e.key, CHARACTER_PALETTE[-1])
            characters_catalog[e.key] = {'id': e.key, 'name': label, 'picture': raw.get('picture'),
                'reference_ref_id': raw.get('reference_ref_id'), 'color_name': color_name, 'rgb': list(color_rgb),
                'position': raw.get('position'), 'size': raw.get('size'), 'orientation_deg': raw.get('orientation_deg'),
                'present_in_take': e.present, 'world_center_m': list(e.center), 'world_forward': list(e.forward)}
            continue
        if not e.present:
            continue
        item = {'id': e.key, 'name': label, 'kind': e.kind, 'position': raw.get('position'), 'size': raw.get('size'),
                'orientation_deg': raw.get('orientation_deg'), 'world_center_m': list(e.center),
                'world_position_cardinal': _cardinal(e.center, cardinal),
                'world_forward': list(e.forward), 'orientation_cardinal': _cardinal(e.forward, cardinal),
                'reference_ref_id': raw.get('reference_ref_id'), 'picture': raw.get('picture')}
        if e.kind in ('object', 'opening'):
            wall_id = _nearby_wall(e, walls)
            if wall_id:
                item['near_wall_id'] = wall_id
        for field in ('wall_id', 'parent_wall_id', 'host_wall_id'):
            if raw.get(field) is not None:
                item[field] = raw[field]
        catalog[e.key] = item

    unresolved_characters = {}
    for kind, raw, key in _registered(analysis['scene']):
        if kind == 'character' and key and key not in characters_catalog:
            unresolved_characters[key] = {'category': 'UNKNOWN', 'reason': 'invalid_or_missing_geometry'}
            characters_catalog[key] = {'id': key, 'name': (registry.label(key) if registry is not None
                                                           else raw.get('name') or key),
                'picture': raw.get('picture'),
                'reference_ref_id': raw.get('reference_ref_id'), 'color_name': None, 'rgb': None,
                'position': raw.get('position'), 'size': raw.get('size'),
                'orientation_deg': raw.get('orientation_deg'), 'present_in_take': raw.get('present_in_take') is not False}
    observed = {key: set() for key in characters_catalog}
    projection = analysis.get('projection') or {}
    shots = []
    for view in analysis['shots']:
        initial = None
        changes = []
        previous = None
        last_key = None
        for frame in view['frames']:
            if not view['evaluated'] or frame['position'] is None:
                continue
            key = (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))
            if key == last_key:
                continue
            pose = CameraPose(*key[:3], tangent_scale=projection.get('fov_tangent_scale'),
                              distortion=projection.get('barrel_distortion'))
            left_limit, vertical_limit = _virtual_limits(pose, analysis['aspect'], left, peripheral_vertical)
            right_limit, _ = _virtual_limits(pose, analysis['aspect'], right, peripheral_vertical)
            virtual_pose = copy.copy(pose)
            virtual_pose.tan_half = 1.0
            virtual_pose.distortion = 0.0
            entities, physical, _, _ = context.geometry(frame)
            ids, depth = context.buffers(frame)
            labels = {e.key: i + 1 for i, e in enumerate(physical)}
            visible_labels = set(int(i) for i in np.unique(ids) if i)
            values = {}
            character_states = copy.deepcopy(unresolved_characters)
            for char_id in unresolved_characters:
                observed[char_id].add('UNKNOWN')
            composition = None
            for e in entities:
                if e.is_character:
                    if not e.present:
                        character_states[e.key] = {'category': 'OUTSIDE', 'reason': 'not_present_in_take',
                                                   'world_center_m': list(e.center), 'world_forward': list(e.forward)}
                        observed[e.key].add('OUTSIDE')
                        continue
                    record = frame['entities'][e.key]
                    box = record.get('bbox')
                    visible = labels.get(e.key) in visible_labels
                    virtual_projection = _box_screen(virtual_pose, e, 1.0) if peripheral_enabled else None
                    virtual_box = virtual_projection[0] if virtual_projection else None
                    extents = virtual_frustum_limits((left_limit, vertical_limit, right_limit))
                    in_virtual = intersects_virtual_frustum(virtual_box, extents)
                    if visible:
                        category, reason = 'VISIBLE', None
                    elif record.get('state') in ('visible', 'occluded'):
                        saved = context.peripheral_status.get(key) if context.peripheral_status is not None else None
                        status = saved.get(e.key) if saved is not None else None
                        if status is None:
                            if composition is None:
                                composition = context.composition_state(frame)
                            status = composition.get(e.key, {}).get('status')
                        edge_samples = edge_blocked = 0
                        if (peripheral_enabled and (left > 0 or right > 0 or peripheral_vertical > 0)
                                and in_virtual and box is not None
                                and (box[0] < 0 or box[2] > 1 or box[1] < 0 or box[3] > 1)):
                            edge_samples, edge_blocked = _character_sample_visibility(
                                pose, e, entities, left_limit, right_limit, vertical_limit,
                                peripheral_only=True, aspect=analysis['aspect'],
                                enabled_edges=(left > 0, right > 0, peripheral_vertical > 0))
                        if edge_samples > edge_blocked:
                            category, reason = 'PERIPHERAL', 'visible_virtual_samples_outside_real_frame'
                        elif status == 'fully_occluded':
                            category, reason = 'OCCLUDED', 'real_frame_id_buffer'
                        else:
                            category, reason = 'UNKNOWN', 'projection_unresolved_at_raster_resolution'
                    elif (peripheral_enabled and (left > 0 or right > 0 or peripheral_vertical > 0)
                          and in_virtual and box is not None
                          and ((left > 0 or box[2] >= 0) and (right > 0 or box[0] <= 1))
                          and (peripheral_vertical > 0 or (box[3] >= 0 and box[1] <= 1))):
                        count, blocked = _character_sample_visibility(
                            pose, e, entities, left_limit, right_limit, vertical_limit,
                            aspect=analysis['aspect'], enabled_edges=(left > 0, right > 0, peripheral_vertical > 0))
                        category = 'OCCLUDED' if count and count == blocked else 'PERIPHERAL'
                        reason = 'virtual_samples_fully_occluded' if category == 'OCCLUDED' else ('virtual_bounds_only' if not count else None)
                    else:
                        category, reason = 'OUTSIDE', None
                    state = {'category': category, 'world_center_m': [round(v, 3) for v in e.center],
                             'world_forward': [round(v, 4) for v in e.forward]}
                    if reason:
                        state['reason'] = reason
                    character_states[e.key] = state
                    observed[e.key].add(category)
                    continue
                if not e.present or character_only:
                    continue
                record = frame['entities'][e.key]
                box = record.get('bbox')
                is_visible = labels.get(e.key) in visible_labels
                proxy_status = None
                if uses_visual_proxy(e) and record.get('state') in ('visible', 'occluded'):
                    cached = context.peripheral_status.get(key) if context.peripheral_status is not None else None
                    proxy_status = cached.get(e.key) if cached is not None else None
                    if proxy_status is None:
                        if composition is None:
                            composition = context.composition_state(frame)
                        proxy_status = composition.get(e.key, {}).get('status')
                    is_visible = proxy_status in ('visible', 'partly_occluded')
                if e.kind in ('opening', 'placeholder'):
                    is_visible = record.get('state') in ('visible', 'occluded') and box is not None
                virtual_projection = _box_screen(virtual_pose, e, 1.0)
                virtual_box = virtual_projection[0] if virtual_projection else None
                # The undistorted projection above maps camera x/z and y/z to frame fractions.
                extents = virtual_frustum_limits((left_limit, vertical_limit, right_limit))
                is_peripheral = (record.get('state') == 'outside' and box is not None
                                 and (left > 0 or right > 0 or peripheral_vertical > 0)
                                 and ((left > 0 or box[2] >= 0) and (right > 0 or box[0] <= 1))
                                 and (peripheral_vertical > 0 or (box[3] >= 0 and box[1] <= 1))
                                 and intersects_virtual_frustum(virtual_box, extents))
                category = 'VISIBLE' if is_visible else 'PERIPHERAL' if is_peripheral else 'OFFSCREEN'
                item = {'category': category}
                if uses_visual_proxy(e):
                    item['visibility_basis'] = 'approximate bounds proxy depth-tested against physical geometry'
                if category == 'OFFSCREEN':
                    if record.get('state') == 'behind':
                        item['reason'] = 'behind_camera'
                    elif record.get('state') in ('visible', 'occluded'):
                        saved_status = context.peripheral_status.get(key) if context.peripheral_status is not None else None
                        if saved_status is not None and e.key in saved_status:
                            status = saved_status[e.key]
                        else:
                            if composition is None:
                                saved_reporting = context.report_object_occlusion
                                try:
                                    context.report_object_occlusion = True
                                    composition = context.composition_state(frame)
                                finally:
                                    context.report_object_occlusion = saved_reporting
                            status = composition.get(e.key, {}).get('status')
                        item['reason'] = 'occluded' if status == 'fully_occluded' else 'not_resolved_in_id_buffer'
                    else:
                        item['reason'] = 'outside_virtual_area'
                if category != 'OFFSCREEN':
                    camera = _to_camera(pose, e.center)
                    item.update(bbox=[round(v, 4) for v in box] if box else None,
                                screen=_screen(box) if box else None, frame_edges=_sides(box) if box else [],
                                camera_space_m=[round(v, 3) for v in camera], depth_m=round(camera[2], 3),
                                depth_band=depth_band(camera[2]).value)
                    if e.kind == 'wall' and box:
                        item['virtual_peripheral_edges'] = [side for side, condition in (('left', box[0] < 0 and left > 0), ('right', box[2] > 1 and right > 0), ('top', box[1] < 0 and peripheral_vertical > 0), ('bottom', box[3] > 1 and peripheral_vertical > 0)) if condition]
                    if e.kind == 'wall' and is_visible:
                        bounds = _wall_bounds(e, pose, ids, depth, labels[e.key], key)
                        item['visible_wall_local_bounds'] = {k: bounds[k] for k in ('horizontal_m', 'vertical_m')} if bounds else None
                values[e.key] = item
            current = {'camera': {'position_m':list(pose.position), 'forward_world':list(pose.forward),
                                  'look_cardinal':_cardinal(pose.forward, cardinal),
                                  'virtual_tangent_limits': [round(left_limit, 6), round(right_limit, 6), round(vertical_limit, 6)]}, 'entities':values, 'characters': character_states}
            when = {'frame_index': frame['frame_index'], 'time_s': frame['time_s']}
            if initial is None:
                initial = {**when, **copy.deepcopy(current)}
                previous = copy.deepcopy(current)
            else:
                changed, delta = _difference(previous, current)
                if changed:
                    changes.append({**when, **delta})
                    _apply_patch(previous, copy.deepcopy(delta))
            last_key = key
        shot = view['shot']
        shots.append({'shot_id':shot.shot_id, 'start_s':shot.start_s, 'end_s':shot.end_s,
                      'initial':initial, 'changes':changes})
    for key, item in characters_catalog.items():
        seen = observed[key]
        item['take_status'] = next((value for value in ('VISIBLE', 'PERIPHERAL', 'OCCLUDED', 'UNKNOWN', 'OUTSIDE') if value in seen), 'UNKNOWN')
        item['observed_states'] = [value for value in ('VISIBLE', 'PERIPHERAL', 'OCCLUDED', 'UNKNOWN', 'OUTSIDE') if value in seen]
    return {'schema':'spatialdirector.peripheral_context/2', 'peripheral_horizontal_deg': peripheral_horizontal, 'peripheral_left_deg': left, 'peripheral_right_deg': right, 'peripheral_vertical_deg': peripheral_vertical,
            'coordinate_axes':axes, 'cardinal_directions':cardinal,
            'method': {'changes': 'Each shot starts with initial state; apply changes in order. Dictionary patches merge recursively; $remove lists deleted keys, while null is a value. Unchanged fields retain their last reported values; times are take time. Changes apply until the next change or shot end.',
                       'thresholds': {'bbox_frame_fraction':BBOX_CHANGE, 'camera_space_and_character_delta_m':DEPTH_CHANGE_M,
                                      'depth_m':DEPTH_CHANGE_M, 'wall_bounds_m':WALL_BOUNDS_CHANGE_M,
                                      'camera_position_m':CAMERA_POSITION_CHANGE_M, 'camera_forward_component':CAMERA_FORWARD_CHANGE},
                       'wall_bounds': 'Visible ID-buffer pixels, inverse-depth and calibrated raster rays; bounds may include gaps. Local origin is wall box centre; horizontal along longer local horizontal axis, vertical +Y.',
                       'wall_association': 'near_wall_id only for a unique wall within 0.3 m spanning the object',
                       'virtual_peripheral_edges': 'wall extends beyond the real frame on an enabled axis; not an occlusion test',
                       'virtual_area': 'rectilinear camera-space tangent limits per frame; calibrated axis edge rays expanded by the specified angle, clamped to 89.5 degrees per side',
                       'character_visibility': 'VISIBLE uses actual ID-buffer pixels, including partial visibility. OCCLUDED uses isolated raster in frame or fully blocked character samples in the virtual frustum; virtual samples use the same opaque meshes as SOLID, OPEN and CUSTOM previs. PERIPHERAL has no real pixels and intersects the virtual frustum, with sample-free bounds marked as uncertain. OUTSIDE is outside active frusta or explicitly absent. UNKNOWN means missing geometry, no evaluated frames, or an unresolved projected raster. Take status prioritizes VISIBLE, PERIPHERAL, OCCLUDED, UNKNOWN, OUTSIDE.',
                       'relations': 'Object-character depth relations are in SCENE PROJECTION JSON; anatomical relations and screen directions are in SHOT COMPOSITION DESCRIPTION.'},
            'instructions':'VISIBLE uses the actual ID buffer for physical surfaces and approximate depth-tested bounds for OPEN and CUSTOM objects (openings and placeholders use landmark projection); PERIPHERAL is outside the actual frame and is not directly visible. Preserve physical positions when extending the scene. OFFSCREEN includes occluded and other unselected objects; it does not assert visibility. Cardinal directions are null when not specified by the map. World position, orientation, camera look and screen location are distinct.',
            'objects':catalog, 'characters':characters_catalog, 'shots':shots}
