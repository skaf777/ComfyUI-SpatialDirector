"""Virtual context built from existing projections and the actual previs ID/depth buffers."""
import math
import numpy as np

from .projection import CameraPose, _to_camera, _box_screen
from .render import WIDTH, HEIGHT, _warp_indices
from .scene_projection import _registered, BBOX_CHANGE, DEPTH_CHANGE_M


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


def _wall_bounds(entity, pose, ids, depth, label):
    ys, xs = np.nonzero((ids == label) & (depth > 0))
    if not len(xs):
        return None
    # The renderer nearest-neighbour warps its overscan raster. Reconstruct the exact source rays.
    iw, ih, sy, sx = _warp_indices(WIDTH, HEIGHT, pose.distortion)
    # inner_pose uses tan_half scaled by inner_height / output height.
    x = ((sx[ys, xs] + .5) * 2 / iw - 1) * (iw / ih) * pose.tan_half * ih / HEIGHT
    y = (1 - (sy[ys, xs] + .5) * 2 / ih) * pose.tan_half * ih / HEIGHT
    z = 1.0 / depth[ys, xs]
    world = (np.asarray(pose.position) + z[:, None] * (np.asarray(pose.forward) + x[:, None] * np.asarray(pose.right) + y[:, None] * np.asarray(pose.up)))
    offset = world - np.asarray(entity.center)
    horizontal_axis = entity.right if entity.half[0] >= entity.half[2] else entity.forward
    horizontal = offset @ np.asarray(horizontal_axis)
    vertical = offset[:, 1]
    return {'horizontal_m': [round(float(horizontal.min()), 3), round(float(horizontal.max()), 3)],
            'vertical_m': [round(float(vertical.min()), 3), round(float(vertical.max()), 3)],
            'origin': 'wall box centre; horizontal along longer local horizontal axis, vertical +Y',
            'method': 'visible ID-buffer pixels, inverse-depth and calibrated raster rays; bounds may include gaps'}


def _sides(box):
    return [side for side, condition in (('left', box[2] < 0), ('right', box[0] > 1),
                                          ('top', box[3] < 0), ('bottom', box[1] > 1)) if condition]


def _screen(box):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return {'horizontal': 'left' if x < 1/3 else 'right' if x > 2/3 else 'centre',
            'vertical': 'top' if y < 1/3 else 'bottom' if y > 2/3 else 'centre'}



def _nearby_wall(entity, walls):
    """Return a wall only if a single wall is within 30 cm and spans the object."""
    matches = []
    for wall in walls:
        long_axis, normal = ((wall.right, wall.forward) if wall.half[0] >= wall.half[2]
                             else (wall.forward, wall.right))
        length, thickness = max(wall.half[0], wall.half[2]), min(wall.half[0], wall.half[2])
        delta = [entity.center[i] - wall.center[i] for i in range(3)]
        dot = lambda a, b: sum(a[i] * b[i] for i in range(3))
        extent = lambda axis: abs(dot(entity.right, axis))*entity.half[0] + abs(dot(entity.forward, axis))*entity.half[2]
        gap = abs(dot(delta, normal)) - thickness - extent(normal)
        along = abs(dot(delta, long_axis))
        if -.15 <= gap <= .3 and along + extent(long_axis) <= length + .05 and abs(delta[1]) <= wall.half[1] + entity.half[1]:
            matches.append(wall.key)
    return matches[0] if len(matches) == 1 else None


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
                      'forward_world': CAMERA_FORWARD_CHANGE}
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
    # The calibrated raster maps an output axis edge to source radius 1 + k.
    # Expand those axis rays in angle, then use a rectilinear camera-space frustum.
    def limit(tangent, extra):
        half_angle = math.degrees(math.atan(tangent * (1 + pose.distortion)))
        return math.tan(math.radians(min(MAX_HALF_ANGLE, half_angle + max(0, min(90, float(extra))))))
    return limit(pose.tan_half * aspect, horizontal), limit(pose.tan_half, vertical)


def peripheral_context(analysis, context, peripheral_horizontal=DEFAULT_PERIPHERAL_HORIZONTAL,
                       peripheral_vertical=DEFAULT_PERIPHERAL_VERTICAL, peripheral_left=None, peripheral_right=None):
    import copy
    left = min(90, peripheral_horizontal + (peripheral_left or 0))
    right = min(90, peripheral_horizontal + (peripheral_right or 0))
    source = {key: item for _, item, key in _registered(analysis['scene']) if key}
    coordinate_system = analysis['scene'].get('coordinate_system') or {}
    axes = coordinate_system.get('axes') or {}
    cardinal = coordinate_system.get('cardinal_directions') or {}
    entities = analysis['entities']
    walls = [e for e in entities if e.kind == 'wall']
    catalog = {}
    characters_catalog = {}
    for e in entities:
        raw = source.get(e.key, {})
        if e.is_character:
            characters_catalog[e.key] = {'name': e.name, 'picture': raw.get('picture'),
                                          'reference_ref_id': raw.get('reference_ref_id')}
            continue
        if not e.present:
            continue
        item = {'name': e.name, 'kind': e.kind, 'position': raw.get('position'), 'size': raw.get('size'),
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
            pose = CameraPose(*key[:3])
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
            composition = None
            for e in entities:
                if e.is_character or not e.present:
                    continue
                record = frame['entities'][e.key]
                box = record.get('bbox')
                is_visible = labels.get(e.key) in visible_labels
                if e.kind in ('opening', 'placeholder'):
                    is_visible = record.get('state') in ('visible', 'occluded') and box is not None
                virtual_projection = _box_screen(virtual_pose, e, 1.0)
                virtual_box = virtual_projection[0] if virtual_projection else None
                # The undistorted projection above maps camera x/z and y/z to frame fractions.
                limits = ((1-left_limit)/2, (1-vertical_limit)/2,
                          (1+right_limit)/2, (1+vertical_limit)/2)
                is_peripheral = (record.get('state') == 'outside' and box is not None
                                 and (left > 0 or right > 0 or peripheral_vertical > 0)
                                 and ((left > 0 or box[2] >= 0) and (right > 0 or box[0] <= 1))
                                 and (peripheral_vertical > 0 or (box[3] >= 0 and box[1] <= 1))
                                 and virtual_box is not None and all(math.isfinite(v) for v in virtual_box)
                                 and virtual_box[0] <= limits[2] and virtual_box[2] >= limits[0]
                                 and virtual_box[1] <= limits[3] and virtual_box[3] >= limits[1])
                category = 'VISIBLE' if is_visible else 'PERIPHERAL' if is_peripheral else 'OFFSCREEN'
                item = {'category': category}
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
                                depth_band=('foreground' if camera[2] < 2.5 else 'background' if camera[2] > 6 else 'midground'))
                    if e.kind == 'wall' and box:
                        item['virtual_peripheral_edges'] = [side for side, condition in (('left', box[0] < 0 and left > 0), ('right', box[2] > 1 and right > 0), ('top', box[1] < 0 and peripheral_vertical > 0), ('bottom', box[3] > 1 and peripheral_vertical > 0)) if condition]
                    if e.kind == 'wall' and is_visible:
                        bounds = _wall_bounds(e, pose, ids, depth, labels[e.key])
                        item['visible_wall_local_bounds'] = {k: bounds[k] for k in ('horizontal_m', 'vertical_m')} if bounds else None
                values[e.key] = item
            current = {'camera': {'position_m':list(pose.position), 'forward_world':list(pose.forward),
                                  'look_cardinal':_cardinal(pose.forward, cardinal),
                                  'virtual_tangent_limits': [round(left_limit, 6), round(right_limit, 6), round(vertical_limit, 6)]}, 'entities':values}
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
                       'relations': 'Object-character depth relations are in SCENE PROJECTION JSON; anatomical relations and screen directions are in SHOT COMPOSITION DESCRIPTION.'},
            'instructions':'VISIBLE uses the actual ID buffer (openings and placeholders use landmark projection); PERIPHERAL is outside the actual frame and is not directly visible. Preserve physical positions when extending the scene. OFFSCREEN includes occluded and other unselected objects; it does not assert visibility. Cardinal directions are null when not specified by the map. World position, orientation, camera look and screen location are distinct.',
            'objects':catalog, 'characters':characters_catalog, 'shots':shots}
