"""Virtual context built from existing projections and the actual previs ID/depth buffers."""
import math
import numpy as np

from .projection import CameraPose, _to_camera
from .render import WIDTH, HEIGHT, _warp_indices
from .scene_projection import _registered


def _cardinal(vector, axes):
    # Only use cardinal labels actually specified in the Blocking Map.
    directions = {'east': (1, 0), 'west': (-1, 0), 'north': (0, 1), 'south': (0, -1)}
    values = []
    for component, axis in ((vector[0], 'x'), (vector[2], 'z')):
        text = str(axes.get(axis, '')).lower().strip()
        found = [name for name in directions if name in text]
        if len(found) > 1:
            import re
            match = re.search(r'(?:toward|towards|to)\s+(?:the\s+)?(north|south|east|west)', text)
            found = [match.group(1)] if match else []
        if len(found) != 1:
            return None
        values.append((component, directions[found[0]]))
    east = sum(a * b[0] for a, b in values)
    north = sum(a * b[1] for a, b in values)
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


def peripheral_context(analysis, context):
    source = {key: item for _, item, key in _registered(analysis['scene']) if key}
    axes = analysis['scene'].get('coordinate_system', {}).get('axes', {}) or {}
    shots = []
    for view in analysis['shots']:
        frames_out = []
        last_key = last_value = None
        for frame in view['frames']:
            if not view['evaluated'] or frame['position'] is None:
                continue
            key = (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))
            if key == last_key:
                last_value['end_frame_exclusive'] = frame['frame_index'] + 1
                last_value['end_time_s_exclusive'] = round((frame['frame_index'] + 1) / analysis['fps'], 6)
                continue
            pose = CameraPose(*key[:3])
            entities, physical, _, _ = context.geometry(frame)
            ids, depth = context.buffers(frame)
            labels = {e.key: i + 1 for i, e in enumerate(physical)}
            visible_labels = set(int(i) for i in np.unique(ids) if i)
            characters = [e for e in entities if e.is_character and e.present]
            walls = [e for e in entities if e.kind == 'wall']
            values = []
            for e in entities:
                if e.is_character or not e.present:
                    continue
                record = frame['entities'][e.key]
                box = record.get('bbox')
                is_visible = labels.get(e.key) in visible_labels
                # Openings and placeholders have no raster surface: use their existing landmark projection.
                if e.kind in ('opening', 'placeholder'):
                    is_visible = record.get('state') in ('visible', 'occluded') and box is not None
                is_peripheral = (record.get('state') == 'outside' and box is not None and record.get('depth', 0) > 0
                                 and all(math.isfinite(v) for v in box)
                                 and box[0] <= 1.5 and box[2] >= -.5 and box[1] <= 1.5 and box[3] >= -.5)
                category = 'VISIBLE' if is_visible else 'PERIPHERAL' if is_peripheral else 'OFFSCREEN'
                item = {'id': e.key, 'name': e.name, 'kind': e.kind, 'category': category}
                if category != 'OFFSCREEN':
                    raw = source.get(e.key, {})
                    camera = _to_camera(pose, e.center)
                    item.update(position=raw.get('position'), size=raw.get('size'), orientation_deg=raw.get('orientation_deg'),
                                world_center_m=list(e.center), world_forward=list(e.forward), world_cardinal=_cardinal(e.forward, axes),
                                reference_ref_id=raw.get('reference_ref_id'), picture=raw.get('picture'),
                                bbox=[round(v, 4) for v in box] if box else None,
                                screen=_screen(box) if box else None, frame_edges=_sides(box) if box else [],
                                camera_space_m=[round(v, 3) for v in camera], depth_m=round(camera[2], 3),
                                depth_band=('foreground' if camera[2] < 2.5 else 'background' if camera[2] > 6 else 'midground'),
                                relative_to_characters=[{'id': c.key, 'name': c.name,
                                    'world_delta_m':[round(e.center[i]-c.center[i],3) for i in range(3)],
                                    'camera_depth_relation': 'in_front_of' if camera[2] < _to_camera(pose,c.center)[2]-1e-9 else 'behind' if camera[2] > _to_camera(pose,c.center)[2]+1e-9 else 'same_depth'} for c in characters])
                    if e.kind in ('object', 'opening'):
                        wall_id = _nearby_wall(e, walls)
                        if wall_id:
                            item['near_wall_id'] = wall_id
                            item['near_wall_basis'] = 'unique wall within 0.3m and spanning object'
                    if e.kind == 'wall' and box:
                        item['virtual_peripheral_edges'] = [side for side, condition in (('left', box[0] < 0 and box[2] >= -.5), ('right', box[2] > 1 and box[0] <= 1.5), ('top', box[1] < 0 and box[3] >= -.5), ('bottom', box[3] > 1 and box[1] <= 1.5)) if condition]
                        item['virtual_peripheral_edges_basis'] = 'projected bounding box; virtual extent, not an occlusion test'
                    if e.kind == 'wall' and is_visible:
                        item['visible_wall_local_bounds'] = _wall_bounds(e, pose, ids, depth, labels[e.key])
                    # Only explicit associations are carried through; no proximity inference.
                    for field in ('wall_id', 'parent_wall_id', 'host_wall_id'):
                        if raw.get(field) is not None:
                            item[field] = raw[field]
                values.append(item)
            value = {'start_frame':frame['frame_index'], 'end_frame_exclusive':frame['frame_index']+1,
                     'start_time_s':frame['time_s'], 'end_time_s_exclusive':round((frame['frame_index']+1)/analysis['fps'],6),
                     'camera':{'position_m':list(pose.position), 'forward_world':list(pose.forward),
                               'look_cardinal':_cardinal(pose.forward, axes)}, 'entities':values}
            frames_out.append(value)
            last_key, last_value = key, value
        shots.append({'shot_id':view['shot'].shot_id, 'intervals':frames_out})
    return {'schema':'spatialdirector.peripheral_context/1', 'virtual_frame':[-.5,-.5,1.5,1.5],
            'coordinate_axes':axes, 'instructions':'VISIBLE uses the actual ID buffer (openings and placeholders use landmark projection); PERIPHERAL is outside the actual frame and is not directly visible. Preserve physical positions when extending the scene. OFFSCREEN includes occluded and other unselected objects; it does not assert visibility. Cardinal directions are null when map axes do not define them.', 'shots':shots}
