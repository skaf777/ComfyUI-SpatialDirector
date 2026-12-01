"""Deterministic shot composition from the same z-buffered geometry as the previs."""
import json
from collections import OrderedDict
import math
import numpy as np

from .projection import CameraPose, _to_camera, _view_angle, project_entity
from .render import (WIDTH, HEIGHT, Mesh, _background, _floor_layer, _rasterize, build_mesh)
from .scene_projection import _visibility, _registered
from .projection import _entity


def _meshes(entities):
    physical = [e for e in entities if e.kind not in ('opening', 'placeholder')]
    full = build_mesh(physical)
    owners = np.empty(len(full.triangles), dtype=np.int32)
    pieces = []
    start = 0
    for index, entity in enumerate(physical):
        piece = build_mesh([entity])
        end = start + len(piece.triangles)
        owners[start:end] = index
        piece.parts = np.full(len(piece.triangles), index, dtype=np.int32)
        pieces.append(piece)
        start = end
    # Mesh geometry, triangle order and back-face/depth rules are identical to the previs;
    # only the per-triangle surface labels are replaced with entity indices.
    full.parts = owners
    return physical, full, pieces


def _id_buffer(pose, mesh, background):
    image, depth = _floor_layer(pose, WIDTH, HEIGHT, background)
    ids = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
    normals = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    _rasterize(image, depth, ids, normals, pose, mesh, WIDTH, HEIGHT)
    return ids


def _screen_bounds(mask):
    y, x = np.nonzero(mask)
    return [round(float(x.min()) / WIDTH, 3), round(float(y.min()) / HEIGHT, 3),
            round((float(x.max()) + 1) / WIDTH, 3), round((float(y.max()) + 1) / HEIGHT, 3)]


def _region(bounds):
    x = (bounds[0] + bounds[2]) / 2
    return 'left' if x < 1 / 3 else 'right' if x > 2 / 3 else 'centre'


def _band(depth):
    return 'foreground' if depth < 2.5 else 'background' if depth > 6 else 'midground'


def _frame_state(frame, entities, physical, full, pieces, background, aspect, buffers=None):
    pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
    ids = _id_buffer(pose, full, background) if buffers is None else buffers[0]
    state = {}
    for index, entity in enumerate(physical):
        projection = project_entity(pose, entity, aspect)
        rendered = ids == index + 1
        count = int(rendered.sum())
        if projection['state'] != 'visible' and not count:
            state[entity.key] = {'status': projection['state']}
            continue
        isolated = _id_buffer(pose, pieces[index], background) == index + 1
        total = int(isolated.sum())
        if not total:
            state[entity.key] = {'status': 'projected_but_unresolved_at_render_resolution'}
            continue
        blocked = isolated & ~rendered
        blockers = sorted({int(value) - 1 for value in np.unique(ids[blocked]) if value > 0})
        status = 'fully_occluded' if not count else 'partly_occluded' if blocked.any() else 'visible'
        info = {'status': status, 'visible_pixels': count, 'projected_pixels': total,
                'occluders': [physical[i].key for i in blockers]}
        if (blocked & (ids == 0)).any():
            info['occluded_by_floor'] = True
        bounds = _screen_bounds(rendered if count else isolated)
        depth = _to_camera(pose, entity.center)[2]
        info.update(bounds=bounds, bounds_type='visible' if count else 'projected',
                    region=_region(bounds), depth_m=depth, band=_band(depth))
        if count:
            if entity.is_character:
                info['visible_height_fraction'] = round(bounds[3] - bounds[1], 3)
                info['view_angle_deg'] = round(_view_angle(pose.position, entity.center, entity.forward), 1)
        state[entity.key] = info
    for entity in entities:
        if entity.kind not in ('placeholder', 'opening'):
            continue
        projection = project_entity(pose, entity, aspect)
        if projection['state'] != 'visible':
            state[entity.key] = {'status': projection['state']}
            continue
        bounds = [round(x, 3) for x in projection['bbox']]
        depth = projection['depth']
        visibility = _visibility(pose, entity, entities, aspect)
        state[entity.key] = {'status': 'in_frame', 'bounds': bounds, 'region': projection['region'],
                             'depth_m': depth, 'band': _band(depth),
                             'reference_visibility': visibility['state'],
                             'occluders': [o['id'] for o in visibility['occluders']]}
    return state


def _signature(value):
    # Categories change immediately; movement changes are quantized to avoid per-frame repetition.
    return (value.get('status'), value.get('region'), value.get('band'),
            value.get('reference_visibility'), tuple(value.get('occluders', ())),
            value.get('occluded_by_floor', False),
            tuple(round(x * 10) for x in value.get('bounds', ())),
            round(value.get('depth_m', 0) * 2),
            round(value.get('view_angle_deg', 0) / 15),
            round(value.get('visible_pixels', 0) / max(value.get('projected_pixels', 1), 1) * 10))


def _time(time):
    milliseconds = round(time * 1000)
    return f'{milliseconds // 60000:02d}:{(milliseconds // 1000) % 60:02d}.{milliseconds % 1000:03d}'


def _quoted(value):
    return json.dumps(value, ensure_ascii=False)


def _format_state(entity, state):
    label = f'{_quoted(entity.name)} [id={_quoted(entity.key)}, kind={entity.kind}]'
    if entity.description:
        label += f'; description={_quoted(entity.description)}'
    if entity.picture:
        label += f'; picture={_quoted(entity.picture)}'
    label += f'; {state["status"]}'
    if 'bounds' in state:
        label += (f'; screen={state["region"]} {state.get("bounds_type", "projected")}-bbox={state["bounds"]}; '
                  f'camera-depth={state["depth_m"]:.2f}m ({state["band"]})')
    if entity.is_character:
        yaw = math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360
        label += f'; world-facing={yaw:.1f}deg'
        if 'visible_height_fraction' in state:
            label += (f'; view-angle={state["view_angle_deg"]:.1f}deg '
                      f'(0=front, 180=back); visible-height={state["visible_height_fraction"]:.3f} frame')
    if 'projected_pixels' in state:
        label += f'; pixels={state["visible_pixels"]}/{state["projected_pixels"]} visible'
    if 'reference_visibility' in state:
        label += f'; reference-visibility={state["reference_visibility"]} (box-ray sampling)'
    if state.get('occluders'):
        label += '; occluded-by IDs=' + ','.join(_quoted(x) for x in state['occluders'])
    if state.get('occluded_by_floor'):
        label += '; occluded by rendered floor'
    return label


def _rendered_shot_composition_steps(analysis):
    entities = analysis['entities']
    lines = ['Method: physical visibility uses the 640x360 previs mesh, back-face culling and depth buffer; '
             'pixel counts compare the complete scene against each object rendered alone. '
             'Depth order uses camera-space centres, with equal depths ordered by ID, not semantic room labels. '
             'Landmark visibility is sampled and does not represent a physical surface. '
             'Values and changes are sampled at rendered frame times.']
    ids = [e.key for e in entities]
    if len(set(ids)) != len(ids):
        return '\n'.join(lines + ['Unavailable: duplicate object IDs in Blocking Map.'])
    unresolved = [(kind, item, key) for kind, item, key in _registered(analysis['scene'])
                  if _entity(item, kind, []) is None]
    if unresolved:
        lines.append('UNRESOLVED MAP ENTRIES:')
        for kind, item, key in unresolved:
            lines.append('- id=' + _quoted(key) + '; name=' + _quoted(item.get('name')) +
                         '; kind=' + kind + '; description=' + _quoted(item.get('description')) +
                         '; geometry or ID unavailable; visibility and placement unknown')
    for view in analysis['shots']:
        shot, frames = view['shot'], view['frames']
        lines.extend(['', f'SHOT {shot.shot_id} | {_time(shot.start_s)}–{_time(shot.end_s)} (end exclusive; exact seconds {shot.start_s!r}–{shot.end_s!r})'])
        if not view['evaluated'] or not frames or frames[0]['position'] is None:
            lines.append('Not rendered or camera mode not evaluated.')
            continue
        lines.append('CAMERA:')
        lines.append(f'- mode={shot.mode}; rendered frames {frames[0]["frame_index"]}–{frames[-1]["frame_index"]}; '
                     f'rendered interval {_time(frames[0]["time_s"])}–'
                     f'{_time((frames[-1]["frame_index"] + 1) / analysis["fps"])} (end exclusive; exact frame ticks {frames[0]["frame_index"]}/{analysis["fps"]}–{frames[-1]["frame_index"] + 1}/{analysis["fps"]} s); '
                     f'placement={view.get("placement", {}).get("status", "not_checked")}')
        for key in shot.keyframes:
            lines.append(f'- {_time(key.time_s)} position={list(key.position_m)}m '
                         f'look_at={list(key.look_at_m)}m fov_y={key.fov_y_deg:.2f}deg')
        lines.append('- Between keyframes, position, aim and FOV interpolate linearly; held outside keyframes.')
        cache = OrderedDict()
        timeline = []
        for frame in frames:
            key = (frame['position'], frame['target'], frame['fov_y_deg'])
            if key not in cache:
                cache[key] = yield frame
                if len(cache) > 256:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            timeline.append(cache[key])
        initial = timeline[0]
        groups = {'CHARACTERS': [], 'FOREGROUND': [], 'MIDGROUND': [], 'BACKGROUND': [],
                  'SPATIAL LANDMARKS': [], 'NOT VISIBLE': []}
        for entity in entities:
            state = initial[entity.key]
            if entity.kind in ('placeholder', 'opening'):
                group = 'SPATIAL LANDMARKS' if state['status'] == 'in_frame' else 'NOT VISIBLE'
            elif state['status'] not in ('visible', 'partly_occluded'):
                group = 'NOT VISIBLE'
            elif entity.is_character:
                group = 'CHARACTERS'
            else:
                group = state['band'].upper()
            groups[group].append('- ' + _format_state(entity, state))
        for group, items in groups.items():
            lines.append(group + ':')
            lines.extend(items or ['- none'])
        ordered = sorted(((value['depth_m'], key) for key, value in initial.items() if 'depth_m' in value))
        lines.append('DEPTH ORDER (nearest to farthest, centre depth): ' +
                     (' -> '.join(_quoted(key) for _, key in ordered) if ordered else 'unknown'))
        lines.append('COMPOSITION CHANGES:')
        changes = []
        previous = {key: _signature(value) for key, value in initial.items()}
        by_key = {entity.key: entity for entity in entities}
        last_order = tuple(key for _, key in ordered)
        for frame, states in zip(frames[1:], timeline[1:]):
            for key, value in states.items():
                signature = _signature(value)
                if signature != previous[key]:
                    changes.append(f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '
                                   + _format_state(by_key[key], value))
                    previous[key] = signature
            order = tuple(key for _, key in sorted((value['depth_m'], key)
                                                   for key, value in states.items() if 'depth_m' in value))
            if order != last_order:
                changes.append(f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '+
                               'centre depth order: ' + (' -> '.join(_quoted(key) for key in order) if order else 'unknown'))
                last_order = order
        lines.extend(changes or ['- none at rendered frame times'])
    return '\n'.join(lines)


def rendered_shot_composition(analysis, context=None):
    from .render_context import RenderContext, run_description
    context = context or RenderContext(analysis)
    return run_description(_rendered_shot_composition_steps(analysis), context.composition_state)
