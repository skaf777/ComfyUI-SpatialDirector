"""Narrative shot composition from the previs ID/depth raster, projected landmarks and camera-relative
orientation."""
from collections import OrderedDict

import numpy as np

from .orientation import orientation_lines
from .projection import CameraPose, _to_camera, project_entity
from .render import (WIDTH, HEIGHT, Mesh, _append_box, _floor_layer, _rasterize)
from .rendered_composition import _quoted, _region, _screen_bounds, _time


def _landmark_mesh(entity):
    out = ([], [], [])
    _append_box(out, entity.center, entity.right, entity.forward,
                tuple(2 * value for value in entity.half), (0, 0, 0))
    mesh = Mesh(out[0], out[1], out[2], [0] * len(out[1]))
    # Rasterize the far-facing box surface to exclude objects inside/in front of the volume.
    mesh.normals = -mesh.normals
    return mesh


def _buffers(pose, mesh, background, floor=True):
    if floor:
        image, depth = _floor_layer(pose, WIDTH, HEIGHT, background)
    else:
        image = background.copy()
        depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
    ids = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
    normals = np.zeros((HEIGHT, WIDTH, 3), dtype=np.float32)
    _rasterize(image, depth, ids, normals, pose, mesh, WIDTH, HEIGHT)
    return ids, depth


def _label(entity):
    return _quoted(entity.name) + ' [' + _quoted(entity.key) + ']'


def _details(entity):
    details = ''
    if entity.picture:
        details += '; picture ' + _quoted(entity.picture)
    if entity.description:
        details += '; description ' + _quoted(entity.description)
    return details


def _shot_state(frame, entities, physical, mesh, landmarks, background, buffers=None):
    pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
    ids, depth = _buffers(pose, mesh, background) if buffers is None else buffers
    values = {}
    for index, entity in enumerate(physical):
        mask = ids == index + 1
        if not mask.any():
            continue
        bounds = _screen_bounds(mask)
        values[entity.key] = {'region': _region(bounds),
                              'x': (bounds[0] + bounds[2]) / 2,
                              'depth': _to_camera(pose, entity.center)[2]}
    through = set()
    for entity, shape in landmarks:
        projection = project_entity(pose, entity, WIDTH / HEIGHT)
        if projection['state'] != 'visible':
            continue
        bbox = projection['bbox']
        values[entity.key] = {'region': projection['region'],
                              'x': (bbox[0] + bbox[2]) / 2,
                              'depth': _to_camera(pose, entity.center)[2]}
        area, far_depth = _buffers(pose, shape, background, floor=False)
        behind = (area != 0) & (ids != 0) & (depth < far_depth - 1e-6)
        for label in np.unique(ids[behind]):
            through.add((physical[int(label) - 1].key, entity.key))
    relations = set()
    characters = [e for e in physical if e.is_character and e.key in values]
    for entity in entities:
        if entity.key not in values:
            continue
        for character in characters:
            if character is entity:
                continue
            item, person = values[entity.key], values[character.key]
            difference = item['depth'] - person['depth']
            if abs(difference) > 1e-9:
                relations.add((entity.key, 'in front of' if difference < 0 else 'behind', character.key))
            xdifference = item['x'] - person['x']
            if abs(xdifference) > 1e-9:
                relations.add((entity.key, 'left of' if xdifference < 0 else 'right of', character.key))
    return values, through, relations


def _shot_composition_description_steps(analysis):
    entities = analysis['entities']
    if len({e.key for e in entities}) != len(entities):
        return 'Composition unavailable: object IDs are not unique.'
    by_id = {entity.key: entity for entity in entities}
    lines = []
    for view in analysis['shots']:
        shot, frames = view['shot'], view['frames']
        lines.extend([f'SHOT {shot.shot_id} | {_time(shot.start_s)}–{_time(shot.end_s)}'])
        if not view['evaluated'] or not frames or frames[0]['position'] is None:
            lines.extend(['Composition unavailable for this shot.', ''])
            continue
        cache = OrderedDict()
        timeline = []
        for frame in frames:
            pose = (frame['position'], frame['target'], frame['fov_y_deg'])
            if pose not in cache:
                cache[pose] = yield frame
                if len(cache) > 256:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(pose)
            timeline.append(cache[pose])
        values, through, relations = timeline[0]
        lines.append('At ' + _time(frames[0]['time_s']) + ':')
        for key in values:
            entity = by_id[key]
            suffix = 'is an in-frame spatial landmark' if entity.kind in ('opening', 'placeholder') else 'is visible'
            lines.append('- ' + _label(entity) + ' ' + suffix + ' in the ' + values[key]['region'] +
                         ' of the frame' + _details(entity) + '.')
        for left, relation, right in sorted(relations):
            lines.append('- ' + _label(by_id[left]) + ' is ' + relation + ' ' + _label(by_id[right]) +
                         (' in the frame.' if relation in ('left of', 'right of') else ' in camera depth.'))
        for obj, landmark in sorted(through):
            lines.append('- ' + _label(by_id[obj]) + ' is visible through the projected area of ' + _label(by_id[landmark]) + '.')
        if not values:
            lines.append('- No registered object or spatial landmark is in view.')
        previous_values, previous_through, previous_relations = values, through, relations
        for frame, (values, through, relations) in zip(frames[1:], timeline[1:]):
            events = []
            for key in sorted(previous_values.keys() - values.keys()):
                entity = by_id[key]
                events.append(_label(entity) + (' leaves the frame.' if entity.kind in ('opening', 'placeholder')
                                                else ' is no longer visible.'))
            for key in sorted(values.keys() - previous_values.keys()):
                entity = by_id[key]
                events.append(_label(entity) + (' enters the frame' if entity.kind in ('opening', 'placeholder')
                                                else ' becomes visible') + ' in the ' + values[key]['region'] + _details(entity) + '.')
            for key in sorted(values.keys() & previous_values.keys()):
                if values[key]['region'] != previous_values[key]['region']:
                    events.append(_label(by_id[key]) + ' moves to the ' + values[key]['region'] + ' of the frame.')
            for obj, landmark in sorted(through - previous_through):
                events.append(_label(by_id[obj]) + ' becomes visible through the projected area of ' + _label(by_id[landmark]) + '.')
            for obj, landmark in sorted(previous_through - through):
                events.append(_label(by_id[obj]) + ' is no longer visible through the projected area of ' + _label(by_id[landmark]) + '.')
            for left, relation, right in sorted(relations - previous_relations):
                events.append(_label(by_id[left]) + ' is now ' + relation + ' ' + _label(by_id[right]) +
                              (' in the frame.' if relation in ('left of', 'right of') else ' in camera depth.'))
            for left, relation, right in sorted(previous_relations - relations):
                if left in values and right in values and not any(r[0] == left and r[2] == right and
                    ((r[1] in ('left of', 'right of')) == (relation in ('left of', 'right of'))) for r in relations):
                    events.append(_label(by_id[left]) + ' is no longer ' + relation + ' ' + _label(by_id[right]) +
                                  (' in the frame.' if relation in ('left of', 'right of') else ' in camera depth.'))
            if events:
                lines.append('At ' + _time(frame['time_s']) + ':')
                lines.extend('- ' + event for event in events)
            previous_values, previous_through, previous_relations = values, through, relations
        lines.append('')
        lines.extend(orientation_lines(view, entities, timeline))
        lines.append('')
    return '\n'.join(lines).rstrip()


def shot_composition_description(analysis, context=None):
    from .render_context import RenderContext, run_description
    context = context or RenderContext(analysis)
    return run_description(_shot_composition_description_steps(analysis), context.shot_state)
