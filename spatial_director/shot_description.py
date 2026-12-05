"""Narrative shot composition from the previs ID/depth raster, projected landmarks and camera-relative
orientation."""
from collections import OrderedDict

import numpy as np

from .orientation import orientation_lines
from .projection import pose_from_frame, project_entity
from .render import (WIDTH, HEIGHT, Mesh, _append_box, _render_id_depth_buffers)
from .rendered_composition import _quoted, _time


def _landmark_mesh(entity):
    out = ([], [], [])
    _append_box(out, entity.center, entity.right, entity.forward,
                tuple(2 * value for value in entity.half), (0, 0, 0))
    mesh = Mesh(out[0], out[1], out[2], [0] * len(out[1]))
    # Rasterize the far-facing box surface to exclude objects inside/in front of the volume.
    mesh.normals = -mesh.normals
    return mesh


def _buffers(pose, mesh, background, floor=True):
    return _render_id_depth_buffers(pose, mesh, WIDTH, HEIGHT, background, floor=floor)


def _label(entity):
    return _quoted(entity.name) + ' [' + _quoted(entity.key) + ']'


def _details(entity):
    details = ''
    if entity.picture:
        details += '; picture ' + _quoted(entity.picture)
    if entity.description:
        details += '; description ' + _quoted(entity.description)
    return details


def _shot_state(frame, entities, physical, mesh, landmarks, background, buffers=None,
                report_object_occlusion=True, composition=None, strict_visibility=True):
    pose = pose_from_frame(frame)
    ids, depth = _buffers(pose, mesh, background) if buffers is None else buffers
    if composition is None:
        from .rendered_composition import _meshes, _frame_state
        physical, full, pieces = _meshes(entities)
        composition = _frame_state(frame, entities, physical, full, pieces, background,
                                   WIDTH / HEIGHT, (ids, depth),
                                   report_object_occlusion=report_object_occlusion)
    values = {}
    for index, entity in enumerate(physical):
        state = composition[entity.key]
        if entity.is_character:
            # The character bounds, region and depth already come from the shared frame state;
            # re-reading the ID mask here would be a second extraction of the same raster.
            if not state.get('raster_visible') or 'bounds' not in state:
                continue
            bounds = state['bounds']
            values[entity.key] = {'region': state['region'],
                                  'x': (bounds[0] + bounds[2]) / 2,
                                  'bounds': bounds,
                                  'depth': state['depth_m'],
                                  'coverage': state}
            continue
        if strict_visibility and not state.get('camera_visible', state.get('raster_visible', False)):
            continue
        if 'bounds' not in state:
            continue
        bounds = state['bounds']
        info = {'region': state['region'],
                'x': (bounds[0] + bounds[2]) / 2,
                'bounds': bounds, 'depth': state['depth_m'], 'coverage': state}
        if report_object_occlusion:
            mask = ids == index + 1
            info['visibility'] = ('visible' if state.get('camera_visible', bool(mask.any())) else 'unknown'
                                  if state['status'] == 'projected_but_unresolved_at_render_resolution'
                                  else 'fully_occluded')
        values[entity.key] = info
    through = set()
    for entity, shape in landmarks:
        projection = project_entity(pose, entity, WIDTH / HEIGHT)
        if projection['state'] != 'visible':
            continue
        bbox = projection['bbox']
        values[entity.key] = {'region': projection['region'],
                              'x': (bbox[0] + bbox[2]) / 2,
                              'depth': projection['depth']}
        coverage = composition[entity.key].get('opening_coverage')
        if coverage:
            values[entity.key]['coverage'] = coverage
            for key in coverage['observed']:
                through.add((key, entity.key))
    # The former third component contained centre-vs-box guesses, but no report
    # consumed them. Keep the tuple shape for callers without computing those claims.
    return values, through, set()


def _shot_composition_description_steps(analysis, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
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
            pose = (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))
            if pose not in cache:
                cache[pose] = yield frame
                if len(cache) > 256:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(pose)
            timeline.append(cache[pose])
        values, through, _ = timeline[0]
        lines.append('At ' + _time(frames[0]['time_s']) + ':')
        for key in values:
            entity = by_id[key]
            if entity.kind in ('opening', 'placeholder'):
                suffix = 'is an in-frame spatial landmark'
            elif entity.is_character:
                suffix = 'is visible'
            elif strict_visibility:
                suffix = 'is visible'
            elif report_object_occlusion:
                suffix = ('is visible' if values[key].get('visibility') != 'fully_occluded'
                          else 'is in the camera field of view but fully occluded')
            else:
                suffix = 'is in the camera field of view'
            coverage = values[key].get('coverage', {})
            extra = ''
            if 'body_coverage' in coverage:
                extra = '; approximate mannequin regions: ' + ', '.join(
                    name + ' ' + status for name, status in coverage['body_coverage'].items())
            if entity.kind in ('opening', 'placeholder'):
                extra += '; approximate rectangular proxy plane'
            elif coverage.get('visibility_basis'):
                extra += '; visibility is approximate, based on depth-tested object bounds'
            lines.append('- ' + _label(entity) + ' ' + suffix + ' in the ' + values[key]['region'] +
                         ' of the frame' + extra + _details(entity) + '.')
        for obj, landmark in sorted(through):
            lines.append('- ' + _label(by_id[obj]) + ' is visible through the projected area of ' + _label(by_id[landmark]) + '.')
        if not values:
            lines.append('- No registered object or spatial landmark is in view.')
        previous_values, previous_through = values, through
        for frame, (values, through, _) in zip(frames[1:], timeline[1:]):
            events = []
            for key in sorted(previous_values.keys() - values.keys()):
                entity = by_id[key]
                if entity.kind in ('opening', 'placeholder'):
                    events.append(_label(entity) + ' leaves the frame.')
                elif entity.is_character:
                    events.append(_label(entity) + ' is no longer visible.')
                elif strict_visibility:
                    events.append(_label(entity) + ' is no longer visible.')
                else:
                    events.append(_label(entity) + ' leaves the frame.')
            for key in sorted(values.keys() - previous_values.keys()):
                entity = by_id[key]
                if entity.kind in ('opening', 'placeholder'):
                    events.append(_label(entity) + ' enters the frame in the ' + values[key]['region'] + _details(entity) + '.')
                elif entity.is_character:
                    events.append(_label(entity) + ' becomes visible in the ' + values[key]['region'] + _details(entity) + '.')
                elif strict_visibility:
                    events.append(_label(entity) + ' becomes visible in the ' + values[key]['region'] +
                                  (' (approximate depth-tested bounds)' if values[key].get('coverage', {}).get('visibility_basis') else '') + _details(entity) + '.')
                else:
                    events.append(_label(entity) + ' enters the frame in the ' + values[key]['region'] + _details(entity) + '.')
            for key in sorted(values.keys() & previous_values.keys()):
                current_body = values[key].get('coverage', {}).get('body_coverage')
                previous_body = previous_values[key].get('coverage', {}).get('body_coverage')
                if current_body is not None and current_body != previous_body:
                    changes = {name: status for name, status in current_body.items()
                               if previous_body is None or previous_body.get(name) != status}
                    events.append(_label(by_id[key]) + ' approximate mannequin regions: ' + ', '.join(
                        name + ' ' + status for name, status in changes.items()) + '.')
                if values[key]['region'] != previous_values[key]['region']:
                    events.append(_label(by_id[key]) + ' screen region changes to the ' + values[key]['region'] + ' of the frame.')
            for obj, landmark in sorted(through - previous_through):
                events.append(_label(by_id[obj]) + ' becomes visible through the projected area of ' + _label(by_id[landmark]) + '.')
            for obj, landmark in sorted(previous_through - through):
                events.append(_label(by_id[obj]) + ' is no longer visible through the projected area of ' + _label(by_id[landmark]) + '.')
            if events:
                lines.append('At ' + _time(frame['time_s']) + ':')
                lines.extend('- ' + event for event in events)
            previous_values, previous_through = values, through
        lines.append('')
        lines.extend(orientation_lines(view, entities, timeline, report_object_occlusion, full_spatial_context, strict_visibility))
        lines.append('')
    return '\n'.join(lines).rstrip()


def shot_composition_description(analysis, context=None, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
    from .render_context import RenderContext, run_description
    context = context or RenderContext(analysis)
    context.report_object_occlusion = report_object_occlusion
    context.strict_visibility = strict_visibility
    return run_description(_shot_composition_description_steps(analysis, report_object_occlusion, full_spatial_context, strict_visibility),
                           context.shot_state)
