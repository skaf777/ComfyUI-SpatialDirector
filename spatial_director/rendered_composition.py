"""Deterministic shot composition from the same z-buffered geometry as the previs."""
import json
from collections import OrderedDict
import math
import threading
import numpy as np

from .projection import pose_from_frame, _band, _view_angle, project_entity
from .render import (WIDTH, HEIGHT, Mesh, _background, _render_id_depth_buffers, build_mesh,
                     uses_visual_proxy, visual_proxy_masks)
from .scene_projection import _visibility, _registered
from .projection import _entity
from .screen_geometry import opening, body_coverage, rays
from .text_numbers import metre_range as _metre_range, metres as _metres, percent as _percent
from .unified_spatial_facts import frame_depth_measurements, screen_region, surface_depth_pairs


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
    return _render_id_depth_buffers(pose, mesh, WIDTH, HEIGHT, background)[0]


class IsolatedMaskCache:
    """One camera pose worth of isolated ID masks for static scene entities.

    The isolated mask of a non-character entity depends only on the camera pose and that
    entity's own geometry. When a static camera watches moving characters, every frame has
    the same pose but a different full ID buffer; caching the static masks removes the
    repeated per-entity rasters without touching the per-frame full buffer or the masks of
    moving characters. The cache is replaced whenever the pose changes, so a moving camera
    keeps the previous cost and memory stays bounded to a single pose.
    """

    __slots__ = ("pose", "masks", "lock")

    def __init__(self):
        self.pose = None
        self.masks = {}
        self.lock = threading.Lock()

    def get(self, pose_key, key, compute):
        with self.lock:
            if pose_key != self.pose:
                self.pose = pose_key
                self.masks = {}
            if key not in self.masks:
                self.masks[key] = compute()
            return self.masks[key]

    def clear(self):
        self.pose = None
        self.masks = {}


def _screen_bounds(mask):
    y, x = np.nonzero(mask)
    return [round(float(x.min()) / WIDTH, 3), round(float(y.min()) / HEIGHT, 3),
            round((float(x.max()) + 1) / WIDTH, 3), round((float(y.max()) + 1) / HEIGHT, 3)]


def _coverage(mask):
    bounds = _screen_bounds(mask)
    return {'screen_bounds': bounds,
            # Keep sub-display precision so a nonzero area is not stored as zero.
            'visible_width_pct': round(100 * (bounds[2] - bounds[0]), 3),
            'visible_height_pct': round(100 * (bounds[3] - bounds[1]), 3),
            'visible_frame_area_pct': round(100 * int(mask.sum()) / mask.size, 4),
            'frame_edges': [name for name, touched in (
                ('left', mask[:, 0].any()), ('right', mask[:, -1].any()),
                ('top', mask[0, :].any()), ('bottom', mask[-1, :].any())) if touched]}


def _region(bounds):
    """Frame-third region, measured by the shared screen-region fact."""
    return screen_region(bounds).value


def _frame_state(frame, entities, physical, full, pieces, background, aspect, buffers=None,
                 isolated_cache=None, report_object_occlusion=True, peripheral_status=None, depth_facts=None):
    pose = pose_from_frame(frame)
    pose_key = (frame['position'], frame['target'], frame['fov_y_deg'])
    if buffers is None:
        ids, depth_buffer = _render_id_depth_buffers(pose, full, WIDTH, HEIGHT, background)
    else:
        ids, depth_buffer = buffers
    if depth_facts is None:
        depth_facts = frame_depth_measurements(pose, physical, (ids, depth_buffer), f'frame {frame["frame_index"]}')
    direction = rays(pose) if any(e.is_character or e.kind in ('placeholder', 'opening') for e in entities) else None
    state = {}
    for index, entity in enumerate(physical):
        projection = project_entity(pose, entity, aspect)
        rendered = ids == index + 1
        count = int(rendered.sum())
        yaw = math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360 if entity.is_character else None
        if projection['state'] != 'visible' and not count:
            state[entity.key] = {'status': projection['state']}
            if entity.is_character:
                state[entity.key]['world_facing'] = yaw
            continue
        if uses_visual_proxy(entity):
            isolated, proxy_visible = visual_proxy_masks(pose, entity, WIDTH, HEIGHT, background,
                                                         depth_buffer, ids, index + 1)
            # CUSTOM components may extend outside the reference bounds. Their real ID pixels remain visible.
            isolated |= rendered
            proxy_visible |= rendered
            total, visible_count = int(isolated.sum()), int(proxy_visible.sum())
            blocked = isolated & ~proxy_visible
            status = ('fully_occluded' if not visible_count and total else
                      'partly_occluded' if visible_count and blocked.any() else
                      'visible' if visible_count else 'projected_but_unresolved_at_render_resolution')
            if peripheral_status is not None:
                peripheral_status[entity.key] = status
            bounds_mask = proxy_visible if visible_count else isolated
            bounds = (_screen_bounds(bounds_mask) if bounds_mask.any() else
                      [round(max(0., min(1., x)), 3) for x in projection['bbox']])
            depth = depth_facts[entity.key].value['centre_m']
            info = {'status': status, 'raster_visible': bool(count), 'camera_visible': bool(visible_count),
                    'visibility_basis': 'approximate bounds proxy depth-tested against physical geometry',
                    'bounds': bounds, 'bounds_type': 'approximate-visible' if visible_count else 'approximate-projected',
                    'region': _region(bounds), 'depth_m': depth, 'band': _band(depth)}
            if report_object_occlusion:
                blockers = sorted({int(value) - 1 for value in np.unique(ids[blocked]) if value > 0 and value != index + 1})
                info.update(visible_pixels=visible_count, projected_pixels=total,
                            occluders=[physical[i].key for i in blockers], occluded_by_floor=bool((blocked & (ids == 0)).any()))
            if visible_count:
                info.update(_coverage(proxy_visible))
                if total:
                    info['visible_fraction_pct'] = round(100 * visible_count / total, 3)
            state[entity.key] = info
            continue
        need_isolated = not count or report_object_occlusion or entity.is_character
        isolated_depth = None
        if not need_isolated:
            isolated = None
        elif isolated_cache is not None and not entity.is_character:
            isolated = isolated_cache.get(
                pose_key, (index, entity.key),
                lambda: _id_buffer(pose, pieces[index], background) == index + 1)
        else:
            if entity.is_character:
                isolated_ids, isolated_depth = _render_id_depth_buffers(pose, pieces[index], WIDTH, HEIGHT, background)
                isolated = isolated_ids == index + 1
            else:
                isolated = _id_buffer(pose, pieces[index], background) == index + 1
        total = int(isolated.sum()) if isolated is not None else 0
        blocked = isolated & ~rendered if isolated is not None else None
        status = ('fully_occluded' if not count and total else
                  'partly_occluded' if count and blocked is not None and blocked.any() else
                  'visible' if count else 'projected_but_unresolved_at_render_resolution')
        if peripheral_status is not None and not count:
            peripheral_status[entity.key] = status
        info = {'status': status if report_object_occlusion or entity.is_character else 'in_frame',
                'raster_visible': bool(count)}
        if entity.is_character:
            info['world_facing'] = yaw
            if isolated_depth is not None:
                info['body_coverage'] = body_coverage(pose, entity, rendered, isolated, isolated_depth, direction)
        if isolated is not None and (report_object_occlusion or entity.is_character):
            blockers = sorted({int(value) - 1 for value in np.unique(ids[blocked]) if value > 0})
            info.update(visible_pixels=count, projected_pixels=total,
                        occluders=[physical[i].key for i in blockers])
            if (blocked & (ids == 0)).any():
                info['occluded_by_floor'] = True
        if count or total:
            bounds = _screen_bounds(rendered if count else isolated)
            bounds_type = 'visible' if count else 'isolated'
        else:
            bounds = [round(max(0., min(1., x)), 3) for x in projection['bbox']]
            bounds_type = 'approximate-projected'
        depth = depth_facts[entity.key].value['centre_m']
        info.update(bounds=bounds, bounds_type=bounds_type,
                    region=_region(bounds), depth_m=depth, band=_band(depth))
        if count:
            info.update(_coverage(rendered))
            if total:
                info['visible_fraction_pct'] = round(100 * count / total, 3)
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
        state[entity.key] = {'status': 'in_frame', 'bounds': bounds, 'region': projection['region'],
                             'depth_m': depth, 'band': _band(depth)}
        measurement = opening(pose, entity, ids, depth_buffer, physical, direction)
        if measurement is not None:
            state[entity.key]['opening_coverage'] = measurement
        if report_object_occlusion and entity.kind == 'placeholder':
            # Box-face samples can all hit a character even when the sides
            # of the plane are clear. A sub-pixel plane remains unconfirmed.
            state[entity.key]['reference_visibility'] = (measurement or {}).get('reference_visibility', 'unknown')
            state[entity.key]['occluders'] = (measurement or {}).get('occluders', [])
        elif report_object_occlusion:
            visibility = _visibility(pose, entity, entities, aspect)
            state[entity.key]['reference_visibility'] = visibility['state']
            state[entity.key]['occluders'] = [o['id'] for o in visibility['occluders']]
    for entity in entities:
        if entity.key not in state:
            # A rigid subject absent from the take has no mesh, so nothing above reported it.
            state[entity.key] = {'status': 'not present in the take'}
            if entity.is_character:
                state[entity.key]['world_facing'] = math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360
    return state


def _signature(value):
    # Categories change immediately; movement changes are quantized to avoid per-frame repetition.
    return (value.get('status'), value.get('region'), value.get('band'), tuple(value.get('surface_depth_zones', ())),
            value.get('reference_visibility'), tuple(value.get('occluders', ())),
            value.get('occluded_by_floor', False),
            tuple(round(x * 10) for x in value.get('bounds', ())),
            round(value.get('depth_m', 0) * 2),
            round(value.get('world_facing', 0), 1),
            round(value.get('view_angle_deg', 0) / 15),
            round(value.get('visible_pixels', 0) / max(value.get('projected_pixels', 1), 1) * 10),
            tuple(value.get('body_coverage', {}).items()),
            tuple(round(x * 10) for x in value.get('opening_coverage', {}).get('bounds', ())),
            tuple(value.get('opening_coverage', {}).get('observed', {})),
            round(value.get('visible_frame_area_pct', 0) / 5))


def _time(time):
    milliseconds = round(time * 1000)
    return f'{milliseconds // 60000:02d}:{(milliseconds // 1000) % 60:02d}.{milliseconds % 1000:03d}'


def _quoted(value):
    return json.dumps(value, ensure_ascii=False)


def _format_state(entity, state, labels=None):
    name = entity.label or entity.name or entity.key
    label = f'{_quoted(name)} [kind={entity.kind}]'
    if entity.description:
        label += f'; description={_quoted(entity.description)}'
    if entity.picture:
        label += f'; picture={_quoted(entity.picture)}'
    label += f'; {state["status"]}'
    if state.get('visibility_basis'):
        label += '; visibility=' + state['visibility_basis']
    if 'bounds' in state:
        label += (f'; screen={state["region"]} {state.get("bounds_type", "projected")}-bbox={state["bounds"]}; '
                  f'camera-depth={_metres(state["depth_m"])} (geometric centre; centre band {state["band"]})')
    measurement = state.get('surface_depth_measurement')
    if measurement and measurement['visible_surface']:
        surface = measurement['visible_surface']
        label += (f'; raster-visible camera-Z={_metre_range(surface["near_m"], surface["far_m"])} '
                  f'(median {_metres(surface["median_m"])}; zones {", ".join(state["surface_depth_zones"])})')
    if entity.is_character:
        yaw = state['world_facing']
        label += f'; world-facing={yaw:.1f}deg'
        if 'visible_height_fraction' in state:
            label += (f'; view-angle={state["view_angle_deg"]:.1f}deg '
                      f'(0=front, 180=back); visible-height={state["visible_height_fraction"]:.3f} frame')
    if 'visible_frame_area_pct' in state:
        label += (f'; visible_width_pct={_percent(state["visible_width_pct"], 1)}; '
                  f'visible_height_pct={_percent(state["visible_height_pct"], 1)}; '
                  f'visible_frame_area_pct={_percent(state["visible_frame_area_pct"], 2)}; '
                  f'frame_edges={state["frame_edges"]}')
        if 'visible_fraction_pct' in state:
            label += f'; visible_fraction_pct={_percent(state["visible_fraction_pct"], 1)} (of in-frame isolated projection)'
    if 'opening_coverage' in state:
        item = state['opening_coverage']
        observed = {((labels.get(key, key) if labels else key)): value
                    for key, value in item['observed'].items()}
        label += (f'; approximate rectangular proxy plane: unclipped_bounds={item["unclipped_bounds"]}; '
                  f'screen_bounds={item["bounds"]}; width={_percent(item["visible_width_pct"], 1)}; '
                  f'height={_percent(item["visible_height_pct"], 1)}; '
                  f'area={_percent(item["visible_frame_area_pct"], 2)}; '
                  f'frame_edges={item["frame_edges"]}; observed entities and camera-depth behind plane in m={observed}')
    if 'body_coverage' in state:
        label += '; approximate mannequin body coverage: ' + ', '.join(
            f'{name}={status}' for name, status in state['body_coverage'].items())
    if 'projected_pixels' in state:
        label += f'; {"approximate proxy pixels" if state.get("visibility_basis") else "pixels"}={state["visible_pixels"]}/{state["projected_pixels"]} visible'
    if 'reference_visibility' in state:
        method = 'plane depth test' if entity.kind == 'placeholder' else 'bounds and mesh-ray sampling'
        label += f'; reference-visibility={state["reference_visibility"]} ({method})'
    if state.get('occluders'):
        names = [labels.get(key, key) if labels else key for key in state['occluders']]
        label += '; occluded by ' + ', '.join(_quoted(value) for value in names)
    if state.get('occluded_by_floor'):
        label += '; occluded by rendered floor'
    return label


def _state_delta(previous, current):
    """Lossless recursive changes from the last emitted state, including removed keys."""
    delta = {}
    removed = sorted(previous.keys() - current.keys())
    if removed:
        delta['$remove'] = removed
    for key, value in current.items():
        if key not in previous:
            delta[key] = value
        elif isinstance(value, dict) and isinstance(previous[key], dict):
            child = _state_delta(previous[key], value)
            if child:
                delta[key] = child
        elif value != previous[key]:
            delta[key] = value
    return delta


def _format_delta(entity, previous, current, labels=None):
    delta = _state_delta(previous, current)
    facing = (f"; world-facing={current['world_facing']:.1f}deg"
              if 'world_facing' in delta else '')
    return (_quoted(entity.label or entity.name or entity.key) + facing + '; changes=' +
            json.dumps(delta, ensure_ascii=False, separators=(',', ':')))


def _state_in_view(entity, state, report_object_occlusion, strict_visibility=False):
    if entity.is_character or entity.kind in ('placeholder', 'opening'):
        return True
    if strict_visibility:
        return state.get('camera_visible', state.get('raster_visible', False))
    return 'bounds' in state


def _join_zones(zones):
    zones = list(zones)
    if len(zones) < 2:
        return zones[0] if zones else ''
    return ', '.join(zones[:-1]) + ' and ' + zones[-1]


def _depth_comparison_text(fact, labels=None):
    value = fact.value

    def name(key):
        return labels.get(key, key) if labels else key

    parts = [f'{_quoted(name(a))} nearer than {_quoted(name(b))}' for a, b in value['nearer_farther']]
    parts.extend(f'{_quoted(name(a))} and {_quoted(name(b))} depth ranges overlap'
                 for a, b in value['overlapping_ranges'])
    if value['unconfirmed']:
        parts.append('no raster-confirmed surface depth: ' +
                     ', '.join(_quoted(name(key)) for key in value['unconfirmed']))
    return '; '.join(parts) if parts else 'unknown'


def _rendered_shot_composition_steps(analysis, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True, compact_camera=False):
    entities = analysis['entities']
    if report_object_occlusion:
        method = ('Method: physical visibility uses the 640x360 previs mesh, back-face culling and depth buffer; '
                  'pixel counts compare the complete scene against each object rendered alone. '
                  'Surface depth comparisons use disjoint ID-confirmed camera-Z ranges; overlapping ranges have no total order. '
                  'Landmark visibility is sampled and does not represent a physical surface. '
                  'Values and changes are sampled at rendered frame times.')
    else:
        method = ('Method: object occlusion statistics are suppressed. Screen bounds use the scene ID buffer, '
                  'or the isolated render when no pixels are visible; unresolved projections are approximate. Character visibility '
                  'uses the 640x360 previs mesh, back-face culling and depth buffer. Surface depth comparisons use '
                  'disjoint ID-confirmed camera-Z ranges; overlapping ranges have no total order. '
                  'Values and changes are sampled at rendered frame times.')
    if strict_visibility:
        method += ' Strict visibility uses scene ID-buffer pixels for physical surfaces and approximate bounds proxies depth-tested against physical geometry for OPEN and CUSTOM objects.'
    method += (' An entity whose visible surface spans several depth bands is listed once with its span. '
               'Composition changes are patches to the last emitted entity state: dictionaries merge recursively, '
               '$remove deletes keys; unchanged fields retain their values. Anatomical regions are approximate mannequin bands; '
               'opening_coverage is an approximate rectangular proxy plane.')
    lines = [method]
    ids = [e.key for e in entities]
    if len(set(ids)) != len(ids):
        return '\n'.join(lines + ['Unavailable: duplicate object IDs in Blocking Map.'])
    labels = {entity.key: (entity.label or entity.name or entity.key) for entity in entities}
    registry = analysis.get('entity_registry')
    unresolved = [(kind, item, key) for kind, item, key in _registered(analysis['scene'])
                  if _entity(item, kind, []) is None]
    if unresolved:
        lines.append('UNRESOLVED MAP ENTRIES:')
        for kind, item, key in unresolved:
            name = registry.label(key) if registry is not None else item.get('name')
            lines.append('- id=' + _quoted(key) + '; name=' + _quoted(name) +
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
        if compact_camera:
            lines.append('- Exact camera keyframes are listed once in RENDERED EDIT JSON for this shot.')
        else:
            for key in shot.keyframes:
                lines.append(f'- {_time(key.time_s)} position={list(key.position_m)}m '
                             f'look_at={list(key.look_at_m)}m fov_y={key.fov_y_deg:.2f}deg')
        lines.append('- Between keyframes, position, aim and FOV interpolate linearly; held outside keyframes.')
        cache = OrderedDict()
        timeline = []
        for frame in frames:
            key = (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))
            if key not in cache:
                cache[key] = yield frame
                if len(cache) > 256:
                    cache.popitem(last=False)
            else:
                cache.move_to_end(key)
            timeline.append(cache[key])
        initial = timeline[0]
        by_key = {entity.key: entity for entity in entities}
        groups = {'CHARACTERS': [], 'SPANS MULTIPLE DEPTH ZONES': [], 'FOREGROUND': [], 'MIDGROUND': [],
                  'BACKGROUND': [], 'UNCONFIRMED SURFACE DEPTH': [], 'SPATIAL LANDMARKS': [], 'NOT VISIBLE': []}
        for entity in entities:
            state = initial[entity.key]
            if entity.kind in ('placeholder', 'opening'):
                group = 'SPATIAL LANDMARKS' if state['status'] == 'in_frame' else 'NOT VISIBLE'
            elif entity.is_character:
                group = 'CHARACTERS' if state['status'] in ('visible', 'partly_occluded') else 'NOT VISIBLE'
            else:
                if not _state_in_view(entity, state, report_object_occlusion, strict_visibility):
                    if not full_spatial_context and 'bounds' not in state:
                        continue
                    group = 'NOT VISIBLE'
                else:
                    zones = state.get('surface_depth_zones') or ()
                    if len(zones) > 1:
                        # One entity, one entry: state the span instead of repeating every
                        # measurement in each depth group.
                        groups['SPANS MULTIPLE DEPTH ZONES'].append(
                            '- ' + _format_state(entity, state, labels) + f'; spans {_join_zones(zones)}')
                        continue
                    if zones:
                        groups[zones[0].upper()].append('- ' + _format_state(entity, state, labels))
                        continue
                    group = 'UNCONFIRMED SURFACE DEPTH'
            display_state = state
            if strict_visibility and group == 'NOT VISIBLE' and 'bounds' in state and not report_object_occlusion:
                display_state = {**state, 'status': 'not_visible'}
            groups[group].append('- ' + _format_state(entity, display_state, labels))
        for group, items in groups.items():
            if group == 'SPANS MULTIPLE DEPTH ZONES' and not items:
                continue
            lines.append(group + ':')
            lines.extend(items or ['- none'])
        visible_keys = [key for key, value in initial.items() if 'bounds' in value and
                        _state_in_view(by_key[key], value, report_object_occlusion, strict_visibility)]
        depth_fact = surface_depth_pairs(initial, visible_keys, f'frame {frames[0]["frame_index"]}')
        lines.append('DEPTH ORDER (visible surface camera-Z ranges): ' + _depth_comparison_text(depth_fact, labels))
        lines.append('COMPOSITION CHANGES:')
        changes = []
        previous = {key: _signature(value) for key, value in initial.items()}
        emitted = dict(initial)
        previous_view = {entity.key: _state_in_view(entity, initial[entity.key], report_object_occlusion, strict_visibility)
                         for entity in entities}
        last_order = depth_fact.value
        for frame, states in zip(frames[1:], timeline[1:]):
            for entity in entities:
                key = entity.key
                value = states[key]
                signature = _signature(value)
                in_view = _state_in_view(entity, value, report_object_occlusion, strict_visibility)
                if entity.is_character or entity.kind in ('placeholder', 'opening'):
                    if signature != previous[key]:
                        changes.append(f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '
                                       + _format_delta(entity, emitted[key], value, labels))
                        emitted[key] = value
                elif in_view and not previous_view[key]:
                    changes.append(f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '
                                   + _format_state(entity, value, labels))
                    emitted[key] = value
                elif not in_view and previous_view[key]:
                    prefix = f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '
                    if strict_visibility and report_object_occlusion and 'bounds' in value:
                        changes.append(prefix + _format_delta(entity, emitted[key], value, labels))
                        emitted[key] = value
                    else:
                        changes.append(prefix + _quoted(entity.label or entity.name or key) + ' ' +
                                       ('is no longer visible.' if strict_visibility else 'leaves the camera field of view.'))
                elif in_view and signature != previous[key]:
                    changes.append(f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '
                                   + _format_delta(entity, emitted[key], value, labels))
                    emitted[key] = value
                previous[key] = signature
                previous_view[key] = in_view
            visible_keys = [key for key, value in states.items() if 'bounds' in value and
                            _state_in_view(by_key[key], value, report_object_occlusion, strict_visibility)]
            depth_fact = surface_depth_pairs(states, visible_keys, f'frame {frame["frame_index"]}')
            if depth_fact.value != last_order:
                changes.append(f'- {_time(frame["time_s"])} frame={frame["frame_index"]}: '+
                               'visible surface depth comparisons: ' + _depth_comparison_text(depth_fact, labels))
                last_order = depth_fact.value
        lines.extend(changes or ['- none at rendered frame times'])
    return '\n'.join(lines)


def rendered_shot_composition(analysis, context=None, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
    from .render_context import RenderContext, run_description
    context = context or RenderContext(analysis)
    context.report_object_occlusion = report_object_occlusion
    return run_description(_rendered_shot_composition_steps(analysis, report_object_occlusion, full_spatial_context, strict_visibility),
                           context.composition_state)
