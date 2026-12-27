"""Typed measurements of resolved geometry, independent of text and rendering.

Measurements retain their coordinate system, evidence and sampled time scope.
"""

import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any
import numpy as np

from .spatial_relationships import (body_surface_relation, footprint_axes, footprint_side, local_station,
                                    nearest_footprint_point, ray_distance, segment_crosses_footprint,
                                    clip_segment_to_frame, project_worktop_axis,
                                    axis_relation, overlap_fraction_of, rect_distance_xz, screen_relationship,
                                    visible_surface_depth, xz)
from .projection import (DEPTH_BANDS, HIT_EPSILON, NEAR_CLIP, _band, _corners, _ray_box,
                         _ray_opaque, _region, _screen, _sub, _to_camera, character_samples, pose_from_frame)


@dataclass(frozen=True)
class SpatialFact:
    participants: tuple[str, ...]
    anchors: tuple[str, ...]
    coordinate_frame: str
    relation: str
    measurement: str
    geometry_basis: str
    value: Any
    units: str
    time_scope: str
    source: str = 'geometry_bounds'
    uncertainty: str | None = None


class SpatialFactStore:
    """Share immutable measurements while retaining frame membership separately.

    ``samples`` holds the expensive per-pose raster measurements. ``memo`` holds any other
    fact resolved through :func:`resolve`, so repeated world, architecture, staging or screen
    relations are measured once per execution and reused by every serializer. Frame membership
    is stored apart from the measurements: a pose reused by several frame times never implies
    that the frames are the same interval.
    """

    def __init__(self):
        self.samples = {}
        self.frames = {}
        self.memo = {}

    def record(self, pose, frame_index, depth_facts, visible_centres):
        self.samples[pose] = {'depth': depth_facts, 'visible_centre': visible_centres}
        self.frames[frame_index] = pose

    def record_facts(self, pose, frame_index, facts):
        """Attach additional named facts to an already measured pose."""
        sample = self.samples.setdefault(pose, {'depth': {}, 'visible_centre': {}})
        sample.setdefault('facts', {}).update(facts)
        self.frames[frame_index] = pose

    def bind(self, frame_index, pose):
        if pose in self.samples:
            self.frames[frame_index] = pose

    def for_frame(self, frame_index):
        return self.samples.get(self.frames.get(frame_index), {})

    def resolve(self, key, factory):
        """Return the single fact identified by ``key``, measuring it on first use."""
        if key not in self.memo:
            self.memo[key] = factory()
        return self.memo[key]

    def remember(self, key, fact):
        self.memo[key] = fact
        return fact

    def __len__(self):
        return len(self.memo) + len(self.samples)


_ACTIVE_STORE = contextvars.ContextVar('spatial_fact_store', default=None)


@contextmanager
def facts_scope(store):
    """Route unified measurements through one store for the duration of a serialization."""
    token = _ACTIVE_STORE.set(store)
    try:
        yield store
    finally:
        _ACTIVE_STORE.reset(token)


def resolve(key, factory):
    """Resolve a fact through the active store, or measure it directly when none is active."""
    store = _ACTIVE_STORE.get()
    return factory() if store is None else store.resolve(key, factory)


def _pose_identity(pose):
    return (tuple(pose.position), tuple(pose.target), float(pose.fov_y_deg),
            round(float(pose.tan_half), 12), float(pose.distortion))


def _entity_identity(entity):
    return (entity.key, tuple(entity.center), tuple(entity.forward), tuple(entity.right), tuple(entity.half))


def _box_identity(box):
    return tuple(float(value) for value in box)


def _nearest_blockers(origin, directions, limits, others):
    """First opaque entity in front of each limit, or None. All rays are tested as one batch."""
    from .ray_engine import active_ray_session
    session = active_ray_session()
    if session is not None and session.mode != 'legacy' and directions:
        matrix, selected = session._hits_matrix(origin, directions, others, allow_cuda=False)
        if not selected:
            return [None] * len(directions)
        # The first of equal hits wins, as in the ordered scalar comparison below.
        columns = matrix.argmin(axis=1)
        return [selected[column] if matrix[row, column] < limit else None
                for row, (column, limit) in enumerate(zip(columns.tolist(), limits))]
    result = []
    for direction, nearest in zip(directions, limits):
        blocker = None
        for other in others:
            hit = _ray_opaque(origin, direction, other)
            if hit is not None and hit < nearest:
                nearest, blocker = hit, other
        result.append(blocker)
    return result


def sampled_box_visibility(pose, entity, entities, aspect, time_scope='sampled state'):
    """Existing finite box-face ray samples, kept distinct from raster evidence."""
    directions, limits = [], []
    for axis in range(3):
        other_axes = [index for index in range(3) if index != axis]
        for sign in (-1, 1):
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    local = [0.0, 0.0, 0.0]
                    local[axis] = sign * entity.half[axis]
                    local[other_axes[0]] = a * entity.half[other_axes[0]]
                    local[other_axes[1]] = b * entity.half[other_axes[1]]
                    point = (entity.center[0] + local[0] * entity.right[0] + local[2] * entity.forward[0],
                             entity.center[1] + local[1],
                             entity.center[2] + local[0] * entity.right[2] + local[2] * entity.forward[2])
                    view = _to_camera(pose, point)
                    if view[2] <= NEAR_CLIP:
                        continue
                    x, y = _screen(pose, view, aspect)
                    if not (0 <= x <= 1 and 0 <= y <= 1):
                        continue
                    direction = _sub(point, pose.position)
                    own_hit = _ray_box(pose.position, direction, entity)
                    if own_hit is None:
                        continue
                    directions.append(direction)
                    limits.append(own_hit - HIT_EPSILON)
    count = len(directions)
    others = [other for other in entities
              if other is not entity and other.kind not in ('opening', 'placeholder')]
    blocking = _nearest_blockers(pose.position, directions, limits, others)
    blocked = sum(other is not None for other in blocking)
    blockers = {(other.kind, other.key, other.label or other.name or other.key)
                for other in blocking if other is not None}
    value = {'state': ('unknown' if not count else 'fully_occluded_sampled' if count == blocked
                       else 'partly_occluded_sampled' if blocked else 'visible_sampled'),
             'samples_in_frame': count, 'samples_blocked': blocked,
             'occluders': [{'kind': kind, 'id': key, 'name': name} for kind, key, name in sorted(blockers)]}
    return SpatialFact((entity.key,), ('oriented box face samples',), 'camera and screen',
                       'sampled visibility', 'box-face ray samples', 'bounds and opaque geometry ray samples',
                       value, 'sample counts', time_scope, 'geometry_bounds' if count else 'unresolved',
                       'finite box-face samples; not an exact hidden-surface solution')


def peripheral_frustum(pose, aspect, horizontal, vertical, max_half_angle, time_scope='sampled state'):
    return resolve(('peripheral_frustum', _pose_identity(pose), round(aspect, 9), horizontal, vertical,
                    max_half_angle, time_scope),
                   lambda: _peripheral_frustum(pose, aspect, horizontal, vertical, max_half_angle, time_scope))


def _peripheral_frustum(pose, aspect, horizontal, vertical, max_half_angle, time_scope):
    def limit(tangent, extra):
        half_angle = math.degrees(math.atan(tangent * (1 + pose.distortion)))
        return math.tan(math.radians(min(max_half_angle, half_angle + max(0, min(90, float(extra))))))
    value = (limit(pose.tan_half * aspect, horizontal), limit(pose.tan_half, vertical))
    return SpatialFact(('camera',), ('camera projection and configured angular limits',), 'camera space',
                       'peripheral frustum', 'horizontal and vertical tangent limits',
                       'calibrated camera projection and user limits', value, 'unitless', time_scope, 'geometry_bounds')


def peripheral_character_samples(pose, character, entities, left_limit, right_limit, vertical_limit,
                                 peripheral_only=False, aspect=16/9, enabled_edges=(True, True, True),
                                 time_scope='sampled state'):
    points = []
    for point in character_samples(character):
        x, y, z = _to_camera(pose, point)
        if z <= NEAR_CLIP or not (-left_limit <= x / z <= right_limit and abs(y / z) <= vertical_limit):
            continue
        sx, sy = _screen(pose, (x, y, z), aspect)
        if ((sx < 0 and not enabled_edges[0]) or (sx > 1 and not enabled_edges[1])
                or ((sy < 0 or sy > 1) and not enabled_edges[2])):
            continue
        if peripheral_only and 0 <= sx <= 1 and 0 <= sy <= 1:
            continue
        points.append(point)
    blocked = 0
    if points:
        from .ray_engine import active_ray_session
        session = active_ray_session()
        if session is not None and session.mode != 'legacy':
            directions = [_sub(point, pose.position) for point in points]
            blocked = int(np.count_nonzero(session.blocked_batch(pose.position, directions, entities,
                                                                 exclude_key=character.key)))
            session.performance.count('PERIPHERAL_RAYS', len(points))
        else:
            for point in points:
                direction = _sub(point, pose.position)
                if any((hit is not None and hit < 1.0 - HIT_EPSILON)
                       for other in entities if other.key != character.key
                       for hit in [_ray_opaque(pose.position, direction, other)]):
                    blocked += 1
    return SpatialFact((character.key, 'camera'), ('sampled character body points', 'camera and opaque geometry'),
                       'camera and screen', 'peripheral character samples', 'sampled frustum and ray visibility',
                       'character samples and opaque geometry rays', {'samples': len(points), 'blocked': blocked},
                       'sample counts', time_scope, 'geometry_bounds' if points else 'unresolved',
                       'sampled body points; a sample-free result is unresolved, not proof of absence')


def visible_wall_bounds(entity, pose, ids, depth, label, time_scope='sampled state', buffer_key=None):
    """Visible wall pixels. The buffer key is required whenever the same pose can have several
    ID buffers, for example a static camera watching moving characters."""
    return resolve(('visible_wall_bounds', _pose_identity(pose), _entity_identity(entity), int(label),
                    time_scope, buffer_key),
                   lambda: _visible_wall_bounds(entity, pose, ids, depth, label, time_scope))


def _visible_wall_bounds(entity, pose, ids, depth, label, time_scope):
    ys, xs = np.nonzero((ids == label) & (depth > 0))
    if not len(xs):
        return None
    from .render import WIDTH, HEIGHT, _warp_indices
    iw, ih, sy, sx = _warp_indices(WIDTH, HEIGHT, pose.distortion)
    x = ((sx[ys, xs] + .5) * 2 / iw - 1) * (iw / ih) * pose.tan_half * ih / HEIGHT
    y = (1 - (sy[ys, xs] + .5) * 2 / ih) * pose.tan_half * ih / HEIGHT
    z = 1.0 / depth[ys, xs].astype(np.float64)
    world = (np.asarray(pose.position) + z[:, None] *
             (np.asarray(pose.forward) + x[:, None] * np.asarray(pose.right) + y[:, None] * np.asarray(pose.up)))
    offset = world - np.asarray(entity.center)
    horizontal_axis = entity.right if entity.half[0] >= entity.half[2] else entity.forward
    horizontal, vertical = offset @ np.asarray(horizontal_axis), offset[:, 1]
    value = {'horizontal_m': [float(horizontal.min()), float(horizontal.max())],
             'vertical_m': [float(vertical.min()), float(vertical.max())],
             'origin': 'wall box centre; horizontal along longer local horizontal axis, vertical +Y',
             'method': 'visible ID-buffer pixels, inverse-depth and calibrated raster rays; bounds may include gaps'}
    return SpatialFact((entity.key,), ('visible ID pixels', 'wall box centre'), 'wall local horizontal and world Y',
                       'visible wall bounds', 'inverse-depth raster rays', 'ID/depth buffer',
                       value, 'm', time_scope, 'raster_confirmed',
                       'raster-confirmed pixels; bounds may include hidden gaps')


def bounding_depth(pose, entity, time_scope):
    return resolve(('bounding_depth', _pose_identity(pose), _entity_identity(entity), time_scope),
                   lambda: _bounding_depth(pose, entity, time_scope))


def _bounding_depth(pose, entity, time_scope):
    centre = _to_camera(pose, entity.center)[2]
    depths = [_to_camera(pose, corner)[2] for corner in _corners(entity)]
    value = {'centre_m': centre, 'bounds_near_m': min(depths), 'bounds_far_m': max(depths)}
    return SpatialFact((entity.key,), ('entity centre', 'oriented bounding volume'), 'camera Z',
                       'bounding depth', 'centre and bounding volume depth', 'oriented bounding volume',
                       value, 'm', time_scope, 'geometry_bounds')


def depth_measurement(pose, entity, ids, depth_buffer, entity_index, time_scope):
    """Measure centre, bounding-volume and ID-confirmed visible surface camera Z."""
    bounds = bounding_depth(pose, entity, time_scope)
    surface = visible_surface_depth(ids, depth_buffer, entity_index)
    value = {**bounds.value, 'visible_surface': surface}
    return SpatialFact((entity.key,), ('entity centre', 'oriented bounding volume', 'visible ID pixels'),
                       'camera Z', 'depth', 'centre, bounds and visible surface depth',
                       'bounding volume and ID/depth buffer', value, 'm', time_scope,
                       'raster_confirmed' if surface else 'geometry_bounds')


def frame_depth_measurements(pose, physical, buffers, time_scope):
    ids, depth = buffers
    return {entity.key: depth_measurement(pose, entity, ids, depth, index, time_scope)
            for index, entity in enumerate(physical)}


def visible_pixel_centre(entity, ids, entity_index, time_scope):
    ys, xs = (ids == entity_index + 1).nonzero()
    if not len(xs):
        return None
    height, width = ids.shape
    return SpatialFact((entity.key,), ('visible ID pixels',), 'normalized screen XY',
                       'visible pixel centroid', 'pixel centroid', 'ID buffer',
                       ((float(xs.mean()) + .5) / width, (float(ys.mean()) + .5) / height),
                       'frame fraction', time_scope, 'raster_confirmed')


def projected_axis(pose, entity, aspect, time_scope):
    return resolve(('projected_axis', _pose_identity(pose), _entity_identity(entity), round(aspect, 9), time_scope),
                   lambda: _projected_axis(pose, entity, aspect, time_scope))


def _projected_axis(pose, entity, aspect, time_scope):
    projection = project_worktop_axis(pose, entity, aspect)
    if projection is None or not projection['sampling_converged']:
        return None
    runs = []
    for first, second in zip(projection['polyline'], projection['polyline'][1:]):
        clipped = clip_segment_to_frame(first, second)
        if clipped is None:
            continue
        start, end = clipped[:2]
        if runs and math.hypot(start[0] - runs[-1][-1][0], start[1] - runs[-1][-1][1]) < 1e-8:
            runs[-1].append(end)
        else:
            runs.append([start, end])
    value = {**projection, 'frame_runs': runs,
             'approximate': True,
             'sampling_error_limit_fraction': .00025 if projection['sampling_converged'] else None,
             'sampling_method': ('adaptive subdivision; the chord deviation is checked at the'
                                 ' quarter, mid and three-quarter points of every accepted segment,'
                                 ' so the bound applies to those samples, not to every point between them')}
    return SpatialFact((entity.key,), ('top-surface long axis',), 'normalized screen XY',
                       'projected axis', 'near-clipped projected polyline',
                       'calibrated camera and oriented bounding footprint', value,
                       'frame fraction and m', time_scope, 'projected_geometry',
                       'projected geometry; the deviation bound applies to the sampled points')


def depth_order(first, second, tolerance=1e-6):
    """Compare only disjoint ID-confirmed surface intervals."""
    a = first.value['visible_surface'] if first else None
    b = second.value['visible_surface'] if second else None
    if not a or not b:
        return None
    if a['far_m'] + tolerance < b['near_m']:
        return 'first_nearer'
    if b['far_m'] + tolerance < a['near_m']:
        return 'second_nearer'
    return 'overlap'


def surface_depth_pairs(states, keys, time_scope):
    """All pairwise orderings supported by disjoint raster-confirmed Z ranges."""
    keys = sorted(keys)
    confirmed = {key: (states[key].get('surface_depth_measurement') or {}).get('visible_surface') for key in keys}
    pairs, overlaps = [], []
    for index, first in enumerate(keys):
        a = confirmed[first]
        if not a:
            continue
        for second in keys[index + 1:]:
            b = confirmed[second]
            if not b:
                continue
            if a['far_m'] + 1e-6 < b['near_m']:
                pairs.append((first, second))
            elif b['far_m'] + 1e-6 < a['near_m']:
                pairs.append((second, first))
            else:
                overlaps.append((first, second))
    value = {'nearer_farther': pairs, 'overlapping_ranges': overlaps,
             'unconfirmed': [key for key in keys if not confirmed[key]]}
    return SpatialFact(tuple(keys), tuple('visible ID pixels' for _ in keys), 'camera Z',
                       'visible surface depth comparisons', 'pairwise depth ranges', 'ID/depth buffer',
                       value, 'm', time_scope, 'raster_confirmed' if any(confirmed.values()) else 'unresolved')


def screen_intervals(first_id, first_bounds, second_id, second_bounds, time_scope):
    key = ('screen_intervals', str(first_id), _box_identity(first_bounds),
           str(second_id), _box_identity(second_bounds), time_scope)
    return resolve(key, lambda: _screen_intervals(first_id, first_bounds, second_id, second_bounds, time_scope))


def _screen_intervals(first_id, first_bounds, second_id, second_bounds, time_scope):
    value = screen_relationship(first_bounds, second_bounds)
    value['horizontal_gap'] = max(0.0, max(first_bounds[0], second_bounds[0]) - min(first_bounds[2], second_bounds[2]))
    if value['horizontal'][0] == 'overlap':
        fraction = overlap_fraction_of(first_bounds, second_bounds)
        overlap_left = max(first_bounds[0], second_bounds[0])
        overlap_right = min(first_bounds[2], second_bounds[2])
        value['second_overlap_portion'] = ('most' if fraction >= .9 else
            'the left portion' if overlap_left - second_bounds[0] <= .02 else
            'the right portion' if second_bounds[2] - overlap_right <= .02 else 'a central portion')
    return SpatialFact((first_id, second_id), ('first screen bounds', 'second screen bounds'),
                       'normalized screen XY', 'screen interval relation', 'axis-aligned intervals',
                       'supplied screen bounds', value, 'frame fraction', time_scope, 'unresolved',
                       'screen overlap is not physical occlusion')


def screen_interval_groups(items, time_scope='sampled state'):
    """Connected components of overlapping horizontal intervals, not pairwise cliques."""
    ordered = sorted(items, key=lambda item: (item[2]['bounds'][0], item[2]['bounds'][2], item[1]))
    groups = []
    for item in ordered:
        left, right = item[2]['bounds'][0], item[2]['bounds'][2]
        if groups and left < groups[-1]['right'] - .001:
            groups[-1]['items'].append(item)
            groups[-1]['right'] = max(groups[-1]['right'], right)
        else:
            groups.append({'items': [item], 'right': right})
    value = [[item[1] for item in group['items']] for group in groups]
    return SpatialFact(tuple(item[1] for item in ordered), tuple('screen bounds' for _ in ordered),
                       'normalized screen X', 'screen interval components', 'overlap connectivity',
                       'supplied screen bounds', value, 'frame fraction', time_scope, 'unresolved')


def bounding_range(raw):
    """Near and far bounding camera-Z carried by a frame record, measured once upstream."""
    measurement = raw.get('surface_depth_measurement')
    if measurement:
        return measurement.get('bounds_near_m'), measurement.get('bounds_far_m')
    return raw.get('bounds_near_m'), raw.get('bounds_far_m')


def visibility_state(entity, raw, peripheral, report_object_occlusion, time_scope):
    """Keep presence, projection, ID pixels, occlusion and peripheral status distinct."""
    status = raw.get('status')
    bounds_near, bounds_far = bounding_range(raw)
    # The projector's "behind" also covers geometry wholly inside the near clip.
    # Only a complete bounds range at nonpositive camera Z proves behind-camera.
    behind = status == 'behind' and bounds_far is not None and bounds_far <= 0
    near_clip = status in ('behind', 'near_clip') and not behind
    raster = bool(raw.get('raster_visible'))
    proxy = bool(raw.get('camera_visible')) and raw.get('bounds_type') == 'approximate-visible'
    source = ('raster_confirmed' if raster else 'depth_tested_proxy' if proxy else
              'projected_geometry' if raw.get('bounds_type') in ('approximate-projected', 'isolated') else
              'unresolved')
    peripheral_category = peripheral.get('category')
    reason = peripheral.get('reason')
    if entity.is_character and not entity.present:
        category = 'N'
    elif entity.kind == 'placeholder' and status == 'outside' and peripheral_category != 'PERIPHERAL':
        category = 'O'
    elif entity.kind in ('opening', 'placeholder'):
        category = ('P' if raw.get('opening_coverage') or status == 'in_frame' else
                    'E' if peripheral_category == 'PERIPHERAL' else 'B' if behind else 'U')
    elif raw.get('camera_visible', raster):
        category = 'V'
    elif peripheral_category == 'PERIPHERAL':
        category = 'E'
    elif (peripheral_category == 'OCCLUDED' or (peripheral_category == 'OFFSCREEN' and reason == 'occluded')
          or status == 'fully_occluded') and (report_object_occlusion or entity.is_character):
        category = 'H'
    elif peripheral_category == 'UNKNOWN' or reason == 'not_resolved_in_id_buffer':
        category = 'U'
    elif behind:
        category = 'B'
    elif near_clip:
        category = 'U'
    elif status in ('visible', 'occluded', 'fully_occluded', 'partly_occluded', 'in_frame') and not report_object_occlusion:
        category = 'U'
    else:
        category = 'O'
    basis = ('raster_visible' if raster else 'proxy_visible' if proxy else
             'occluded' if status == 'fully_occluded' else 'behind_camera' if behind else
             'outside_frame' if status == 'outside' else 'projected_unconfirmed'
             if raw.get('bounds_type') in ('approximate-projected', 'isolated') else 'unresolved')
    occlusion = status if status in ('fully_occluded', 'partly_occluded') else None
    if entity.kind == 'placeholder' and category == 'P' and report_object_occlusion:
        # Preserve P (a nonphysical reference plane) even when entirely covered.
        plane = raw.get('opening_coverage') or {}
        tested = plane.get('reference_visibility')
        if tested in ('visible_sampled', 'partly_occluded_sampled', 'fully_occluded_sampled'):
            state = tested.removesuffix('_sampled')
            basis = 'proxy_' + state
            source = 'depth_tested_proxy'
            occlusion = None if state == 'visible' else state
            proxy = state != 'fully_occluded'
    value = {'present': bool(entity.present), 'projection_status': status, 'behind_camera': behind,
             'near_clip_or_unresolved': near_clip, 'raster_pixels': raster,
             'depth_tested_proxy': proxy, 'occlusion_status': occlusion,
             'peripheral_category': peripheral_category, 'category': category, 'basis': basis}
    return SpatialFact((entity.key,), ('resolved entity and raster/proxy coverage',), 'camera and screen',
                       'visibility state', 'independent presence, projection and observation',
                       'resolved scene and existing frame states', value, 'categorical', time_scope, source,
                       'proxy visibility is depth-tested bounds; only raster pixels confirm a physical surface')


def screen_region(bounds, time_scope='sampled state', participants=()):
    """Frame-third region of a projected bounding box, using the established split."""
    if not bounds:
        return SpatialFact(tuple(participants), ('projected bounds',), 'normalized screen X',
                           'screen region', 'frame thirds of the bounds centre', 'projected bounding box',
                           'outside', 'categorical', time_scope, 'unresolved')
    value = _region((bounds[0] + bounds[2]) / 2)
    return SpatialFact(tuple(participants), ('projected bounds',), 'normalized screen X',
                       'screen region', 'frame thirds of the bounds centre', 'projected bounding box',
                       value, 'categorical', time_scope, 'projected_geometry',
                       'bounds centre in frame thirds; not a visible-mass centroid')


def screen_region_axes(bounds, time_scope='sampled state', participants=()):
    """Horizontal and vertical frame-thirds of a projected bounding box."""
    if not bounds:
        value = {'horizontal': 'outside', 'vertical': 'outside'}
        source = 'unresolved'
    else:
        centre_x, centre_y = (bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2
        value = {'horizontal': 'left' if centre_x < 1 / 3 else 'right' if centre_x > 2 / 3 else 'centre',
                 'vertical': 'top' if centre_y < 1 / 3 else 'bottom' if centre_y > 2 / 3 else 'centre'}
        source = 'projected_geometry'
    return SpatialFact(tuple(participants), ('projected bounds',), 'normalized screen XY',
                       'screen region axes', 'frame thirds of the bounds centre',
                       'projected bounding box', value, 'categorical', time_scope, source)


def depth_band(depth, time_scope='sampled state', participants=()):
    """Camera-space depth band, measured from the established depth thresholds."""
    return resolve(('depth_band', depth, time_scope, tuple(participants)),
                   lambda: SpatialFact(tuple(participants), ('camera-space centre depth',), 'camera Z',
                                       'depth band', 'camera-space depth threshold', 'resolved camera depth',
                                       _band(depth), 'categorical', time_scope, 'geometry_bounds'))


def frame_edge_sides(bounds):
    """Named frame edges crossed by a projected bounding box; a pure interval test."""
    if not bounds:
        return ()
    return tuple(name for name, condition in (('left', bounds[0] < 0), ('right', bounds[2] > 1),
                                              ('top', bounds[1] < 0), ('bottom', bounds[3] > 1))
                 if condition)


def frame_edges(bounds, time_scope='sampled state', participants=()):
    """Frame edges crossed by a projected bounding box."""
    value = list(frame_edge_sides(bounds))
    return SpatialFact(tuple(participants), ('projected bounds',), 'normalized screen XY',
                       'clipped frame edges', 'bounds outside the unit frame',
                       'projected bounding box', value, 'categorical', time_scope,
                       'projected_geometry' if bounds else 'unresolved',
                       'projected bounds crossing; not a visible-mask boundary')


def virtual_frustum_limits(limits):
    """Frame-fraction extents of a virtual frustum given its tangent limits."""
    left, vertical, right = limits
    lower = (1 - left) / 2
    upper = (1 + right) / 2
    vertical_lower = (1 - vertical) / 2
    vertical_upper = (1 + vertical) / 2
    return lower, vertical_lower, upper, vertical_upper


def intersects_virtual_frustum(box, extents):
    """Whether a projected box intersects the virtual frame extents; not an occlusion test."""
    if box is None or not all(math.isfinite(float(value)) for value in box):
        return False
    left, top, right, bottom = extents
    return box[0] <= right and box[2] >= left and box[1] <= bottom and box[3] >= top


def depth_zones(depth):
    """Depth bands touched by the visible surface, or none if not raster confirmed."""
    surface = depth.value['visible_surface'] if depth else None
    if not surface:
        return ()
    near, far = surface['near_m'], surface['far_m']
    zones = []
    if near < DEPTH_BANDS[0]:
        zones.append('foreground')
    if near <= DEPTH_BANDS[1] and far >= DEPTH_BANDS[0]:
        zones.append('midground')
    if far > DEPTH_BANDS[1]:
        zones.append('background')
    return tuple(zones)


def footprint_distance(first, second, time_scope='sampled state'):
    return resolve(('footprint_distance', _entity_identity(first), _entity_identity(second), time_scope),
                   lambda: _footprint_distance(first, second, time_scope))


def _footprint_distance(first, second, time_scope):
    distance = rect_distance_xz(first, second)
    if distance is None:
        return None
    vertical_overlap = (abs(first.center[1] - second.center[1]) <= first.half[1] + second.half[1])
    return SpatialFact((first.key, second.key), ('first footprint', 'second footprint'), 'world XZ',
                       'footprint distance', 'minimum distance of closed oriented footprints',
                       'oriented bounding footprints', {'distance_m': distance, 'vertical_overlap': vertical_overlap},
                       'm', time_scope, 'geometry_bounds')


def wall_position(item, wall, time_scope='sampled state'):
    return resolve(('wall_position', _entity_identity(item), _entity_identity(wall), time_scope),
                   lambda: _wall_position(item, wall, time_scope))


def _wall_position(item, wall, time_scope):
    distance = footprint_distance(item, wall, time_scope)
    axes = footprint_axes(wall)
    local = local_station(item.center, wall)
    if distance is None or axes is None or local is None:
        return None
    axis = wall.right if wall.half[0] >= wall.half[2] else wall.forward
    value = {'along_fraction': (local[0] + axes['half_length']) / (2 * axes['half_length']),
             'long_axis': axis, 'distance_m': distance.value['distance_m'],
             'vertical_overlap': distance.value['vertical_overlap']}
    return SpatialFact((item.key, wall.key), ('item centre', 'wall footprint'), 'wall local XZ',
                       'wall position', 'longitudinal position and footprint distance',
                       'oriented bounding footprints', value, 'fraction and m', time_scope, 'geometry_bounds')


def nearby_wall_candidates(entity, walls, time_scope='sampled state'):
    walls = tuple(walls)
    return resolve(('nearby_wall_candidates', _entity_identity(entity),
                    tuple(_entity_identity(wall) for wall in walls), time_scope),
                   lambda: _nearby_wall_candidates(entity, walls, time_scope))


def _nearby_wall_candidates(entity, walls, time_scope):
    candidates = []
    for wall in walls:
        fact = footprint_distance(entity, wall, time_scope)
        if fact and fact.value['vertical_overlap'] and fact.value['distance_m'] <= .3:
            candidates.append((wall.key, fact.value['distance_m']))
    return SpatialFact((entity.key,) + tuple(key for key, _ in candidates),
                       ('entity footprint',) + tuple('wall footprint' for _ in candidates),
                       'world XZ and Y', 'nearby walls', 'footprint distance and vertical overlap',
                       'oriented bounding volumes', candidates, 'm', time_scope, 'geometry_bounds')


def wall_descriptors(walls, time_scope='start of take'):
    walls = tuple(walls)
    return resolve(('wall_descriptors', tuple(_entity_identity(wall) for wall in walls), time_scope),
                   lambda: _wall_descriptors(walls, time_scope))


def _wall_descriptors(walls, time_scope):
    lengths = {wall.key: 2 * max(wall.half[0], wall.half[2]) for wall in walls}
    longest = max(lengths.values(), default=0)
    facts = {}
    for wall in walls:
        long_x = wall.half[0] >= wall.half[2]
        normal = wall.forward if long_x else wall.right
        axis = wall.right if long_x else wall.forward
        value = {'normal_axis': tuple(normal), 'long_axis': tuple(axis), 'length_m': lengths[wall.key],
                 'long': bool(longest) and lengths[wall.key] >= longest * .55}
        facts[wall.key] = SpatialFact((wall.key,), ('wall bounding footprint',), 'world XZ',
                                      'wall axes and length', 'undirected axes and length',
                                      'oriented bounding footprint', value, 'm and unitless', time_scope,
                                      'geometry_bounds')
    return facts


def wall_extent(walls, time_scope='start of take'):
    walls = tuple(walls)
    if not walls:
        return None
    return resolve(('wall_extent', tuple(_entity_identity(wall) for wall in walls), time_scope),
                   lambda: _wall_extent(walls, time_scope))


def _wall_extent(walls, time_scope):
    corners = [corner for wall in walls for corner in _corners(wall)]
    value = {'x_min': min(corner[0] for corner in corners), 'x_max': max(corner[0] for corner in corners),
             'z_min': min(corner[2] for corner in corners), 'z_max': max(corner[2] for corner in corners)}
    return SpatialFact(tuple(wall.key for wall in walls), tuple('wall bounding corners' for _ in walls),
                       'world XZ', 'mapped wall extent', 'axis-aligned extent',
                       'oriented bounding volumes', value, 'm', time_scope, 'geometry_bounds')


def background_relations(person, pose, entities, samples, person_depth, furniture, time_scope):
    """Plan-free camera/person ray and nearby raster depth evidence."""
    result = []
    direction = tuple(person.center[i] - pose.position[i] for i in range(3))
    length = math.sqrt(sum(component * component for component in direction))
    if length > 1e-6:
        unit = tuple(component / length for component in direction)
        hits = []
        for entity in entities.values():
            if entity.kind == 'wall':
                distance = _ray_box(person.center, unit, entity)
                if distance is not None and distance >= .02:
                    hits.append((distance, entity.key))
        if hits:
            distance, key = min(hits)
            result.append(SpatialFact((person.key, key, 'camera'), ('body centre', 'wall bounds', 'camera position'),
                                      'world XYZ', 'camera-subject ray wall', 'ray to box distance',
                                      'oriented bounding box', distance, 'm', time_scope, 'geometry_bounds'))
    surface = person_depth.value['visible_surface'] if person_depth else None
    if surface:
        for key, values in samples.items():
            entity = entities.get(key)
            if entity is None or entity.kind not in ('wall', 'object'):
                continue
            if any(entity.key == parent.key or bounds_above(entity, parent, time_scope) for parent in furniture):
                continue
            if values[0] <= surface['far_m'] + 1e-6:
                continue
            result.append(SpatialFact((person.key, key), ('visible body pixels', 'nearby visible pixels'),
                                      'camera Z and screen region', 'nearby background surface',
                                      'disjoint visible surface depth ranges', 'ID/depth buffer',
                                      {'near_m': values[0], 'far_m': values[1], 'pixels': values[2]},
                                      'm and pixels', time_scope, 'raster_confirmed',
                                      'only pixels near the visible body are sampled; the sampled region does'
                                      ' not establish the whole background'))
    return result


def opening_wall_candidates(opening, walls, time_scope='start of take'):
    candidates = []
    for wall in walls:
        distance = footprint_distance(opening, wall, time_scope)
        axes = footprint_axes(wall)
        if distance is None or axes is None or not distance.value['vertical_overlap']:
            continue
        axis = axes['long_axis']
        centre = float((xz(opening.center) - xz(wall.center)) @ axis)
        extent = (abs(float(xz(opening.right) @ axis)) * opening.half[0]
                  + abs(float(xz(opening.forward) @ axis)) * opening.half[2])
        if abs(centre) + extent <= axes['half_length'] + 1e-9 and distance.value['distance_m'] <= .35:
            candidates.append((wall.key, distance.value['distance_m']))
    return SpatialFact((opening.key,) + tuple(key for key, _ in candidates),
                       ('opening footprint',) + tuple('wall footprint' for _ in candidates), 'world XZ and Y',
                       'opening wall candidates', 'longitudinal containment and footprint distance',
                       'oriented bounding volumes', candidates, 'm', time_scope, 'geometry_bounds')


def architecture_relations(walls, descriptors, time_scope='start of take'):
    """Wall axis groups and finite-footprint gaps, retaining the representative axis."""
    walls = tuple(walls)
    if len(walls) < 2:
        return []
    key = ('architecture_relations', tuple(_entity_identity(wall) for wall in walls),
           tuple(sorted((wall.key, descriptors[wall.key]['long'], tuple(descriptors[wall.key]['axis']))
                        for wall in walls)), time_scope)
    return resolve(key, lambda: _architecture_relations(walls, descriptors, time_scope))


def _architecture_relations(walls, descriptors, time_scope):
    long_walls = [wall for wall in walls if descriptors[wall.key]['long']]
    if len(long_walls) < 2:
        long_walls = sorted(walls, key=lambda wall: -max(wall.half[0], wall.half[2]))[:4]
    groups = []
    for wall in long_walls:
        axis = descriptors[wall.key]['axis']
        for group in groups:
            if axis_relation(axis, group['axis'])[0] == 'parallel':
                group['walls'].append(wall)
                break
        else:
            groups.append({'walls': [wall], 'axis': axis})
    facts = []
    def make(participants, relation, measurement, value, units):
        return SpatialFact(tuple(wall.key for wall in participants), tuple('wall footprint' for _ in participants),
                           'world XZ', relation, measurement, 'oriented wall bounding footprints',
                           value, units, time_scope, 'geometry_bounds')
    for group in groups:
        members = group['walls']
        if len(members) < 2:
            continue
        facts.append(make(members, 'parallel wall axes', 'angles to first axis', {'limit_deg': 10}, 'degree'))
        pairs = [(footprint_distance(first, second, time_scope).value['distance_m'], first, second)
                 for i, first in enumerate(members) for second in members[i + 1:]]
        distance, first, second = min(pairs, key=lambda item: item[0])
        if distance > 0:
            facts.append(make((first, second), 'nearest wall footprint gap', 'footprint distance', distance, 'm'))
    for i, first in enumerate(groups):
        for second in groups[i + 1:]:
            relation, angle = axis_relation(first['axis'], second['axis'])
            if relation == 'perpendicular':
                facts.append(make((first['walls'][0], second['walls'][0]), 'perpendicular wall axes',
                                  'undirected axis angle', angle, 'degree'))
    long_keys = {wall.key for wall in long_walls}
    for wall in sorted((wall for wall in walls if wall.key not in long_keys), key=lambda wall: wall.key):
        candidates = [(footprint_distance(wall, other, time_scope).value['distance_m'], other)
                      for other in walls if other is not wall]
        distance = min(value for value, _ in candidates)
        nearest = tuple(other for value, other in candidates if abs(value - distance) <= 1e-9)
        facts.append(make((wall,) + nearest, 'short wall nearest boundaries', 'footprint distance',
                          {'distance_m': distance, 'axis': descriptors[wall.key]['axis']}, 'm'))
    return facts


def bounds_above(item, parent, time_scope='sampled state'):
    return resolve(('bounds_above', _entity_identity(item), _entity_identity(parent), time_scope),
                   lambda: _bounds_above(item, parent, time_scope))


def _bounds_above(item, parent, time_scope):
    distance = footprint_distance(item, parent, time_scope)
    if distance is None or distance.value['distance_m'] > 1e-9:
        return None
    gap = item.center[1] - item.half[1] - parent.center[1] - parent.half[1]
    if abs(gap) > .3:
        return None
    axes = footprint_axes(parent)
    along, cross = local_station(item.center, parent)
    value = {'u_from_negative_end': (along + axes['half_length']) / (2 * axes['half_length']),
             'cross_offset_m': cross, 'base_to_top_m': gap,
             'long_axis': parent.right if parent.half[0] >= parent.half[2] else parent.forward}
    return SpatialFact((item.key, parent.key), ('item base and footprint', 'parent top and footprint'),
                       'world Y and parent local XZ', 'bounds above', 'footprint intersection and vertical gap',
                       'oriented bounding volumes', value, 'm', time_scope, 'geometry_bounds')


def bounds_containment(item, parent, time_scope='sampled state'):
    return resolve(('bounds_containment', _entity_identity(item), _entity_identity(parent), time_scope),
                   lambda: _bounds_containment(item, parent, time_scope))


def _bounds_containment(item, parent, time_scope):
    offset = xz(item.center) - xz(parent.center)
    axes = (xz(parent.right), xz(parent.forward))
    coords = [float(offset @ axis) for axis in axes]
    extents = [abs(float(xz(item.right) @ axis)) * item.half[0]
               + abs(float(xz(item.forward) @ axis)) * item.half[2] for axis in axes]
    contained = (math.prod(item.half) < math.prod(parent.half) - 1e-12
                 and abs(coords[0]) + extents[0] <= parent.half[0]
                 and abs(coords[1]) + extents[1] <= parent.half[2]
                 and abs(item.center[1] - parent.center[1]) + item.half[1] <= parent.half[1])
    if not contained:
        return None
    return SpatialFact((item.key, parent.key), ('item bounding volume', 'parent bounding volume'),
                       'parent local XYZ', 'bounds containment', 'volume containment',
                       'oriented bounding volumes', {'type': 'inside_bounds'}, 'boolean', time_scope,
                       'geometry_bounds')


def parent_candidates(above, inside, authored, time_scope='start of take'):
    """Separate declared parents from ranked, potentially ambiguous bounding relations."""
    facts = {}
    for key in set(above) | set(inside) | set(authored):
        chosen = None
        ambiguous = None
        source = 'geometry_bounds'
        if key in authored:
            chosen, source = (authored[key], 'authored'), 'authored_relation'
        elif key in inside:
            candidates = sorted(inside[key], key=lambda pair: math.prod(pair[0].half))
            best = math.prod(candidates[0][0].half)
            tied = [parent.key for parent, _ in candidates if abs(math.prod(parent.half) - best) <= 1e-9]
            if len(tied) == 1:
                chosen = (tied[0], 'inside')
            else:
                ambiguous = ('inside bounds', tied)
        elif key in above:
            candidates = sorted(above[key], key=lambda pair: abs(pair[1]['base_to_top_m']))
            best = abs(candidates[0][1]['base_to_top_m'])
            tied = [parent.key for parent, relation in candidates if abs(abs(relation['base_to_top_m']) - best) <= 1e-9]
            if len(tied) == 1:
                chosen = (tied[0], 'above')
            else:
                ambiguous = ('above bounds', tied)
        candidate_ids = sorted({parent.key for parent, _ in above.get(key, []) + inside.get(key, [])}
                               | ({authored[key]} if key in authored else set()))
        facts[key] = SpatialFact((key,) + tuple(candidate_ids),
                                 ('item bounding volume',) + tuple('candidate bounding volume or authored reference' for _ in candidate_ids), 'world XYZ',
                                 'parent candidates', 'declared or ranked bounding relations',
                                 'authored relation' if source == 'authored_relation' else 'oriented bounding volumes',
                                 {'chosen': chosen, 'ambiguous': ambiguous}, 'categorical', time_scope, source)
    return facts


def footprint_position(point, target, subject='point', time_scope='sampled state'):
    """Point against an oriented bounding footprint, including its closest feature."""
    point = tuple(point)
    return resolve(('footprint_position', point, _entity_identity(target), str(subject), time_scope),
                   lambda: _footprint_position(point, target, subject, time_scope))


def _footprint_position(point, target, subject, time_scope):
    axes = footprint_axes(target)
    station = local_station(point, target)
    if axes is None or station is None:
        return None
    nearest = nearest_footprint_point(point, target)
    distance = float(math.hypot(*(xz(point) - nearest)))
    along, lateral = station
    value = {'side': footprint_side(point, target), 'along_m': along, 'lateral_m': lateral,
             'half_length_m': axes['half_length'], 'half_width_m': axes['half_width'],
             'distance_m': distance,
             'centre_distance_m': float(math.hypot(*(xz(point) - xz(target.center)))),
             'nearest_world_xz_m': (float(nearest[0]), float(nearest[1]))}
    return SpatialFact((str(subject), target.key), ('point horizontal projection', 'bounding footprint'),
                       'target local XZ', 'footprint position', 'point to footprint',
                       'oriented bounding footprint', value, 'm', time_scope)


def anatomical_offset(character, target, time_scope='sampled state'):
    """Centre-to-centre offset in the character's anatomical horizontal frame."""
    return resolve(('anatomical_offset', _entity_identity(character), _entity_identity(target), time_scope),
                   lambda: _anatomical_offset(character, target, time_scope))


def _anatomical_offset(character, target, time_scope):
    dx = target.center[0] - character.center[0]
    dz = target.center[2] - character.center[2]
    value = {'forward_m': dx * character.forward[0] + dz * character.forward[2],
             'left_m': dx * character.right[0] + dz * character.right[2],
             'distance_m': math.hypot(dx, dz)}
    return SpatialFact((character.key, target.key), ('character centre', 'target centre'),
                       'character anatomical XZ', 'relative position', 'centre to centre',
                       'resolved entity centres', value, 'm', time_scope)


def character_object_relation(character, character_record, entity, record, time_scope='sampled state'):
    offset = anatomical_offset(character, entity, time_scope).value
    def centre(projected):
        if projected['state'] in ('behind', 'near_clip') or 'bbox' not in projected:
            return None
        bounds = projected['bbox']
        return ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
    target_screen, person_screen = centre(record), centre(character_record)
    screen = ((target_screen[0] - person_screen[0], target_screen[1] - person_screen[1])
              if target_screen is not None and person_screen is not None else None)
    forward, left = offset['forward_m'], offset['left_m']
    value = {'screen': screen, 'visibility': record['state'],
             'character_depth': 'front' if forward > 1e-9 else 'behind' if forward < -1e-9 else 'level',
             'character_side': 'left' if left > 1e-9 else 'right' if left < -1e-9 else 'level',
             'character_left_m': left, 'character_forward_m': forward,
             'character_distance_m': offset['distance_m']}
    return SpatialFact((character.key, entity.key), ('character centre', 'object centre', 'projected bounding centres'),
                       'character anatomical XZ and normalized screen XY', 'character-object relation',
                       'centre displacement and projected bounds offset',
                       'resolved centres and projected bounding boxes', value, 'm and frame fraction', time_scope,
                       'projected_geometry' if screen is not None else 'geometry_bounds')


def screen_exit_direction(box):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    vertical = 'upper' if y < 0 else 'lower' if y > 1 else ''
    horizontal = 'left' if x < 0 else 'right' if x > 1 else ''
    return '-'.join(part for part in (vertical, horizontal) if part)


def projected_object_state(pose, entity, record, report_object_occlusion, time_scope='sampled state'):
    view = _to_camera(pose, entity.center)
    depth = record.get('depth', view[2])
    visibility = record['state']
    if not report_object_occlusion and visibility in ('visible', 'occluded'):
        visibility = 'in_frame'
    box = record.get('bbox')
    edges = []
    exit_direction = ''
    if box is not None and record['state'] not in ('behind', 'near_clip'):
        edges = [name for name, condition in (('left', box[0] < 0), ('right', box[2] > 1),
                                               ('top', box[1] < 0), ('bottom', box[3] > 1)) if condition]
        if record['state'] == 'outside':
            exit_direction = screen_exit_direction(box)
    value = {'visibility': visibility, 'camera_depth_m': depth, 'camera_lateral_m': view[0],
             'camera_band': _band(depth), 'exit_direction': exit_direction, 'clipped_edges': edges}
    return SpatialFact((entity.key, 'camera'), ('entity centre or nearest projected bounds', 'camera basis'),
                       'camera and normalized screen', 'projected object state',
                       'camera depth, lateral offset and frame clipping', 'projected bounding volume',
                       value, 'm and categorical', time_scope, 'projected_geometry')


def screen_offset_sector(screen, participants=(), time_scope='sampled state'):
    if screen is None:
        value = None
    else:
        dx, dy = screen
        if abs(dx) < .01 and abs(dy) < .01:
            value = 'same'
        else:
            angle = math.degrees(math.atan2(dy, dx)) % 360
            sectors = ('right', 'lower-right', 'below', 'lower-left', 'left', 'upper-left', 'above', 'upper-right')
            value = sectors[int((angle + 22.5) // 45) % 8]
    return SpatialFact(tuple(participants), ('projected centre offset',), 'normalized screen XY',
                       'screen offset sector', 'screen direction classification', 'projected bounding centres',
                       value, 'categorical', time_scope, 'projected_geometry' if screen is not None else 'unresolved')


def horizontal_distance(first, second, participants, anchors, time_scope):
    value = math.hypot(first[0] - second[0], first[2] - second[2])
    return SpatialFact(tuple(participants), tuple(anchors), 'world XZ', 'horizontal distance',
                       'point to point', 'resolved world positions', value, 'm', time_scope, 'geometry_bounds')


def camera_track_change(first, last, projection):
    def pose(key):
        return pose_from_frame({'position': key['position_m'], 'target': key['look_at_m'],
                                'fov_y_deg': key['fov_y_deg'], 'projection': projection})
    before, after = pose(first), pose(last)
    delta = [last['position_m'][i] - first['position_m'][i] for i in range(3)]
    distance = horizontal_distance(first['position_m'], last['position_m'], ('camera', 'camera'),
                                   ('initial camera position', 'final camera position'), 'keyframe interval')
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(before.forward, after.forward))))
    value = {'delta': delta, 'distance_m': distance.value, 'fov_change_deg': last['fov_y_deg'] - first['fov_y_deg'],
             'aim_change_deg': math.degrees(math.acos(dot)), 'final_forward': after.forward}
    return SpatialFact(('camera',), ('initial camera pose', 'final camera pose'), 'world XYZ',
                       'camera track change', 'position displacement, view angle and FOV change',
                       'resolved camera keyframes', value, 'm and degree',
                       f'{first["time_s"]}–{last["time_s"]} s', 'geometry_bounds')


def camera_view_type(angle):
    magnitude = abs(angle)
    return ('frontal' if magnitude < 22.5 else 'front three-quarter' if magnitude < 67.5 else
            'profile' if magnitude < 112.5 else 'rear three-quarter' if magnitude < 157.5 else 'rear')


def camera_world_axis(pose, axis, name, time_scope):
    length = math.hypot(axis[0], axis[2])
    if length < 1e-9:
        return None
    x, z = axis[0] / length, axis[2] / length
    value = {'camera_right': x * pose.right[0] + z * pose.right[2],
             'camera_forward': x * pose.forward[0] + z * pose.forward[2]}
    return SpatialFact((name, 'camera'), ('world direction vector', 'camera basis'), 'camera basis',
                       'world axis components', 'signed direction projections', 'resolved camera basis',
                       value, 'unitless', time_scope, 'geometry_bounds')


def camera_anatomical_side(angle):
    magnitude = abs(angle)
    return ('front' if magnitude < 22.5 else ('left' if angle > 0 else 'right') if magnitude < 112.5 else 'rear')


def camera_body_orientation(pose, entity, time_scope='sampled state'):
    return resolve(('camera_body_orientation', _pose_identity(pose), _entity_identity(entity), time_scope),
                   lambda: _camera_body_orientation(pose, entity, time_scope))


def _camera_body_orientation(pose, entity, time_scope):
    eye = (entity.center[0], entity.center[1] - entity.half[1] + entity.eye_height, entity.center[2])
    dx, dz = pose.position[0] - eye[0], pose.position[2] - eye[2]
    lateral = dx * entity.right[0] + dz * entity.right[2]
    facing = dx * entity.forward[0] + dz * entity.forward[2]
    angle = math.degrees(math.atan2(lateral, facing)) if math.hypot(dx, dz) >= 1e-6 else None
    view, side = ((camera_view_type(angle), camera_anatomical_side(angle)) if angle is not None
                  else ('unresolved', 'unresolved'))
    forward_length = math.hypot(pose.forward[0], pose.forward[2])
    fx, fz = (pose.forward[0] / forward_length, pose.forward[2] / forward_length) if forward_length >= 1e-6 else (pose.forward[0], pose.forward[2])
    lateral = entity.forward[0] * pose.right[0] + entity.forward[2] * pose.right[2]
    depth = entity.forward[0] * fx + entity.forward[2] * fz
    axis_angle = math.degrees(math.atan2(lateral, depth))
    body = ('away from camera' if abs(axis_angle) <= 22.5 else 'toward camera' if abs(axis_angle) >= 157.5
            else 'screen-right' if axis_angle > 0 else 'screen-left')
    value = {'signed_view_angle_deg': angle, 'anatomical_side': side, 'view_type': view,
             'body_screen_direction': body, 'body_axis_angle_deg': axis_angle,
             'camera_distance_m': math.dist(pose.position, eye), 'camera_rise_m': pose.position[1] - eye[1]}
    return SpatialFact((entity.key, 'camera'), ('character eye and body forward', 'camera position and basis'),
                       'anatomical XZ and camera basis', 'camera body orientation',
                       'signed angles and eye distance', 'resolved body direction and camera pose',
                       value, 'degree and m', time_scope, 'geometry_bounds')


def anatomical_footprint(character, target, time_scope='sampled state'):
    return resolve(('anatomical_footprint', _entity_identity(character), _entity_identity(target), time_scope),
                   lambda: _anatomical_footprint(character, target, time_scope))


def _anatomical_footprint(character, target, time_scope):
    value = body_surface_relation(character, target)
    if value is None:
        return None
    value['left_relation'] = ('left' if value['anatomical_left_m'] > 1e-9 else
                              'right' if value['anatomical_left_m'] < -1e-9 else 'level')
    value['forward_relation'] = ('ahead' if value['ahead_m'] > 1e-9 else
                                 'behind' if value['ahead_m'] < -1e-9 else 'level')
    return SpatialFact((character.key, target.key), ('character centre', 'nearest footprint point'),
                       'character anatomical XZ', 'nearest footprint position', 'point to footprint',
                       'oriented bounding footprint', value, 'm', time_scope)


def directional_box_distance(character, target, direction, time_scope='sampled state'):
    direction = tuple(float(value) for value in direction)
    return resolve(('directional_box_distance', _entity_identity(character), _entity_identity(target),
                    direction, time_scope),
                   lambda: _directional_box_distance(character, target, direction, time_scope))


def _directional_box_distance(character, target, direction, time_scope):
    value = ray_distance(character.center, direction, target)
    if value is None:
        return None
    return SpatialFact((character.key, target.key), ('character centre', 'box intersection'),
                       'world XZ', 'directional box intersection', 'horizontal ray distance',
                       'oriented bounding box at character centre height', value, 'm', time_scope)


def body_axis_alignment(character, target, time_scope='sampled state'):
    return resolve(('body_axis_alignment', _entity_identity(character), _entity_identity(target), time_scope),
                   lambda: _body_axis_alignment(character, target, time_scope))


def _body_axis_alignment(character, target, time_scope):
    axes = footprint_axes(target)
    if axes is None:
        return None
    forward = (character.forward[0], character.forward[2])
    value = {'along': float(forward[0] * axes['long_axis'][0] + forward[1] * axes['long_axis'][1]),
             'lateral': float(forward[0] * axes['short_axis'][0] + forward[1] * axes['short_axis'][1])}
    return SpatialFact((character.key, target.key), ('body forward', 'footprint axes'),
                       'target local XZ', 'body axis alignment', 'signed direction cosine',
                       'resolved body direction and oriented bounding footprint', value, 'unitless', time_scope)


def camera_furniture_alignment(pose, target, time_scope):
    return resolve(('camera_furniture_alignment', _pose_identity(pose), _entity_identity(target), time_scope),
                   lambda: _camera_furniture_alignment(pose, target, time_scope))


def _camera_furniture_alignment(pose, target, time_scope):
    axes = footprint_axes(target)
    if axes is None:
        return None
    length = math.hypot(pose.forward[0], pose.forward[2])
    direction = (pose.forward[0] / length, pose.forward[2] / length) if length > 1e-9 else None
    relation, angle = axis_relation(direction, axes['long_axis'])
    return SpatialFact(('camera', target.key), ('camera forward', 'footprint long axis'), 'world XZ',
                       'camera furniture axis alignment', 'undirected horizontal angle',
                       'resolved camera and oriented bounding footprint', {'relation': relation, 'angle_deg': angle},
                       'degree', time_scope, 'geometry_bounds' if relation else 'unresolved')


def station(character, parent, time_scope='sampled state'):
    """Existing long-side station policy, measured using the shared footprint fact."""
    return resolve(('station', _entity_identity(character), _entity_identity(parent), time_scope),
                   lambda: _station(character, parent, time_scope))


def _station(character, parent, time_scope):
    if parent.kind != 'object' or parent.primitive != 'box':
        return None
    if min(parent.half[0], parent.half[2]) < .3 or max(parent.half[0], parent.half[2]) <= min(parent.half[0], parent.half[2]) * 1.05:
        return None
    position = footprint_position(character.center, parent, character.key, time_scope)
    if position is None or not position.value['side'].startswith('long_side_'):
        return None
    along, cross = position.value['along_m'], position.value['lateral_m']
    long_half = position.value['half_length_m']
    gap = position.value['distance_m']
    if gap > 1.0:
        return None
    long_x = parent.half[0] >= parent.half[2]
    side_axis = parent.forward if long_x else parent.right
    side_sign = 1 if cross > 0 else -1
    value = {'parent': parent.key, 'type': 'geometric_near_long_edge',
             'side_local': ('+z' if long_x else '+x') if side_sign > 0 else ('-z' if long_x else '-x'),
             'side_world_vector': [side_sign * side_axis[0], 0, side_sign * side_axis[2]],
             'long_axis_local': '+x' if long_x else '+z',
             'long_axis_world': parent.right if long_x else parent.forward,
             'u_from_negative_end': (along + long_half) / (2 * long_half),
             'base_point_to_edge_m': gap, 'distance_along_axis_to_negative_end_m': along + long_half,
             'distance_along_axis_to_positive_end_m': long_half - along,
             'body_forward_world': character.forward}
    return SpatialFact((character.key, parent.key), ('character centre horizontal projection', 'long footprint edge'),
                       'target local XZ', 'station', 'point to footprint',
                       'oriented bounding footprint', value, 'm', time_scope)


def common_station(people, entities, time_scope='sampled state'):
    people, entities = tuple(people), tuple(entities)
    return resolve(('common_station', tuple(_entity_identity(person) for person in people),
                    tuple(_entity_identity(entity) for entity in entities), time_scope),
                   lambda: _common_station(people, entities, time_scope))


def _common_station(people, entities, time_scope):
    candidates = []
    for entity in entities:
        if entity.kind != 'object':
            continue
        measurements = [station(person, entity, time_scope) for person in people]
        if measurements and all(measurements):
            candidates.append(entity.key)
    return SpatialFact(tuple(person.key for person in people) + tuple(candidates),
                       tuple('character centre' for _ in people) + tuple('furniture footprint' for _ in candidates),
                       'world XZ', 'common station candidates', 'shared long-side stations',
                       'oriented bounding footprints', candidates, 'categorical', time_scope, 'geometry_bounds')


def camera_above_footprint(pose, entity, time_scope):
    return resolve(('camera_above_footprint', _pose_identity(pose), _entity_identity(entity), time_scope),
                   lambda: _camera_above_footprint(pose, entity, time_scope))


def _camera_above_footprint(pose, entity, time_scope):
    position = footprint_position(pose.position, entity, 'camera', time_scope)
    if position is None or position.value['side'] != 'inside_footprint':
        return None
    rise = pose.position[1] - entity.center[1] - entity.half[1]
    if rise <= 0:
        return None
    return SpatialFact(('camera', entity.key), ('camera position', 'bounding footprint and top'), 'world XYZ',
                       'camera above footprint', 'vertical distance above bounding top',
                       'oriented bounding volume', rise, 'm', time_scope, 'geometry_bounds')


def body_orientation(character, scene, parent, time_scope='sampled state'):
    station_fact = station(character, parent, time_scope) if parent is not None else None
    relation = station_fact.value if station_fact else None
    target, target_distance = None, None
    for other in scene.values():
        if not other.is_character or other.key == character.key or not other.present:
            continue
        offset = anatomical_offset(character, other, time_scope).value
        distance = offset['distance_m']
        if distance >= .01 and offset['forward_m'] / distance >= .7 and (target_distance is None or distance < target_distance):
            target, target_distance = other, distance
    relative, normal, along = None, None, None
    if relation is not None:
        toward = relation['side_world_vector']
        normal = -character.forward[0] * toward[0] - character.forward[2] * toward[2]
        along = body_axis_alignment(character, parent, time_scope).value['along']
        if normal >= .7:
            relative = 'worktop'
        elif normal <= -.7:
            relative = 'away'
        elif abs(along) >= .7:
            relative = 'along'
        else:
            relative = 'oblique'
    separated = footprint_separation(character.center, target.center, parent, character.key, target.key, time_scope) if target is not None and parent is not None else None
    value = {'target_id': target.key if target else None, 'relative': relative, 'normal': normal, 'along': along,
             'parent_id': parent.key if parent else None, 'relation': relation,
             'separated': bool(separated and separated.value)}
    return SpatialFact((character.key,) + ((parent.key,) if parent else ()) + ((target.key,) if target else ()),
                       ('body forward', 'footprint axes', 'character centres'), 'world and target local XZ',
                       'body orientation', 'signed direction cosines and footprint intersection',
                       'resolved body direction and oriented bounding footprint', value, 'unitless and m', time_scope)


def footprint_separation(start, end, target, subject='point', other='point', time_scope='sampled state'):
    """Whether the segment between two outside points traverses the footprint interior."""
    first = footprint_position(start, target, subject, time_scope)
    second = footprint_position(end, target, other, time_scope)
    if first is None or second is None:
        return None
    # A point on or inside the footprint does not establish separation of two sides.
    separated = (first.value['side'] != 'inside_footprint'
                 and second.value['side'] != 'inside_footprint'
                 and segment_crosses_footprint(start, end, target, interior=True))
    return SpatialFact((str(subject), str(other), target.key),
                       ('first point horizontal projection', 'second point horizontal projection', 'bounding footprint'),
                       'world XZ', 'footprint separates points', 'segment footprint intersection',
                       'oriented bounding footprint', separated, 'boolean', time_scope)
