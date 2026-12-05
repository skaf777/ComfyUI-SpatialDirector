"""Pure geometric relations between the already resolved scene entities.

This module only measures the entities, the camera pose and the existing raster buffers.
It does not move, render or re-project the scene, and it never decides visibility from a
bounding box. The serializer uses these values to state architecture, body, furniture,
camera and screen relations directly instead of leaving the compiler to reconstruct them
from coordinates.
"""

import math

import numpy as np

from .projection import _ray_box, _screen, _to_camera, NEAR_CLIP

PARALLEL_LIMIT_DEG = 10.0
PERPENDICULAR_LIMIT_DEG = 80.0
EPSILON = 1e-9


def xz(vector):
    return np.array([vector[0], vector[2]], dtype=float)


def unit_xz(vector):
    direction = xz(vector)
    length = float(np.linalg.norm(direction))
    if length < EPSILON:
        return None
    return direction / length


def _axes(entity):
    return (unit_xz(entity.right), unit_xz(entity.forward))


def nearest_footprint_point(point, entity):
    """Closest point of the oriented XZ footprint, not of the visual surface."""
    axis_x, axis_z = _axes(entity)
    if axis_x is None or axis_z is None:
        return xz(entity.center)
    centre = xz(entity.center)
    offset = xz(point) - centre
    local_x = float(np.dot(offset, axis_x))
    local_z = float(np.dot(offset, axis_z))
    local_x = float(np.clip(local_x, -entity.half[0], entity.half[0]))
    local_z = float(np.clip(local_z, -entity.half[2], entity.half[2]))
    return centre + local_x * axis_x + local_z * axis_z


def inside_footprint(point, entity, margin=0.0):
    axis_x, axis_z = _axes(entity)
    if axis_x is None or axis_z is None:
        return False
    offset = xz(point) - xz(entity.center)
    return (abs(float(np.dot(offset, axis_x))) <= entity.half[0] + margin
            and abs(float(np.dot(offset, axis_z))) <= entity.half[2] + margin)


def body_surface_relation(character, target):
    """Direction from the character body to the nearest target footprint point.

    ``character.right`` is the established positive anatomical-left axis, so the dot
    product with it is positive on the character's anatomical left.
    """
    nearest = nearest_footprint_point(character.center, target)
    delta = nearest - xz(character.center)
    forward = unit_xz(character.forward)
    left = unit_xz(character.right)
    if forward is None or left is None:
        return None
    return {
        'ahead_m': float(np.dot(delta, forward)),
        'anatomical_left_m': float(np.dot(delta, left)),
        'footprint_distance_m': float(np.linalg.norm(delta)),
        'inside_footprint': bool(inside_footprint(character.center, target)),
    }


def footprint_axes(entity):
    """Long and short axes of any non-degenerate oriented footprint."""
    axis_x, axis_z = _axes(entity)
    if axis_x is None or axis_z is None:
        return None
    if min(entity.half[0], entity.half[2]) <= 0:
        return None
    if entity.half[0] >= entity.half[2]:
        return {'long_axis': axis_x, 'short_axis': axis_z,
                'half_length': float(entity.half[0]), 'half_width': float(entity.half[2])}
    return {'long_axis': axis_z, 'short_axis': axis_x,
            'half_length': float(entity.half[2]), 'half_width': float(entity.half[0])}


def furniture_axes(entity):
    """Furniture axes, excluding very thin boxes from furniture-specific reporting."""
    if min(entity.half[0], entity.half[2]) < .05:
        return None
    return footprint_axes(entity)


def axis_angle(first, second):
    """Angle between undirected axes in degrees; opposite directions stay parallel."""
    if first is None or second is None:
        return None
    cosine = abs(float(np.dot(first, second)))
    return float(np.degrees(np.arccos(min(1.0, max(0.0, cosine)))))


def axis_relation(first, second):
    angle = axis_angle(first, second)
    if angle is None:
        return None, None
    if angle <= PARALLEL_LIMIT_DEG:
        return 'parallel', angle
    if angle >= PERPENDICULAR_LIMIT_DEG:
        return 'perpendicular', angle
    return 'oblique', angle


def local_station(point, furniture):
    axes = footprint_axes(furniture)
    if axes is None:
        return None
    offset = xz(point) - xz(furniture.center)
    return (float(np.dot(offset, axes['long_axis'])),
            float(np.dot(offset, axes['short_axis'])))


def footprint_side(point, furniture):
    """Position of a point in the oriented footprint: long side, short end or corner."""
    axes = footprint_axes(furniture)
    station = local_station(point, furniture)
    if axes is None or station is None:
        return None
    along, lateral = station
    long_extent, short_extent = axes['half_length'], axes['half_width']
    if abs(along) <= long_extent and abs(lateral) <= short_extent:
        return 'inside_footprint'
    if abs(along) <= long_extent:
        return 'long_side_positive' if lateral > 0 else 'long_side_negative'
    if abs(lateral) <= short_extent:
        return 'short_end_positive' if along > 0 else 'short_end_negative'
    return 'diagonal_corner_sector'


def same_long_side(first, second, furniture):
    first_side = footprint_side(first, furniture)
    second_side = footprint_side(second, furniture)
    if first_side is None or second_side is None:
        return False
    return first_side == second_side and first_side.startswith('long_side_')


def segment_crosses_footprint(start, end, furniture, interior=False):
    """Slab intersection of the horizontal line with the furniture footprint."""
    axes = footprint_axes(furniture)
    if axes is None:
        return False
    origin = xz(start) - xz(furniture.center)
    target = xz(end) - xz(furniture.center)
    direction = target - origin
    origin = np.array([float(np.dot(origin, axes['long_axis'])),
                       float(np.dot(origin, axes['short_axis']))])
    direction = np.array([float(np.dot(direction, axes['long_axis'])),
                          float(np.dot(direction, axes['short_axis']))])
    extents = (axes['half_length'], axes['half_width'])
    enter, exit_ = 0.0, 1.0
    for index, half in enumerate(extents):
        if abs(direction[index]) < EPSILON:
            if abs(origin[index]) > half:
                return False
            continue
        first = (-half - origin[index]) / direction[index]
        second = (half - origin[index]) / direction[index]
        enter = max(enter, min(first, second))
        exit_ = min(exit_, max(first, second))
        if enter > exit_:
            return False
    if enter >= exit_:
        return False
    if interior:
        midpoint = origin + ((enter + exit_) / 2) * direction
        return all(abs(midpoint[index]) < half - EPSILON for index, half in enumerate(extents))
    return True


def rectangle_corners_xz(entity):
    """The four oriented footprint corners in world XZ, or ``None`` when degenerate.

    Public form of the existing helper used by footprint distance. It describes the resolved
    footprint, not an axis-aligned bounding box, so rotated entities keep their true corners.
    """
    axes = _axes(entity)
    if axes[0] is None or axes[1] is None:
        return None
    centre = xz(entity.center)
    axis_x, axis_z = axes
    return [centre + sx * entity.half[0] * axis_x + sz * entity.half[2] * axis_z
            for sx, sz in ((-1, -1), (-1, 1), (1, 1), (1, -1))]


# Backwards-compatible private name used by the existing geometry above.
_rectangle_corners_xz = rectangle_corners_xz


def _cross2(first, second):
    return first[0] * second[1] - first[1] * second[0]


def _segments_intersect(first_a, first_b, second_a, second_b):
    def orient(a, b, c):
        return _cross2((b[0] - a[0], b[1] - a[1]), (c[0] - a[0], c[1] - a[1]))

    def on_segment(a, b, c):
        return (abs(orient(a, b, c)) <= EPSILON
                and min(a[0], b[0]) - EPSILON <= c[0] <= max(a[0], b[0]) + EPSILON
                and min(a[1], b[1]) - EPSILON <= c[1] <= max(a[1], b[1]) + EPSILON)

    first_c = orient(first_a, first_b, second_a)
    first_d = orient(first_a, first_b, second_b)
    second_c = orient(second_a, second_b, first_a)
    second_d = orient(second_a, second_b, first_b)
    if ((first_c > EPSILON and first_d < -EPSILON) or (first_c < -EPSILON and first_d > EPSILON)) and \
       ((second_c > EPSILON and second_d < -EPSILON) or (second_c < -EPSILON and second_d > EPSILON)):
        return True
    return (on_segment(first_a, first_b, second_a) or on_segment(first_a, first_b, second_b)
            or on_segment(second_a, second_b, first_a) or on_segment(second_a, second_b, first_b))


def _point_segment_distance(point, first, second):
    delta = second - first
    length_squared = float(np.dot(delta, delta))
    if length_squared < EPSILON:
        return float(np.linalg.norm(point - first))
    ratio = float(np.dot(point - first, delta)) / length_squared
    ratio = min(1.0, max(0.0, ratio))
    closest = first + ratio * delta
    return float(np.linalg.norm(point - closest))


def rect_distance_xz(first, second):
    """Minimum boundary distance between two oriented footprints; 0 when they meet."""
    first_corners = _rectangle_corners_xz(first)
    second_corners = _rectangle_corners_xz(second)
    if first_corners is None or second_corners is None:
        return None
    for corner in first_corners:
        if inside_footprint((corner[0], 0.0, corner[1]), second):
            return 0.0
    for corner in second_corners:
        if inside_footprint((corner[0], 0.0, corner[1]), first):
            return 0.0
    first_edges = list(zip(first_corners, first_corners[1:] + first_corners[:1]))
    second_edges = list(zip(second_corners, second_corners[1:] + second_corners[:1]))
    for first_a, first_b in first_edges:
        for second_a, second_b in second_edges:
            if _segments_intersect(first_a, first_b, second_a, second_b):
                return 0.0
    best = float('inf')
    for first_a, first_b in first_edges:
        for second_a, second_b in second_edges:
            best = min(best,
                       _point_segment_distance(first_a, second_a, second_b),
                       _point_segment_distance(first_b, second_a, second_b),
                       _point_segment_distance(second_a, first_a, first_b),
                       _point_segment_distance(second_b, first_a, first_b))
    return best


def clip_segment_to_frame(first, second):
    """Clip a screen-space segment to the real frame; None when it never enters."""
    x0, y0 = float(first[0]), float(first[1])
    x1, y1 = float(second[0]), float(second[1])
    dx, dy = x1 - x0, y1 - y0
    lower, upper = 0.0, 1.0
    for numerator, denominator in ((x0, -dx), (1.0 - x0, dx), (y0, -dy), (1.0 - y0, dy)):
        if abs(denominator) < EPSILON:
            if numerator < -EPSILON:
                return None
            continue
        ratio = numerator / denominator
        if denominator < 0:
            if ratio > upper:
                return None
            lower = max(lower, ratio)
        else:
            if ratio < lower:
                return None
            upper = min(upper, ratio)
        if lower > upper:
            return None
    return ((x0 + lower * dx, y0 + lower * dy),
            (x0 + upper * dx, y0 + upper * dy), lower, upper)


def project_worktop_axis(pose, entity, aspect):
    """Near-plane-clipped top axis as an adaptively sampled distorted screen polyline."""
    axes = furniture_axes(entity)
    if axes is None:
        return None
    centre = np.array(entity.center, dtype=float)
    centre[1] += entity.half[1]
    axis = np.array([axes['long_axis'][0], 0.0, axes['long_axis'][1]])
    offset = axis * axes['half_length']
    first_view = np.array(_to_camera(pose, tuple(centre - offset)), dtype=float)
    second_view = np.array(_to_camera(pose, tuple(centre + offset)), dtype=float)
    near_plane_clipped = first_view[2] <= NEAR_CLIP or second_view[2] <= NEAR_CLIP
    if first_view[2] <= NEAR_CLIP and second_view[2] <= NEAR_CLIP:
        return None
    if first_view[2] <= NEAR_CLIP:
        first_view += (second_view - first_view) * ((NEAR_CLIP - first_view[2]) / (second_view[2] - first_view[2]))
    elif second_view[2] <= NEAR_CLIP:
        second_view += (first_view - second_view) * ((NEAR_CLIP - second_view[2]) / (first_view[2] - second_view[2]))
    def screen(view):
        x, y = _screen(pose, view, aspect)
        return (x, y, float(view[2]))
    def deviation(point, a, b):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        return math.hypot(point[0] - a[0], point[1] - a[1]) if length < EPSILON else abs(dx * (a[1] - point[1]) - (a[0] - point[0]) * dy) / length
    def sample(a, b, pa, pb, level):
        q1, mid, q3 = (a * .75 + b * .25, (a + b) * .5, a * .25 + b * .75)
        p1, pm, p3 = screen(q1), screen(mid), screen(q3)
        error = max(deviation(p, pa, pb) for p in (p1, pm, p3))
        if error <= .00025:
            return [pa, pb], True
        if level >= 16:
            return [pa, pb], False
        left, left_ok = sample(a, mid, pa, pm, level + 1)
        right, right_ok = sample(mid, b, pm, pb, level + 1)
        return left[:-1] + right, left_ok and right_ok
    first, second = screen(first_view), screen(second_view)
    points, converged = (sample(first_view, second_view, first, second, 0) if pose.distortion
                         else ([first, second], True))
    if first[2] > second[2]:
        points.reverse()
    near, far = points[0], points[-1]
    return {'first': first, 'second': second, 'near': near, 'far': far,
            'screen_dx': far[0] - near[0], 'screen_dy': far[1] - near[1],
            'depth_delta_m': far[2] - near[2], 'polyline': points,
            'near_plane_clipped': near_plane_clipped, 'sampling_converged': converged}


def screen_axis_direction(dx, dy):
    """Plain screen direction of a projected segment."""
    if abs(dx) < .02 and abs(dy) < .02:
        return 'a point'
    parts = []
    if abs(dy) > .02:
        parts.append('downward' if dy > 0 else 'upward')
    if abs(dx) > .02:
        parts.append('screen-right' if dx > 0 else 'screen-left')
    if abs(dy) <= .25 * abs(dx):
        return 'roughly horizontal toward ' + ('screen-right' if dx > 0 else 'screen-left')
    if abs(dx) <= .25 * abs(dy):
        return 'roughly vertical ' + ('downward' if dy > 0 else 'upward')
    return 'diagonally ' + ' '.join(parts)


def interval_relation(first, second, eps=1e-6):
    first_a, first_b = first
    second_a, second_b = second
    overlap = max(0.0, min(first_b, second_b) - max(first_a, second_a))
    if first_b < second_a - eps:
        return 'before', 0.0
    if second_b < first_a - eps:
        return 'after', 0.0
    if overlap > eps:
        return 'overlap', overlap
    return 'touching', 0.0


def screen_relationship(first_bounds, second_bounds):
    return {
        'horizontal': interval_relation((first_bounds[0], first_bounds[2]),
                                        (second_bounds[0], second_bounds[2])),
        'vertical': interval_relation((first_bounds[1], first_bounds[3]),
                                      (second_bounds[1], second_bounds[3])),
    }


def overlap_fraction_of(first_bounds, second_bounds):
    """How much of the second horizontal interval is covered by the first."""
    width = second_bounds[2] - second_bounds[0]
    if width < EPSILON:
        return 0.0
    overlap = max(0.0, min(first_bounds[2], second_bounds[2]) - max(first_bounds[0], second_bounds[0]))
    return overlap / width


def ray_distance(origin, direction, entity):
    """Distance to the oriented box along a unit horizontal direction, or None."""
    unit = unit_xz(direction)
    if unit is None:
        return None
    hit = _ray_box(origin, (unit[0], 0.0, unit[1]), entity)
    if hit is None or hit < .02:
        return None
    return float(hit)


def nearest_surface(origin, direction, entities, keys):
    best = None
    for entity in entities:
        if entity.key not in keys:
            continue
        distance = ray_distance(origin, direction, entity)
        if distance is None:
            continue
        if best is None or distance < best[1]:
            best = (entity, distance)
    return best


def visible_surface_depth(ids, depth_buffer, entity_index):
    """Camera-space Z of the pixels this entity owns in the resolved ID buffer."""
    mask = ((ids == entity_index + 1) & np.isfinite(depth_buffer) & (depth_buffer > 0))
    if not mask.any():
        return None
    z = 1.0 / depth_buffer[mask].astype(np.float64)
    return {'near_m': float(z.min()), 'median_m': float(np.median(z)), 'far_m': float(z.max())}


def surface_samples_around(ids, depth_buffer, bounds, exclude_index, pad_x=.35, pad_y=.25):
    """Entity IDs present in the visible area around a raster bounds, with depth ranges."""
    height, width = ids.shape
    left, top, right, bottom = bounds
    span_x = max(right - left, .02) * pad_x
    span_y = max(bottom - top, .02) * pad_y
    x0 = max(0, int((left - span_x) * width))
    x1 = min(width, int(math.ceil((right + span_x) * width)))
    y0 = max(0, int((top - span_y) * height))
    y1 = min(height, int(math.ceil((bottom + span_y) * height)))
    if x1 <= x0 or y1 <= y0:
        return {}
    region_ids = ids[y0:y1, x0:x1]
    region_depth = depth_buffer[y0:y1, x0:x1]
    result = {}
    for value in np.unique(region_ids):
        if value <= 0 or value - 1 == exclude_index:
            continue
        mask = (region_ids == value) & np.isfinite(region_depth) & (region_depth > 0)
        count = int(mask.sum())
        if not count:
            continue
        z = 1.0 / region_depth[mask].astype(np.float64)
        result[int(value) - 1] = [float(z.min()), float(z.max()), count]
    return result
