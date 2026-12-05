"""Scalar and batched CPU ray intersections.

Two query families stay deliberately separate:

* oriented boxes (OBB) for camera and face placement checks;
* the exact triangle meshes used by the previs for physical occlusion.

The batched routines reproduce the arithmetic order of the scalar reference in
``projection.py``. Directions are ``target - origin`` and are never normalised, so a hit
distance is a fraction of the segment.
"""

import math

import numpy as np

# Bound the temporary arrays created by a batch.
MAX_RAY_BOX_PAIRS = 65536
MAX_RAY_TRIANGLE_PAIRS = 262144


def _as_rays(array):
    values = np.asarray(array, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, 3)
    return values


def ray_box_scalar(origin, direction, entity, epsilon=1e-9):
    """Reference slab test, identical to ``projection._ray_box``."""
    ox = origin[0] - entity.center[0]
    oy = origin[1] - entity.center[1]
    oz = origin[2] - entity.center[2]
    local_origin = (
        ox * entity.right[0] + oy * entity.right[1] + oz * entity.right[2],
        oy,
        ox * entity.forward[0] + oy * entity.forward[1] + oz * entity.forward[2],
    )
    local_direction = (
        direction[0] * entity.right[0] + direction[1] * entity.right[1] + direction[2] * entity.right[2],
        direction[1],
        direction[0] * entity.forward[0] + direction[1] * entity.forward[1] + direction[2] * entity.forward[2],
    )
    enter, exit_ = -math.inf, math.inf
    for axis in range(3):
        start = local_origin[axis]
        step = local_direction[axis]
        half = entity.half[axis]
        if abs(step) < epsilon:
            if start < -half or start > half:
                return None
            continue
        low = (-half - start) / step
        high = (half - start) / step
        if low > high:
            low, high = high, low
        enter = max(enter, low)
        exit_ = min(exit_, high)
        if enter > exit_:
            return None
    if exit_ < 0:
        return None
    return max(enter, 0.0)


def ray_box_batch(origins, directions, centers, right, forward, half, epsilon=1e-9):
    """Distances for every ray/box pair, ``inf`` where the segment misses.

    Returns an array of shape ``[rays, boxes]``.
    """
    origins = _as_rays(origins)
    directions = _as_rays(directions)
    centers = _as_rays(centers)
    right = _as_rays(right)
    forward = _as_rays(forward)
    half = _as_rays(half)
    ray_count = len(origins)
    box_count = len(centers)
    result = np.full((ray_count, box_count), np.inf, dtype=np.float64)
    if ray_count == 0 or box_count == 0:
        return result
    chunk = max(1, MAX_RAY_BOX_PAIRS // box_count)
    for start in range(0, ray_count, chunk):
        stop = min(ray_count, start + chunk)
        origin = origins[start:stop]
        direction = directions[start:stop]
        offset = origin[:, None, :] - centers[None, :, :]
        local_x = (offset[..., 0] * right[None, :, 0]
                   + offset[..., 1] * right[None, :, 1]
                   + offset[..., 2] * right[None, :, 2])
        local_z = (offset[..., 0] * forward[None, :, 0]
                   + offset[..., 1] * forward[None, :, 1]
                   + offset[..., 2] * forward[None, :, 2])
        local_origin = np.stack((local_x, offset[..., 1], local_z), axis=-1)
        direction_x = (direction[:, 0, None] * right[None, :, 0]
                       + direction[:, 1, None] * right[None, :, 1]
                       + direction[:, 2, None] * right[None, :, 2])
        direction_z = (direction[:, 0, None] * forward[None, :, 0]
                       + direction[:, 1, None] * forward[None, :, 1]
                       + direction[:, 2, None] * forward[None, :, 2])
        local_direction = np.stack(
            (direction_x,
             np.broadcast_to(direction[:, 1, None], local_x.shape),
             direction_z),
            axis=-1)
        parallel = np.abs(local_direction) < epsilon
        invalid_parallel = parallel & (
            (local_origin < -half[None, :, :]) | (local_origin > half[None, :, :]))
        safe_direction = np.where(parallel, 1.0, local_direction)
        low = (-half[None, :, :] - local_origin) / safe_direction
        high = (half[None, :, :] - local_origin) / safe_direction
        axis_enter = np.where(parallel, -np.inf, np.minimum(low, high))
        axis_exit = np.where(parallel, np.inf, np.maximum(low, high))
        enter = np.max(axis_enter, axis=-1)
        exit_ = np.min(axis_exit, axis=-1)
        valid = (~np.any(invalid_parallel, axis=-1)) & (enter <= exit_) & (exit_ >= 0.0)
        result[start:stop] = np.where(valid, np.maximum(enter, 0.0), np.inf)
    return result


def point_in_box_batch(points, centers, right, forward, half):
    """Boolean ``[points, boxes]`` for strict containment used by camera clearance."""
    points = _as_rays(points)
    centers = _as_rays(centers)
    right = _as_rays(right)
    forward = _as_rays(forward)
    half = _as_rays(half)
    if len(points) == 0 or len(centers) == 0:
        return np.zeros((len(points), len(centers)), dtype=bool)
    offset = points[:, None, :] - centers[None, :, :]
    local_x = (offset[..., 0] * right[None, :, 0]
               + offset[..., 1] * right[None, :, 1]
               + offset[..., 2] * right[None, :, 2])
    local_z = (offset[..., 0] * forward[None, :, 0]
               + offset[..., 1] * forward[None, :, 1]
               + offset[..., 2] * forward[None, :, 2])
    return ((np.abs(local_x) < half[None, :, 0])
            & (np.abs(offset[..., 1]) < half[None, :, 1])
            & (np.abs(local_z) < half[None, :, 2]))


def intersect_triangle_geometry(origins, directions, prepared):
    """Nearest positive hit per ray for one prepared triangle geometry.

    Returns ``[rays]`` with ``inf`` where nothing is hit. The filters and culling match
    ``projection._ray_opaque`` exactly: ``det > 1e-10``, barycentric tolerances
    ``-1e-7`` and ``distance >= 0``.
    """
    origins = _as_rays(origins)
    directions = _as_rays(directions)
    vertices0 = prepared.vertices0
    edge1 = prepared.edge1
    edge2 = prepared.edge2
    ray_count = len(origins)
    triangle_count = prepared.triangle_count
    result = np.full(ray_count, np.inf, dtype=np.float64)
    if ray_count == 0 or triangle_count == 0:
        return result
    chunk = max(1, MAX_RAY_TRIANGLE_PAIRS // triangle_count)
    for start in range(0, ray_count, chunk):
        stop = min(ray_count, start + chunk)
        origin = origins[start:stop, None, :]
        direction = directions[start:stop, None, :]
        hx = direction[..., 1] * edge2[None, :, 2] - direction[..., 2] * edge2[None, :, 1]
        hy = direction[..., 2] * edge2[None, :, 0] - direction[..., 0] * edge2[None, :, 2]
        hz = direction[..., 0] * edge2[None, :, 1] - direction[..., 1] * edge2[None, :, 0]
        det = (edge1[None, :, 0] * hx + edge1[None, :, 1] * hy + edge1[None, :, 2] * hz)
        valid = det > 1e-10
        inverse = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
        sx = origin[..., 0] - vertices0[None, :, 0]
        sy = origin[..., 1] - vertices0[None, :, 1]
        sz = origin[..., 2] - vertices0[None, :, 2]
        u = inverse * (sx * hx + sy * hy + sz * hz)
        qx = sy * edge1[None, :, 2] - sz * edge1[None, :, 1]
        qy = sz * edge1[None, :, 0] - sx * edge1[None, :, 2]
        qz = sx * edge1[None, :, 1] - sy * edge1[None, :, 0]
        v = inverse * (qx * direction[..., 0] + qy * direction[..., 1] + qz * direction[..., 2])
        distance = inverse * (edge2[None, :, 0] * qx + edge2[None, :, 1] * qy
                              + edge2[None, :, 2] * qz)
        valid &= (u >= -1e-7) & (v >= -1e-7) & (u + v <= 1 + 1e-7) & (distance >= 0)
        nearest = np.min(np.where(valid, distance, np.inf), axis=1)
        result[start:stop] = nearest
    return result
