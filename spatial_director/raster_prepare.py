"""Prepare camera-space triangles and ordered tile lists for CUDA rasterization."""

import numpy as np

from .projection import NEAR_CLIP
from .render import _clip_near


def prepare_raster_triangles(pose, mesh, width, height):
    if not len(mesh.triangles):
        return (np.empty((0, 10), np.float32), np.empty(0, np.int32),
                np.empty((0, 4), np.int32))
    offset = mesh.vertices - np.asarray(pose.position, dtype=np.float32)
    camera = np.stack((offset @ np.asarray(pose.right, dtype=np.float32),
                       offset @ np.asarray(pose.up, dtype=np.float32),
                       offset @ np.asarray(pose.forward, dtype=np.float32)), axis=1)
    facing = np.einsum('ij,ij->i', mesh.normals,
                       np.asarray(pose.position, dtype=np.float32) - mesh.centers)
    triangles = camera[mesh.triangles]
    visible = np.nonzero((facing > 0) & (triangles[:, :, 2].max(axis=1) > NEAR_CLIP))[0]
    visible_triangles = triangles[visible]
    crossing = np.nonzero(visible_triangles[:, :, 2].min(axis=1) <= NEAR_CLIP)[0]
    clipped = {index: _clip_near(visible_triangles[index]) for index in crossing}
    counts = np.ones(len(visible), dtype=np.int32)
    for index, pieces in clipped.items():
        counts[index] = len(pieces)
    if not counts.sum():
        return (np.empty((0, 10), np.float32), np.empty(0, np.int32),
                np.empty((0, 4), np.int32))
    starts = np.cumsum(counts) - counts
    tri = np.empty((int(counts.sum()), 3, 3), dtype=np.float32)
    ordinary = np.ones(len(visible), dtype=bool)
    ordinary[crossing] = False
    tri[starts[ordinary]] = visible_triangles[ordinary]
    for index, pieces in clipped.items():
        tri[starts[index]:starts[index] + counts[index]] = pieces
    parents = np.repeat(visible, counts)
    x = (tri[:, :, 0] / (tri[:, :, 2] * pose.tan_half * (width / height)) + 1.0) * 0.5 * width - 0.5
    y = (1.0 - tri[:, :, 1] / (tri[:, :, 2] * pose.tan_half)) * 0.5 * height - 0.5
    inverse = 1.0 / tri[:, :, 2]
    area = (x[:, 1] - x[:, 0]) * (y[:, 2] - y[:, 0]) - (x[:, 2] - x[:, 0]) * (y[:, 1] - y[:, 0])
    bounds = np.stack((np.maximum(0, np.floor(x.min(axis=1))), np.minimum(width - 1, np.ceil(x.max(axis=1))),
                       np.maximum(0, np.floor(y.min(axis=1))), np.minimum(height - 1, np.ceil(y.max(axis=1)))), axis=1)
    valid = (bounds[:, 0] <= bounds[:, 1]) & (bounds[:, 2] <= bounds[:, 3]) & (np.abs(area) >= 1e-9)
    packed = np.concatenate((np.stack((x, y, inverse), axis=2).reshape(-1, 9), area[:, None]), axis=1)
    return packed[valid].astype(np.float32), np.asarray(parents, np.int32)[valid], bounds[valid].astype(np.int32)


def tile_triangles(bounds, width, height):
    nx, ny = (width + 15) // 16, (height + 15) // 16
    if not len(bounds):
        return np.zeros(nx * ny + 1, np.int32), np.empty(0, np.int32)
    x0, x1, y0, y1 = (bounds[:, i] // 16 for i in range(4))
    spans = x1 - x0 + 1
    counts = spans * (y1 - y0 + 1)
    triangles = np.repeat(np.arange(len(bounds), dtype=np.int32), counts)
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    local = np.arange(len(triangles)) - offsets
    tiles = (np.repeat(y0, counts) + local // np.repeat(spans, counts)) * nx + np.repeat(x0, counts) + local % np.repeat(spans, counts)
    order = np.argsort(tiles, kind='stable')
    counts = np.bincount(tiles, minlength=nx * ny)
    return np.concatenate(([0], np.cumsum(counts))).astype(np.int32), triangles[order]
