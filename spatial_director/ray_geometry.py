"""Immutable ray geometry prepared once for each unique entity spatial state.

The renderer's ``opaque_triangles`` remains the single source of truth for the physical
mesh. This module only removes the repeated edge arithmetic and keeps a bounded cache of
the prepared arrays. Coordinates are never rounded: a state that differs by one micrometre
is a different state.
"""

from collections import OrderedDict
from dataclasses import dataclass
import threading

import numpy as np


@dataclass
class PreparedBox:
    center: np.ndarray
    half: np.ndarray
    right: np.ndarray
    forward: np.ndarray


@dataclass
class PreparedTriangles:
    vertices0: np.ndarray
    edge1: np.ndarray
    edge2: np.ndarray
    triangle_count: int

    @property
    def nbytes(self):
        return (self.vertices0.nbytes + self.edge1.nbytes + self.edge2.nbytes)


def _stable(value):
    """A hashable, order-preserving representation without numeric rounding."""
    if isinstance(value, dict):
        return tuple((str(key), _stable(value[key])) for key in sorted(value))
    if isinstance(value, (list, tuple)):
        return tuple(_stable(item) for item in value)
    if isinstance(value, bool):
        return ('bool', value)
    if isinstance(value, int):
        return ('int', value)
    if isinstance(value, float):
        return ('float', value)
    return ('other', repr(value))


def geometry_state_key(entity):
    """Every field that can change the entity's physical triangle mesh."""
    return (
        entity.key,
        entity.kind,
        entity.primitive,
        bool(entity.present),
        tuple(entity.center),
        tuple(entity.half),
        tuple(entity.right),
        tuple(entity.forward),
        tuple(entity.up),
        entity.eye_height,
        _stable(entity.occlusion_geometry),
    )


def prepare_triangles(entity):
    """Build the reusable vertex/edge arrays from the exact previs mesh."""
    from .render import opaque_triangles
    triangles = opaque_triangles(entity)
    if not len(triangles):
        empty = np.empty((0, 3), dtype=np.float64)
        return PreparedTriangles(empty, empty, empty, 0)
    vertices = np.asarray(triangles, dtype=np.float64)
    vertices0 = np.ascontiguousarray(vertices[:, 0], dtype=np.float64)
    edge1 = np.ascontiguousarray(vertices[:, 1] - vertices[:, 0], dtype=np.float64)
    edge2 = np.ascontiguousarray(vertices[:, 2] - vertices[:, 0], dtype=np.float64)
    return PreparedTriangles(vertices0, edge1, edge2, len(vertices0))


class GeometryCache:
    """Bounded LRU of prepared triangle meshes for one execution session."""

    def __init__(self, max_bytes=64 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.size = 0
        self.entries = OrderedDict()
        self.lock = threading.Lock()
        self._identity = {}
        self.hits = 0
        self.misses = 0
        self.preparation_seconds = 0.0

    def state_key(self, entity):
        identity = id(entity)
        fingerprint = (entity.center, entity.half, entity.right, entity.up, entity.forward,
                       entity.eye_height, entity.primitive, entity.kind, entity.present,
                       id(entity.occlusion_geometry))
        record = self._identity.get(identity)
        if record is not None and record[0] is entity and record[1] == fingerprint:
            return record[2]
        key = geometry_state_key(entity)
        if len(self._identity) > 200000:
            self._identity.clear()
        self._identity[identity] = (entity, fingerprint, key)
        return key

    def triangles(self, entity):
        key = self.state_key(entity)
        with self.lock:
            prepared = self.entries.get(key)
            if prepared is not None:
                self.entries.move_to_end(key)
                self.hits += 1
                return prepared
        self.misses += 1
        import time
        start = time.perf_counter()
        prepared = prepare_triangles(entity)
        self.preparation_seconds += time.perf_counter() - start
        with self.lock:
            previous = self.entries.pop(key, None)
            if previous is not None:
                self.size -= previous.nbytes
            if prepared.nbytes <= self.max_bytes:
                while self.size + prepared.nbytes > self.max_bytes and self.entries:
                    _, removed = self.entries.popitem(last=False)
                    self.size -= removed.nbytes
                self.entries[key] = prepared
                self.size += prepared.nbytes
        return prepared

    def clear(self):
        with self.lock:
            self.entries.clear()
            self._identity.clear()
            self.size = 0


def box_arrays(entities):
    """Centres, right, forward and half extents for an ordered entity list."""
    count = len(entities)
    centers = np.empty((count, 3), dtype=np.float64)
    right = np.empty((count, 3), dtype=np.float64)
    forward = np.empty((count, 3), dtype=np.float64)
    half = np.empty((count, 3), dtype=np.float64)
    for index, entity in enumerate(entities):
        centers[index] = entity.center
        right[index] = entity.right
        forward[index] = entity.forward
        half[index] = entity.half
    return centers, right, forward, half
