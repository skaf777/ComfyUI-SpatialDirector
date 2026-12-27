"""One execution-scoped ray engine for Smart Camera, OTS, visibility and peripheral context.

The engine is deliberately a calculator, not a second spatial model. It answers the same
questions as the original CPU functions with the same arithmetic and semantics:

* oriented boxes for placement and face checks,
* the exact previs triangle meshes for physical occlusion.

It adds prepared geometry, an exact query cache, batched CPU kernels, an optional CUDA
kernel and a motion snapshot cache. When no session is active every public wrapper in
``projection`` falls back to its original scalar implementation.
"""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import os
import threading
import warnings

import numpy as np

from .performance import Performance
from .ray_cpu import (intersect_triangle_geometry, point_in_box_batch, ray_box_batch,
                      ray_box_scalar)
from .ray_geometry import GeometryCache, box_arrays
from .spatial_query_cache import SpatialQueryCache

HIT_EPSILON = 1e-4
RAY_MODE_ENV = 'SPATIALDIRECTOR_RAY_MODE'
RAY_CUDA_THRESHOLD_ENV = 'SPATIALDIRECTOR_RAY_CUDA_THRESHOLD'
DEFAULT_RAY_CUDA_THRESHOLD = 32768
MOTION_CACHE_LIMIT = 1024
# Small scalar checks are faster than building numpy batches and cache keys.
SMALL_RAY_PAIRS = 64
SMALL_ENTITY_COUNT = 8

_active = ContextVar('spatialdirector_ray_session', default=None)
_MISSING = object()


def active_ray_session():
    return _active.get()


def ray_mode(backend=None):
    """``legacy``, ``optimized_cpu`` or ``auto`` for the current execution."""
    value = os.environ.get(RAY_MODE_ENV, '').strip().lower()
    if value in ('legacy', 'optimized_cpu', 'auto'):
        return value
    return 'auto' if backend is not None else 'optimized_cpu'


class MotionStateCache:
    """Exact-time snapshots of character motion for one session."""

    def __init__(self, limit=MOTION_CACHE_LIMIT):
        self.limit = limit
        self.entries = OrderedDict()
        self.refs = {}
        self.lock = threading.Lock()

    def get(self, motion, time_s):
        identity = id(motion)
        record = self.refs.get(identity)
        if record is not motion:
            self.refs[identity] = motion
            self.entries.clear()
        key = (identity, float(time_s))
        with self.lock:
            value = self.entries.get(key)
            if value is not None:
                self.entries.move_to_end(key)
                return value
        return None

    def put(self, motion, time_s, value):
        identity = id(motion)
        self.refs.setdefault(identity, motion)
        key = (identity, float(time_s))
        with self.lock:
            self.entries[key] = value
            while len(self.entries) > self.limit:
                self.entries.popitem(last=False)


class RaySession:
    def __init__(self, backend=None, mode=None, performance=None):
        self.backend = backend
        self.mode = mode or ray_mode(backend)
        if performance is None:
            from .raster_backend import active_performance
            performance = active_performance()
        self.performance = performance or Performance()
        self.geometry_cache = GeometryCache()
        self.query_cache = SpatialQueryCache()
        self.motion_cache = MotionStateCache()
        self.statistics = {
            'ray_box_queries': 0, 'ray_opaque_queries': 0, 'unique_rays': 0,
            'reused_rays': 0, 'triangles_checked': 0, 'cpu_batches': 0,
            'cuda_batches': 0, 'cuda_fallbacks': 0,
        }
        self._lock = threading.Lock()
        self._cuda = None
        self._cuda_disabled = self.mode != 'auto' or backend is None
        self.cuda_threshold = int(os.environ.get(RAY_CUDA_THRESHOLD_ENV,
                                                 DEFAULT_RAY_CUDA_THRESHOLD))
        self._modes = {}

    # --- lifecycle -----------------------------------------------------------------------------------------------
    def __enter__(self):
        self._token = _active.set(self)
        return self

    def __exit__(self, exc_type, exc, traceback):
        _active.reset(self._token)
        self.close()
        return False

    def close(self):
        if self._cuda is not None:
            try:
                self._cuda.close()
            except Exception:
                pass
            self._cuda = None

    # --- identity helpers ----------------------------------------------------------------------------------------
    def state_key(self, entity):
        return self.geometry_cache.state_key(entity)

    def _states(self, entities):
        return tuple(self.state_key(entity) for entity in entities)

    def _cuda_backend(self):
        if self._cuda_disabled:
            return None
        if self._cuda is None:
            try:
                from .ray_cuda import RayCudaBackend
                self._cuda = RayCudaBackend(self.backend)
            except Exception as exc:
                self._cuda_disabled = True
                warnings.warn(f'SpatialDirector ray CUDA unavailable; using CPU: {exc}', RuntimeWarning)
                return None
        return self._cuda

    # --- scalar opacity ------------------------------------------------------------------------------------------
    def ray_opaque(self, origin, direction, entity):
        key = ('ray_opaque', self.state_key(entity), tuple(origin), tuple(direction))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            self.statistics['reused_rays'] += 1
            return cached
        self.statistics['ray_opaque_queries'] += 1
        value = self._opaque_scalar(origin, direction, entity)
        self.query_cache.put(key, value)
        return value

    def _opaque_scalar(self, origin, direction, entity):
        from .render import occlusion_mode
        if entity.kind in ('opening', 'placeholder'):
            return None
        if not entity.is_character:
            mode = occlusion_mode(entity.occlusion_geometry)
            if mode not in ('solid', 'components'):
                return None
            if mode == 'solid' and ray_box_scalar(origin, direction, entity) is None:
                return None
        prepared = self.geometry_cache.triangles(entity)
        if not prepared.triangle_count:
            return None
        hit = intersect_triangle_geometry((origin,), (direction,), prepared)[0]
        self.statistics['triangles_checked'] += prepared.triangle_count
        return float(hit) if np.isfinite(hit) else None

    # --- batch opacity -------------------------------------------------------------------------------------------
    def entity_mode(self, entity):
        key = self.geometry_cache.state_key(entity)
        mode = self._modes.get(key)
        if mode is None:
            from .render import occlusion_mode
            if entity.kind in ('opening', 'placeholder'):
                mode = 'none'
            elif entity.is_character:
                mode = 'character'
            else:
                mode = occlusion_mode(entity.occlusion_geometry) or 'none'
            self._modes[key] = mode
        return mode

    def _is_occluder(self, entity):
        return self.entity_mode(entity) in ('character', 'solid', 'components')

    def opacity_distances(self, origin, directions, entity, prepared=None):
        """``[rays]`` nearest hit distance for one entity, ``inf`` where it misses."""
        directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        ray_count = len(directions)
        result = np.full(ray_count, np.inf, dtype=np.float64)
        mode = self.entity_mode(entity)
        if ray_count == 0 or mode not in ('character', 'solid', 'components'):
            return result
        prepared = prepared or self.geometry_cache.triangles(entity)
        if not prepared.triangle_count:
            return result
        origin_array = np.repeat(np.asarray(origin, dtype=np.float64)[None, :], ray_count, axis=0)
        candidates = np.arange(ray_count)
        if mode == 'solid':
            hits = ray_box_batch(origin_array, directions, *box_arrays([entity]))[:, 0]
            candidates = np.nonzero(np.isfinite(hits))[0]
        if not len(candidates):
            return result
        self.statistics['triangles_checked'] += prepared.triangle_count * len(candidates)
        result[candidates] = intersect_triangle_geometry(origin_array[candidates],
                                                         directions[candidates], prepared)
        return result

    def _selected_occluders(self, entities, exclude_key=None):
        return [entity for entity in entities
                if entity.key != exclude_key and self._is_occluder(entity)]

    def _hits_matrix(self, origin, directions, entities, exclude_key=None, allow_cuda=True):
        """Hit distances for every ray and every ordered occluder.

        One oriented-box batch rejects non-candidates for every solid object, then only
        the surviving rays are tested against the exact triangle mesh. Components and
        characters are never rejected by placement bounds.
        """
        selected = self._selected_occluders(entities, exclude_key)
        directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        ray_count = len(directions)
        result = np.full((ray_count, len(selected)), np.inf, dtype=np.float64)
        if not selected or not ray_count:
            return result, selected
        prepared = [self.geometry_cache.triangles(entity) for entity in selected]
        modes = [self.entity_mode(entity) for entity in selected]
        origin_array = np.repeat(np.asarray(origin, dtype=np.float64)[None, :], ray_count, axis=0)
        box_hits = None
        if any(mode == 'solid' for mode in modes):
            box_hits = ray_box_batch(origin_array, directions, *box_arrays(selected))
        workload = sum(item.triangle_count for item in prepared) * ray_count
        cuda = self._cuda_backend() if allow_cuda else None
        used_cuda = False
        if cuda is not None and workload >= self.cuda_threshold:
            try:
                geometries = [(self.state_key(entity), item) for entity, item in zip(selected, prepared)]
                matrix = cuda.intersect(origin_array, directions, geometries)
                self.statistics['cuda_batches'] += 1
                self.performance.count('RAY_BATCH_CUDA')
                result = self._verify_cuda_matrix(origin, directions, selected, prepared, matrix)
                used_cuda = True
            except Exception as exc:
                self.statistics['cuda_fallbacks'] += 1
                self._cuda_disabled = True
                warnings.warn(f'SpatialDirector ray CUDA failed; using CPU: {exc}', RuntimeWarning)
                result = np.full((ray_count, len(selected)), np.inf, dtype=np.float64)
        if not used_cuda:
            for column, prepared_geometry in enumerate(prepared):
                if not prepared_geometry.triangle_count:
                    continue
                mode = modes[column]
                if mode == 'solid':
                    candidates = np.nonzero(np.isfinite(box_hits[:, column]))[0]
                else:
                    candidates = np.arange(ray_count)
                if not len(candidates):
                    continue
                result[candidates, column] = intersect_triangle_geometry(
                    origin_array[candidates], directions[candidates], prepared_geometry)
            self.statistics['cpu_batches'] += 1
            self.performance.count('RAY_BATCH_CPU')
        elif box_hits is not None:
            for column, mode in enumerate(modes):
                if mode == 'solid':
                    result[~np.isfinite(box_hits[:, column]), column] = np.inf
        self.statistics['triangles_checked'] += sum(
            item.triangle_count for item in prepared) * ray_count
        self.performance.count('RAY_OPAQUE', ray_count * len(selected))
        return result, selected

    def _verify_cuda_matrix(self, origin, directions, entities, prepared, matrix):
        """Re-check numerically sensitive rays with the reference CPU kernel."""
        ray_count, column_count = matrix.shape
        sensitive = np.zeros((ray_count, column_count), dtype=bool)
        finite = np.isfinite(matrix)
        limited = 1.0 - HIT_EPSILON
        sensitive |= finite & ((matrix < 1e-9) | (np.abs(matrix - limited) < 1e-6))
        if column_count > 1:
            ordered = np.sort(np.where(finite, matrix, np.inf), axis=1)
            near_tie = np.zeros(ray_count, dtype=bool)
            for index in range(column_count - 1):
                both = np.isfinite(ordered[:, index]) & np.isfinite(ordered[:, index + 1])
                difference = np.zeros(ray_count, dtype=np.float64)
                difference[both] = np.abs(ordered[both, index] - ordered[both, index + 1])
                near_tie |= both & (difference < 1e-9)
            sensitive |= near_tie[:, None]
        if not sensitive.any():
            return matrix
        verified = matrix.copy()
        origin = np.asarray(origin, dtype=np.float64)
        for column, entity, geometry in zip(range(column_count), entities, prepared):
            rows = np.nonzero(sensitive[:, column])[0]
            if not len(rows):
                continue
            verified[rows, column] = intersect_triangle_geometry(
                np.repeat(origin[None, :], len(rows), axis=0), np.asarray(directions)[rows], geometry)
        return verified

    # --- occlusion -----------------------------------------------------------------------------------------------
    def occlusion(self, pose, entity, aspect, entities):
        from .projection import _screen, _sub, _to_camera, character_samples
        key = ('occlusion', pose.position, pose.target, pose.fov_y_deg, pose.tan_half,
               pose.distortion, aspect, self.state_key(entity), self._states(entities))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            samples, blocked, keys, fully = cached
            return {'samples': samples, 'blocked': blocked, 'occluders': set(keys),
                    'fully_occluded': fully}
        samples = character_samples(entity)
        in_frame_points = []
        for sample in samples:
            view = _to_camera(pose, sample)
            if view[2] <= 0.05:
                continue
            x, y = _screen(pose, view, aspect)
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                continue
            in_frame_points.append(sample)
        directions = np.asarray([_sub(point, pose.position) for point in in_frame_points],
                                dtype=np.float64).reshape(-1, 3)
        matrix, selected = self._hits_matrix(pose.position, directions, entities,
                                             exclude_key=entity.key)
        best = np.full(len(directions), 1.0 - HIT_EPSILON, dtype=np.float64)
        blocker = np.full(len(directions), -1, dtype=np.int32)
        for column in range(len(selected)):
            hits = matrix[:, column]
            mask = hits < best
            best[mask] = hits[mask]
            blocker[mask] = column
        blocked = int(np.count_nonzero(blocker >= 0))
        keys = sorted({selected[index].key for index in blocker[blocker >= 0]})
        fully = len(directions) > 0 and blocked == len(directions)
        result = {'samples': len(directions), 'blocked': blocked,
                  'occluders': set(keys), 'fully_occluded': fully}
        self.query_cache.put(key, (len(directions), blocked, tuple(keys), fully))
        return result

    def blocked_batch(self, origin, directions, entities, exclude_key=None,
                      threshold=1.0 - HIT_EPSILON):
        """Boolean ``[rays]``: any ordered occluder hit closer than ``threshold``."""
        directions = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        if len(directions) == 0:
            return np.zeros(0, dtype=bool)
        matrix, _ = self._hits_matrix(origin, directions, entities, exclude_key=exclude_key)
        return np.any(matrix < threshold, axis=1)

    # --- placement helpers ---------------------------------------------------------------------------------------
    def camera_clear(self, position, entities):
        physical = [entity for entity in entities if entity.kind not in ('opening', 'placeholder')]
        if len(physical) <= SMALL_ENTITY_COUNT:
            from .projection import _point_in_box
            return not any(_point_in_box(position, entity) for entity in physical)
        key = ('camera_clear', position, self._states(physical))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        if not physical:
            value = True
        else:
            boxes = box_arrays(physical)
            inside = point_in_box_batch((position,), *boxes)
            value = not bool(inside.any())
        self.query_cache.put(key, value)
        return value

    def face_visible(self, position, landmarks, entities, subject_key):
        selected = [entity for entity in entities
                    if entity.key != subject_key and entity.kind not in ('opening', 'placeholder')]
        points = list(landmarks.values())
        if len(selected) * max(1, len(points)) <= SMALL_RAY_PAIRS:
            for point in points:
                direction = (point[0] - position[0], point[1] - position[1],
                             point[2] - position[2])
                for entity in selected:
                    hit = ray_box_scalar(position, direction, entity)
                    if hit is not None and hit < 1.0 - HIT_EPSILON:
                        return False
            return True
        key = ('face_visible', position, tuple(landmarks.items()), subject_key,
               self._states(entities))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        if not selected or not points:
            value = True
        else:
            origins = np.repeat(np.asarray(position, dtype=np.float64)[None, :], len(points), axis=0)
            directions = np.asarray(points, dtype=np.float64) - np.asarray(position, dtype=np.float64)
            boxes = box_arrays(selected)
            hits = ray_box_batch(origins, directions, *boxes)
            self.statistics['ray_box_queries'] += len(points) * len(selected)
            value = not bool(np.any(hits < 1.0 - HIT_EPSILON))
        self.query_cache.put(key, value)
        return value

    def points_unobstructed(self, position, points, entities, exclude_keys):
        points = list(points)
        selected = [entity for entity in entities
                    if entity.key not in exclude_keys and entity.kind not in ('opening', 'placeholder')]
        if len(selected) * max(1, len(points)) <= SMALL_RAY_PAIRS:
            flags = []
            for point in points:
                direction = (point[0] - position[0], point[1] - position[1],
                             point[2] - position[2])
                blocked = False
                for entity in selected:
                    hit = ray_box_scalar(position, direction, entity)
                    if hit is not None and hit < 1.0 - HIT_EPSILON:
                        blocked = True
                        break
                flags.append(not blocked)
            return tuple(flags)
        key = ('points_unobstructed', position, tuple(points), tuple(sorted(exclude_keys)),
               self._states(entities))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        if not selected or not points:
            value = tuple(True for _ in points)
        else:
            origins = np.repeat(np.asarray(position, dtype=np.float64)[None, :], len(points), axis=0)
            directions = np.asarray(points, dtype=np.float64) - np.asarray(position, dtype=np.float64)
            boxes = box_arrays(selected)
            hits = ray_box_batch(origins, directions, *boxes)
            self.statistics['ray_box_queries'] += len(points) * len(selected)
            value = tuple(not bool(item) for item in np.any(hits < 1.0 - HIT_EPSILON, axis=1))
        self.query_cache.put(key, value)
        return value

    def positions_clear(self, positions, entities):
        """All camera sample points outside the physical boxes."""
        positions = tuple(tuple(point) for point in positions)
        physical = [entity for entity in entities if entity.kind not in ('opening', 'placeholder')]
        key = ('positions_clear', positions, self._states(physical))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        if not physical or not positions:
            value = True
        else:
            boxes = box_arrays(physical)
            inside = point_in_box_batch(positions, *boxes)
            value = not bool(inside.any())
        self.query_cache.put(key, value)
        return value

    def segments_clear(self, positions, entities):
        """All swept camera segments stay outside the physical boxes."""
        positions = tuple(tuple(point) for point in positions)
        physical = [entity for entity in entities if entity.kind not in ('opening', 'placeholder')]
        key = ('segments_clear', positions, self._states(physical))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        if not physical or len(positions) < 2:
            value = True
        else:
            starts = np.asarray(positions[:-1], dtype=np.float64)
            ends = np.asarray(positions[1:], dtype=np.float64)
            hits = ray_box_batch(starts, ends - starts, *box_arrays(physical))
            self.statistics['ray_box_queries'] += len(starts) * len(physical)
            value = not bool(np.any(hits <= 1.0))
        self.query_cache.put(key, value)
        return value

    def segment_clear(self, start, end, entities):
        key = ('segment_clear', start, end, self._states(entities))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        physical = [entity for entity in entities if entity.kind not in ('opening', 'placeholder')]
        if not physical:
            value = True
        else:
            boxes = box_arrays(physical)
            direction = (end[0] - start[0], end[1] - start[1], end[2] - start[2])
            hits = ray_box_batch((start,), (direction,), *boxes)
            self.statistics['ray_box_queries'] += len(physical)
            value = not bool(np.any(hits <= 1.0))
        self.query_cache.put(key, value)
        return value

    def view_allowed(self, subject, position, eye, facing):
        from .projection import _view_angle, VIEW_ANGLE_RANGES
        key = ('view_allowed', subject['view'], position, eye, facing)
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        low, high = VIEW_ANGLE_RANGES[subject['view']]
        value = low - 1e-6 <= _view_angle(position, eye, facing) <= high + 1e-6
        self.query_cache.put(key, value)
        return value

    def project_entity(self, pose, entity, aspect):
        key = ('project_entity', pose.position, pose.target, pose.fov_y_deg, pose.tan_half,
               pose.distortion, aspect, self.state_key(entity))
        cached = self.query_cache.get(key, _MISSING)
        if cached is not _MISSING:
            return dict(cached)
        from .projection import project_entity_uncached
        value = project_entity_uncached(pose, entity, aspect)
        if 'bbox' in value:
            value['bbox'] = tuple(value['bbox'])
        self.query_cache.put(key, dict(value))
        return dict(value)

    # --- motion --------------------------------------------------------------------------------------------------
    def motion_entities(self, motion, time_s):
        self.performance.count('MOTION_STATE_LOOKUPS')
        cached = self.motion_cache.get(motion, time_s)
        if cached is not None:
            self.performance.count('MOTION_CACHE_HITS')
            return list(cached)
        value = motion.entities_at_uncached(time_s)
        self.motion_cache.put(motion, time_s, value)
        return list(value)

    def report(self):
        self.performance.count('GEOMETRY_CACHE_HITS', self.geometry_cache.hits)
        self.performance.count('GEOMETRY_CACHE_MISSES', self.geometry_cache.misses)
        self.performance.count('QUERY_CACHE_HITS', self.query_cache.hits)
        self.performance.count('QUERY_CACHE_MISSES', self.query_cache.misses)
        for name, value in self.statistics.items():
            self.performance.count(name, value)


@contextmanager
def ray_session(backend=None, mode=None):
    session = RaySession(backend, mode)
    with session:
        yield session
