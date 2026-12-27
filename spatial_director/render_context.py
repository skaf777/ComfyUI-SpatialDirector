"""Per-execution geometry and transient camera buffers for previs and descriptions."""

from collections import OrderedDict
from itertools import groupby
import zlib
import threading

import numpy as np

from .parallel import ordered_map
from .projection import pose_from_frame
from .render import HEIGHT, WIDTH, Mesh, _background, build_mesh, transform_character_mesh
from .rendered_composition import IsolatedMaskCache, _frame_state, _rendered_shot_composition_steps
from .shot_description import _buffers, _landmark_mesh, _shot_state, _shot_composition_description_steps


class BoundedBufferCache:
    """Compressed per-frame buffers, with a fixed memory ceiling and thread-safe LRU."""

    def __init__(self, max_bytes=64 * 1024 * 1024):
        self.max_bytes = max_bytes
        self.size = 0
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def __setitem__(self, key, value):
        size = sum(map(len, value))
        with self.lock:
            old = self.entries.pop(key, None)
            if old is not None:
                self.size -= sum(map(len, old))
            if size > self.max_bytes:
                return
            while self.size + size > self.max_bytes:
                _, removed = self.entries.popitem(last=False)
                self.size -= sum(map(len, removed))
            self.entries[key] = value
            self.size += size

    def get(self, key):
        with self.lock:
            result = self.entries.get(key)
            if result is not None:
                self.entries.move_to_end(key)
            return result


def attach_depth_state(composition, depth_facts):
    """Attach the shared depth measurement and its derived near-plane status to frame states."""
    from .unified_spatial_facts import depth_zones
    for key, fact in depth_facts.items():
        if key not in composition:
            continue
        composition[key]['surface_depth_measurement'] = fact.value
        composition[key]['surface_depth_zones'] = depth_zones(fact)
        if composition[key].get('status') == 'behind' and fact.value['bounds_far_m'] > 0:
            composition[key]['status'] = 'near_clip'
    return composition


class RenderContext:
    def __init__(self, analysis, workers=2):
        self.analysis = analysis
        self.workers = workers
        self.mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        self.ranges = ranges
        self.physical = [entity for entity, _, _ in ranges]
        self.background = _background(WIDTH, HEIGHT)
        self.full = self._view(0, len(self.mesh.triangles))
        self.full.parts = np.empty(len(self.mesh.triangles), dtype=np.int32)
        self.pieces = []
        for index, (_, start, end) in enumerate(ranges):
            self.full.parts[start:end] = index
            piece = self._view(start, end)
            piece.parts = np.full(end - start, index, dtype=np.int32)
            self.pieces.append(piece)
        self.landmarks = [(entity, _landmark_mesh(entity)) for entity in analysis['entities']
                          if entity.kind in ('placeholder', 'opening')]
        self._key = None
        self._buffers = None
        self.saved_buffers = None
        self.peripheral_status = None
        self.isolated_cache = IsolatedMaskCache()
        self.report_object_occlusion = True
        self.strict_visibility = True
        self.frame_extras = None

    def _view(self, start, end):
        view = Mesh.__new__(Mesh)
        view.vertices = self.mesh.vertices
        for name in ('triangles', 'normals', 'centers', 'colors', 'parts'):
            setattr(view, name, getattr(self.mesh, name)[start:end])
        return view

    def geometry(self, frame):
        if 'scene_entities' not in frame:
            return self.analysis['entities'], self.physical, self.full, self.pieces
        entities = frame['scene_entities']
        mesh = transform_character_mesh(self.mesh, self.ranges, entities)
        by_id = {entity.key: entity for entity in entities}
        ranges = [(by_id[entity.key], start, end) for entity, start, end in self.ranges]
        physical = [entity for entity, _, _ in ranges]
        full = Mesh.__new__(Mesh)
        for name in ('vertices', 'triangles', 'normals', 'centers', 'colors'):
            setattr(full, name, getattr(mesh, name))
        full.parts = np.empty(len(mesh.triangles), dtype=np.int32)
        pieces = []
        for index, (_, start, end) in enumerate(ranges):
            full.parts[start:end] = index
            piece = Mesh.__new__(Mesh)
            piece.vertices = mesh.vertices
            for name in ('triangles', 'normals', 'centers', 'colors'):
                setattr(piece, name, getattr(mesh, name)[start:end])
            piece.parts = np.full(end - start, index, dtype=np.int32)
            pieces.append(piece)
        return entities, physical, full, pieces

    def buffers(self, frame):
        key = (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))
        if key != self._key:
            pose = pose_from_frame(frame)
            _, _, full, _ = self.geometry(frame)
            saved = self.saved_buffers.get(key) if self.saved_buffers is not None else None
            if saved is None:
                if self.analysis.get('scene', {}).get('scene_type') == 'SPACE':
                    self._buffers = _buffers(pose, full, self.background, floor=False)
                else:
                    self._buffers = _buffers(pose, full, self.background)
            else:
                ids, depth = saved
                self._buffers = (np.frombuffer(zlib.decompress(ids), dtype=np.int32).reshape(HEIGHT, WIDTH),
                                 np.frombuffer(zlib.decompress(depth), dtype=np.float32).reshape(HEIGHT, WIDTH))
            self._key = key
        return self._buffers

    def composition_state(self, frame):
        entities, physical, full, pieces = self.geometry(frame)
        buffers = self.buffers(frame)
        from .unified_spatial_facts import frame_depth_measurements
        pose = pose_from_frame(frame)
        depth_facts = frame_depth_measurements(pose, physical, buffers, f'frame {frame["frame_index"]}')
        state = _frame_state(frame, entities, physical, full, pieces,
                             self.background, WIDTH / HEIGHT, buffers,
                             self.isolated_cache, self.report_object_occlusion, depth_facts=depth_facts)
        attach_depth_state(state, depth_facts)
        return state

    def shot_state(self, frame):
        entities, physical, full, _ = self.geometry(frame)
        composition = self.composition_state(frame)
        return _shot_state(frame, entities, physical, full, self.landmarks,
                           self.background, self.buffers(frame), self.report_object_occlusion, composition, self.strict_visibility)


def run_description(steps, calculate):
    try:
        frame = next(steps)
        while True:
            frame = steps.send(calculate(frame))
    except StopIteration as done:
        return done.value


def _requested_frames(analysis):
    for view in analysis['shots']:
        frames = view['frames']
        if not view['evaluated'] or not frames or frames[0]['position'] is None:
            continue
        seen = OrderedDict()
        for frame in frames:
            key = (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature'))
            if key in seen:
                seen.move_to_end(key)
                continue
            seen[key] = None
            if len(seen) > 256:
                seen.popitem(last=False)
            yield frame


def frame_groups(analysis):
    """Consecutive requested frames sharing one pose and one character state."""
    return [list(group) for _, group in groupby(
        _requested_frames(analysis),
        key=lambda frame: (frame['position'], frame['target'], frame['fov_y_deg'], frame.get('character_signature')))]


def frame_states(context, frame):
    """Both report states of one frame, plus the buffers and statuses the caller keeps."""
    from .unified_spatial_facts import frame_depth_measurements
    pose = pose_from_frame(frame)
    entities, physical, full, pieces = context.geometry(frame)
    buffers = _buffers(pose, full, context.background)
    depth_facts = frame_depth_measurements(pose, physical, buffers, 'sampled pose; frame membership stored separately')
    saved = (tuple(zlib.compress(value.tobytes(), 1) for value in buffers)
             if context.saved_buffers is not None else None)
    peripheral_status = {} if context.peripheral_status is not None else None
    composition = _frame_state(frame, entities, physical, full,
                               pieces, context.background, WIDTH / HEIGHT, buffers,
                               context.isolated_cache, context.report_object_occlusion, peripheral_status, depth_facts)
    shot = _shot_state(frame, entities, physical, full,
                       context.landmarks, context.background, buffers,
                       context.report_object_occlusion, composition, context.strict_visibility)
    extras = (context.frame_extras(frame, entities, physical, buffers, composition, shot, depth_facts)
              if context.frame_extras is not None else None)
    attach_depth_state(composition, depth_facts)
    return (composition, shot, extras), saved, peripheral_status


def _all_states(analysis, context, groups):
    """Frame states in request order, from worker processes when a pool is active."""
    from .frame_pool import active_pool
    pool = active_pool()
    if pool is None or not pool.usable(len(groups)):
        yield from ordered_map(lambda group: frame_states(context, group[0]), groups, context.workers)
        return
    from .ray_engine import active_ray_session
    session = active_ray_session()
    payload = {'analysis': analysis, 'ray_mode': session.mode if session is not None else None,
               'context': {'report_object_occlusion': context.report_object_occlusion,
                           'strict_visibility': context.strict_visibility,
                           'frame_extras': context.frame_extras,
                           # Only their presence matters to a worker: they request the extra results.
                           'saved_buffers': {} if context.saved_buffers is not None else None,
                           'peripheral_status': {} if context.peripheral_status is not None else None}}
    yield from pool.map('states', payload, len(groups), lambda index: frame_states(context, groups[index][0]))


def descriptions(analysis, context, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True, compact_camera=False, state_observer=None):
    """Build both reports, optionally exposing their shared structured frame results.

    The observer runs in frame-request order on the caller's thread, once for each
    requested frame. A pose reused by the report generators need not be requested
    again; consumers can key states by pose and character signature.
    """
    context.report_object_occlusion = report_object_occlusion
    context.strict_visibility = strict_visibility
    generators = [_rendered_shot_composition_steps(analysis, report_object_occlusion, full_spatial_context, strict_visibility, compact_camera=compact_camera),
                  _shot_composition_description_steps(analysis, report_object_occlusion, full_spatial_context, strict_visibility)]
    pending = [None, None]
    results = [None, None]
    active = [True, True]
    for i, generator in enumerate(generators):
        try:
            pending[i] = next(generator)
        except StopIteration as done:
            active[i] = False
            results[i] = done.value

    groups = frame_groups(analysis) if all(active) else []
    for group, (states, saved, status) in zip(groups, _all_states(analysis, context, groups)):
        key = (group[0]['position'], group[0]['target'], group[0]['fov_y_deg'], group[0].get('character_signature'))
        if saved is not None:
            context.saved_buffers[key] = saved
        if status is not None:
            context.peripheral_status[key] = status
        for frame in group:
            if state_observer is not None:
                if context.frame_extras is None:
                    state_observer(frame, states[0], states[1])
                else:
                    state_observer(frame, states[0], states[1], states[2])
            for i in range(2):
                if not active[i] or pending[i] is not frame:
                    raise RuntimeError('SpatialDirector description states are out of order')
                try:
                    pending[i] = generators[i].send(states[i])
                except StopIteration as done:
                    active[i] = False
                    results[i] = done.value
    if any(active):
        raise RuntimeError('SpatialDirector description states are incomplete')
    context._buffers = None
    context._key = None
    context.isolated_cache.clear()
    return tuple(results)
