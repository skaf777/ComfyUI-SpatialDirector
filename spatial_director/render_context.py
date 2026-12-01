"""Per-execution geometry and transient camera buffers for previs and descriptions."""

from collections import OrderedDict
from itertools import groupby

import numpy as np

from .parallel import ordered_map
from .projection import CameraPose
from .render import HEIGHT, WIDTH, Mesh, _background, build_mesh
from .rendered_composition import _frame_state, _rendered_shot_composition_steps
from .shot_description import _buffers, _landmark_mesh, _shot_state, _shot_composition_description_steps


class RenderContext:
    def __init__(self, analysis, workers=2):
        self.analysis = analysis
        self.workers = workers
        self.mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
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

    def _view(self, start, end):
        view = Mesh.__new__(Mesh)
        view.vertices = self.mesh.vertices
        for name in ('triangles', 'normals', 'centers', 'colors', 'parts'):
            setattr(view, name, getattr(self.mesh, name)[start:end])
        return view

    def buffers(self, frame):
        key = (frame['position'], frame['target'], frame['fov_y_deg'])
        if key != self._key:
            pose = CameraPose(*key)
            self._buffers = _buffers(pose, self.full, self.background)
            self._key = key
        return self._buffers

    def composition_state(self, frame):
        return _frame_state(frame, self.analysis['entities'], self.physical, self.full, self.pieces,
                            self.background, WIDTH / HEIGHT, self.buffers(frame))

    def shot_state(self, frame):
        return _shot_state(frame, self.analysis['entities'], self.physical, self.full, self.landmarks,
                           self.background, self.buffers(frame))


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
            key = (frame['position'], frame['target'], frame['fov_y_deg'])
            if key in seen:
                seen.move_to_end(key)
                continue
            seen[key] = None
            if len(seen) > 256:
                seen.popitem(last=False)
            yield frame


def descriptions(analysis, context):
    generators = [_rendered_shot_composition_steps(analysis),
                  _shot_composition_description_steps(analysis)]
    pending = [None, None]
    results = [None, None]
    active = [True, True]
    for i, generator in enumerate(generators):
        try:
            pending[i] = next(generator)
        except StopIteration as done:
            active[i] = False
            results[i] = done.value

    def calculate(group):
        frame = group[0]
        pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
        buffers = _buffers(pose, context.full, context.background)
        composition = _frame_state(frame, analysis['entities'], context.physical, context.full,
                                   context.pieces, context.background, WIDTH / HEIGHT, buffers)
        shot = _shot_state(frame, analysis['entities'], context.physical, context.full,
                           context.landmarks, context.background, buffers)
        return group, (composition, shot)

    frames = _requested_frames(analysis) if all(active) else ()
    groups = (list(group) for _, group in groupby(
        frames, key=lambda frame: (frame['position'], frame['target'], frame['fov_y_deg'])))
    for group, states in ordered_map(calculate, groups, context.workers):
        for frame in group:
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
    return tuple(results)
