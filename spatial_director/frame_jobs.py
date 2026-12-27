"""The two frame jobs a worker process can run: previs pixels and frame states."""

from multiprocessing import shared_memory

import numpy as np

_session = None


def open_shared(name):
    try:
        return shared_memory.SharedMemory(name=name, track=False)
    except TypeError:  # Python < 3.13
        return shared_memory.SharedMemory(name=name)


def previs_views(memory, shape):
    """RGB and wall-code arrays laid out one after the other in one shared block."""
    count, height, width = shape
    rgb = np.ndarray((count, height, width, 3), dtype=np.float32, buffer=memory.buf)
    codes = np.ndarray((count, height, width), dtype=np.uint8, buffer=memory.buf, offset=rgb.nbytes)
    return rgb, codes


def _use_ray_mode(mode):
    global _session
    from .ray_engine import RaySession
    if _session is not None:
        _session.__exit__(None, None, None)
        _session = None
    if mode is not None:
        _session = RaySession(None, mode)
        _session.__enter__()


def _open_previs(payload):
    from .render import PrevisDrawer
    drawer = PrevisDrawer(payload['analysis'], **payload['options'])
    frames = payload['analysis']['frames']
    memory = open_shared(payload['memory'])
    rgb, codes = previs_views(memory, payload['shape'])
    items = payload['items']

    def calculate(position, _keep=memory):
        index = items[position]
        image, labels, geometry, owners = drawer(frames[index])
        rgb[position] = image
        if labels is not None:
            codes[position] = labels
        return geometry, owners
    return calculate


def _open_states(payload):
    from .render_context import RenderContext, frame_groups, frame_states
    context = RenderContext(payload['analysis'], workers=1)
    for name, value in payload['context'].items():
        setattr(context, name, value)
    groups = frame_groups(payload['analysis'])

    def calculate(position):
        return frame_states(context, groups[position][0])
    return calculate


def open_job(name, payload):
    _use_ray_mode(payload['ray_mode'])
    return {'previs': _open_previs, 'states': _open_states}[name](payload)
