"""Bounded, atomic checkpoints for completed JiT blocks."""
import hashlib
import json
import os
import pickle
from pathlib import Path
import tempfile

import torch


def _update(h, value):
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        metadata = str((tuple(tensor.shape), tensor.dtype)).encode()
        raw = tensor.view(torch.uint8).numpy().tobytes()
        h.update(b't' + len(metadata).to_bytes(8, 'big') + metadata + len(raw).to_bytes(8, 'big') + raw)
    elif isinstance(value, dict):
        h.update(b'd' + len(value).to_bytes(8, 'big'))
        for key in sorted(value):
            _update(h, str(key))
            _update(h, value[key])
    elif isinstance(value, (list, tuple)):
        h.update(b'l' + len(value).to_bytes(8, 'big'))
        for item in value:
            _update(h, item)
    else:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
        h.update(b'v' + len(raw).to_bytes(8, 'big') + raw)


def digest(value):
    h = hashlib.sha256()
    _update(h, value)
    return h.hexdigest()


def model_version(model):
    info = getattr(model, 'cached_patcher_init', None)
    if not info or not info[1] or not isinstance(info[1][0], (str, Path)):
        return None
    path = Path(info[1][0])
    if not path.is_file():
        return None
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def cache_key(model, inputs):
    version = model_version(model)
    if version is None:
        return None
    root = Path(__file__).parent
    sources = [root / n for n in ('jit_native_pipeline.py', 'jit_native_attention.py',
                                   'jit_native_sampling.py', 'jit_native_recording.py',
                                   'jit_native_cache.py', 'jit_h3_grounding.py', 'jit_h3_weights.py',
                                   'jit03_bridge/__init__.py', 'jit03_bridge/native.py',
                                   'jit03_bridge/pictures.py', 'jit03_bridge/camera_history.py',
                                   'jit03_bridge/scene_history.py')]
    code = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
    return digest([version, code, inputs])


def _path(key, index):
    return Path(tempfile.gettempdir()) / 'SpatialDirectorJiT' / f'{key}-{index:06d}.pt'


def read(key, index, state, selected):
    if key is None:
        return None
    path = _path(key, index)
    if not path.is_file():
        return None
    try:
        value = torch.load(path, map_location='cpu', weights_only=True)
        block, after = value['block'], value['rng_after']
        if (value['key'] != key or value['index'] != index or value['selected'] != selected
                or value['rng_before'] != digest(state) or value['checksum'] != digest([block, after])
                or tuple(block.shape) != (1, 24, 5, 30, 52) or not torch.isfinite(block).all()
                or after.dtype != torch.uint8 or after.ndim != 1):
            return None
        return block, after
    except (OSError, EOFError, RuntimeError, KeyError, IndexError, TypeError, ValueError, pickle.UnpicklingError):
        return None


def write(key, index, state, selected, block, after):
    if key is None:
        return False
    path = _path(key, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() and sum(1 for _ in path.parent.glob('*.pt')) >= 512:
        return False
    value = dict(key=key, index=index, rng_before=digest(state), selected=selected,
                 block=block.detach().cpu().contiguous(), rng_after=after.cpu().contiguous())
    value['checksum'] = digest([value['block'], value['rng_after']])
    fd, temp = tempfile.mkstemp(prefix='jit-', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)
    return True
