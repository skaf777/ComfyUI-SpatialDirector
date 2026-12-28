import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
import zipfile

import numpy as np
import torch

from .spatial_masks import SpatialMaskPacket, WallBinding
from .jit_world_data import JitWorldPacket

# Cache belongs to this installation, not to ComfyUI's execution cache.
CACHE_DIR = Path(__file__).resolve().parent.parent / '.render_cache'
MAX_BYTES = 10 * 1024**3
_LOCK = threading.RLock()


def _read_code_fingerprint():
    # The prefix retires entries of earlier versions, which hashed the files at render time.
    digest = hashlib.sha256(b"loaded-code\0")
    root = Path(__file__).resolve().parent
    for path in sorted(root.rglob('*.py')):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


# Read once, when ComfyUI loads the node pack: files edited afterwards are not the code that is running,
# and a result of the running code must never be stored under their fingerprint.
_LOADED_CODE = _read_code_fingerprint()


def code_fingerprint():
    return _LOADED_CODE


def _npy(value):
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


def _pack(frames, masks, strings=None):
    metadata = {name: getattr(masks, name) for name in (
        'authored_count', 'aligned_count', 'width', 'height', 'min_picture_count',
        'active_pictures', 'diagnostics', 'source_key', 'fps', 'schema')}
    metadata['bindings'] = [vars(item) for item in masks.bindings]
    metadata['mask_digest'] = masks.digest
    metadata['strings'] = strings
    return {'meta.json': json.dumps(metadata, ensure_ascii=True).encode(),
            'frames.npy': _npy(frames.detach().cpu().contiguous().numpy()),
            'masks.npy': _npy(masks.codes)}


def save(kind, key, frames, masks, strings=None, *, jit=None):
    try:
        files = _pack(frames, masks, strings)
        if jit is not None:
            if not isinstance(jit, JitWorldPacket) or jit.unpack()["status"] != "ready":
                raise ValueError("invalid JiT packet")
            files["jit.json"] = jit.payload
        manifest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
        with _LOCK:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix='.pending-', dir=CACHE_DIR)
            try:
                with os.fdopen(fd, 'w+b') as stream, zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as archive:
                    archive.writestr('manifest.json', json.dumps(manifest))
                    for name, data in files.items():
                        archive.writestr(name, data)
                os.replace(temp, CACHE_DIR / f'{kind}-{key}.zip')
            finally:
                if os.path.exists(temp):
                    os.unlink(temp)
            entries = sorted(CACHE_DIR.glob('*.zip'), key=lambda p: p.stat().st_mtime_ns)
            total = sum(p.stat().st_size for p in entries)
            for path in entries:
                if total <= MAX_BYTES:
                    break
                size = path.stat().st_size
                path.unlink()
                total -= size
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'[SpatialDirector] Cache write failed: {exc}')


def load(kind, key, *, with_jit=False):
    path = CACHE_DIR / f'{kind}-{key}.zip'
    try:
        with _LOCK, zipfile.ZipFile(path, 'r') as archive:
            manifest = json.loads(archive.read('manifest.json'))
            required = {'meta.json', 'frames.npy', 'masks.npy'}
            if set(manifest) not in (required, required | {'jit.json'}):
                raise ValueError('invalid manifest')
            if with_jit and 'jit.json' not in manifest:
                return None
            files = {name: archive.read(name) for name in manifest}
            if any(hashlib.sha256(data).hexdigest() != manifest[name] for name, data in files.items()):
                raise ValueError('checksum mismatch')
            metadata = json.loads(files['meta.json'])
            frames = torch.from_numpy(np.load(io.BytesIO(files['frames.npy']), allow_pickle=False))
            codes = np.load(io.BytesIO(files['masks.npy']), allow_pickle=False)
            strings = metadata.pop('strings')
            expected = metadata.pop('mask_digest')
            metadata['bindings'] = tuple(WallBinding(**item) for item in metadata['bindings'])
            metadata['active_pictures'] = tuple(metadata['active_pictures'])
            metadata['diagnostics'] = tuple(metadata['diagnostics'])
            masks = SpatialMaskPacket(codes=codes, **metadata)
            if masks.digest != expected:
                raise ValueError('mask checksum mismatch')
            jit = JitWorldPacket(files['jit.json']) if 'jit.json' in files else None
            if jit is not None:
                doc = jit.unpack()
                if (doc['status'] != 'ready' or doc['source_key'] != masks.source_key
                        or doc['authored_count'] != masks.authored_count or doc['h3_aligned_count'] != masks.aligned_count
                        or doc['width'] != masks.width or doc['height'] != masks.height or doc['fps'] != masks.fps):
                    raise ValueError('JiT packet does not match masks')
            os.utime(path, None)
            return (frames, masks, strings, jit) if with_jit else (frames, masks, strings)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        print(f'[SpatialDirector] Cache entry invalid ({kind}): {exc}')
        return None


def discard(entry):
    kind, key = entry
    try:
        (CACHE_DIR / f'{kind}-{key}.zip').unlink(missing_ok=True)
    except OSError as exc:
        print(f'[SpatialDirector] Cache cleanup failed: {exc}')
