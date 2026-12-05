"""Execution-scoped raster backend selection."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import warnings
from .performance import Performance

_active = ContextVar('spatialdirector_raster_backend', default=None)
_performance = ContextVar('spatialdirector_performance', default=None)
RASTER_VERSION = 1


class CudaBackendError(RuntimeError):
    pass


def active_backend():
    return _active.get()


def active_performance():
    return _performance.get()


def backend_key():
    backend = active_backend()
    return ('cuda', RASTER_VERSION, backend.device_id) if backend else ('cpu', RASTER_VERSION, None)


def track_cache(cache, key):
    backend = active_backend()
    if backend is not None:
        backend.cache_entries.append((cache, key))


@contextmanager
def raster_session(enabled=False):
    backend = None
    if enabled:
        try:
            import cupy
            from .cuda_rasterizer import CudaRasterizer
            override = os.environ.get('SPATIALDIRECTOR_CUDA_DEVICE')
            if override is not None:
                device_id = int(override)
            else:
                import comfy.model_management
                device = comfy.model_management.get_torch_device()
                if device.type != 'cuda':
                    raise RuntimeError('ComfyUI is not using a CUDA device')
                device_id = device.index if device.index is not None else cupy.cuda.runtime.getDevice()
            with cupy.cuda.Device(device_id):
                name = cupy.cuda.runtime.getDeviceProperties(device_id)['name']
                if isinstance(name, bytes):
                    name = name.decode('utf-8', 'replace')
                backend = CudaRasterizer(cupy, device_id)
            print(f'[SpatialDirector] CUDA backend initialized\n[SpatialDirector] Device: {name}\n[SpatialDirector] Device index: {device_id}')
        except Exception as exc:
            warnings.warn(f'SpatialDirector CUDA unavailable; using CPU: {exc}', RuntimeWarning)
    token = _active.set(backend)
    performance = backend.performance if backend is not None else Performance()
    performance_token = _performance.set(performance)
    try:
        yield backend
    finally:
        _active.reset(token)
        _performance.reset(performance_token)
        if backend is not None:
            try:
                backend.close()
            except Exception as exc:
                raise CudaBackendError(f'CUDA cleanup failed: {exc}') from exc
        else:
            performance.report()
