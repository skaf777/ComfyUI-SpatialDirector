"""CUDA rasterization of prepared triangles into inverse depth and winner IDs."""

import threading
import numpy as np

from .cuda_kernels import CUDA_SOURCE
from .raster_prepare import prepare_raster_triangles, tile_triangles
from .performance import Performance


class CudaRasterizer:
    def __init__(self, cupy, device_id):
        self.cp = cupy
        self.device_id = device_id
        self.lock = threading.Lock()
        self.cache_entries = []
        self.performance = Performance()
        self.peak_bytes = 0
        with cupy.cuda.Device(device_id):
            self.pool = cupy.cuda.MemoryPool()
            self.pool.set_limit(size=256 * 1024 * 1024)
            self.stream = cupy.cuda.Stream(non_blocking=True)
            self.kernel = cupy.RawKernel(CUDA_SOURCE, 'rasterize_tiled',
                                         options=('--fmad=false', '--prec-div=true', '--ftz=false'), backend='nvrtc')

    def rasterize(self, image, depth, surface, normals, pose, mesh, width, height):
        with self.performance.measure('Triangle preparation'):
            triangles, parents, bounds = prepare_raster_triangles(pose, mesh, width, height)
        self.performance.count('Rasterizer calls')
        self.performance.count('Prepared triangles', len(triangles))
        if not len(triangles):
            return
        with self.performance.measure('Tile binning'):
            offsets, indices = tile_triangles(bounds, width, height)
        cp = self.cp
        with self.lock, cp.cuda.Device(self.device_id), cp.cuda.using_allocator(self.pool.malloc), self.stream:
            with self.performance.measure('GPU upload and allocation'):
                args = (cp.asarray(triangles), cp.asarray(bounds), cp.asarray(offsets), cp.asarray(indices),
                        cp.asarray(depth), cp.empty(depth.shape, dtype=cp.float32), cp.empty(depth.shape, dtype=cp.int32),
                        np.int32(width), np.int32(height))
                if self.performance.enabled:
                    self.stream.synchronize()
            with self.performance.measure('CUDA rasterization'):
                if self.performance.enabled:
                    start_event, end_event = cp.cuda.Event(), cp.cuda.Event()
                    start_event.record(self.stream)
                self.kernel(((width + 15) // 16, (height + 15) // 16), (16, 16), args)
                if self.performance.enabled:
                    end_event.record(self.stream)
                    self.stream.synchronize()
                    self.performance.add_time('CUDA kernel device time', cp.cuda.get_elapsed_time(start_event, end_event) / 1000)
            with self.performance.measure('GPU download'):
                gpu_depth, winner = args[5].get(), args[6].get()
            self.peak_bytes = max(self.peak_bytes, self.pool.total_bytes())
        mask = winner >= 0
        parent = parents[winner[mask]]
        depth[:] = gpu_depth
        surface[mask] = mesh.parts[parent] + 1
        if image is not None:
            image[mask] = mesh.colors[parent]
        if normals is not None:
            normals[mask] = mesh.normals[parent]

    def close(self):
        with self.lock, self.cp.cuda.Device(self.device_id):
            try:
                self.stream.synchronize()
            finally:
                self.performance.report(self.peak_bytes)
                self.pool.free_all_blocks()
