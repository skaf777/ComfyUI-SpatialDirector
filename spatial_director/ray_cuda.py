"""Device-side cache and job dispatch for the Ray Engine.

The CUDA context, memory pool and stream belong to the existing raster backend. This
module adds only prepared triangle arrays and one intersection kernel; it never creates a
second CUDA context.
"""

import numpy as np

from .ray_kernels import RAY_SOURCE


class RayCudaBackend:
    THREADS = 64

    def __init__(self, backend):
        self.backend = backend
        self.cp = backend.cp
        self.device_id = backend.device_id
        self.lock = backend.lock
        self.pool = backend.pool
        self.stream = backend.stream
        self._kernel = None
        self._geometry = {}
        self.uploads = 0
        self.batches = 0

    def _kernel_object(self):
        if self._kernel is None:
            from cupy.cuda import compiler
            with self.cp.cuda.Device(self.device_id):
                cubin, _ = compiler.compile_using_nvrtc(
                    RAY_SOURCE,
                    options=('--fmad=false', '--prec-div=true', '--ftz=false'),
                    name_expressions=('intersect_triangle_jobs',))
                self._module = self.cp.cuda.Module()
                self._module.load(cubin)
                self._kernel = self._module.get_function('intersect_triangle_jobs')
        return self._kernel

    def _geometry_arrays(self, key, prepared):
        cached = self._geometry.get(key)
        if cached is not None:
            return cached
        cp = self.cp
        with cp.cuda.using_allocator(self.pool.malloc):
            arrays = (cp.asarray(prepared.vertices0), cp.asarray(prepared.edge1),
                      cp.asarray(prepared.edge2))
        self.uploads += 1
        self._geometry[key] = arrays
        return arrays

    def intersect(self, origins, directions, geometries):
        """Distances ``[rays, geometries]``; ``inf`` where no triangle is hit.

        ``geometries`` is an ordered list of ``(state_key, PreparedTriangles)``.
        """
        cp = self.cp
        origins = np.ascontiguousarray(origins, dtype=np.float64)
        directions = np.ascontiguousarray(directions, dtype=np.float64)
        ray_count = len(origins)
        geometry_count = len(geometries)
        result = np.full((ray_count, geometry_count), np.inf, dtype=np.float64)
        if ray_count == 0 or geometry_count == 0:
            return result
        kernel = self._kernel_object()
        threads = self.THREADS
        with self.lock, cp.cuda.Device(self.device_id), cp.cuda.using_allocator(self.pool.malloc), self.stream:
            arrays = [self._geometry_arrays(key, prepared) for key, prepared in geometries]
            vertices0 = cp.concatenate([item[0] for item in arrays]) if geometry_count > 1 else arrays[0][0]
            edge1 = cp.concatenate([item[1] for item in arrays]) if geometry_count > 1 else arrays[0][1]
            edge2 = cp.concatenate([item[2] for item in arrays]) if geometry_count > 1 else arrays[0][2]
            counts = np.asarray([prepared.triangle_count for _, prepared in geometries], dtype=np.int32)
            starts = np.zeros(geometry_count, dtype=np.int32)
            starts[1:] = np.cumsum(counts[:-1], dtype=np.int32)
            job_count = ray_count * geometry_count
            job_ray = np.repeat(np.arange(ray_count, dtype=np.int32), geometry_count)
            job_start = np.tile(starts, ray_count)
            job_triangles = np.tile(counts, ray_count)
            gpu_origins = cp.asarray(origins)
            gpu_directions = cp.asarray(directions)
            gpu_output = cp.empty(job_count, dtype=cp.float64)
            args = (gpu_origins, gpu_directions, vertices0, edge1, edge2,
                    cp.asarray(job_ray), cp.asarray(job_start), cp.asarray(job_triangles),
                    gpu_output)
            self.batches += 1
            kernel((job_count,), (threads,), args, shared_mem=threads * 8)
            result = gpu_output.get().reshape(ray_count, geometry_count)
        return result

    def close(self):
        self._geometry.clear()
