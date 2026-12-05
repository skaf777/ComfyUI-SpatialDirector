import unittest
from unittest.mock import patch

from spatial_director.parallel import ordered_map
from spatial_director.previs_cache import ResultCache
from spatial_director.raster_backend import _active, active_backend, backend_key, raster_session


class BackendTests(unittest.TestCase):
    def test_context_is_copied_to_each_worker(self):
        sentinel = object()
        token = _active.set(sentinel)
        try:
            self.assertEqual(list(ordered_map(lambda _: active_backend(), range(8), 2)), [sentinel] * 8)
        finally:
            _active.reset(token)

    def test_unavailable_cuda_falls_back(self):
        with self.assertWarns(RuntimeWarning), patch.dict('sys.modules', {'cupy': None}):
            with raster_session(True):
                self.assertEqual(backend_key()[0], 'cpu')

    def test_cache_keys_include_actual_backend(self):
        cpu = ResultCache.key('', '', 1)
        class Fake:
            device_id = 1
        token = _active.set(Fake())
        try:
            self.assertNotEqual(cpu, ResultCache.key('', '', 1))
        finally:
            _active.reset(token)
