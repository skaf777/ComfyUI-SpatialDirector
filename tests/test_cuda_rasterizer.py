import os
import unittest

import numpy as np
import torch

from spatial_director.projection import CameraPose
from spatial_director.render import Mesh, _append_box, _append_cylinder, _append_sphere, _rasterize_cpu
from spatial_director.raster_prepare import tile_triangles


class TileTests(unittest.TestCase):
    def test_stable_order_and_partial_tiles(self):
        offsets, indices = tile_triangles(np.array([[0, 20, 0, 20], [10, 31, 1, 3]], np.int32), 33, 25)
        self.assertEqual(indices[offsets[0]:offsets[1]].tolist(), [0, 1])
        self.assertEqual(indices[offsets[1]:offsets[2]].tolist(), [0, 1])
        self.assertEqual(indices[offsets[3]:offsets[4]].tolist(), [0])


class CudaParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy
            from spatial_director.cuda_rasterizer import CudaRasterizer
            index = int(os.environ.get('SPATIALDIRECTOR_CUDA_DEVICE', '0'))
            cls.cuda = CudaRasterizer(cupy, index)
        except Exception as exc:
            raise unittest.SkipTest(f'CUDA unavailable: {exc}')

    @classmethod
    def tearDownClass(cls):
        cls.cuda.close()

    def test_shapes_clipping_depth_and_frame_edges(self):
        out = ([], [], [])
        _append_box(out, (0, 1, 3), (1, 0, 0), (0, 0, 1), (2, 2, 1), (.5, .5, .5))
        _append_box(out, (1.3, 1, .1), (1, 0, 0), (0, 0, 1), (1, 1, 1), (.5, .5, .5))
        _append_cylinder(out, (-1, 1, 2), (1, 0, 0), (0, 0, 1), .4, .6, .4, (.5, .5, .5))
        _append_sphere(out, (.5, 1.5, 2), (.4, .4, .4), (.5, .5, .5))
        mesh = Mesh(*out, list(range(len(out[1]))))
        pose = CameraPose((0, 1, 0), (0, 1, 4), 55)
        for width, height in ((320, 180), (233, 129)):
            def buffers():
                return [np.zeros((height, width, 3), np.float32), np.zeros((height, width), np.float32),
                        np.zeros((height, width), np.int32), np.zeros((height, width, 3), np.float32)]
            cpu, gpu = buffers(), buffers()
            _rasterize_cpu(*cpu, pose, mesh, width, height)
            self.cuda.rasterize(*gpu, pose, mesh, width, height)
            np.testing.assert_array_equal(cpu[2], gpu[2])
            np.testing.assert_allclose(cpu[1], gpu[1], rtol=1e-5, atol=1e-6)
            np.testing.assert_array_equal(cpu[0], gpu[0])
            np.testing.assert_array_equal(cpu[3], gpu[3])

    def test_equal_depth_and_initial_depth_keep_first_winner(self):
        mesh = Mesh([(-1, -1, 2), (0, 1, 2), (1, -1, 2)], [(0, 1, 2), (0, 1, 2)],
                    [(1, 0, 0), (0, 1, 0)], [3, 8])
        pose = CameraPose((0, 0, 0), (0, 0, 2), 55)
        width, height = 80, 60
        def buffers(initial):
            return [np.zeros((height, width, 3), np.float32), np.full((height, width), initial, np.float32),
                    np.zeros((height, width), np.int32), np.zeros((height, width, 3), np.float32)]
        for initial in (0, .5):
            cpu, gpu = buffers(initial), buffers(initial)
            _rasterize_cpu(*cpu, pose, mesh, width, height)
            self.cuda.rasterize(*gpu, pose, mesh, width, height)
            np.testing.assert_array_equal(cpu[2], gpu[2])
            np.testing.assert_array_equal(cpu[1], gpu[1])
