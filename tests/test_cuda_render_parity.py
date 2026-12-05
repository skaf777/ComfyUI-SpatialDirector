import json
import os
import unittest
from itertools import product
from unittest.mock import patch

import numpy as np
import torch

from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.raster_backend import raster_session


class RenderParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with raster_session(True) as backend:
            if backend is None:
                raise unittest.SkipTest('CUDA unavailable')

    def test_node_outputs_and_perspective(self):
        doc = scene(objects=[box('a', 'A', (0, 0, 2), (2, 2, .5)),
                             box('b', 'B', (.5, 0, 3), (.5, 1, .5))],
                    characters=[character('person', 'Person', (-1, 0, 2.5))])
        keys = [keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 50),
                keyframe(.125, (.2, 1.5, 0), (.2, 1.5, 4), 50)]
        story = storyboard(camera_doc([shot('s', 0, .125, keys)], .125))
        for perspective in (0, 50, 100):
            for full, occlusion, peripheral, contrast in product((False, True), repeat=4):
                options = dict(perspective=perspective, full_spatial_context=full,
                               report_object_occlusion=occlusion, peripheral_vision=peripheral,
                               contrast_previs=contrast)
                cpu = SpatialDirectorRender.execute(story, json.dumps(doc), .125, **options)
                gpu = SpatialDirectorRender.execute(story, json.dumps(doc), .125, gpu_acceleration=True, **options)
                for index in range(7):
                    if index == 4:
                        np.testing.assert_array_equal(cpu.args[index].numpy(), gpu.args[index].numpy())
                    else:
                        self.assertEqual(cpu.args[index], gpu.args[index], (perspective, full, occlusion, peripheral, contrast, index))

    def test_cuda_failure_retries_complete_execution_on_cpu(self):
        from spatial_director.cuda_rasterizer import CudaRasterizer
        doc = scene(objects=[box('a', 'A', (0, 0, 2), (2, 2, .5))])
        story = storyboard(camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1.5, 4))])], .125))
        with patch.object(CudaRasterizer, 'rasterize', side_effect=RuntimeError('test CUDA failure')):
            with self.assertWarnsRegex(RuntimeWarning, 'retrying on CPU'):
                result = SpatialDirectorRender.execute(story, json.dumps(doc), .125, gpu_acceleration=True)
        cpu = SpatialDirectorRender.execute(story, json.dumps(doc), .125)
        self.assertEqual(result.args[5], cpu.args[5])
        np.testing.assert_array_equal(result.args[4].numpy(), cpu.args[4].numpy())

    def test_ots_and_character_turn(self):
        from test_ots_camera import request, staging
        doc = staging()
        camera = request(movement='slow_push_in')
        camera['character_actions'] = [dict(char_id='b', action='turn', angle_deg=120, start_s=0, end_s=.5)]
        story = storyboard(camera)
        cpu = SpatialDirectorRender.execute(story, json.dumps(doc), 1)
        gpu = SpatialDirectorRender.execute(story, json.dumps(doc), 1, gpu_acceleration=True)
        for index in (0, 1, 2, 3, 5, 6):
            self.assertEqual(cpu.args[index], gpu.args[index])
        np.testing.assert_array_equal(cpu.args[4].numpy(), gpu.args[4].numpy())
