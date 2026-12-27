"""Worker processes must give exactly the results of the in-process path."""

import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(__file__)]

import numpy as np
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director import frame_pool
from spatial_director.ray_engine import ray_session
from spatial_director.render import render_frames
from spatial_director.render_context import RenderContext, descriptions


class FramePoolTests(unittest.TestCase):
    def setUp(self):
        document = scene(objects=[box("table", "Table", (0, 0.4, 0), (1.4, 0.8, 0.8))],
                         characters=[character("anna", "Anna", (0.4, 0, -1))])
        frames = [keyframe(0, (0, 1.5, 4), (0, 1, 0)), keyframe(2, (1, 1.5, 4), (0, 1, 0))]
        self.analysis, _ = analyze(document, camera_doc([shot("s1", 0, 2, frames)], duration=2), duration=2)

    def run_all(self):
        context = RenderContext(self.analysis)
        pixels, masks = render_frames(self.analysis, 160, 90, context=context, return_spatial_masks=True)
        return pixels.numpy(), masks.codes, descriptions(self.analysis, context)

    def check(self, **changes):
        with ray_session():
            expected = self.run_all()
        with patch.object(frame_pool, 'default_workers', return_value=2), \
                ray_session(), frame_pool.pool_session() as pool:
            pool.start()
            for name, value in changes.items():
                getattr(self, name)(pool, value)
            actual = self.run_all()
            failed = pool.failed
        np.testing.assert_array_equal(expected[0], actual[0])
        np.testing.assert_array_equal(expected[1], actual[1])
        self.assertEqual(expected[2], actual[2])
        self.assertEqual(pool.processes, [])
        return failed

    def kill(self, pool, index):
        pool.processes[index].kill()

    def test_workers_match_the_single_process_result(self):
        self.assertFalse(self.check())

    def test_a_dead_worker_falls_back_without_changing_the_result(self):
        with self.assertWarns(RuntimeWarning):
            self.assertTrue(self.check(kill=0))


if __name__ == "__main__":
    unittest.main()
