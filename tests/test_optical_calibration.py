import json
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from test_ots_camera import request, staging
from spatial_director.compiler import compiler_input, rendered_edit
from spatial_director.projection import (BARREL_DISTORTION, CameraPose,
                                         project_entity, project_point)
from spatial_director.render import _background, _render_buffers, _warp_indices, build_mesh, render_frame
from spatial_director.render_context import RenderContext
from spatial_director.scene_projection import scene_projection


class OpticalCalibration(unittest.TestCase):
    def test_scale_and_barrel_mapping(self):
        pose = CameraPose((0, 1, 0), (0, 1, 5), 60)
        raw = CameraPose((0, 1, 0), (0, 1, 5), 60, calibrated=False)
        self.assertAlmostEqual(pose.tan_half / raw.tan_half, 1.15)
        self.assertEqual(project_point(pose, (0, 1, 5), 16 / 9)[:2], (.5, .5))
        # Construct a world ray for a selected output coordinate and invert it analytically.
        for x, y in ((.1, .1), (.5, .5), (.92, .85), (.99, .5)):
            u, v = 2*x-1, 1-2*y
            scale = 1 + BARREL_DISTORTION * (u*u + v*v)
            point = tuple(pose.position[i] + 5 * (pose.forward[i] +
                          pose.right[i]*u*scale*pose.tan_half*16/9 + pose.up[i]*v*scale*pose.tan_half)
                          for i in range(3))
            sx, sy, _ = project_point(pose, point, 16 / 9)
            self.assertAlmostEqual(sx, x, places=12)
            self.assertAlmostEqual(sy, y, places=12)
        # Distortion is practically absent at the centre but pulls peripheral rays into the frame.
        at_edge = pose.position[0] + pose.right[0] * pose.tan_half * (16/9) * 5
        no_distortion = CameraPose((0, 1, 0), (0, 1, 5), 60)
        no_distortion.distortion = 0
        self.assertLess(project_point(pose, (at_edge, 1, 5), 16/9)[0],
                        project_point(no_distortion, (at_edge, 1, 5), 16/9)[0])

    def test_overscan_never_samples_outside_and_preserves_ids(self):
        for width, height in ((640, 360), (31, 17), (1, 1)):
            iw, ih, y, x = _warp_indices(width, height, BARREL_DISTORTION)
            self.assertGreater(iw, width)
            self.assertGreater(ih, height)
            self.assertGreaterEqual(x.min(), 0)
            self.assertLess(x.max(), iw)
            self.assertGreaterEqual(y.min(), 0)
            self.assertLess(y.max(), ih)
        doc = scene(objects=[box('one', 'One', (-2.0, .8, 5), (.4, .6, .3)),
                             box('two', 'Two', (2.0, .8, 5), (.4, .6, .3))])
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.3, 0), (0, 1.3, 5), 34)])], .1)
        analysis, _ = analyze(doc, camera, .1)
        frame = analysis['frames'][0]
        context = RenderContext(analysis)
        pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
        image, depth, ids, normals = _render_buffers(pose, context.full, 640, 360, context.background)
        self.assertEqual(ids.dtype, np.int32)
        self.assertEqual(set(np.unique(ids)), {0, 1, 2})
        self.assertTrue(np.all(depth[ids > 0] > 0))
        self.assertTrue(np.all(np.linalg.norm(normals[ids > 0], axis=1) > 0))
        np.testing.assert_array_equal(ids, context.buffers(frame)[0])
        original_parts = context.full.parts.copy()
        context.full.parts[:] = np.where(original_parts == 0, 1030, 20010)
        high_ids = _render_buffers(pose, context.full, 640, 360, context.background)[2]
        self.assertEqual(set(np.unique(high_ids)), {0, 1031, 20011})
        context.full.parts[:] = original_parts
        # The source pixels for each ID carry exactly the colour of that entity's triangles.
        for index in (0, 1):
            colors = context.full.colors[context.full.parts == index]
            for color in image[ids == index + 1][::max(1, (ids == index + 1).sum() // 20)]:
                self.assertTrue(np.any(np.all(np.isclose(colors, color, atol=1e-6), axis=1)))

    def test_peripheral_object_and_character_match_all_outputs(self):
        doc = scene(objects=[box('edge', 'Edge', (-3.05, .8, 5), (.25, .5, .25))],
                    characters=[character('person', 'Person', (3.15, 0, 5))])
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.3, 0), (0, 1.3, 5), 34)])], .1)
        analysis, prompt = analyze(doc, camera, .1)
        frame = analysis['frames'][0]
        raw = CameraPose(frame['position'], frame['target'], 34, calibrated=False)
        self.assertFalse(project_entity(raw, analysis['entities'][0], 16/9)['visible'])
        context = RenderContext(analysis)
        ids, _ = context.buffers(frame)
        for index, entity in enumerate(analysis['entities']):
            mask = ids == index + 1
            self.assertTrue(mask.any(), entity.key)
            bounds = project_entity(CameraPose(frame['position'], frame['target'], 34), entity, 16/9)['bbox']
            ys, xs = np.nonzero(mask)
            self.assertGreaterEqual(xs.min()/640, max(0, bounds[0]) - .006)
            self.assertLessEqual((xs.max()+1)/640, min(1, bounds[2]) + .006)
            self.assertGreaterEqual(ys.min()/360, max(0, bounds[1]) - .006)
            self.assertLessEqual((ys.max()+1)/360, min(1, bounds[3]) + .006)
            self.assertEqual(context.composition_state(frame)[entity.key]['status'], 'visible')
        self.assertEqual(render_frame(frame, context.mesh, 640, 360, context.background).shape, (360, 640, 3))
        objects = scene_projection(analysis)['shots'][0]['objects']
        self.assertTrue(all(entry['initial']['projection'] == 'in_frame' for entry in objects))
        output = compiler_input(prompt, analysis, '', context)
        self.assertIn('"id":"edge"', output)
        self.assertIn('"person"', output)
        edit = json.loads(output.split('[RENDERED EDIT JSON]')[1].split('[/RENDERED EDIT JSON]')[0])
        self.assertEqual(edit['projection']['fov_tangent_scale'], 1.15)
        self.assertEqual(edit['projection']['barrel_distortion'], .03)

    def test_newly_visible_blocked_subject_does_not_move_metric_camera(self):
        doc = scene(objects=[box('block', 'Block', (-1.6, 0, 2.5), (.7, 3, .2))],
                    characters=[character('p', 'Person', (-3.2, 0, 5))])
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.3, 0), (0, 1.3, 5), 34)])], .1)
        analysis, _ = analyze(doc, camera, .1)
        self.assertEqual(analysis['placement']['s']['status'], 'ok')
        self.assertEqual(analysis['frames'][0]['position'], (0, 1.3, 0))
        self.assertEqual(analysis['frames'][0]['target'], (0, 1.3, 5))
        self.assertEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')

    def test_nonstandard_camera_aspect_uses_the_previs_projection(self):
        doc = scene(objects=[box('edge', 'Edge', (-3.05, .8, 5), (.25, .5, .25))])
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.3, 0), (0, 1.3, 5), 34)])], .1, aspect='4:3')
        analysis, _ = analyze(doc, camera, .1)
        self.assertAlmostEqual(analysis['aspect'], 16 / 9)
        frame = analysis['frames'][0]
        context = RenderContext(analysis)
        self.assertTrue((context.buffers(frame)[0] == 1).any())
        self.assertTrue(frame['entities']['edge']['visible'])
        self.assertEqual(scene_projection(analysis)['shots'][0]['objects'][0]['initial']['projection'], 'in_frame')
        self.assertEqual(context.composition_state(frame)['edge']['status'], 'visible')

    def test_placement_is_independent_of_calibration_for_all_modes(self):
        metric_scene = scene(characters=[character('p', 'Person', (0, 0, 5))])
        metric = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.4, 0), (0, 1.4, 5), 34)])], .1)
        relative = camera_doc([{'shot_id': 's', 'start_s': 0, 'end_s': .1, 'mode': 'subject_relative',
                                'subject': {'char_id': 'p', 'view': 'frontal'},
                                'keyframes': [{'time_s': 0, 'distance_m': 3, 'vertical_angle_deg': 0,
                                               'fov_y_deg': 34}]}], .1)
        for doc, camera, duration in ((metric_scene, metric, .1), (metric_scene, relative, .1),
                                      (staging(), request(), 1)):
            with self.subTest(mode=camera['shots'][0]['mode']):
                calibrated, _ = analyze(doc, camera, duration)
                with patch('spatial_director.projection.FOV_TANGENT_SCALE', 1), \
                     patch('spatial_director.projection.BARREL_DISTORTION', 0):
                    baseline, _ = analyze(doc, camera, duration)
                for key in calibrated['placement']:
                    self.assertEqual(calibrated['placement'][key]['status'], baseline['placement'][key]['status'])
                a = rendered_edit(calibrated)['shots'][0]['keyframes']
                b = rendered_edit(baseline)['shots'][0]['keyframes']
                self.assertEqual(a, b)


if __name__ == '__main__':
    unittest.main()
