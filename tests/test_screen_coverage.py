import unittest
import numpy as np
from unittest.mock import patch
from scene_fixtures import analyze, camera_doc, character, keyframe, scene, shot
from test_ots_camera import staging, request
from spatial_director.render_context import RenderContext
from spatial_director.shot_description import shot_composition_description
from spatial_director.projection import CameraPose, Entity
from spatial_director.screen_geometry import opening
from spatial_director.rendered_composition import _coverage
from spatial_director.render import WIDTH, HEIGHT


class ScreenCoverage(unittest.TestCase):
    def test_pixel_area_not_bounding_rectangle(self):
        mask = np.zeros((HEIGHT, WIDTH), dtype=bool)
        mask[:, 0] = True
        mask[0, :WIDTH // 3] = True
        data = _coverage(mask)
        self.assertEqual(data['visible_height_pct'], 100)
        self.assertLess(data['visible_frame_area_pct'], 1)
        self.assertIn('left', data['frame_edges'])
        self.assertIn('bottom', data['frame_edges'])

    def test_wide_off_center_opening_and_edge(self):
        pose = CameraPose((0, 1, 0), (0, 1, 1), 60)
        ids = np.zeros((HEIGHT, WIDTH), dtype=np.int32)
        depth = np.zeros((HEIGHT, WIDTH), dtype=np.float32)
        marker = Entity('door', 'door', 'opening', 'box', '', True, (5, 1, 3), (10, 4, .1),
                        (1, 0, 0), (0, 0, 1), 1)
        result = opening(pose, marker, ids, depth, [])
        self.assertEqual(result['visible_width_pct'], 100)
        self.assertIn('left', result['frame_edges'])
        marker.center = (-3.0, 1, 3)
        marker.half = (1, 1, .1)
        result = opening(pose, marker, ids, depth, [])
        self.assertIsNotNone(result)
        self.assertIn('right', result['frame_edges'])
        self.assertNotIn('left', result['frame_edges'])

    def test_opening_rejects_front_and_accepts_rear(self):
        pose = CameraPose((0, 1, 0), (0, 1, 1), 60)
        marker = Entity('door', 'door', 'opening', 'box', '', True, (0, 1, 3), (10, 5, .1),
                        (1, 0, 0), (0, 0, 1), 1)
        physical = [Entity(k, k, 'object', 'box', '', True, (0, 1, z), (.1, .1, .1),
                           (1, 0, 0), (0, 0, 1), 1) for k, z in [('front', 2), ('rear', 5)]]
        ids = np.ones((HEIGHT, WIDTH), dtype=np.int32)
        ids[:, WIDTH // 2:] = 2
        depth = np.full((HEIGHT, WIDTH), .5, dtype=np.float32)
        depth[:, WIDTH // 2:] = .2
        result = opening(pose, marker, ids, depth, physical)
        self.assertEqual(result['visible_width_pct'], 100)
        self.assertEqual(result['visible_height_pct'], 100)
        self.assertIn('rear', result['observed'])
        self.assertNotIn('front', result['observed'])

class BodyFraming(unittest.TestCase):
    def analyze_camera(self, keys, duration=.125):
        doc = scene(characters=[character('p', 'Person', (0, 0, 3))])
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            return analyze(doc, camera_doc([shot('s', 0, duration, keys)], duration), duration)[0]

    def test_portrait_waist_and_full_body(self):
        cases = [
            (keyframe(0, (0, 1.52, 1.8), (0, 1.52, 3), 45), 'pelvis'),
            (keyframe(0, (0, 1.2, 1.3), (0, 1.2, 3), 34), 'knees'),
        ]
        for camera, outside in cases:
            analysis = self.analyze_camera([camera])
            state = RenderContext(analysis).composition_state(analysis['frames'][0])['p']['body_coverage']
            self.assertEqual(state['head'], 'visible')
            self.assertEqual(state['chest'], 'visible')
            self.assertEqual(state[outside], 'outside frame')
        analysis = self.analyze_camera([keyframe(0, (0, .84, -1), (0, .84, 3), 45)])
        state = RenderContext(analysis).composition_state(analysis['frames'][0])['p']['body_coverage']
        self.assertTrue(all(value == 'visible' for value in state.values()), state)

    def test_ots_partial_occlusion(self):
        doc = staging()
        doc['characters'][0]['size']['x'] = .8
        analysis, _ = analyze(doc, request(side='left'), 1)
        self.assertEqual(analysis['placement']['dialogue']['actual_composition'], 'ots')
        state = RenderContext(analysis).composition_state(analysis['frames'][0])['b']
        self.assertEqual(state['status'], 'partly_occluded')
        self.assertIn('a', state['occluders'])
        self.assertTrue(any('occluded' in value for value in state['body_coverage'].values()))

    def test_dynamic_change_is_reported(self):
        keys = [keyframe(0, (0, .84, -1), (0, .84, 3), 45),
                keyframe(.25, (0, 1.52, 1.8), (0, 1.52, 3), 45)]
        analysis = self.analyze_camera(keys, .25)
        context = RenderContext(analysis)
        first = context.composition_state(analysis['frames'][0])['p']['body_coverage']
        last = context.composition_state(analysis['frames'][-1])['p']['body_coverage']
        self.assertNotEqual(first, last)
        description = shot_composition_description(analysis)
        self.assertGreater(description.count('approximate mannequin regions:'), 1)


if __name__ == '__main__':
    unittest.main()


