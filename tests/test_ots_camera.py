import copy
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import analyze, box, camera_doc, character, scene, storyboard
from spatial_director.camera import CameraError, read_camera
from spatial_director.compiler import rendered_edit
from spatial_director.debug_map import debug_payload
from spatial_director.projection import _camera_clear, _face_visible, _view_angle, face_landmarks


def request(**options):
    shot = {"shot_id": "dialogue", "start_s": 0, "end_s": 1, "mode": "ots",
            "foreground_id": "a", "target_id": "b"}
    shot.update(options)
    return camera_doc([shot], 1)


def staging(target_yaw=180, target_height=1.68, objects=()):
    return scene(characters=[character('a', 'A', (0, 0, 0)),
                             character('b', 'B', (0, 0, 2.5), size=(.5, target_height, .4),
                                       orientation_deg=target_yaw)], objects=objects)


class OtsCamera(unittest.TestCase):
    def test_sides_height_and_determinism(self):
        for side in ('left', 'right', 'auto'):
            for height in (1.45, 1.68, 1.95):
                with self.subTest(side=side, height=height):
                    source = staging(target_height=height)
                    before = copy.deepcopy(source)
                    result, _ = analyze(source, request(side=side), 1)
                    repeat, _ = analyze(source, request(side=side), 1)
                    record = result['placement']['dialogue']
                    self.assertEqual(record['status'], 'ok')
                    if side != 'auto':
                        self.assertEqual(record['side'], side)
                    self.assertEqual(result['frames'][0]['position'], repeat['frames'][0]['position'])
                    self.assertEqual(source, before)
                    frame = result['frames'][0]
                    foreground, target = result['entities']
                    self.assertTrue(_camera_clear(frame['position'], result['entities']))
                    self.assertTrue(_face_visible(frame['position'], face_landmarks(target), result['entities'], target.key))
                    self.assertLessEqual(_view_angle(frame['position'], target.center, target.forward), 75)
                    self.assertLess(abs(frame['position'][2] - foreground.center[2]), abs(frame['position'][2] - target.center[2]))

    def test_obstacle_selects_other_shoulder(self):
        obstacle = box('wall', 'Obstacle', (.8, 0, -1.7), (1.2, 3, 3.2))
        result, _ = analyze(staging(objects=[obstacle]), request(), 1)
        self.assertEqual(result['placement']['dialogue']['side'], 'right')
        left, _ = analyze(staging(objects=[obstacle]), request(side='left'), 1)
        self.assertEqual(left['placement']['dialogue']['status'], 'fallback')

    def test_fallback_is_reported_in_compiler_and_debug(self):
        result, _ = analyze(staging(target_yaw=0), request(), 1)
        record = result['placement']['dialogue']
        self.assertEqual(record['status'], 'fallback')
        entry = rendered_edit(result)['shots'][0]
        self.assertIn('portrait', entry['camera_placement']['actual_composition'])
        self.assertEqual(entry['start_s'], 0)
        self.assertEqual(entry['end_s'], 1)
        debug = debug_payload(result, json.dumps(result['scene']))['shots'][0]
        self.assertEqual(debug['ots']['target_id'], 'b')
        self.assertEqual(debug['status'], 'fallback')
        self.assertEqual(debug['actual_keyframes'][0]['position_m'], list(result['frames'][0]['position']))

    def test_motion_and_framing(self):
        for movement in ('static', 'slow_zoom_in', 'slow_push_in'):
            result, _ = analyze(staging(), request(movement=movement), 1)
            self.assertEqual(result['placement']['dialogue']['movement'], movement)
            frames = result['frames']
            if movement == 'slow_zoom_in':
                self.assertEqual(frames[0]['position'], frames[-1]['position'])
                self.assertLess(frames[-1]['fov_y_deg'], frames[0]['fov_y_deg'])
            if movement == 'slow_push_in':
                self.assertNotEqual(frames[0]['position'], frames[-1]['position'])
            for frame in frames:
                self.assertTrue(_camera_clear(frame['position'], result['entities']))
                self.assertTrue(_face_visible(frame['position'], face_landmarks(result['entities'][1]), result['entities'], 'b'))
        fovs = []
        for framing in ('medium', 'medium_closeup', 'closeup'):
            result, _ = analyze(staging(), request(framing=framing), 1)
            self.assertEqual(result['placement']['dialogue']['status'], 'ok')
            fovs.append(result['frames'][0]['fov_y_deg'])
        # Distances can vary between selected positions; all three must remain valid.
        self.assertTrue(all(0 < value < 180 for value in fovs))

    def test_contract_rejects_bad_values(self):
        for changes in ({'side': 'up'}, {'framing': 'wide'}, {'movement': 'pan'},
                        {'target_id': 'a'}, {'foreground_id': ''}, {'keyframes': []}):
            with self.subTest(changes=changes), self.assertRaises(CameraError):
                read_camera(storyboard(request(**changes)))
        with self.assertRaises(CameraError):
            analyze(staging(), request(target_id='missing'), 1)


if __name__ == '__main__':
    unittest.main()
