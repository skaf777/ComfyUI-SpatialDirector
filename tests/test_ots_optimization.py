"""OTS position caching must not change the chosen shoulder, score or framing."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_ots_camera import request, staging
from scene_fixtures import box, scene, storyboard
from spatial_director.camera import read_camera
from spatial_director.ots_camera import _OTSContext, _valid, foreground_visibility_samples
from spatial_director.projection import analyze_scene, face_landmarks, head_layout, scene_entities
from spatial_director.ray_engine import RaySession


class ValidParity(unittest.TestCase):
    def test_prepared_checks_match_reference_for_many_candidates(self):
        document = staging()
        entities = scene_entities(document, [])
        foreground, target = entities[0], entities[1]
        prepared = _OTSContext(foreground, target, entities, 16 / 9)
        layout = head_layout(foreground)
        look_points = [face_landmarks(target)['mouth'],
                       (0, target.center[1] - .1, target.center[2])]
        checked = 0
        for side in (1, -1):
            for back in (.25, .6, 1.15, 2.0):
                for lateral in (.18, .46, .9, 1.8):
                    for height in (-.12, 0., .12):
                        position = (foreground.center[0] + side * layout['width'] * lateral,
                                    layout['base_y'] + layout['eye_y'] + height,
                                    foreground.center[2] - back * layout['height'])
                        for look in look_points:
                            distance = sum((look[i] - position[i]) ** 2 for i in range(3)) ** .5
                            fov = max(8., min(100., 2 * 20.0 / max(distance, 1e-9)))
                            with self.subTest(position=position, look=look):
                                reference = _valid(position, look, fov, foreground, target,
                                                   entities, 16 / 9)
                                cached = _valid(position, look, fov, foreground, target,
                                                entities, 16 / 9, prepared=prepared)
                                self.assertEqual(cached, reference)
                                checked += 1
        self.assertGreater(checked, 50)
        self.assertGreater(prepared.unique_positions, 10)
        self.assertGreater(prepared.cache_hits, 0)

    def test_samples_keep_the_original_order(self):
        document = staging()
        entities = scene_entities(document, [])
        samples = foreground_visibility_samples(entities[0])
        self.assertEqual(len(samples), 24)
        self.assertEqual(len(set(samples)), 24)


class SolveParity(unittest.TestCase):
    def analyze(self, session=None):
        parsed, _ = read_camera(storyboard(request()))
        if session is None:
            return analyze_scene(staging(), parsed, 1)
        with session:
            return analyze_scene(staging(), parsed, 1)

    def test_ots_solution_and_frames_match_reference(self):
        reference = self.analyze()
        optimized = self.analyze(RaySession(None))
        self.assertEqual(reference['camera_document'], optimized['camera_document'])
        for first, second in zip(reference['frames'], optimized['frames']):
            for field in ('position', 'target', 'fov_y_deg', 'entities'):
                self.assertEqual(first[field], second[field])

    def test_ots_solution_with_an_obstacle_matches_reference(self):
        document = scene(characters=[dict(item) for item in staging()['characters']],
                         objects=[box('wall', 'Obstacle', (.8, 0, -1.7), (1.2, 3, 3.2))])
        parsed, _ = read_camera(storyboard(request()))
        reference = analyze_scene(document, parsed, 1)
        parsed, _ = read_camera(storyboard(request()))
        with RaySession(None):
            optimized = analyze_scene(document, parsed, 1)
        self.assertEqual(reference['camera_document'], optimized['camera_document'])
        self.assertEqual(reference['placement']['dialogue']['side'],
                         optimized['placement']['dialogue']['side'])
        for first, second in zip(reference['frames'], optimized['frames']):
            self.assertEqual(first['position'], second['position'])
            self.assertEqual(first['entities'], second['entities'])


if __name__ == '__main__':
    unittest.main()
