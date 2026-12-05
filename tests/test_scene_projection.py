import json
import unittest
from unittest.mock import patch
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera
from spatial_director.compiler import compiler_input
from spatial_director.scene_projection import scene_projection


class SceneProjection(unittest.TestCase):
    def test_geometry_inside_near_plane_is_not_reported_behind(self):
        doc = scene(objects=[box('near', 'Near', (0, 0, .01), (.01, .01, .01)),
                             box('behind', 'Behind', (0, 0, -1), (.1, .1, .1))])
        camera = camera_doc([shot('s', 0, .125, static_camera((0, 0, 0), (0, 0, 1), 60))], .125)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, camera, .125)
        states = {item['id']: item['initial']['projection']
                  for item in scene_projection(analysis)['shots'][0]['objects']}
        self.assertEqual(states['near'], 'near_clip')
        self.assertEqual(states['behind'], 'behind')

    def test_opposite_views_reverse_screen_and_depth(self):
        doc = scene(objects=[box('left', 'Left', (-1, 0, 0), (.2, 1, .2)),
                             box('near', 'Near', (0, 0, -1), (.2, 1, .2)),
                             box('far', 'Far', (0, 0, 1), (.2, 1, .2))],
                    characters=[character('person', 'Person', (0, 0, 0))])
        camera = camera_doc([shot('a', 0, 1, static_camera((0, 1, -5), (0, 1, 0), 60)),
                             shot('b', 1, 2, [keyframe(1, (0, 1, 5), (0, 1, 0), 60)])], 2)
        analysis, _ = analyze(doc, camera, 2)
        shots = scene_projection(analysis)['shots']
        a, b = [{o['id']: o['initial'] for o in s['objects']} for s in shots]
        self.assertGreater(sum(a['left']['bbox'][::2]) / 2, .5)
        self.assertLess(sum(b['left']['bbox'][::2]) / 2, .5)
        def depth(shot, key):
            return next(o for o in shot['objects'] if o['id'] == key)['initial']['depth_m']
        self.assertLess(depth(shots[0], 'near'), depth(shots[0], 'person'))
        self.assertGreater(depth(shots[1], 'near'), depth(shots[1], 'person'))
        self.assertGreater(depth(shots[0], 'far'), depth(shots[0], 'person'))
        self.assertLess(depth(shots[1], 'far'), depth(shots[1], 'person'))

    def test_same_camera_with_changed_frame_record_is_recomputed(self):
        doc = scene(objects=[box('desk', 'Desk', (0, 0, 3), (1, 1, 1))])
        camera = camera_doc([shot('s', 0, .125, static_camera((0, 1, 0), (0, 1, 3), 60))], .125)
        analysis, _ = analyze(doc, camera, .125)
        analysis['frames'][1]['entities']['desk']['depth'] += 1
        entry = scene_projection(analysis)['shots'][0]['objects'][0]
        self.assertEqual(entry['changes'][0]['frame_index'], 1)
        self.assertIn('depth_m', entry['changes'][0])
        self.assertEqual(entry['changes'][1]['frame_index'], 2)

    def test_motion_occlusion_opening_and_unknown(self):
        doc = scene(objects=[box('front', 'Front', (0, 0, 2), (2, 3, .3)),
                             box('back', 'Back', (0, 0, 4), (.4, 1, .4)),
                             {'id': 'missing', 'name': 'Unknown'}],
                    openings=[box('door', 'Opening', (0, 0, 1), (2, 3, .1))])
        camera = camera_doc([shot('s', 0, 1, [keyframe(0, (0, 1, 0), (0, 1, 4), 60),
                                               keyframe(.5, (0, 1, 5), (0, 1, 0), 60)])], 1)
        analysis, _ = analyze(doc, camera, 1)
        projection = scene_projection(analysis)
        objects = {o['id']: o for o in projection['shots'][0]['objects']}
        first = {key: o['initial'] for key, o in objects.items()}
        last = {}
        for key, obj in objects.items():
            last[key] = dict(obj['initial'])
            for change in obj['changes']:
                last[key].update(change)
        self.assertEqual(first['back']['projection'], 'in_frame')
        self.assertEqual(first['back']['visibility']['state'], 'fully_occluded_sampled')
        self.assertEqual(first['back']['visibility']['occluders'][0]['id'], 'front')
        self.assertEqual(last['back']['visibility']['state'], 'visible_sampled')
        self.assertTrue(any(c.get('visibility', {}).get('state') == 'visible_sampled'
                            for c in objects['back']['changes']))
        self.assertEqual(projection['unresolved_objects'][0]['projection'], 'unknown')
        compiled = compiler_input('prompt', analysis, 'text')
        payload = compiled.split('[SCENE PROJECTION JSON]')[1].split('[/SCENE PROJECTION JSON]')[0]
        self.assertEqual(json.loads(payload), projection)

    def test_static_scene_is_one_state_per_object(self):
        doc = scene(objects=[box('desk', 'Desk', (0, 0, 3), (1, 1, 1))])
        camera = camera_doc([shot('s', 0, 10, static_camera((0, 1, 0), (0, 1, 3), 60))], 10)
        analysis, _ = analyze(doc, camera, 10)
        projection = scene_projection(analysis)
        obj = projection['shots'][0]['objects'][0]
        self.assertEqual(len(analysis['shots'][0]['frames']), 240)
        self.assertEqual(obj['initial']['frame_index'], 0)
        self.assertEqual(obj['changes'], [])
        self.assertEqual(projection['schema'], 'spatialdirector.scene_projection/2')

    def test_motion_records_categorical_and_numeric_changes_with_times(self):
        doc = scene(objects=[box('item', 'Item', (0, 0, 3), (.3, 1, .3))])
        camera = camera_doc([shot('s', 0, 2, [keyframe(0, (0, 1, 0), (0, 1, 3), 60),
                                                keyframe(2, (5, 1, 0), (5, 1, 3), 60)])], 2)
        analysis, _ = analyze(doc, camera, 2)
        obj = scene_projection(analysis)['shots'][0]['objects'][0]
        self.assertTrue(any('bbox' in change for change in obj['changes']))
        self.assertTrue(any(change.get('projection') == 'outside' for change in obj['changes']))
        for change in obj['changes']:
            self.assertAlmostEqual(change['time_s'], change['frame_index'] / 24)


if __name__ == '__main__':
    unittest.main()

