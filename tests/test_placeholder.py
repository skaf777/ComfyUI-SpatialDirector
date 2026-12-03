import copy
import unittest
from unittest.mock import patch

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.composition import spatial_text
from spatial_director.packet import spatial_brief
from spatial_director.projection import _camera_clear, _face_visible
from spatial_director.render import build_mesh
from spatial_director.scene_projection import scene_projection


def placeholder():
    return {'id': 'obj_d08e4aaf866b', 'name': 'South open passage to technical room',
            'primitive_type': 'placeholder', 'description': 'Wide octagonal open passage.',
            'position': {'x': .05, 'y': 1.2, 'z': 3.26},
            'size': {'x': 4.79, 'y': 2.4, 'z': .38}, 'orientation_deg': 0,
            'physical_obstacle': False, 'base_y': 0, 'top_y': 2.4}


def with_placeholders(*items, **kwargs):
    doc = scene(**kwargs)
    doc['geometry']['placeholders'] = list(items)
    return doc


class PlaceholderTests(unittest.TestCase):
    def test_height_projection_and_opposite_views(self):
        doc = with_placeholders(placeholder(), characters=[character('p', 'Person', (0, 0, 2))])
        camera = camera_doc([shot('front', 0, .1, [keyframe(0, (0, 1.2, -4), (0, 1.2, 3.26), 75)]),
                             shot('reverse', .1, .2, [keyframe(.1, (0, 1.2, 10), (0, 1.2, 3.26), 75)])], .2)
        analysis, _ = analyze(doc, camera, .2)
        entity = next(e for e in analysis['entities'] if e.kind == 'placeholder')
        self.assertEqual(entity.center, (.05, 1.2, 3.26))
        self.assertEqual(entity.half[1], 1.2)
        projections = scene_projection(analysis)['shots']
        first, second = [next(o for o in sh['objects'] if o['id'] == entity.key) for sh in projections]
        self.assertEqual(first['description'], 'Wide octagonal open passage.')
        self.assertEqual(first['initial']['projection'], 'in_frame')
        self.assertEqual(second['initial']['projection'], 'in_frame')
        self.assertLess(sum(first['initial']['bbox'][::2]) / 2, .5)
        self.assertGreater(sum(second['initial']['bbox'][::2]) / 2, .5)
        def depth(shot, key):
            return next(o for o in shot['objects'] if o['id'] == key)['initial']['depth_m']
        self.assertGreater(depth(projections[0], entity.key), depth(projections[0], 'p'))
        self.assertLess(depth(projections[1], entity.key), depth(projections[1], 'p'))
        text = spatial_text(analysis)
        self.assertIn(entity.key, text)
        self.assertIn(first['description'], text)
        self.assertIn('sampled visibility of reference bounds:', text)
        self.assertIn('camera depth', text)
        self.assertIn('PLACEHOLDERS (1)', spatial_brief({}, doc))

    def test_non_blocking_but_can_be_occluded(self):
        marker = placeholder()
        marker['position'] = {'x': 0, 'y': 1.2, 'z': 2}
        marker['size'] = {'x': 3, 'y': 2.4, 'z': .2}
        doc = with_placeholders(marker, characters=[character('p', 'Person', (0, 0, 4))])
        cam = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.2, 0), (0, 1.2, 4), 60)])], .1)
        analysis, _ = analyze(doc, cam, .1)
        entity = next(e for e in analysis['entities'] if e.kind == 'placeholder')
        self.assertEqual(len(build_mesh([entity]).triangles), 0)
        self.assertTrue(_camera_clear(entity.center, [entity]))
        self.assertTrue(_face_visible((0, 1, 0), {'eye': (0, 1, 4)}, [entity], 'p'))
        self.assertEqual(analysis['frames'][0]['entities']['p']['blocked'], 0)
        states = {o['id']: o['initial'] for o in scene_projection(analysis)['shots'][0]['objects']}
        self.assertEqual(states['p']['visibility']['state'], 'visible_sampled')
        doc['geometry']['objects'].append(box('wall', 'Wall', (0, 0, 1), (5, 3, .2)))
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            blocked, _ = analyze(doc, cam, .1)
        marker_state = next(o for o in scene_projection(blocked)['shots'][0]['objects'] if o['id'] == entity.key)
        self.assertEqual(marker_state['initial']['visibility']['state'], 'fully_occluded_sampled')
        self.assertEqual(marker_state['initial']['visibility']['occluders'][0]['id'], 'wall')
        self.assertIn('fully_occluded_sampled', spatial_text(blocked))

    def test_smart_camera_unchanged(self):
        doc = with_placeholders(placeholder(), characters=[character('p', 'Person', (0, 0, 0))])
        sh = {'shot_id': 's', 'start_s': 0, 'end_s': .1, 'mode': 'subject_relative',
              'subject': {'char_id': 'p', 'view': 'frontal'},
              'keyframes': [{'time_s': 0, 'distance_m': 3, 'vertical_angle_deg': 0, 'fov_y_deg': 34}]}
        camera = camera_doc([sh], .1)
        base = copy.deepcopy(doc)
        base['geometry']['placeholders'] = []
        a, _ = analyze(doc, camera, .1)
        b, _ = analyze(base, camera, .1)
        self.assertEqual(a['shots'][0]['shot'].keyframes[0].position_m,
                         b['shots'][0]['shot'].keyframes[0].position_m)
        self.assertEqual(a['placement']['s']['status'], b['placement']['s']['status'])

    def test_unknown_placeholder_preserves_description(self):
        item = {'id': 'missing', 'name': 'Passage', 'description': 'No coordinates'}
        doc = with_placeholders(item)
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1, 0), (0, 1, 3))])], .1)
        analysis, _ = analyze(doc, camera, .1)
        unknown = scene_projection(analysis)['unresolved_objects'][0]
        self.assertEqual((unknown['kind'], unknown['projection'], unknown['description']),
                         ('placeholder', 'unknown', 'No coordinates'))
        self.assertIn('No coordinates', spatial_text(analysis))


if __name__ == '__main__':
    unittest.main()
