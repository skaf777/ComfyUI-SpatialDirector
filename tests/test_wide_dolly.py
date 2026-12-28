import json
import math
import unittest

from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.camera import read_camera
from spatial_director.debug_map import debug_json
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.previs_cache import ResultCache
from spatial_director.projection import (_point_in_box, analyze_scene, face_landmarks, _face_visible,
                                         pose_from_frame, project_entity)

NEIGHBOURS = [character('hero', 'Hero', (0, 0, 0)), character('left', 'Left', (-2.5, 0, .3)),
              character('right', 'Right', (2.5, 0, .3))]
CLOSEUP = [shot('s', 0, 1, [keyframe(0, (0, 1.58, 1.2), (0, 1.58, 0), 24)])]


def run(document, shots=CLOSEUP, duration=1, **options):
    camera, _ = read_camera(storyboard(camera_doc(json.loads(json.dumps(shots)), duration)))
    return analyze_scene(document, camera, duration, 100.0, **options)


def wide(document, amount=100, **options):
    return run(document, wide_dolly_zoom=True, wide_dolly_amount=amount, **options)


def in_frame(analysis, key):
    result = []
    for frame in analysis['frames']:
        entity = next(item for item in frame.get('scene_entities', analysis['entities']) if item.key == key)
        x0, y0, x1, y1 = project_entity(pose_from_frame(frame), entity, analysis['aspect'])['bbox']
        result.append(x0 >= 0 and y0 >= 0 and x1 <= 1 and y1 <= 1)
    return all(result)


def pulled(analysis):
    return analysis['placement']['s']['wide_dolly']['pull_m']


class WideDollyTests(unittest.TestCase):
    def test_off_is_the_previous_camera(self):
        document = scene(characters=NEIGHBOURS)
        plain, off = run(document), run(document, wide_dolly_zoom=False, wide_dolly_amount=100)
        self.assertEqual(plain['camera_document'], off['camera_document'])
        self.assertEqual(plain['projection'], off['projection'])
        self.assertEqual(ResultCache.key('p', 's', 1), ResultCache.key('p', 's', 1, wide_dolly_amount=30))
        self.assertNotEqual(ResultCache.key('p', 's', 1, wide_dolly_zoom=True, wide_dolly_amount=30),
                            ResultCache.key('p', 's', 1, wide_dolly_zoom=True, wide_dolly_amount=31))

    def test_zero_keeps_the_camera_and_uses_a_plain_lens(self):
        frame = wide(scene(characters=NEIGHBOURS), 0)['frames'][0]
        self.assertEqual((frame['position'], frame['target'], frame['fov_y_deg']), ((0, 1.58, 1.2), (0, 1.58, 0), 24))
        self.assertEqual((frame['projection']['fov_tangent_scale'], frame['projection']['barrel_distortion']), (1, 0))

    def test_full_setting_frames_everyone(self):
        document = scene(characters=NEIGHBOURS)
        self.assertFalse(in_frame(run(document), 'left'))
        analysis = wide(document)
        for key in ('hero', 'left', 'right'):
            self.assertTrue(in_frame(analysis, key), key)

    def test_slider_grows_monotonically(self):
        document = scene(characters=NEIGHBOURS)
        states = [wide(document, amount)['frames'][0] for amount in (0, 25, 50, 75, 100)]
        distances = [math.dist(frame['position'], frame['target']) for frame in states]
        angles = [frame['fov_y_deg'] for frame in states]
        self.assertEqual(distances, sorted(distances))
        self.assertEqual(angles, sorted(angles))
        self.assertGreater(distances[-1], distances[0])

    def test_wall_behind_the_camera_is_not_crossed(self):
        wall = box('wall', 'Wall', (0, 0, 2.5), (12, 6, .2))
        analysis = wide(scene(objects=[wall], characters=NEIGHBOURS))
        for frame in analysis['frames']:
            self.assertLess(frame['position'][2], 2.4)
        self.assertGreater(analysis['frames'][0]['fov_y_deg'], 60)

    def test_person_behind_the_camera_does_not_hide_the_face(self):
        people = [*NEIGHBOURS, character('back', 'Back', (0, 0, 2.6), orientation_deg=180)]
        for amount in (30, 60, 100):
            analysis = wide(scene(characters=people), amount)
            frame = analysis['frames'][0]
            entities = {entity.key: entity for entity in analysis['entities']}
            self.assertFalse(any(_point_in_box(frame['position'], entity) for entity in entities.values()))
            self.assertTrue(_face_visible(frame['position'], face_landmarks(entities['hero']),
                                          list(entities.values()), 'hero'))

    def test_railing_does_not_fill_the_frame(self):
        railing = box('rail', 'Railing', (0, 0, 2.7), (12, 1.5, .08))
        analysis = wide(scene(objects=[railing], characters=NEIGHBOURS))
        self.assertTrue(in_frame(analysis, 'left'))
        frame = analysis['frames'][0]
        self.assertTrue(frame['position'][2] < 2.7 or frame['position'][1] > 1.8)

    def test_every_consumer_reads_the_same_camera(self):
        document = scene(characters=NEIGHBOURS)
        analysis = wide(document, cinematic_motion=True, motion_strength=100, duration=2,
                        shots=[shot('s', 0, 2, CLOSEUP[0]['keyframes'])])
        slots = json.loads(debug_json(analysis, json.dumps(document)))['frames']
        for frame, slot in zip(analysis['frames'], slots):
            for actual, wanted in zip(slot[1:], (*frame['position'], *frame['target'], frame['fov_y_deg'])):
                self.assertAlmostEqual(actual, wanted, places=3)
        exported = analysis['camera_document']['shots'][0]
        self.assertEqual(exported['mode'], 'metric')
        self.assertEqual(tuple(exported['keyframes'][0]['position_m']), analysis['frames'][0]['position'])

    def test_exported_camera_reproduces_the_shot(self):
        document = scene(characters=NEIGHBOURS)
        analysis = wide(document)
        again = run(document, analysis['camera_document']['shots'], wide_dolly_zoom=True, wide_dolly_amount=0)
        self.assertEqual(analysis['frames'][0]['position'], again['frames'][0]['position'])
        self.assertEqual(analysis['frames'][0]['fov_y_deg'], again['frames'][0]['fov_y_deg'])

    def test_moving_camera_and_ots(self):
        moving = [shot('s', 0, 1, [keyframe(0, (0, 1.58, 1.2), (0, 1.58, 0), 24),
                                   keyframe(1, (.8, 1.58, 1.0), (0, 1.58, 0), 30)])]
        self.assertTrue(in_frame(wide(scene(characters=NEIGHBOURS), shots=moving), 'right'))
        ots = [{'shot_id': 's', 'start_s': 0, 'end_s': 1, 'mode': 'ots', 'foreground_id': 'a', 'target_id': 'b'}]
        pair = [character('a', 'A', (0, 0, 2), orientation_deg=180), character('b', 'B', (0, 0, 0)),
                character('c', 'C', (2, 0, 0))]
        self.assertTrue(in_frame(wide(scene(characters=pair), shots=ots), 'c'))

    def test_inputs_are_appended_with_the_mode_off(self):
        inputs = SpatialDirectorRender.define_schema().inputs
        self.assertEqual([item.id for item in inputs[-2:]], ['wide_dolly_zoom', 'wide_dolly_amount'])
        self.assertFalse(inputs[-2].default)


if __name__ == '__main__':
    unittest.main()
