import unittest

from scene_fixtures import character, scene
from spatial_director.character_motion import OrientationTimeline, face_angle, shortest_turn, yaw
from spatial_director.projection import scene_entities


class OrientationMotionTests(unittest.TestCase):
    def test_face_each_other_without_mutation(self):
        a, b = scene_entities(scene(characters=[character('tair', 'Tair', (-1, 0, 0)),
                                               character('chara', 'Chara', (1, 0, 0))]), [])
        first = OrientationTimeline(a, [(0, 1.2, face_angle(a, b))])
        second = OrientationTimeline(b, [(0, 1.2, face_angle(b, a))])
        self.assertAlmostEqual(yaw(first.entity_at(1.2)), 90)
        self.assertAlmostEqual(yaw(second.entity_at(1.2)), 270)
        self.assertEqual(first.entity_at(.6).center, a.center)
        self.assertEqual(yaw(a), 0)

    def test_turn_crosses_zero_by_shortest_route(self):
        a = scene_entities(scene(characters=[character('a', 'A', (0, 0, 0), orientation_deg=350)]), [])[0]
        motion = OrientationTimeline(a, [(0, 2, 10)])
        self.assertAlmostEqual(shortest_turn(350, 10), 20)
        self.assertAlmostEqual(motion.angle_at(1), 0)
        self.assertAlmostEqual(motion.angle_at(2), 10)

    def test_overlapping_intervals_rejected(self):
        a = scene_entities(scene(characters=[character('a', 'A', (0, 0, 0))]), [])[0]
        with self.assertRaises(ValueError):
            OrientationTimeline(a, [(0, 2, 90), (1, 3, 180)])

    def test_colocated_target_rejected(self):
        a = scene_entities(scene(characters=[character('a', 'A', (0, 0, 0))]), [])[0]
        with self.assertRaises(ValueError):
            face_angle(a, a)


class BlockingIntegrationTests(unittest.TestCase):
    def test_tair_chara_turn_render_cache_and_debug(self):
        import numpy as np
        from scene_fixtures import analyze, camera_doc, shot, static_camera
        from spatial_director.debug_map import debug_payload
        from spatial_director.render import render_frames
        from spatial_director.render_context import RenderContext
        doc = scene(characters=[character('tair', 'Tair', (-1, 0, 3)),
                                character('chara', 'Chara', (1, 0, 3))])
        cam = camera_doc([shot('s', 0, 1, static_camera((0, 1.5, -4), (0, 1, 3), 50))], 1)
        cam['character_actions'] = [dict(char_id='tair', action='face_target', target_id='chara', start_s=0, end_s=.5),
                                    dict(char_id='chara', action='face_target', target_id='tair', start_s=0, end_s=.5)]
        analysis, _ = analyze(doc, cam, 1)
        self.assertEqual([x['status'] for x in analysis['character_motion']], ['completed', 'completed'])
        self.assertEqual(doc['characters'][0]['orientation_deg'], 0)
        self.assertAlmostEqual(yaw(analysis['frames'][12]['scene_entities'][0]), 90)
        self.assertAlmostEqual(yaw(analysis['frames'][12]['scene_entities'][1]), 270)
        self.assertNotEqual(analysis['frames'][0]['character_signature'], analysis['frames'][6]['character_signature'])
        images = render_frames(analysis, width=96, height=54).numpy()
        self.assertFalse(np.array_equal(images[0], images[6]))
        context = RenderContext(analysis, workers=1)
        self.assertFalse(np.array_equal(context.buffers(analysis['frames'][0])[0], context.buffers(analysis['frames'][6])[0]))
        debug = debug_payload(analysis, '')
        self.assertEqual(debug['character_orientations'][12]['tair'], 90)

    def test_blocked_rotation_is_reported(self):
        from scene_fixtures import box
        from spatial_director.character_motion import CharacterMotion
        entities = scene_entities(scene(objects=[box('wall', 'wall', (.25, 0, 0), (.1, 2, 1))],
                                        characters=[character('a', 'A', (0, 0, 0))]), [])
        motion = CharacterMotion(entities, [dict(char_id='a', action='turn', angle_deg=90, start_s=0, end_s=1)], 1)
        self.assertEqual(motion.results[0]['status'], 'blocked')
        self.assertEqual(yaw(motion.entities_at(1)[1]), 0)

    def test_ots_after_turn_uses_actual_orientation(self):
        from scene_fixtures import analyze, camera_doc
        chars = [character('a', 'A', (0, 0, 0), orientation_deg=90),
                 character('b', 'B', (0, 0, 2.5), orientation_deg=0)]
        camera = camera_doc([{'shot_id': 'ots', 'start_s': .5, 'end_s': 1, 'mode': 'ots',
                              'foreground_id': 'a', 'target_id': 'b', 'side': 'auto'}], 1)
        camera['character_actions'] = [dict(char_id='a', action='turn', angle_deg=0, start_s=0, end_s=.5),
                                       dict(char_id='b', action='face_target', target_id='a', start_s=0, end_s=.5)]
        analysis, _ = analyze(scene(characters=chars), camera, 1)
        self.assertEqual(analysis['placement']['ots']['actual_composition'], 'ots')
        self.assertEqual(analysis['placement']['ots']['status'], 'ok')
        self.assertAlmostEqual(yaw(analysis['frames'][12]['scene_entities'][1]), 180)

    def test_actual_lab03_turns(self):
        import os
        from spatial_director.packet import parse_packet
        from spatial_director.character_motion import CharacterMotion
        path = r'J:\SceneForge\runtime\take-packet-lab03.txt'
        if not os.path.isfile(path):
            self.skipTest('LAB-03 take packet unavailable')
        with open(path, encoding='utf-8') as file:
            _, source, _ = parse_packet(file.read())
        actions = [dict(char_id='tair', action='face_target', target_id='chara', start_s=0, end_s=1.2),
                   dict(char_id='chara', action='face_target', target_id='tair', start_s=0, end_s=1.2)]
        entities = scene_entities(source, [])
        motion = CharacterMotion(entities, actions, 10)
        self.assertEqual([x['status'] for x in motion.results], ['completed', 'completed'])
        state = {e.key: e for e in motion.entities_at(1.2)}
        self.assertAlmostEqual(yaw(state['tair']), 90)
        self.assertAlmostEqual(yaw(state['chara']), 270)
        self.assertEqual(state['tair'].center, next(e.center for e in entities if e.key == 'tair'))

    def test_motion_compiler_and_mesh_match_rendered_state(self):
        import json
        import numpy as np
        from scene_fixtures import analyze, camera_doc, shot, static_camera
        from spatial_director.compiler import compiler_input
        from spatial_director.render import build_mesh, transform_character_mesh
        from spatial_director.render_context import RenderContext
        doc = scene(characters=[character('a', 'A', (0, 0, 3))])
        camera = camera_doc([shot('s', 0, .125, static_camera((0, 1.5, -2), (0, 1.2, 3), 50))], .125)
        camera['character_actions'] = [dict(char_id='a', action='turn', angle_deg=90, start_s=0, end_s=.08)]
        analysis, prompt = analyze(doc, camera, .125)
        context = RenderContext(analysis, workers=1)
        frame = analysis['frames'][1]
        transformed = transform_character_mesh(context.mesh, context.ranges, frame['scene_entities'])
        rebuilt = build_mesh(frame['scene_entities'])
        np.testing.assert_allclose(transformed.vertices, rebuilt.vertices, atol=1e-6)
        np.testing.assert_allclose(transformed.normals, rebuilt.normals, atol=2e-5)
        np.testing.assert_allclose(transformed.colors, rebuilt.colors, atol=2e-5)
        text = compiler_input(prompt, analysis, 'spatial', context)
        start = text.index('[RENDERED CHARACTER MOTION JSON]') + len('[RENDERED CHARACTER MOTION JSON]')
        end = text.index('[/RENDERED CHARACTER MOTION JSON]')
        motion = json.loads(text[start:end])
        self.assertEqual(motion[0]['status'], 'completed')
        self.assertEqual(motion[0]['final_orientation_deg'], 90)
        self.assertIn('[SHOT COMPOSITION DESCRIPTION]', text)
        self.assertIn('[SCENE PROJECTION JSON]', text)


    def test_static_camera_pixels_visibility_and_orientation_stay_in_sync(self):
        import numpy as np
        from scene_fixtures import analyze, camera_doc, shot, static_camera
        from spatial_director.orientation import orientation_records, orientation_lines
        from spatial_director.render import render_frames
        from spatial_director.render_context import RenderContext
        camera = camera_doc([shot('s', 0, .25, static_camera((0, 1.5, -2), (0, 1.2, 3), 50))], .25)
        camera['character_actions'] = [dict(char_id='a', action='turn', angle_deg=180, start_s=0, end_s=.21)]
        analysis, _ = analyze(scene(characters=[character('a', 'A', (0, 0, 3))]), camera, .25)
        frames = analysis['frames']
        self.assertEqual(len({(f['position'], f['target'], f['fov_y_deg']) for f in frames}), 1)
        images = render_frames(analysis, width=128, height=72).numpy()
        self.assertFalse(np.array_equal(images[0], images[-1]))
        context = RenderContext(analysis, workers=1)
        first_ids = context.buffers(frames[0])[0].copy()
        last_ids = context.buffers(frames[2])[0].copy()
        self.assertFalse(np.array_equal(first_ids, last_ids))
        timeline = [context.shot_state(frame) for frame in frames]
        records = orientation_records(analysis['shots'][0], analysis['entities'], timeline)[0]['entries']
        self.assertEqual(records[0]['orientation']['view_type'], 'rear')
        self.assertEqual(records[-1]['orientation']['view_type'], 'frontal')
        self.assertEqual(records[0]['frame']['frame_index'], 0)
        self.assertGreater(records[-1]['frame']['frame_index'], 0)
        text = '\n'.join(orientation_lines(analysis['shots'][0], analysis['entities'], timeline))
        self.assertIn('rear', text.lower())
        self.assertIn('frontal', text.lower())

