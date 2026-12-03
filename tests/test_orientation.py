import unittest
from unittest.mock import patch
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.compiler import compiler_input
from spatial_director.orientation import (BODY_DIRECTIONS, SIDES, VIEW_TYPES, _exit_direction, object_records,
                                          orientation_lines, orientation_records, signed_view_angle)
from spatial_director.projection import CameraPose, face_landmarks, project_point
from spatial_director.shot_description import shot_composition_description
from spatial_director.render_context import RenderContext

def timeline(analysis):
    context = RenderContext(analysis)
    return [context.shot_state(frame) for frame in analysis["shots"][0]["frames"]]



def block(text):
    marker = 'CAMERA-RELATIVE ORIENTATION:'
    return text[text.index(marker):]


class CameraRelativeOrientation(unittest.TestCase):
    def analyze(self, doc, keys, duration=.125):
        cam = camera_doc([shot('s', 0, duration, keys)], duration)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            return analyze(doc, cam, duration)[0]

    def entries(self, analysis, index=0):
        return orientation_records(analysis['shots'][0], analysis['entities'], timeline(analysis))[index]['entries']

    def test_mirrored_cameras_flip_side_and_screen_direction(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        left = self.analyze(doc, [keyframe(0, (3, 1.4, 4), (0, 1.4, 4), 60)])
        right = self.analyze(doc, [keyframe(0, (-3, 1.4, 4), (0, 1.4, 4), 60)])
        state = self.entries(left)[0]['orientation']
        mirrored = self.entries(right)[0]['orientation']
        self.assertEqual(state['anatomical_side'], 'left')
        self.assertEqual(mirrored['anatomical_side'], 'right')
        self.assertAlmostEqual(state['signed_view_angle_deg'], 90.0, 3)
        self.assertAlmostEqual(mirrored['signed_view_angle_deg'], -90.0, 3)
        self.assertEqual(state['view_type'], 'profile')
        self.assertEqual(mirrored['view_type'], 'profile')
        self.assertEqual(state['body_screen_direction'], 'screen-left')
        self.assertEqual(mirrored['body_screen_direction'], 'screen-right')
        self.assertIn('Camera views the anatomical left side', block(shot_composition_description(left)))
        self.assertIn('Camera views the anatomical right side', block(shot_composition_description(right)))

    def test_frontal_three_quarter_profile_and_rear(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        cases = [((0, 1.4, 7.4), 'frontal', 'front', 'toward camera'),
                 ((2.1, 1.4, 6.1), 'front three-quarter', 'left', 'screen-left'),
                 ((3, 1.4, 4), 'profile', 'left', 'screen-left'),
                 ((2.1, 1.4, 1.9), 'rear three-quarter', 'rear', 'screen-left'),
                 ((0, 1.4, 0.6), 'rear', 'rear', 'away from camera')]
        for position, view, side, body in cases:
            with self.subTest(position=position):
                analysis = self.analyze(doc, [keyframe(0, position, (0, 1.4, 4), 60)])
                state = self.entries(analysis)[0]['orientation']
                self.assertEqual(state['view_type'], view)
                self.assertEqual(state['anatomical_side'], side)
                self.assertEqual(state['body_screen_direction'], body)
                self.assertIn(state['anatomical_side'], SIDES)
                self.assertIn(state['view_type'], VIEW_TYPES)
                self.assertIn(state['body_screen_direction'], BODY_DIRECTIONS)

    def test_static_shot_is_described_once(self):
        doc = scene(objects=[box('desk', 'Desk', (1, 0, 4.4), (.6, .9, 2.4))],
                    characters=[character('irma', 'Irma', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (3, 1.4, 4), (0, 1.4, 4), 60)])
        text = block(shot_composition_description(analysis))
        self.assertEqual(text.count('At '), 3)
        self.assertEqual(text.count('- Camera views'), 1)
        self.assertEqual(text.count('- "Desk"'), 2)
        self.assertIn('(visible in 3/3 frames):', text)
        self.assertIn('SCENE OBJECTS (visibility and camera placement; each object is listed once):', text)
        self.assertEqual(text, block(shot_composition_description(analysis)))

    def test_moving_camera_reports_changes_with_times(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (2.5, 1.4, 6.5), (0, 1.4, 4), 60),
                                      keyframe(.25, (-2.5, 1.4, 6.5), (0, 1.4, 4), 60)], .25)
        entries = self.entries(analysis)
        self.assertGreater(len(entries), 1)
        times = [entry['frame']['time_s'] for entry in entries]
        self.assertEqual(times, sorted(times))
        text = block(shot_composition_description(analysis))
        self.assertGreater(text.count('At '), 1)
        self.assertIn('At 00:00.000:', text)
        self.assertIn('signed horizontal view angle', text)
        self.assertIn('Camera views the anatomical left side', text)
        self.assertIn('Camera views the anatomical right side', text)

    def test_off_frame_exit_and_behind_camera_have_no_screen_position(self):
        doc = scene(objects=[box('out', 'Terminal', (5, 0, 6), (1, 1, 1)),
                             box('back', 'Behind', (0, .5, 10), (1, 1, 1))],
                    characters=[character('irma', 'Irma', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 7), (0, 1.4, 4), 34)])
        frame = analysis['frames'][0]
        self.assertEqual(frame['entities']['out']['state'], 'outside')
        self.assertEqual(frame['entities']['back']['state'], 'behind')
        records = {record['entity'].key: record
                   for record in object_records(analysis['shots'][0], analysis['entities'], timeline(analysis), full_spatial_context=False)}
        self.assertEqual(records['out']['entries'], [])
        self.assertEqual(records['back']['entries'], [])
        text = block(shot_composition_description(analysis, full_spatial_context=False))
        self.assertNotIn('"Terminal"', text)
        self.assertNotIn('"Behind"', text)
        self.assertNotIn('"Terminal" ["out"]', text)
        self.assertNotIn('"Behind" ["back"]', text)
        full = {record['entity'].key: record for record in
                object_records(analysis['shots'][0], analysis['entities'], timeline(analysis),
                               full_spatial_context=True)}
        self.assertEqual(full['out']['entries'][0]['state']['visibility'], 'outside')
        self.assertEqual(full['back']['entries'][0]['state']['visibility'], 'behind')
        text = block(shot_composition_description(analysis, full_spatial_context=True))
        self.assertIn('outside the frame', text)
        self.assertIn('behind the camera', text)
        self.assertIn('object centre', text)

    def test_character_axes_are_anatomical(self):
        doc = scene(objects=[box('side', 'Side', (0, 0, 2), (.3, 1, .3)),
                             box('front', 'Front', (2, 0, 4), (.3, 1, .3))],
                    characters=[character('irma', 'Irma', (0, 0, 4), orientation_deg=90)])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 7), (0, 1.4, 4), 60)])
        links = self.entries(analysis)[0]['links']
        self.assertEqual(links['side']['character_side'], 'left')
        self.assertAlmostEqual(links['side']['character_left_m'], 2.0, 3)
        self.assertEqual(links['front']['character_depth'], 'front')
        self.assertAlmostEqual(links['front']['character_forward_m'], 2.0, 3)
        self.assertEqual(self.entries(analysis)[0]['orientation']['anatomical_side'], 'right')
        self.assertIn('to the anatomical left of the character', block(shot_composition_description(analysis)))

    def test_orientation_uses_the_corrected_camera(self):
        doc = scene(objects=[box('chamber', 'Chamber', (0, 0, 0), (1, 3, 1))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.3, 0), (0, 1.3, 4), 60)])], .125)
        analysis, _ = analyze(doc, cam, .125)
        frame = analysis['frames'][0]
        entity = next(e for e in analysis['entities'] if e.is_character)
        expected = signed_view_angle(CameraPose(frame['position'], frame['target'], frame['fov_y_deg']), entity)
        self.assertEqual(analysis['placement']['s']['status'], 'corrected')
        self.assertNotEqual(tuple(frame['position']), (0, 1.3, 0))
        state = self.entries(analysis)[0]['orientation']
        self.assertAlmostEqual(state['signed_view_angle_deg'], expected, 3)
        self.assertEqual(state['anatomical_side'], 'rear')
        self.assertAlmostEqual(state['camera_distance_m'], 3.51, 2)

    def test_text_matches_the_rendered_mannequin_face(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        for position, expected in (((3, 1.4, 4), 'screen-left'), ((-3, 1.4, 4), 'screen-right')):
            with self.subTest(position=position):
                analysis = self.analyze(doc, [keyframe(0, position, (0, 1.4, 4), 60)])
                entity = next(e for e in analysis['entities'] if e.is_character)
                frame = analysis['frames'][0]
                pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
                landmarks = face_landmarks(entity)
                nose = project_point(pose, landmarks['nose'], analysis['aspect'])
                eye = project_point(pose, landmarks['left_eye'], analysis['aspect'])
                nose_x = nose[0]
                midpoint = (eye[0] + project_point(pose, landmarks['right_eye'], analysis['aspect'])[0]) / 2
                state = self.entries(analysis)[0]['orientation']
                self.assertEqual(state['view_type'], 'profile')
                self.assertEqual(state['body_screen_direction'], expected)
                if expected == 'screen-left':
                    self.assertLess(nose_x, midpoint)
                else:
                    self.assertGreater(nose_x, midpoint)

    def test_text_matches_the_rendered_face_for_front_and_rear(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        for position, closer in (((0, 1.4, 7.4), True), ((0, 1.4, 0.6), False)):
            with self.subTest(position=position):
                analysis = self.analyze(doc, [keyframe(0, position, (0, 1.4, 4), 60)])
                entity = next(e for e in analysis['entities'] if e.is_character)
                frame = analysis['frames'][0]
                pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
                nose = project_point(pose, face_landmarks(entity)['nose'], analysis['aspect'])
                head = project_point(pose, entity.center, analysis['aspect'])
                state = self.entries(analysis)[0]['orientation']
                if closer:
                    self.assertEqual(state['body_screen_direction'], 'toward camera')
                    self.assertLess(nose[2], head[2])
                else:
                    self.assertEqual(state['body_screen_direction'], 'away from camera')
                    self.assertGreater(nose[2], head[2])

    def test_objects_are_related_to_each_visible_character(self):
        doc = scene(objects=[box('desk', 'Desk', (0, 0, 4.6), (.6, .9, 1.2))],
                    characters=[character('a', 'A', (-1, 0, 4)), character('b', 'B', (1, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 8), (0, 1.4, 4), 60)])
        records = {record['entity'].key: record
                   for record in orientation_records(analysis['shots'][0], analysis['entities'], timeline(analysis))}
        self.assertGreater(records['a']['visible_frames'], 0)
        self.assertGreater(records['b']['visible_frames'], 0)
        self.assertIn('desk', records['a']['entries'][0]['links'])
        self.assertIn('desk', records['b']['entries'][0]['links'])
        text = block(shot_composition_description(analysis))
        self.assertEqual(text.count('- "Desk" ["desk"]: to the screen'), 2)
        self.assertEqual(text.count('- "Desk" ["desk"]: in frame'), 1)

    def test_objects_are_not_related_to_a_character_outside_the_shot(self):
        # Chara is outside the close-up of Irma, even with the wider projection.
        doc = scene(objects=[box('desk', 'Central research workstation', (1.0, 0, 4.2), (0.3, 0.75, 1.0))],
                    characters=[character('irma', 'Irma', (0, 0, 4)),
                                character('chara', 'Chara', (2.1, 0, 4.3))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.5, 7), (-0.5, 1.5, 4), 40)])
        records = {record['entity'].key: record
                   for record in orientation_records(analysis['shots'][0], analysis['entities'], timeline(analysis))}
        self.assertEqual(records['chara']['visible_frames'], 0)
        self.assertEqual(records['chara']['entries'], [])
        self.assertGreater(records['irma']['visible_frames'], 0)
        self.assertIn('desk', records['irma']['entries'][0]['links'])
        text = block(shot_composition_description(analysis))
        self.assertIn('"Chara" ["chara"]: not visible in the shot', text)
        self.assertNotIn('"Chara" ["chara"] (visible', text)
        self.assertFalse(any('"Chara"' in line and 'Central research workstation' in line
                             for line in text.splitlines()))
        self.assertIn('- "Central research workstation" ["desk"]: to the screen-', text)

    def test_entries_start_when_the_character_becomes_visible(self):
        doc = scene(characters=[character('irma', 'Irma', (-1.5, 0, 4)),
                                character('niza', 'Niza', (1.5, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.5, 8), (-6, 1.5, 4), 45),
                                      keyframe(.5, (0, 1.5, 8), (6, 1.5, 4), 45)], .5)
        niza = next(record for record in orientation_records(analysis['shots'][0], analysis['entities'], timeline(analysis))
                    if record['entity'].key == 'niza')
        self.assertGreater(niza['visible_frames'], 0)
        self.assertLess(niza['visible_frames'], niza['frames'])
        self.assertGreater(niza['entries'][0]['frame']['time_s'], 0)
        self.assertTrue(all(entry['frame']['entities']['niza']['visible'] for entry in niza['entries']))
        self.assertIn(f"(visible in {niza['visible_frames']}/{niza['frames']} frames):",
                      block(shot_composition_description(analysis)))

    def test_partially_visible_and_frame_crossing_objects(self):
        doc = scene(objects=[box('edge', 'Edge panel', (-1.55, 0, 4.6), (1.4, 1, .3)),
                             box('out', 'Outside', (5, 0, 6), (1, 1, 1))],
                    characters=[character('irma', 'Irma', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 7), (0, 1.4, 4), 34)])
        records = {record['entity'].key: record
                   for record in object_records(analysis['shots'][0], analysis['entities'], timeline(analysis), full_spatial_context=False)}
        edge = records['edge']['entries'][0]['state']
        self.assertEqual(edge['visibility'], 'visible')
        self.assertIn('left', edge['clipped_edges'])
        self.assertEqual(records['out']['entries'], [])
        self.assertEqual(analysis['frames'][0]['entities']['out']['state'], 'outside')
        self.assertEqual(_exit_direction(analysis['frames'][0]['entities']['out']['bbox']), 'lower-right')
        self.assertIsNotNone(orientation_records(analysis['shots'][0], analysis['entities'], timeline(analysis), full_spatial_context=False)[0]['entries'][0]['links']['edge']['screen'])
        self.assertNotIn('out', orientation_records(analysis['shots'][0], analysis['entities'], timeline(analysis), full_spatial_context=False)[0]['entries'][0]['links'])
        text = block(shot_composition_description(analysis, full_spatial_context=False))
        edge_line = next(line for line in text.splitlines()
                         if '"Edge panel"' in line and ': in frame' in line)
        self.assertIn('in frame but cropped by the left and bottom edges', edge_line)
        self.assertNotIn('"Outside"', text)

    def test_id_buffer_overrides_projected_character_visibility(self):
        doc = scene(objects=[box('wall', 'Wall', (0, 0, 2), (1, 3, .3))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 0), (0, 1.4, 4), 60)])
        states = timeline(analysis)
        self.assertNotIn('p', states[0][0])  # fully covered in the rendered ID buffer
        for frame in analysis['frames']:
            frame['entities']['p']['visible'] = True  # projection reports an in-frame character
        record = orientation_records(analysis['shots'][0], analysis['entities'], states)[0]
        self.assertEqual(record['visible_frames'], 0)
        self.assertEqual(record['entries'], [])
        text = shot_composition_description(analysis)
        self.assertIn('visible characters: 0 (none)', text)
        self.assertIn('"Person" ["p"]: not visible in the shot', text)
        self.assertNotIn('"Person" ["p"] is visible', text)

    def test_partial_occlusion_is_visible_and_hidden_object_keeps_relation(self):
        doc = scene(objects=[box('wall', 'Wall', (.5, 0, 2), (1, 3, .3)),
                             box('hidden', 'Hidden', (.8, 0, 4.5), (.2, .5, .2)),
                             box('back', 'Behind', (0, 0, -2), (1, 1, 1))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 0), (0, 1.4, 4), 60)])
        states = timeline(analysis)
        self.assertIn('p', states[0][0])
        self.assertNotIn('hidden', states[0][0])  # strict composition omits the fully hidden object
        self.assertNotIn('back', states[0][0])
        records = {record['entity'].key: record
                   for record in object_records(analysis['shots'][0], analysis['entities'], states, full_spatial_context=False)}
        self.assertTrue(records['hidden']['entries'])
        self.assertEqual(records['back']['entries'], [])
        text = shot_composition_description(analysis, full_spatial_context=False)
        self.assertIn('visible characters: 1 ("Person" ["p"])', text)
        self.assertIn('"Hidden" ["hidden"]: not visible', text)
        self.assertNotIn('"Behind" ["back"]', text)
        self.assertIn('"Hidden" ["hidden"]: ', text)
        self.assertIn('(not visible; projected position)', text)

    def test_visibility_events_and_counts_follow_timeline(self):
        doc = scene(characters=[character('p', 'Person', (0, 0, 4))])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.5, 8), (-6, 1.5, 4), 45),
                                      keyframe(.25, (0, 1.5, 8), (0, 1.5, 4), 45),
                                      keyframe(.5, (0, 1.5, 8), (6, 1.5, 4), 45)], .5)
        states = timeline(analysis)
        flags = ['p' in values for values, _, _ in states]
        self.assertFalse(flags[0])
        self.assertTrue(any(flags))
        self.assertFalse(flags[-1])
        record = orientation_records(analysis['shots'][0], analysis['entities'], states)[0]
        self.assertEqual(record['visible_frames'], sum(flags))
        text = shot_composition_description(analysis)
        self.assertIn(f"visible in {sum(flags)}/{len(flags)} frames", text)
        for i in range(1, len(flags)):
            if flags[i] != flags[i - 1]:
                from spatial_director.rendered_composition import _time
                moment = 'At ' + _time(analysis['frames'][i]['time_s']) + ':'
                self.assertGreaterEqual(text.count(moment), 2)
                self.assertIn('becomes visible' if flags[i] else 'is no longer visible', text)

    def test_opening_remains_projected_spatial_landmark(self):
        doc = scene(objects=[box('wall', 'Wall', (0, 0, 1), (2, 3, .3))],
                    characters=[character('p', 'Person', (1, 0, 3))])
        doc['geometry']['placeholders'] = [box('door', 'Door', (0, 1, 3), (1, 2, .2),
                                                primitive_type='placeholder')]
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 0), (0, 1.4, 4), 60)])
        self.assertIn('door', timeline(analysis)[0][0])
        text = shot_composition_description(analysis)
        self.assertIn('"Door" ["door"] is an in-frame spatial landmark', text)
        self.assertIn('"Door" ["door"]: in-frame spatial landmark', text)

    def test_absent_character_has_no_orientation(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4), present=False)])
        analysis = self.analyze(doc, [keyframe(0, (0, 1.4, 7), (0, 1.4, 4), 60)])
        text = block(shot_composition_description(analysis))
        self.assertIn('No present character in SCENE_JSON.', text)
        self.assertNotIn('- Camera views', text)

    def test_every_shot_carries_the_block_into_the_compiler_input(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        cam = camera_doc([shot('a', 0, .125, [keyframe(0, (0, 1.4, 7), (0, 1.4, 4), 60)]),
                          shot('b', .125, .25, [keyframe(.125, (3, 1.4, 4), (0, 1.4, 4), 60)])], .25)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, cam, .25)
        description = shot_composition_description(analysis)
        self.assertEqual(description.count('CAMERA-RELATIVE ORIENTATION:'), 2)
        compiled = compiler_input('prompt', analysis, 'spatial')
        start = compiled.index('[SHOT COMPOSITION DESCRIPTION]')
        body = compiled[start:compiled.index('[/SHOT COMPOSITION DESCRIPTION]')]
        self.assertEqual(body.count('CAMERA-RELATIVE ORIENTATION:'), 2)
        self.assertIn('Camera views the front', body)
        self.assertIn('Camera views the anatomical left side', body)
        self.assertTrue(compiled.endswith('[/SPATIAL_TEXT]'))


class OrientationText(unittest.TestCase):
    def test_repeated_calls_are_identical(self):
        doc = scene(characters=[character('irma', 'Irma', (0, 0, 4))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (3, 1.4, 4), (0, 1.4, 4), 60)])], .125)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, cam, .125)
        self.assertEqual(orientation_lines(analysis['shots'][0], analysis['entities'], timeline(analysis)),
                         orientation_lines(analysis['shots'][0], analysis['entities'], timeline(analysis)))


if __name__ == '__main__':
    unittest.main()
