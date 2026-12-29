import unittest

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera
from spatial_director.character_motion import yaw


def chair(key, position, size=(.8, 1.1, .8)):
    return {**character(key, key, position, size=size), 'subject_type': 'OBJECT'}


def turn(key, angle, start=0, end=.5):
    return dict(char_id=key, action='turn', angle_deg=angle, start_s=start, end_s=end)


def run(characters, actions, objects=(), tracks=None):
    camera = camera_doc([shot('s', 0, 1, static_camera((0, 1.5, -4), (0, 1, 3), 50))], 1)
    camera['character_actions'] = actions
    if tracks is not None:
        camera['object_tracks'] = tracks
    analysis, _ = analyze(scene(characters=characters, objects=list(objects)), camera, 1)
    return analysis


def pose(analysis, frame, key):
    return next(e for e in analysis['frames'][frame]['scene_entities'] if e.key == key)


class SeatedTurnTests(unittest.TestCase):
    def test_chair_follows_the_person_at_every_frame(self):
        analysis = run([character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 2.9))], [turn('a', 40)])
        self.assertEqual(analysis['character_motion'][0]['status'], 'completed')
        for frame in range(24):
            person, seat = pose(analysis, frame, 'a'), pose(analysis, frame, 'seat')
            self.assertAlmostEqual(yaw(person), yaw(seat), places=6)
            self.assertAlmostEqual(((seat.center[0] - person.center[0]) ** 2
                                    + (seat.center[2] - person.center[2]) ** 2) ** .5, .1, places=6)
        self.assertAlmostEqual(yaw(pose(analysis, 23, 'seat')), 40)
        track = analysis['camera_document']['object_tracks'][0]
        self.assertEqual((track['char_id'], len(track['keyframes'])), ('seat', 2))

    def test_two_turns_add_up(self):
        analysis = run([character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 3))],
                       [turn('a', 40, 0, .3), turn('a', 350, .4, .7)])
        self.assertAlmostEqual(yaw(pose(analysis, 23, 'seat')), 350)

    def assert_carried(self, analysis, person='a', seat='seat'):
        first = None
        for frame in range(24):
            a, b = pose(analysis, frame, person), pose(analysis, frame, seat)
            d = [a.center[i] - b.center[i] for i in (0, 2)]
            relation = (sum(x * y for x, y in zip(d, (b.right[0], b.right[2]))),
                        sum(x * y for x, y in zip(d, (b.forward[0], b.forward[2]))),
                        (yaw(a) - yaw(b) + 180) % 360)
            first = first or relation
            for x, y in zip(first, relation):
                self.assertAlmostEqual(x, y, places=6)

    def test_person_rides_a_moving_chair_and_then_turns_with_it(self):
        analysis = run([character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 2.9))],
                       [dict(char_id='seat', action='move_to', position_m=[1.5, 3], start_s=0, end_s=.5),
                        turn('a', 180, .6, .9)])
        self.assert_carried(analysis)
        person = pose(analysis, 23, 'a')
        self.assertAlmostEqual(yaw(person), 180, places=4)
        self.assertAlmostEqual(pose(analysis, 23, 'seat').center[0], 1.5)

    def test_chair_turn_carries_the_person(self):
        analysis = run([character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 3))], [turn('seat', 40)])
        self.assert_carried(analysis)
        self.assertAlmostEqual(yaw(pose(analysis, 23, 'a')), 40)

    def test_authored_track_carries_everyone_on_board(self):
        key = lambda t, x: dict(time_s=t, center_m=[x, .5, 3], yaw_deg=0, pitch_deg=0, roll_deg=0)
        analysis = run([character('a', 'A', (-.5, 0, 3)), character('b', 'B', (.5, 0, 3)),
                        chair('cart', (0, 0, 3), (2, 1, 1))], [turn('a', 40)],
                       tracks=[dict(char_id='cart', keyframes=[key(0, 0), key(.5, 1)])])
        self.assertAlmostEqual(pose(analysis, 23, 'a').center[0], .5)
        self.assertAlmostEqual(pose(analysis, 23, 'b').center[0], 1.5)
        self.assertTrue(any('carried by' in note for note in analysis['notes']))

    def test_object_alone_moves_turns_faces_and_approaches(self):
        lamp = {**character('lamp', 'Lamp', (0, 0, 3), size=(.3, .6, .3)), 'subject_type': 'OBJECT'}
        cup = {**character('cup', 'Cup', (2, 0, 3), size=(.1, .1, .1)), 'subject_type': 'OBJECT'}
        cases = [(turn('lamp', 90), 90, 0), (dict(char_id='lamp', action='face_target', target_id='cup', start_s=0, end_s=.5), None, 0),
                 (dict(char_id='lamp', action='move_to', position_m=[1, 3], start_s=0, end_s=.5), 90, 1),
                 (dict(char_id='lamp', action='approach', target_id='a', distance_m=1, start_s=0, end_s=.5), None, None)]
        for action, angle, x in cases:
            item = pose(run([lamp, cup, character('a', 'A', (-2, 0, 3))], [action]), 23, 'lamp')
            if angle is not None:
                self.assertAlmostEqual(yaw(item), angle)
            if x is not None:
                self.assertAlmostEqual(item.center[0], x)
            else:
                self.assertLess(item.center[0], -.5)

    def test_wall_shared_seat_and_large_object_still_block(self):
        a, seat = character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 3))
        cases = [dict(characters=[a, seat], objects=[box('wall', 'wall', (.25, 0, 3), (.1, 2, 1))]),
                 dict(characters=[a, seat, character('b', 'B', (.35, 0, 3))]),
                 dict(characters=[a, chair('van', (0, 0, 3), (2, 2, 4))]),
                 dict(characters=[a], objects=[box('sofa', 'furniture', (0, 0, 3), (.8, 1, .8))])]
        for case in cases:
            analysis = run(actions=[turn('a', 40)], **case)
            self.assertEqual(analysis['character_motion'][0]['status'], 'blocked')
            self.assertFalse(analysis['animated_object_ids'])

    def test_person_beside_a_chair_leaves_it_alone(self):
        analysis = run([character('a', 'A', (0, 0, 3)), chair('seat', (1.5, 0, 3))], [turn('a', 40)])
        self.assertEqual(analysis['character_motion'][0]['status'], 'completed')
        self.assertNotIn('object_tracks', analysis['camera_document'])


    def leave(self, actions, objects=()):
        camera = camera_doc([shot('s', 0, 6, static_camera((0, 1.5, -4), (0, 1, 3), 50))], 6)
        camera['character_actions'] = actions
        people = [character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 2.9))]
        return analyze(scene(characters=people, objects=list(objects)), camera, 6)[0]

    def test_person_leaves_the_chair_and_the_chair_stays(self):
        go = dict(char_id='a', action='move_to', position_m=[0, 0], start_s=1, end_s=5)
        analysis = self.leave([turn('a', 30, 0, .5), go, turn('a', 200, 5.1, 5.8)])
        self.assertEqual([item['status'] for item in analysis['character_motion']], ['completed'] * 3)
        end, seat = pose(analysis, 143, 'a'), pose(analysis, 143, 'seat')
        self.assertAlmostEqual(end.center[2], 0, places=3)
        self.assertAlmostEqual(yaw(end), 200, places=3)
        self.assertAlmostEqual(yaw(seat), 30, places=3)
        self.assertEqual(seat.center, pose(analysis, 30, 'seat').center)

    def test_leaving_the_chair_without_turns_does_not_animate_it(self):
        analysis = self.leave([dict(char_id='a', action='move_to', position_m=[2, 4], start_s=1, end_s=4)])
        self.assertEqual(analysis['character_motion'][0]['status'], 'completed')
        self.assertFalse(analysis['animated_object_ids'])
        self.assertNotIn('object_tracks', analysis['camera_document'])

    def test_a_goal_beside_the_chair_is_moved_to_free_floor(self):
        analysis = self.leave([dict(char_id='a', action='move_to', position_m=[0, 3.5], start_s=1, end_s=4)])
        self.assertEqual(analysis['character_motion'][0]['status'], 'adjusted')

    def test_debug_data_describes_blocked_carried_and_moving_subjects(self):
        from spatial_director.debug_map import debug_payload
        a, seat = character('a', 'A', (0, 0, 3)), chair('seat', (0, 0, 3))
        blocked = debug_payload(run([a, seat], [dict(char_id='a', action='move_to', position_m=[0, 3], start_s=0, end_s=1)]), '')
        self.assertEqual(blocked['character_motion'][0]['status'], 'blocked')
        self.assertTrue(all('a' in frame for frame in blocked['character_states']))
        for action in (turn('a', 40), turn('seat', 40)):
            data = debug_payload(run([a, seat], [action]), '')
            self.assertEqual(data['animated_object_ids'], ['seat'])
            self.assertAlmostEqual(data['object_states'][-1]['seat']['yaw_deg'], 40)
            self.assertAlmostEqual(data['character_states'][-1]['a']['orientation_deg'], 40)

    def test_render_cache_key_belongs_to_the_loaded_code(self):
        from unittest import mock
        from spatial_director import disk_cache
        loaded = disk_cache.code_fingerprint()
        with mock.patch.object(disk_cache.Path, 'read_bytes', return_value=b'edited later'):
            self.assertEqual(disk_cache.code_fingerprint(), loaded)
            self.assertNotEqual(disk_cache._read_code_fingerprint(), loaded)


if __name__ == '__main__':
    unittest.main()
