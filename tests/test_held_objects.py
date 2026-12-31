"""A thing in a person's hands is part of that person: never an obstacle to them, always with them."""
import math
import unittest

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera
from spatial_director.character_motion import held_by, yaw
from spatial_director.projection import scene_entities


def thing(key, position, size=(.16, .02, .11)):
    return {**character(key, key, position, size=size), 'subject_type': 'OBJECT'}


def move(key, x, z, start=0, end=4):
    return dict(char_id=key, action='move_to', position_m=[x, z], start_s=start, end_s=end)


def run(characters, actions, objects=(), tracks=None):
    camera = camera_doc([shot('s', 0, 4, static_camera((0, 1.5, -6), (0, 1, 3), 60))], 4)
    camera['character_actions'] = actions
    if tracks is not None:
        camera['object_tracks'] = tracks
    return analyze(scene(characters=characters, objects=list(objects)), camera, 4)[0]


def pose(analysis, frame, key):
    return next(e for e in analysis['frames'][frame]['scene_entities'] if e.key == key)


def holder(characters, key, objects=()):
    entities = scene_entities(scene(characters=characters, objects=list(objects)), [])
    person = held_by(next(e for e in entities if e.key == key), entities)
    return person and person.key


class HeldObjectTests(unittest.TestCase):
    def test_person_walks_and_turns_with_what_they_hold(self):
        analysis = run([character('a', 'A', (0, 0, 3)), thing('t', (.1, 1.1, 3.2))], [move('a', 2, 3), ])
        self.assertEqual(analysis['character_motion'][0]['status'], 'completed')
        first = None
        for frame in range(0, 96, 5):
            a, t = pose(analysis, frame, 'a'), pose(analysis, frame, 't')
            d = [t.center[i] - a.center[i] for i in range(3)]
            local = [sum(p * q for p, q in zip(d, axis)) for axis in (a.right, a.up, a.forward)]
            first = first or local
            for p, q in zip(first, local):
                self.assertAlmostEqual(p, q, places=6)
        track = analysis['camera_document']['object_tracks'][0]
        self.assertEqual(track['char_id'], 't')
        self.assertLess(len(track['keyframes']), 10)
        self.assertAlmostEqual(yaw(pose(analysis, 95, 't')), 90, places=3)

    def test_the_written_track_can_be_read_again(self):
        people = [character('a', 'A', (0, 0, 3)), thing('t', (.1, 1.1, 3.2))]
        first = run(people, [move('a', 2, 3)])
        again = run(people, [move('a', 2, 3)], tracks=first['camera_document']['object_tracks'])
        self.assertEqual(again['character_motion'][0]['status'], 'completed')
        for frame in (10, 50, 95):
            a, b = pose(first, frame, 't').center, pose(again, frame, 't').center
            self.assertLess(math.dist(a, b), .09)

    def test_another_person_may_pass_where_the_thing_was(self):
        analysis = run([character('a', 'A', (0, 0, 3)), character('b', 'B', (-2, 0, 3)), thing('t', (.1, 1.1, 3.2))],
                       [move('a', 0, 6, 0, 3), move('b', 0, 3, 3, 4)])
        self.assertNotIn('no collision-free route', str(analysis['character_motion'][1]['reason']))

    def test_only_loose_things_on_the_body_are_held(self):
        a = character('a', 'A', (0, 0, 3))
        self.assertEqual(holder([a, thing('t', (.1, 1.1, 3.2))], 't'), 'a')
        self.assertIsNone(holder([a, thing('t', (1.2, 1.1, 3))], 't'), 'out of reach')
        self.assertIsNone(holder([a, thing('t', (.1, 0, 3.2))], 't'), 'on the floor')
        self.assertIsNone(holder([a, thing('t', (.1, .75, 3.35))], 't', [box('d', 'Table', (.1, 0, 3.7), (1, .75, .8))]), 'on a table')
        self.assertIsNone(holder([a, thing('t', (0, 0, 3), size=(.8, 1.1, .8))], 't'), 'a chair')
        self.assertIsNone(holder([a, thing('t', (0, .3, 3), size=(4, 2.5, 8))], 't'), 'a vehicle')

    def test_nothing_moves_without_an_action(self):
        analysis = run([character('a', 'A', (0, 0, 3)), thing('t', (.1, 1.1, 3.2))], [])
        self.assertNotIn('object_tracks', analysis['camera_document'])


if __name__ == '__main__':
    unittest.main()
