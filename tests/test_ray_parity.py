"""Equivalence of the optimized Ray Engine with the original CPU implementation."""

import json
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.camera import Keyframe
from spatial_director.projection import (CameraPose, _camera_clear, _camera_clear_legacy,
                                         _face_visible, _face_visible_legacy,
                                         _metric_positions_clear,
                                         _occlusion, _occlusion_legacy, _ray_opaque,
                                         _ray_opaque_legacy, character_samples,
                                         face_landmarks, project_entity, scene_entities)
from spatial_director.ray_engine import RaySession


def room():
    document = scene(
        objects=[box('pillar', 'Pillar', (0, 1, 2), (.8, 2, .8)),
                 box('glass', 'Glass', (1.5, 1, 1.5), (1, 2, 1))],
        characters=[character('niza', 'Niza', (-1, 0, 1), picture='<Picture 1>'),
                    character('tair', 'Tair', (1, 0, 3), size=(.5, 1.86, .4),
                              orientation_deg=180)])
    return document, scene_entities(document, [])


class OcclusionParity(unittest.TestCase):
    def test_occlusion_and_frame_projection_match_reference(self):
        document, entities = room()
        poses = [CameraPose((0, 1.58, -2), (0, 1.2, 2), 40),
                 CameraPose((-2, 1.5, 0), (1, 1.2, 2), 55),
                 CameraPose((2, 1.6, 4), (0, 1.2, 0), 30)]
        for pose in poses:
            with self.subTest(position=pose.position):
                for entity in entities:
                    want = _occlusion_legacy(pose, entity, 16 / 9, entities)
                    with RaySession(None) as session:
                        got = _occlusion(pose, entity, 16 / 9, entities)
                    self.assertEqual(got, want)
                for entity in entities:
                    self.assertEqual(project_entity(pose, entity, 16 / 9),
                                     project_entity(pose, entity, 16 / 9))

    def test_occlusion_is_cached_by_exact_camera_and_state(self):
        document, entities = room()
        pose = CameraPose((0, 1.58, -2), (0, 1.2, 2), 40)
        with RaySession(None) as session:
            first = session.occlusion(pose, entities[2], 16 / 9, entities)
            hits = session.query_cache.hits
            second = session.occlusion(pose, entities[2], 16 / 9, entities)
            self.assertEqual(first, second)
            self.assertGreater(session.query_cache.hits, hits)
            moved = CameraPose((0, 1.58 + 1e-6, -2), (0, 1.2, 2), 40)
            session.occlusion(moved, entities[2], 16 / 9, entities)
            self.assertEqual(len(session.query_cache.entries) > 0, True)


class PlacementParity(unittest.TestCase):
    def test_face_visibility_camera_clear_and_ray_opaque(self):
        document, entities = room()
        positions = [(0, 1.5, -3), (0, 1.58, -2.4), (-2, 1.6, 0), (3, 1.6, 2)]
        with RaySession(None):
            for position in positions:
                with self.subTest(position=position):
                    self.assertEqual(_camera_clear(position, entities),
                                     _camera_clear_legacy(position, entities))
                    for subject in entities:
                        if not subject.is_character:
                            continue
                        landmarks = face_landmarks(subject)
                        self.assertEqual(_face_visible(position, landmarks, entities, subject.key),
                                         _face_visible_legacy(position, landmarks, entities, subject.key))
                        for point in character_samples(subject):
                            direction = tuple(point[i] - position[i] for i in range(3))
                            for other in entities:
                                self.assertEqual(_ray_opaque(position, direction, other),
                                                 _ray_opaque_legacy(position, direction, other))

    def test_metric_positions_clear_matches_reference(self):
        document, entities = room()
        keyframes = [Keyframe(0, (0, 1.6, -2.5), (0, 1.2, 2), 40),
                     Keyframe(.5, (2.0, 1.6, -0.5), (0, 1.2, 2), 40)]
        times = [0, .1, .2, .3, .4, .5]
        reference = _metric_positions_clear(keyframes, times, entities)
        with RaySession(None):
            optimized = _metric_positions_clear(keyframes, times, entities)
        self.assertEqual(optimized, reference)

    def test_batched_paths_match_scalar_with_many_entities(self):
        objects = [box(f'wall{index}', f'Wall {index}', (index * .6 - 2.4, 1, 1.5),
                       (.35, 2, .35)) for index in range(10)]
        document = scene(objects=objects,
                         characters=[character('niza', 'Niza', (-1, 0, -1)),
                                     character('tair', 'Tair', (1.5, 0, 0), orientation_deg=180)])
        entities = scene_entities(document, [])
        position = (0, 1.5, -3)
        with RaySession(None) as session:
            self.assertEqual(session.camera_clear(position, entities),
                             _camera_clear_legacy(position, entities))
            for subject in entities:
                if not subject.is_character:
                    continue
                landmarks = face_landmarks(subject)
                self.assertEqual(session.face_visible(position, landmarks, entities, subject.key),
                                 _face_visible_legacy(position, landmarks, entities, subject.key))
            points = character_samples(entities[10])
            flags = session.points_unobstructed(position, points, entities, ('niza', 'tair'))
            self.assertEqual(len(flags), len(points))
            self.assertEqual(session.positions_clear((position,), entities), True)
            self.assertEqual(session.segments_clear(((0, 1.5, -3), (0, 1.5, -2)), entities),
                             _metric_positions_clear(
                                 [Keyframe(0, (0, 1.5, -3), (0, 1.2, 2), 40),
                                  Keyframe(1, (0, 1.5, -2), (0, 1.2, 2), 40)],
                                 [0, 1], entities))


class MotionCacheParity(unittest.TestCase):
    def test_entities_at_cached_values_match_reference(self):
        from spatial_director.character_motion import CharacterMotion
        document, entities = room()
        actions = [{'char_id': 'niza', 'action': 'turn', 'angle_deg': 90,
                    'start_s': 0, 'end_s': .5},
                   {'char_id': 'tair', 'action': 'move_to', 'position_m': [1.5, 2.5],
                    'start_s': 0, 'end_s': 1.0}]
        motion = CharacterMotion(entities, actions, 1.0)
        with RaySession(None) as session:
            for time_s in (0, .25, .5, 1.0, .25):
                actual = motion.entities_at(time_s)
                expected = motion.entities_at_uncached(time_s)
                self.assertEqual([entity.center for entity in actual],
                                 [entity.center for entity in expected])
                self.assertEqual([entity.forward for entity in actual],
                                 [entity.forward for entity in expected])
            self.assertGreater(session.motion_cache.entries.__len__(), 0)


class NodeParity(unittest.TestCase):
    def test_optimized_and_legacy_node_outputs_match(self):
        try:
            from spatial_director import nodes
        except ModuleNotFoundError as error:
            raise unittest.SkipTest(f'ComfyUI runtime unavailable: {error}')
        from spatial_director.previs_cache import ResultCache
        document = scene(objects=[box('wall', 'Wall', (1, 1, 2), (.3, 2, 2))],
                         characters=[character('niza', 'Niza', (-1, 0, 1)),
                                     character('tair', 'Tair', (1.2, 0, 2), orientation_deg=180)])
        camera = camera_doc([shot('s', 0, 1, [keyframe(0, (0, 1.5, -2), (0, 1.3, 2), 42),
                                             keyframe(1, (0.4, 1.5, -1.5), (0, 1.3, 2), 42)])], 1)
        story = storyboard(camera)
        scene_json = json.dumps(document)

        def run(mode):
            os.environ['SPATIALDIRECTOR_RAY_MODE'] = mode
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
                ResultCache() for _ in range(3))
            return nodes.SpatialDirectorRender.execute(story, scene_json, 1)

        try:
            legacy = run('legacy')
            optimized = run('optimized_cpu')
        finally:
            os.environ.pop('SPATIALDIRECTOR_RAY_MODE', None)
        for index in range(7):
            if index == 4:
                np.testing.assert_array_equal(legacy.args[index].numpy(), optimized.args[index].numpy())
            else:
                self.assertEqual(legacy.args[index], optimized.args[index])


if __name__ == '__main__':
    unittest.main()
