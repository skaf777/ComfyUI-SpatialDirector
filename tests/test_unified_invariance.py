"""Universal invariants of the shared spatial facts and the unchanged render branches."""

import hashlib
import json
import math
import unittest

import numpy as np

from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.projection import CameraPose, scene_entities
from spatial_director.unified_spatial_facts import (anatomical_offset, body_axis_alignment,
                                                    bounds_above, footprint_distance,
                                                    footprint_position)


def entities(doc):
    return {entity.key: entity for entity in scene_entities(doc, [])}


class GeometryInvarianceTests(unittest.TestCase):
    def test_joint_scene_and_camera_rotation_preserves_all_relations(self):
        table = box('t', 'Table', (0, 0, 0), (3.2, 1, 1.5), orientation_deg=23)
        actor = character('a', 'Actor', (1.4, 0, 2.1), orientation_deg=97)
        other = character('b', 'Other', (-1.1, 0, -1.6), orientation_deg=311)
        reference = entities(scene(objects=[table], characters=[actor, other]))
        baseline = {
            'side': footprint_position(reference['a'].center, reference['t'], 'a').value,
            'distance': footprint_distance(reference['t'], reference['a']).value,
            'alignment': body_axis_alignment(reference['a'], reference['t']).value,
            'offset': anatomical_offset(reference['a'], reference['b']).value,
            'above': bounds_above(reference['a'], reference['t']),
        }
        for degrees in (0, 19, 90, 143, 270):
            angle = math.radians(degrees)

            def transform(x, z):
                return (5 + x * math.cos(angle) + z * math.sin(angle),
                        -2 - x * math.sin(angle) + z * math.cos(angle))

            def move(position):
                x, z = transform(position[0], position[2])
                return (x, position[1], z)

            doc = scene(objects=[box('t', 'Table', move((0, 0, 0)), (3.2, 1, 1.5), 23 + degrees)],
                        characters=[character('a', 'Actor', move((1.4, 0, 2.1)), orientation_deg=97 + degrees),
                                    character('b', 'Other', move((-1.1, 0, -1.6)), orientation_deg=311 + degrees)])
            found = entities(doc)
            position = footprint_position(found['a'].center, found['t'], 'a').value
            self.assertEqual(position['side'], baseline['side']['side'])
            for key in ('distance_m', 'centre_distance_m', 'along_m', 'lateral_m'):
                self.assertAlmostEqual(position[key], baseline['side'][key], places=5)
            self.assertAlmostEqual(footprint_distance(found['t'], found['a']).value['distance_m'],
                                   baseline['distance']['distance_m'], places=5)
            for key in ('along', 'lateral'):
                self.assertAlmostEqual(body_axis_alignment(found['a'], found['t']).value[key],
                                       baseline['alignment'][key], places=5)
            for key in ('forward_m', 'left_m', 'distance_m'):
                self.assertAlmostEqual(anatomical_offset(found['a'], found['b']).value[key],
                                       baseline['offset'][key], places=5)
            if baseline['above'] is not None:
                self.assertIsNotNone(bounds_above(found['a'], found['t']))

    def test_arbitrary_body_directions_keep_position_but_change_anatomy(self):
        target = box('t', 'Table', (0, 0, 0), (3.2, 1, 1.5))
        centres = set()
        footprints = []
        along_signs = set()
        lateral_signs = set()
        for degrees in (0, 45, 90, 135, 180, 225, 270, 315):
            actor = character('a', 'Actor', (1.4, 0, 2.1), size=(.5, 1.68, .5),
                              orientation_deg=degrees)
            found = entities(scene(objects=[target], characters=[actor]))
            centres.add(round(anatomical_offset(found['a'], found['t']).value['distance_m'], 6))
            footprints.append(footprint_distance(found['t'], found['a']).value['distance_m'])
            alignment = body_axis_alignment(found['a'], found['t']).value
            along_signs.add(alignment['along'] >= 0)
            lateral_signs.add(alignment['lateral'] >= 0)
        # The standing position and centre distance are fixed by the map; the oriented
        # footprint rotates with the body, so its boundary distance may change by less than
        # the footprint half-diagonal difference.
        self.assertEqual(len(centres), 1)
        self.assertTrue(all(0.99 < value < 1.11 for value in footprints))
        self.assertEqual(along_signs, {True, False})
        self.assertEqual(lateral_signs, {True, False})


class ToggleInvarianceTests(unittest.TestCase):
    def setUp(self):
        import spatial_director.nodes as nodes
        from spatial_director.previs_cache import ResultCache
        self.nodes = nodes
        self.previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
            ResultCache() for _ in range(3))
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5)),
                             box('top', 'Device', (0.6, 1, 4), (.4, .3, .4))],
                    walls=[box('far', 'Far wall', (0, 0, 7), (8, 3, .2))],
                    characters=[character('a', 'Alice', (0, 0, 2), picture='<Picture 1>'),
                                character('b', 'Bob', (1.2, 0, 2), orientation_deg=180)])
        camera = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 50)])], .125)
        self.story = storyboard(camera)
        self.scene_json = json.dumps(doc)
        self.duration = .125

    def tearDown(self):
        (self.nodes.PREVIS_RESULT, self.nodes.PREVIS_BASE,
         self.nodes.PREVIS_DESCRIPTION) = self.previous

    def run_node(self, **options):
        return self.nodes.SpatialDirectorRender.execute(
            self.story, self.scene_json, self.duration, **options)

    def test_toggle_combinations_preserve_camera_json_and_previs_frames(self):
        reference = self.run_node()
        camera_hash = hashlib.sha256(reference.args[1].encode('utf-8')).hexdigest()
        previs_hash = hashlib.sha256(reference.args[4].numpy().tobytes()).hexdigest()
        for occlusion in (False, True):
            for full in (False, True):
                for peripheral in (False, True):
                    result = self.run_node(report_object_occlusion=occlusion,
                                           full_spatial_context=full,
                                           peripheral_vision=peripheral,
                                           peripheral_horizontal=20,
                                           peripheral_vertical=20)
                    self.assertEqual(result.args[1], reference.args[1])
                    self.assertEqual(hashlib.sha256(result.args[1].encode('utf-8')).hexdigest(),
                                     camera_hash)
                    np.testing.assert_array_equal(result.args[4].numpy(),
                                                  reference.args[4].numpy())
                    self.assertEqual(hashlib.sha256(result.args[4].numpy().tobytes()).hexdigest(),
                                     previs_hash)


if __name__ == '__main__':
    unittest.main()
