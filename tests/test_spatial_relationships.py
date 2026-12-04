import math
import unittest

import numpy as np

from scene_fixtures import box, character, scene
from spatial_director.projection import CameraPose, project_point, scene_entities
from spatial_director.spatial_relationships import (
    axis_relation, body_surface_relation, clip_segment_to_frame, footprint_side,
    furniture_axes, interval_relation, nearest_footprint_point, project_worktop_axis,
    ray_distance, rect_distance_xz, same_long_side, segment_crosses_footprint,
    visible_surface_depth,
)


def entities(doc):
    return {entity.key: entity for entity in scene_entities(doc, [])}


class FurnitureAxisTests(unittest.TestCase):
    def test_rotated_furniture_uses_local_long_axis(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 0), (3.2, 1, 1.0), orientation_deg=37)])
        table = entities(doc)['table']
        axes = furniture_axes(table)
        expected = (math.cos(math.radians(37)), -math.sin(math.radians(37)))
        self.assertAlmostEqual(axes['long_axis'][0], expected[0], 5)
        self.assertAlmostEqual(axes['long_axis'][1], expected[1], 5)
        self.assertAlmostEqual(axes['half_length'], 1.6, 5)
        self.assertAlmostEqual(axes['half_width'], .5, 5)

    def test_axis_relation_treats_opposite_directions_as_parallel(self):
        relation, angle = axis_relation((0, 1), (0, -1))
        self.assertEqual(relation, 'parallel')
        self.assertLess(angle, 1e-6)
        relation, _ = axis_relation((1, 0), (0, 1))
        self.assertEqual(relation, 'perpendicular')


class FootprintTests(unittest.TestCase):
    def test_nearest_point_is_the_footprint_edge_not_the_centre(self):
        doc = scene(objects=[box('wall', 'Wall', (0, 0, 0), (8, 3, .2))])
        wall = entities(doc)['wall']
        point = (0, 1.5, 2.4)
        nearest = nearest_footprint_point(point, wall)
        self.assertAlmostEqual(nearest[0], 0.0, 5)
        self.assertAlmostEqual(nearest[1], .1, 5)
        self.assertAlmostEqual(float(np.linalg.norm(nearest - np.array([point[0], point[2]]))), 2.3, 5)
        self.assertAlmostEqual(ray_distance(point, (0, 0, -1), wall), 2.3, 5)
    def test_same_side_does_not_cross_the_footprint(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))])
        table = entities(doc)['table']
        self.assertTrue(same_long_side((0, 0, 1.2), (0, 0, 2.2), table))
        self.assertFalse(segment_crosses_footprint((0, 0, 1.2), (0, 0, 2.2), table))
        self.assertTrue(segment_crosses_footprint((0, 0, 1.2), (0, 0, 6.8), table))

    def test_footprint_boundary_distance_is_not_a_centre_distance(self):
        doc = scene(objects=[box('first', 'First', (0, 0, 0), (4, 3, .15)),
                             box('second', 'Second', (0, 0, 3), (4, 3, .15))])
        found = entities(doc)
        distance = rect_distance_xz(found['first'], found['second'])
        self.assertAlmostEqual(distance, 2.85, 5)
        self.assertAlmostEqual(rect_distance_xz(found['first'], found['first']), 0.0, 5)

    def test_perpendicular_footprints_use_the_nearest_boundary_segment(self):
        doc = scene(objects=[box('east_west', 'East-west', (0, 0, 0), (8, 3, .15)),
                             box('north_south', 'North-south', (5, 0, 0), (4, 3, .15), orientation_deg=90)])
        found = entities(doc)
        self.assertAlmostEqual(rect_distance_xz(found['east_west'], found['north_south']), .925, 5)

    def test_screen_segment_is_clipped_to_the_real_frame(self):
        clipped = clip_segment_to_frame((-.2, .5, 1.0), (.5, .5, 2.0))
        self.assertIsNotNone(clipped)
        self.assertAlmostEqual(clipped[0][0], 0.0, 6)
        self.assertAlmostEqual(clipped[1][0], .5, 6)
        self.assertIsNone(clip_segment_to_frame((1.2, .5, 1.0), (2.0, .5, 2.0)))
        clipped = clip_segment_to_frame((.2, .2, 1.0), (.8, .8, 2.0))
        self.assertAlmostEqual(clipped[0][0], .2, 6)
        self.assertAlmostEqual(clipped[1][1], .8, 6)

    def test_opposite_long_sides_are_not_the_same_side(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))])
        table = entities(doc)['table']
        self.assertEqual(footprint_side((0, 0, 2.2), table), 'long_side_negative')
        self.assertEqual(footprint_side((0, 0, 5.8), table), 'long_side_positive')
        self.assertFalse(same_long_side((0, 0, 2.2), (0, 0, 5.8), table))

    def test_character_rotation_changes_anatomical_side_only(self):
        target = box('target', 'Target', (1, 0, 2), (.2, 1, .2))
        before_doc = scene(objects=[target], characters=[character('a', 'A', (0, 0, 2), orientation_deg=0)])
        after_doc = scene(objects=[target], characters=[character('a', 'A', (0, 0, 2), orientation_deg=180)])
        actor = entities(before_doc)['a']
        other = entities(before_doc)['target']
        actor_after = entities(after_doc)['a']
        before = body_surface_relation(actor, other)
        after = body_surface_relation(actor_after, other)
        self.assertAlmostEqual(before['anatomical_left_m'], .9, 2)
        self.assertAlmostEqual(after['anatomical_left_m'], -.9, 2)
        self.assertAlmostEqual(before['footprint_distance_m'], after['footprint_distance_m'], 5)
        self.assertAlmostEqual(before['ahead_m'], 0.0, 2)
        self.assertAlmostEqual(after['ahead_m'], 0.0, 2)


class ScreenIntervalTests(unittest.TestCase):
    def test_overlap_is_not_reported_as_before_or_after(self):
        relation, overlap = interval_relation((.1, .4), (.3, .6))
        self.assertEqual(relation, 'overlap')
        self.assertAlmostEqual(overlap, .1, 6)
        self.assertEqual(interval_relation((.1, .2), (.3, .6))[0], 'before')
        self.assertEqual(interval_relation((.5, .7), (.1, .4))[0], 'after')

    def test_overlap_does_not_imply_occlusion(self):
        # The function only describes intervals; no visibility or occlusion value exists.
        self.assertEqual(interval_relation((.1, .4), (.3, .6))[0], 'overlap')


class ProjectionTests(unittest.TestCase):
    def test_rotated_worktop_axis_projects_between_its_ends(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 0), (3.2, 1, 1.0), orientation_deg=30)])
        table = entities(doc)['table']
        pose = CameraPose((0, 2, -5), (0, 0, 0), 50)
        projection = project_worktop_axis(pose, table, 16 / 9)
        self.assertIsNotNone(projection)
        self.assertNotAlmostEqual(projection['screen_dx'], 0.0, 3)
        self.assertAlmostEqual(projection['screen_dx'],
                               projection['far'][0] - projection['near'][0], 6)
        self.assertAlmostEqual(projection['screen_dy'],
                               projection['far'][1] - projection['near'][1], 6)
        self.assertLessEqual(projection['near'][2], projection['far'][2])
        first = project_point(pose, (table.center[0] - math.cos(math.radians(30)) * 1.6,
                                      table.center[1] + table.half[1],
                                      table.center[2] + math.sin(math.radians(30)) * 1.6), 16 / 9)
        self.assertAlmostEqual(projection['first'][0], first[0], 5)

    def test_visible_surface_depth_inverts_the_existing_buffer(self):
        ids = np.zeros((2, 2), dtype=np.int32)
        depth = np.zeros((2, 2), dtype=np.float32)
        ids[0, 0] = 1
        depth[0, 0] = .5
        ids[0, 1] = 1
        depth[0, 1] = .25
        sample = visible_surface_depth(ids, depth, 0)
        self.assertAlmostEqual(sample['near_m'], 2.0, 5)
        self.assertAlmostEqual(sample['far_m'], 4.0, 5)


if __name__ == '__main__':
    unittest.main()
