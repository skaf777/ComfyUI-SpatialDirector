import math
import json
import unittest
from dataclasses import asdict
import numpy as np

from scene_fixtures import box, character, scene
from spatial_director.composition import _relation
from spatial_director.orientation import _camera_line, _link, _orientation
from spatial_director.projection import CameraPose, project_point, scene_entities
from spatial_director.spatial_facts import (_group_camera_text, _orientation_facts,
                                             _orientation_phrase)
from spatial_director.unified_spatial_facts import (SpatialFactStore, anatomical_offset, background_relations, body_axis_alignment, bounds_above,
                                                    camera_body_orientation, depth_band,
                                                    depth_measurement, depth_order, depth_zones, facts_scope,
                                                    footprint_distance, footprint_position, footprint_separation,
                                                    frame_edge_sides, frame_edges, intersects_virtual_frustum,
                                                    projected_axis, screen_interval_groups, screen_region,
                                                    screen_region_axes, surface_depth_pairs, visibility_state,
                                                    virtual_frustum_limits, visible_pixel_centre)


def entities(doc):
    return {entity.key: entity for entity in scene_entities(doc, [])}


class UnifiedSpatialFactsTests(unittest.TestCase):
    def setUp(self):
        self.table = entities(scene(objects=[box('t', 'Table', (0, 0, 0), (4, 1, 1))]))['t']

    def test_corner_and_centre_distance_are_distinct(self):
        fact = footprint_position((2.2, 1.7, 2), self.table, 'camera', 'shot initial frame')
        self.assertEqual(fact.value['side'], 'diagonal_corner_sector')
        self.assertAlmostEqual(fact.value['distance_m'], math.hypot(.2, 1.5))
        self.assertAlmostEqual(fact.value['centre_distance_m'], math.hypot(2.2, 2))
        self.assertEqual(fact.measurement, 'point to footprint')
        self.assertEqual(fact.coordinate_frame, 'target local XZ')
        self.assertEqual(fact.time_scope, 'shot initial frame')
        self.assertEqual(fact.units, 'm')
        self.assertEqual(json.loads(json.dumps(asdict(fact)))['source'], 'geometry_bounds')

    def test_repeated_pose_retains_individual_frame_membership(self):
        store = SpatialFactStore()
        fact = footprint_position((0, 0, 1), self.table, 'camera', 'sampled pose')
        pose = ('pose', 1)
        store.record(pose, 2, {'t': fact}, {})
        store.bind(3, pose)
        store.bind(5, ('missing',))
        self.assertIs(store.for_frame(2)['depth']['t'], fact)
        self.assertIs(store.for_frame(3)['depth']['t'], fact)
        self.assertEqual(store.for_frame(5), {})
        self.assertEqual(set(store.frames), {2, 3})

    def test_side_end_inside_and_boundary(self):
        for point, side, distance in [((0, 0, 1), 'long_side_positive', .5),
                                      ((3, 0, 0), 'short_end_positive', 1),
                                      ((0, 0, 0), 'inside_footprint', 0),
                                      ((2, 0, .5), 'inside_footprint', 0)]:
            fact = footprint_position(point, self.table)
            self.assertEqual(fact.value['side'], side)
            self.assertAlmostEqual(fact.value['distance_m'], distance)

    def test_global_rotation_and_translation_preserve_local_measurements(self):
        point = (2.2, 0, 2)
        reference = footprint_position(point, self.table).value
        for degrees in (0, 37, 90, 173, 270):
            angle = math.radians(degrees)
            def transform(x, z):
                return (7 + x * math.cos(angle) + z * math.sin(angle),
                        -3 - x * math.sin(angle) + z * math.cos(angle))
            x, z = transform(0, 0)
            target = entities(scene(objects=[box('t', 'Table', (x, 0, z), (4, 1, 1), degrees)]))['t']
            x, z = transform(point[0], point[2])
            result = footprint_position((x, 0, z), target).value
            self.assertEqual(result['side'], reference['side'])
            for key in ('distance_m', 'centre_distance_m', 'along_m', 'lateral_m'):
                self.assertAlmostEqual(result[key], reference[key])

    def test_separation_requires_interior_crossing(self):
        for first, second, expected in [((-3, 0, 0), (3, 0, 0), True),
                                         ((-3, 0, 1), (3, 0, 1), False),
                                         ((-3, 0, .5), (3, 0, .5), False),
                                         ((0, 0, 0), (3, 0, 0), False),
                                         ((-3, 0, 1), (3, 0, -1), True)]:
            self.assertEqual(footprint_separation(first, second, self.table).value, expected)

    def test_body_sign_and_anatomical_offsets(self):
        found = entities(scene(objects=[box('t', 'Table', (0, 0, 0), (4, 1, 1))],
                               characters=[character('a', 'A', (0, 0, 1), orientation_deg=90),
                                           character('b', 'B', (0, 0, 1), orientation_deg=270)]))
        self.assertGreater(body_axis_alignment(found['a'], found['t']).value['along'], 0)
        self.assertLess(body_axis_alignment(found['b'], found['t']).value['along'], 0)
        for key in ('a', 'b'):
            fact = anatomical_offset(found[key], found['t'])
            link = _link(found[key], {'state': 'behind'}, found['t'], {'state': 'behind'})
            relation = _relation(found['t'], found[key])
            self.assertAlmostEqual(relation[1], fact.value['forward_m'])
            self.assertAlmostEqual(relation[2], fact.value['left_m'])
            self.assertAlmostEqual(relation[3], fact.value['distance_m'])
            self.assertAlmostEqual(link['character_forward_m'], round(fact.value['forward_m'], 3))

    def test_group_camera_reports_corner_not_one_axis_gap(self):
        found = entities(scene(objects=[box('t', 'Table', (0, 0, 0), (4, 1, 1))],
                               characters=[character('a', 'A', (0, 0, 1)),
                                           character('b', 'B', (1, 0, 1))]))
        pose = CameraPose((2.2, 1.7, 2), (0, 1, 0), 55)
        text = _group_camera_text(pose, [found['a'], found['b']], found.values(), {})
        self.assertIn('corner sector', text)
        self.assertIn('1.51 m from its footprint', text)
        self.assertNotIn('0.2 m beyond', text)

    def test_facing_target_does_not_invent_across(self):
        found = entities(scene(objects=[box('t', 'Table', (0, 0, 0), (4, 1, 1))],
                               characters=[character('a', 'A', (-1, 0, 1), orientation_deg=90),
                                           character('b', 'B', (1, 0, 1), orientation_deg=0)]))
        facts = _orientation_facts(found['a'], found, found['t'], {})
        self.assertFalse(facts['separated'])
        self.assertNotIn('across', _orientation_phrase(facts, {}))
        found = entities(scene(objects=[box('t', 'Table', (0, 0, 0), (4, 1, 1))],
                               characters=[character('a', 'A', (1.99, 0, .6), orientation_deg=180),
                                           character('b', 'B', (2.3, 0, -2))]))
        facts = _orientation_facts(found['a'], found, found['t'], {})
        self.assertEqual(facts['relative'], 'worktop')
        self.assertIs(facts['target'], found['b'])
        self.assertFalse(facts['separated'])
        self.assertNotIn('across', _orientation_phrase(facts, {}))

    def test_depth_interval_separates_surface_from_centre(self):
        pose = CameraPose((0, 0, 0), (0, 0, 1), 55, distortion=0)
        found = entities(scene(objects=[box('a', 'A', (0, 0, 4), (1, 1, 4)),
                                        box('b', 'B', (0, 0, 8), (1, 1, 1))]))
        ids = np.array([[1, 1, 2], [1, 0, 2]])
        inv_depth = np.array([[1 / 2.0, 1 / 6.0, 1 / 7.5], [1 / 4.0, 0, 1 / 8.0]])
        a = depth_measurement(pose, found['a'], ids, inv_depth, 0, 'frame 0')
        b = depth_measurement(pose, found['b'], ids, inv_depth, 1, 'frame 0')
        self.assertAlmostEqual(a.value['centre_m'], 4)
        self.assertAlmostEqual(a.value['bounds_near_m'], 2)
        self.assertAlmostEqual(a.value['visible_surface']['far_m'], 6)
        self.assertEqual(depth_order(a, b), 'first_nearer')
        self.assertEqual(depth_zones(a), ('foreground', 'midground'))
        inv_depth[0, 2] = 1 / 5
        b = depth_measurement(pose, found['b'], ids, inv_depth, 1, 'frame 0')
        self.assertEqual(depth_order(a, b), 'overlap')
        comparison = surface_depth_pairs({'a': {'surface_depth_measurement': a.value},
                                          'b': {'surface_depth_measurement': b.value},
                                          'c': {}}, ['a', 'b', 'c'], 'frame 0')
        self.assertEqual(comparison.value['overlapping_ranges'], [('a', 'b')])
        self.assertEqual(comparison.value['unconfirmed'], ['c'])
        self.assertEqual(comparison.value['nearer_farther'], [])
        self.assertEqual(visible_pixel_centre(found['a'], ids, 0, 'frame 0').source, 'raster_confirmed')

    def test_centre_behind_camera_with_volume_in_front(self):
        pose = CameraPose((0, 0, 0), (0, 0, 1), 55, distortion=0)
        entity = entities(scene(objects=[box('a', 'A', (0, 0, -.2), (1, 1, 2))]))['a']
        fact = depth_measurement(pose, entity, np.ones((1, 1), dtype=int), np.ones((1, 1)), 0, 'frame 0')
        self.assertLess(fact.value['centre_m'], 0)
        self.assertGreater(fact.value['bounds_far_m'], 0)
        self.assertIsNotNone(fact.value['visible_surface'])

    def test_background_requires_disjoint_surface_depth(self):
        found = entities(scene(objects=[box('near', 'Near', (0, 0, 4), (1, 1, 1)),
                                        box('far', 'Far', (0, 0, 6), (1, 1, 1))],
                               characters=[character('p', 'Person', (0, 0, 3))]))
        pose = CameraPose((0, 1, 0), (0, 1, 3), 55, distortion=0)
        depth = depth_measurement(pose, found['p'], np.ones((1, 2), dtype=int),
                                  np.array([[1 / 2, 1 / 4]]), 0, 'frame 0')
        facts = background_relations(found['p'], pose, found,
                                     {'near': (3.5, 5, 10), 'far': (5, 6, 8)}, depth, [], 'frame 0')
        background = [fact.participants[1] for fact in facts if fact.relation == 'nearby background surface']
        self.assertEqual(background, ['far'])

    def test_camera_over_eye_has_undefined_anatomical_side(self):
        person = entities(scene(characters=[character('a', 'A', (0, 0, 0))]))['a']
        pose = CameraPose((0, 2, 0), (0, 2, 1), 55, distortion=0)
        fact = camera_body_orientation(pose, person, 'frame 0')
        self.assertIsNone(fact.value['signed_view_angle_deg'])
        self.assertEqual(fact.value['anatomical_side'], 'unresolved')
        self.assertIn('unresolved', _camera_line(_orientation(pose, person)))

    def test_near_clip_axis_and_distortion_polyline(self):
        pose = CameraPose((0, 1, 0), (0, 1, 1), 70, tangent_scale=1, distortion=.03)
        target = entities(scene(objects=[box('t', 'Table', (.8, 0, .2), (4, 1, 1), 45)]))['t']
        fact = projected_axis(pose, target, 16 / 9, 'frame 0')
        self.assertIsNotNone(fact)
        self.assertGreaterEqual(fact.value['near'][2], .001 - 1e-8)
        self.assertTrue(all(0 <= p[0] <= 1 and 0 <= p[1] <= 1
                            for run in fact.value['frame_runs'] for p in run))
        self.assertEqual(fact.source, 'projected_geometry')
        polyline = fact.value['polyline']
        centre = np.array(target.center) + np.array((0, target.half[1], 0))
        axis = np.array(target.right) * target.half[0]
        for amount in np.linspace(-1, 1, 301):
            sample = project_point(pose, centre + amount * axis, 16 / 9)
            if sample is None:
                continue
            point = np.array(sample[:2])
            distances = []
            for first, second in zip(polyline, polyline[1:]):
                a, b = np.array(first[:2]), np.array(second[:2])
                delta = b - a
                length2 = float(delta @ delta)
                t = max(0, min(1, float((point - a) @ delta) / length2)) if length2 else 0
                distances.append(float(np.linalg.norm(point - (a + t * delta))))
            self.assertLessEqual(min(distances), .0005)

    def test_wall_end_and_partial_footprint_overlap(self):
        found = entities(scene(objects=[box('wall', 'Wall', (0, 0, 0), (4, 3, .1)),
                                        box('end', 'End', (4, 0, .1), (1, 1, .2)),
                                        box('top', 'Top', (2.1, 1, 0), (.4, .2, .4)),
                                        box('base', 'Base', (0, 0, 0), (4, 1, 1))]))
        self.assertGreater(footprint_distance(found['wall'], found['end']).value['distance_m'], 1)
        self.assertIsNotNone(bounds_above(found['top'], found['base']))

    def test_interval_components_do_not_imply_pairwise_overlap(self):
        entries = [(0, 'a', {'bounds': [0, 0, .4, 1]}),
                   (0, 'b', {'bounds': [.3, 0, .7, 1]}),
                   (0, 'c', {'bounds': [.6, 0, 1, 1]})]
        groups = screen_interval_groups(entries).value
        self.assertEqual(len(groups), 1)
        self.assertEqual(len(groups[0]), 3)
        self.assertLess(entries[0][2]['bounds'][2], entries[2][2]['bounds'][0])

    def test_fact_scope_reuses_one_measurement_across_consumers(self):
        store = SpatialFactStore()
        with facts_scope(store):
            first = footprint_position((0, 0, 1), self.table, 'camera', 'shot initial frame')
            second = footprint_position((0, 0, 1), self.table, 'camera', 'shot initial frame')
            distance = footprint_distance(self.table, self.table, 'start of take')
            repeat = footprint_distance(self.table, self.table, 'start of take')
        self.assertIs(first, second)
        self.assertIs(distance, repeat)
        self.assertTrue(store.memo)
        with facts_scope(None):
            self.assertIsNot(footprint_position((0, 0, 1), self.table, 'camera', 'shot initial frame'), first)

    def test_screen_helpers_share_frame_thirds_and_depth_bands(self):
        self.assertEqual(screen_region([0, 0, .2, 1]).value, 'left')
        self.assertEqual(screen_region([.8, 0, 1, 1]).value, 'right')
        self.assertEqual(screen_region([.4, 0, .6, 1]).value, 'centre')
        self.assertEqual(screen_region_axes([.8, .8, 1, 1]).value,
                         {'horizontal': 'right', 'vertical': 'bottom'})
        self.assertEqual(frame_edge_sides([-.2, .1, .4, 1.2]), ('left', 'bottom'))
        self.assertEqual(frame_edges([.2, .2, .4, .4]).value, [])
        self.assertEqual(depth_band(1.0).value, 'foreground')
        self.assertEqual(depth_band(4.0).value, 'midground')
        self.assertEqual(depth_band(9.0).value, 'background')

    def test_virtual_frustum_helpers_use_frame_fractions(self):
        extents = virtual_frustum_limits((.2, .1, .4))
        self.assertAlmostEqual(extents[0], .4)
        self.assertAlmostEqual(extents[2], .7)
        self.assertTrue(intersects_virtual_frustum((.6, .4, .8, .6), extents))
        self.assertFalse(intersects_virtual_frustum((.9, .4, 1.1, .6), extents))
        self.assertFalse(intersects_virtual_frustum(None, extents))

    def test_visibility_distinguishes_raster_and_proxy(self):
        entity = self.table
        raw = {'status': 'partly_occluded', 'raster_visible': True, 'camera_visible': True,
               'bounds_type': 'approximate-visible'}
        fact = visibility_state(entity, raw, {'category': 'PERIPHERAL'}, True, 'frame 1')
        self.assertTrue(fact.value['raster_pixels'])
        self.assertTrue(fact.value['depth_tested_proxy'])
        self.assertEqual(fact.value['occlusion_status'], 'partly_occluded')
        self.assertEqual(fact.value['peripheral_category'], 'PERIPHERAL')
        self.assertEqual(fact.source, 'raster_confirmed')
        raw['raster_visible'] = False
        proxy = visibility_state(entity, raw, {}, False, 'frame 1')
        self.assertEqual(proxy.source, 'depth_tested_proxy')
        raw = {'status': 'behind', 'surface_depth_measurement': {'bounds_far_m': .01}}
        near = visibility_state(entity, raw, {}, True, 'frame 1')
        self.assertEqual(near.value['category'], 'U')
        raw['surface_depth_measurement']['bounds_far_m'] = -.1
        behind = visibility_state(entity, raw, {}, True, 'frame 1')
        self.assertEqual(behind.value['category'], 'B')
        # The same classification reads the bounding range carried by an analysis record.
        record = {'status': 'behind', 'bounds_near_m': -2.0, 'bounds_far_m': .5}
        self.assertEqual(visibility_state(entity, record, {}, True, 'frame 1').value['category'], 'U')
        record['bounds_far_m'] = -0.01
        self.assertEqual(visibility_state(entity, record, {}, True, 'frame 1').value['category'], 'B')
        self.assertTrue(proxy.uncertainty and 'depth-tested bounds' in proxy.uncertainty)

if __name__ == '__main__':
    unittest.main()
