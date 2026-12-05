"""CPU parity tests for prepared geometry, oriented-box batches and triangle batches."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import box, character, scene
from spatial_director.projection import _ray_opaque_legacy, scene_entities
from spatial_director.ray_cpu import (intersect_triangle_geometry, point_in_box_batch,
                                     ray_box_batch, ray_box_scalar)
from spatial_director.ray_geometry import geometry_state_key, prepare_triangles


def entities(document):
    return scene_entities(document, [])


def legacy_depth(origin, direction, entity):
    return _ray_opaque_legacy(origin, direction, entity)


class BoxBatch(unittest.TestCase):
    def setUp(self):
        document = scene(objects=[box('turned', 'Turned', (0, 1, 0), (2, 2, 1), orientation_deg=35),
                                  box('plain', 'Plain', (0, 1, 4), (1, 1, 1))])
        self.items = entities(document)
        self.centers = np.array([entity.center for entity in self.items])
        self.right = np.array([entity.right for entity in self.items])
        self.forward = np.array([entity.forward for entity in self.items])
        self.half = np.array([entity.half for entity in self.items])

    def batch(self, origin, direction):
        return ray_box_batch((origin,), (direction,), self.centers, self.right,
                             self.forward, self.half)[0]

    def test_hit_miss_inside_boundary_and_parallel(self):
        cases = [
            ((0, 1, 2), (0, 0, -4)),      # front hit
            ((0, 1, 2), (3, 0, -4)),      # miss
            ((0, 1, 0), (0, 0, 1)),       # starts inside
            ((0, 1, -0.5), (0, 0, 4)),    # starts on the boundary
            ((0, 1, 2), (0, 2, -4)),      # hits the top edge
            ((0, 1, 2), (2, 2, -4)),      # hits a corner
            ((0, 0, 2), (0, 0, 2)),       # zero direction, outside height
        ]
        for origin, direction in cases:
            with self.subTest(origin=origin, direction=direction):
                expected = [ray_box_scalar(origin, direction, entity) for entity in self.items]
                actual = self.batch(origin, direction)
                for want, got in zip(expected, actual):
                    if want is None:
                        self.assertEqual(got, np.inf)
                    else:
                        self.assertAlmostEqual(got, want, places=12)

    def test_parallel_surface_and_t_equal_one(self):
        origin = (-1, 1, 2)
        direction = (0, 0, 2)  # parallel to the front face plane
        expected = ray_box_scalar(origin, direction, self.items[0])
        got = self.batch(origin, direction)[0]
        if expected is None:
            self.assertEqual(got, np.inf)
        else:
            self.assertAlmostEqual(got, expected, places=12)
        origin = (0, 1, 1.0)
        direction = (0, 0, 1.0)
        expected = ray_box_scalar(origin, direction, self.items[0])
        got = self.batch(origin, direction)[0]
        if expected is None:
            self.assertEqual(got, np.inf)
        else:
            self.assertAlmostEqual(got, expected, places=12)

    def test_point_in_box_batch(self):
        points = ((0, 2.5, 0), (2, 1, 0), (0, 1.8, 4.2))
        inside = point_in_box_batch(points, self.centers, self.right, self.forward, self.half)
        self.assertTrue(inside[0, 0])
        self.assertFalse(inside[1, 0])
        self.assertTrue(inside[2, 1])


class TriangleBatch(unittest.TestCase):
    def prepared(self, entity):
        return prepare_triangles(entity)

    def test_solid_box_triangles_match_reference(self):
        document = scene(objects=[box('solid', 'Solid', (0, 1, 2), (2, 2, 1))])
        entity = entities(document)[0]
        geometry = self.prepared(entity)
        rays = [((0, 1, 0), (0, 0, 4)), ((0, 1, 0), (3, 0, 4)), ((0, 1, 2), (0, 0, 1)),
                ((0, 1, 0), (0, 0, -4)), ((0, 1, 0), (0, 2, 4))]
        for origin, direction in rays:
            with self.subTest(origin=origin, direction=direction):
                want = legacy_depth(origin, direction, entity)
                got = intersect_triangle_geometry((origin,), (direction,), geometry)[0]
                if want is None:
                    self.assertEqual(got, np.inf)
                else:
                    self.assertAlmostEqual(got, want, places=12)

    def test_back_face_degenerate_and_parallel(self):
        vertices = np.array([[(-1, 1, 2), (1, 1, 2), (0, 1, 3)],
                             [(-1, 1, 2), (0, 1, 2), (2, 1, 2)]], dtype=np.float64)
        from spatial_director.ray_geometry import PreparedTriangles
        geometry = PreparedTriangles(np.ascontiguousarray(vertices[:, 0]),
                                     np.ascontiguousarray(vertices[:, 1] - vertices[:, 0]),
                                     np.ascontiguousarray(vertices[:, 2] - vertices[:, 0]), 2)
        front = intersect_triangle_geometry(((0, 0, 2),), ((0, 2, 0),), geometry)[0]
        self.assertAlmostEqual(front, .5, places=12)
        behind = intersect_triangle_geometry(((0, 0, 4),), ((0, 1, -4),), geometry)[0]
        self.assertEqual(behind, np.inf)  # back-face culling
        parallel = intersect_triangle_geometry(((0, 1.5, 0),), ((1, 0, 0),), geometry)[0]
        self.assertEqual(parallel, np.inf)
        degenerate = intersect_triangle_geometry(((0, 0, 0),), ((0, 1, 2),), PreparedTriangles(
            *[np.zeros((1, 3)) for _ in range(3)], triangle_count=1))[0]
        self.assertEqual(degenerate, np.inf)

    def test_mannequin_cylinder_sphere_and_components(self):
        document = scene(
            objects=[box('tube', 'Tube', (2, 1, 2), (1, 2, 1), primitive_type='cylinder'),
                     box('ball', 'Ball', (-2, 1, 2), (1, 1, 1), primitive_type='sphere')],
            characters=[character('person', 'Person', (0, 0, 2))])
        document['geometry']['objects'].append({
            'id': 'parts', 'name': 'Parts', 'primitive_type': 'box',
            'occlusion_geometry': {'mode': 'components', 'components': [
                {'primitive_type': 'box', 'center': {'x': 0, 'y': 1, 'z': 0},
                 'size': {'x': 2, 'y': 2, 'z': 2}, 'orientation_deg': 20},
                {'primitive_type': 'cylinder', 'center': {'x': 0.6, 'y': 1, 'z': 0.4},
                 'size': {'x': 0.4, 'y': 2, 'z': 0.4}}]},
            'position': {'x': 3, 'y': 0, 'z': 2}, 'size': {'x': 1, 'y': 1, 'z': 1},
            'orientation_deg': 0})
        for entity in entities(document):
            with self.subTest(entity=entity.key):
                geometry = self.prepared(entity)
                for origin, direction in (((0, 1, 0), (0, 0, 4)),
                                          ((3, 1, 0), (0, 0, 4)),
                                          ((2, 1, 0), (0, 0, 4)),
                                          ((-2, 1, 0), (0, 0, 4))):
                    want = legacy_depth(origin, direction, entity)
                    got = intersect_triangle_geometry((origin,), (direction,), geometry)[0]
                    if want is None:
                        self.assertEqual(got, np.inf)
                    else:
                        self.assertAlmostEqual(got, want, places=11)

    def test_open_and_placeholder_are_not_occluders(self):
        raw = box('open', 'Open', (0, 1, 2), (2, 2, 1))
        raw['occlusion_geometry'] = {'mode': 'open'}
        document = scene(objects=[raw])
        entity = entities(document)[0]
        self.assertIsNone(legacy_depth((0, 1, 0), (0, 0, 4), entity))


class GeometryState(unittest.TestCase):
    def test_key_tracks_every_geometry_field_and_does_not_round(self):
        document = scene(characters=[character('person', 'Person', (0, 0, 2))])
        entity = entities(document)[0]
        first = geometry_state_key(entity)
        self.assertEqual(first, geometry_state_key(entity))
        entity.center = (entity.center[0] + 1e-6, entity.center[1], entity.center[2])
        self.assertNotEqual(first, geometry_state_key(entity))
        entity.center = (0, 0, 2)
        entity.forward = (0, 0, -1)
        entity.right = (-1, 0, 0)
        self.assertNotEqual(first, geometry_state_key(entity))


class CudaTriangleParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import cupy
            from spatial_director.ray_cuda import RayCudaBackend
            from spatial_director.cuda_rasterizer import CudaRasterizer
            device = int(os.environ.get('SPATIALDIRECTOR_CUDA_DEVICE', '0'))
            cls.raster = CudaRasterizer(cupy, device)
            cls.cuda = RayCudaBackend(cls.raster)
        except Exception as error:
            raise unittest.SkipTest(f'CUDA unavailable: {error}')

    @classmethod
    def tearDownClass(cls):
        cls.cuda.close()
        cls.raster.close()

    def test_random_rays_match_cpu_triangle_kernel(self):
        document = scene(
            objects=[box('solid', 'Solid', (0, 1, 2), (2, 2, 1), orientation_deg=20),
                     box('tube', 'Tube', (2, 1, 2), (1, 2, 1), primitive_type='cylinder')],
            characters=[character('person', 'Person', (-1, 0, 2))])
        items = entities(document)
        rng = np.random.default_rng(7)
        origins = np.zeros((80, 3))
        directions = rng.normal(size=(80, 3)) * 2 + np.array([0, 1.2, 2])
        for entity in items:
            with self.subTest(entity=entity.key):
                prepared = prepare_triangles(entity)
                want = intersect_triangle_geometry(origins, directions, prepared)
                got = self.cuda.intersect(origins, directions,
                                          [(geometry_state_key(entity), prepared)])[:, 0]
                np.testing.assert_array_equal(got, want)

    def test_ray_session_dispatches_large_batches_to_cuda(self):
        from spatial_director.ray_engine import RaySession
        document = scene(
            objects=[box('solid', 'Solid', (0, 1, 2), (2, 2, 1), orientation_deg=20),
                     box('tube', 'Tube', (2, 1, 2), (1, 2, 1), primitive_type='cylinder')],
            characters=[character('person', 'Person', (-1, 0, 2))])
        items = entities(document)
        rng = np.random.default_rng(11)
        origins = np.repeat(np.array([[0, 1.5, -1]]), 256, axis=0)
        directions = rng.normal(size=(256, 3)) * 2 + np.array([0, 1.2, 2])
        session = RaySession(self.raster)
        session.cuda_threshold = 1
        try:
            cuda_result, selected = session._hits_matrix(origins[0], directions, items)
            self.assertGreater(session.statistics['cuda_batches'], 0)
            self.assertEqual(session.statistics['cuda_fallbacks'], 0)
            cpu_session = RaySession(None)
            cpu_session._cuda_disabled = True
            with cpu_session:
                cpu_result, _ = cpu_session._hits_matrix(origins[0], directions, items)
            np.testing.assert_array_equal(cuda_result, cpu_result)
        finally:
            session.close()

    def test_cuda_failure_falls_back_to_the_batched_cpu_kernel(self):
        from unittest.mock import patch
        from spatial_director.ray_engine import RaySession
        from spatial_director.ray_cuda import RayCudaBackend
        document = scene(objects=[box('solid', 'Solid', (0, 1, 2), (2, 2, 1))],
                         characters=[character('person', 'Person', (-1, 0, 2))])
        items = entities(document)
        rng = np.random.default_rng(5)
        origins = np.repeat(np.array([[0, 1.5, -1]]), 64, axis=0)
        directions = rng.normal(size=(64, 3)) * 2 + np.array([0, 1.2, 2])
        session = RaySession(self.raster)
        session.cuda_threshold = 1
        cpu_session = RaySession(None)
        cpu_session._cuda_disabled = True
        try:
            with patch.object(RayCudaBackend, 'intersect', side_effect=RuntimeError('test failure')):
                with self.assertWarns(RuntimeWarning):
                    failed, _ = session._hits_matrix(origins[0], directions, items)
            with cpu_session:
                expected, _ = cpu_session._hits_matrix(origins[0], directions, items)
            np.testing.assert_array_equal(failed, expected)
            self.assertGreater(session.statistics['cuda_fallbacks'], 0)
        finally:
            session.close()


if __name__ == '__main__':
    unittest.main()
