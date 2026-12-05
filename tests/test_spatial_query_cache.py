"""Bounded exact query, geometry and motion caches."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import character, scene
from spatial_director.projection import scene_entities
from spatial_director.ray_geometry import GeometryCache, geometry_state_key
from spatial_director.spatial_query_cache import SpatialQueryCache


class QueryCacheTests(unittest.TestCase):
    def test_lru_eviction_and_statistics(self):
        cache = SpatialQueryCache(max_entries=2)
        cache.put('a', 1)
        cache.put('b', 2)
        self.assertEqual(cache.get('a'), 1)
        cache.put('c', 3)
        self.assertIsNone(cache.get('b'))
        self.assertEqual(cache.get('a'), 1)
        self.assertEqual(cache.get('c'), 3)
        self.assertEqual(cache.evictions, 1)

    def test_none_is_a_cached_value_not_a_miss(self):
        cache = SpatialQueryCache(max_entries=4)
        cache.put('miss', None)
        self.assertIsNone(cache.get('miss'))
        self.assertEqual(cache.hits, 1)
        self.assertEqual(cache.misses, 0)


class GeometryCacheTests(unittest.TestCase):
    def test_prepared_geometry_is_reused_and_bounded(self):
        document = scene(characters=[character('person', 'Person', (0, 0, 2))])
        entity = scene_entities(document, [])[0]
        cache = GeometryCache(max_bytes=4 * 1024 * 1024)
        first = cache.triangles(entity)
        second = cache.triangles(entity)
        self.assertIs(first, second)
        self.assertEqual(cache.hits, 1)
        self.assertGreater(first.triangle_count, 0)

    def test_changed_state_is_a_new_entry_and_identity_is_not_enough(self):
        document = scene(characters=[character('person', 'Person', (0, 0, 2))])
        entity = scene_entities(document, [])[0]
        cache = GeometryCache(max_bytes=4 * 1024 * 1024)
        before = cache.triangles(entity)
        entity.forward = (0, 0, -1)
        entity.right = (-1, 0, 0)
        after = cache.triangles(entity)
        self.assertIsNot(before, after)
        self.assertNotEqual(geometry_state_key(entity),
                            geometry_state_key(scene_entities(document, [])[0]))

    def test_small_cache_drops_old_entries(self):
        document = scene(characters=[character('person', 'Person', (0, 0, 2))])
        entity = scene_entities(document, [])[0]
        cache = GeometryCache(max_bytes=1)
        cache.triangles(entity)
        self.assertEqual(len(cache.entries), 0)
        self.assertEqual(cache.size, 0)


if __name__ == '__main__':
    unittest.main()
