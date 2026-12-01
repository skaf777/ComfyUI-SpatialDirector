"""Checks of the one-slot previs result cache.

Run from the custom node folder:
    python -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatial_director.previs_cache import ResultCache


class ResultCacheKey(unittest.TestCase):
    def test_same_inputs_give_the_same_key(self):
        self.assertEqual(ResultCache.key("prompt", "scene", 10.0), ResultCache.key("prompt", "scene", 10.0))

    def test_prompt_scene_and_duration_change_the_key(self):
        base = ResultCache.key("prompt", "scene", 10)
        self.assertNotEqual(base, ResultCache.key("prompt ", "scene", 10))
        self.assertNotEqual(base, ResultCache.key("prompt", "scene ", 10))
        self.assertNotEqual(base, ResultCache.key("prompt", "scene", 9.5))

    def test_integer_and_float_duration_are_the_same_key(self):
        self.assertEqual(ResultCache.key("p", "s", 10), ResultCache.key("p", "s", 10.0))


class ResultCacheSlot(unittest.TestCase):
    def test_missing_key_returns_none(self):
        self.assertIsNone(ResultCache().get("other"))

    def test_last_result_is_reused_and_another_key_replaces_it(self):
        cache = ResultCache()
        cache.put("a", "first")
        self.assertEqual(cache.get("a"), "first")
        self.assertIsNone(cache.get("b"))
        cache.put("b", "second")
        self.assertIsNone(cache.get("a"))
        self.assertEqual(cache.get("b"), "second")


if __name__ == "__main__":
    unittest.main()
