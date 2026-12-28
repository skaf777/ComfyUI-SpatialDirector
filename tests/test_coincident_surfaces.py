"""Surfaces in one plane keep a stable order in the picture, and approach paths keep their final position."""

import unittest
from types import SimpleNamespace

import numpy as np

from spatial_director import projection
from spatial_director.projection import CameraPose
from spatial_director.render import (Mesh, _append_box, _background, _render_buffers, _render_id_depth_buffers,
                                     coincident_surfaces)

W, H = 160, 90


def boxes(*items):
    out, parts, ranges = ([], [], []), [], []
    for index, (center, size) in enumerate(items):
        first = len(out[1])
        _append_box(out, center, (1, 0, 0), (0, 0, 1), size, (0.2 + 0.3 * index,) * 3)
        parts += [index] * (len(out[1]) - first)
        ranges.append((SimpleNamespace(is_character=False, is_rigid=False), first, len(out[1])))
    return Mesh(out[0], out[1], out[2], parts), ranges


class CoincidentSurfaceTests(unittest.TestCase):
    def poses(self):
        rng = np.random.default_rng(3)
        for _ in range(25):
            yield CameraPose((rng.uniform(-4, 4), rng.uniform(1.4, 2.5), rng.uniform(-6, -3)),
                             (rng.uniform(-1, 1), 0.0, rng.uniform(-1, 1)), rng.uniform(30, 60))

    def surfaces(self, pose, mesh, nearness=None):
        return _render_buffers(pose, mesh, W, H, _background(W, H), nearness=nearness)

    def test_deck_level_with_the_floor_covers_it(self):
        flush, _ = boxes(((0, -0.05, 0), (6, 0.1, 4)))
        for pose in self.poses():
            _, depth, surface, normals = self.surfaces(pose, flush)
            x = ((np.arange(W) + 0.5) / W * 2 - 1)[None, :] * pose.tan_half * W / H
            y = (1 - (np.arange(H) + 0.5) / H * 2)[:, None] * pose.tan_half
            ray = [pose.right[i] * x + pose.up[i] * y + pose.forward[i] for i in range(3)]
            with np.errstate(divide="ignore"):
                distance = -pose.position[1] / ray[1]
            inside = ((distance > 0) & (np.abs(pose.position[0] + distance * ray[0]) < 2.9)
                      & (np.abs(pose.position[2] + distance * ray[2]) < 1.9))
            self.assertTrue(inside.any())
            self.assertLessEqual((surface[inside] != 1).sum(), 1)  # a raster pinhole on the quad diagonal

    def test_two_tops_at_one_height_do_not_flicker(self):
        mesh, ranges = boxes(((0, 0.5, 0), (3, 1, 3)), ((0, 0.75, 0), (1, 0.5, 1)))
        nearness = coincident_surfaces(mesh, ranges)
        self.assertGreater(nearness[1], nearness[0])
        lifted, _ = boxes(((0, 0.5, 0), (3, 1, 3)), ((0, 0.751, 0), (1, 0.5, 1)))
        for pose in self.poses():
            _, depth, surface, _ = self.surfaces(pose, mesh, nearness)
            expected = self.surfaces(pose, lifted)[2]
            self.assertLess((surface != expected).mean(), 0.01)

    def test_separate_surfaces_are_not_reordered(self):
        mesh, ranges = boxes(((0, 0.5, 0), (3, 1, 3)), ((0, 1.27, 0), (1, 0.5, 1)))
        self.assertIsNone(coincident_surfaces(mesh, ranges))

    def test_depth_stays_true_and_facts_do_not_use_the_order(self):
        mesh, ranges = boxes(((0, 0.5, 0), (3, 1, 3)), ((0, 1.25, 0), (1, 0.5, 1)))
        pose = next(self.poses())
        ids, depth = _render_id_depth_buffers(pose, mesh, W, H, _background(W, H))
        _, picture_depth, surface, _ = self.surfaces(pose, mesh)
        np.testing.assert_array_equal(ids, surface)
        np.testing.assert_allclose(depth, picture_depth, rtol=1e-6)


class PassingPersonTests(unittest.TestCase):
    def run_case(self, blocked, last=()):
        key = lambda t, x: SimpleNamespace(time_s=t, position_m=(x, 1.5, 0.0), look_at_m=(x, 1.0, 5.0), fov_y_deg=50.0)
        person = SimpleNamespace(key="bystander")
        times = [index / 10 for index in range(31)]
        targets = [[person]] * 20 + [list(last)] * 11
        original = projection._metric_visibility_ok
        projection._metric_visibility_ok = lambda keys, when, rel, *rest: round(when[0] * 10) not in blocked
        try:
            return projection._ignore_passing([key(0, 0.0), key(3, self.travel)], times, targets, [], 16 / 9)
        finally:
            projection._metric_visibility_ok = original

    travel = 4.0

    def test_short_cover_while_leaving_is_ignored(self):
        self.assertEqual(self.run_case({9, 10})[1], ["bystander"])

    def test_long_cover_first_frame_and_people_in_the_final_still_count(self):
        self.assertEqual(self.run_case(set(range(5, 15)))[1], [])
        self.assertEqual(self.run_case({0, 1})[1], [])
        self.assertEqual(self.run_case({9}, last=[SimpleNamespace(key="bystander")])[1], [])

    def test_short_moves_are_unchanged(self):
        self.travel = 0.4
        self.assertEqual(self.run_case({9})[1], [])


if __name__ == "__main__":
    unittest.main()
