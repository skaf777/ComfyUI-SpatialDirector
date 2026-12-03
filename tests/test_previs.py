"""Checks of the graybox previs renderer: batch format, frame scale, depth, cuts and static mannequins.

Run from the custom node folder:
    python -m unittest discover -s tests
"""

import math
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera
from spatial_director.composition import spatial_text
from spatial_director.render import HEIGHT, WIDTH, _outline, build_mesh, character_palette, render_frames


def render(scene_doc, camera, duration=10, width=160, height=90):
    analysis, _ = analyze(scene_doc, camera, duration)
    return analysis, render_frames(analysis, width, height).numpy()


def diff(first, second):
    return np.abs(first - second).max(axis=-1)


class BatchFormat(unittest.TestCase):
    def test_batch_is_a_comfyui_image(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 3), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 3)))])
        analysis, frames = render(scene_doc, camera, duration=1)
        self.assertEqual(analysis["frame_count"], 24)
        self.assertEqual(frames.shape, (24, 90, 160, 3))
        self.assertEqual(frames.dtype, np.float32)
        self.assertTrue(np.isfinite(frames).all())
        self.assertGreaterEqual(float(frames.min()), 0.0)
        self.assertLessEqual(float(frames.max()), 1.0)

    def test_default_frames_are_640_by_360(self):
        camera = camera_doc([shot("shot_01", 0, 0.5, static_camera((0, 1.4, 0), (0, 1.4, 3)))])
        analysis, _ = analyze(scene(characters=[character("niza", "Niza", (0, 0, 3))]), camera, duration=0.5)
        frames = render_frames(analysis)
        self.assertEqual(WIDTH, 640)
        self.assertEqual(HEIGHT, 360)
        self.assertEqual(tuple(frames.shape), (12, 360, 640, 3))
        self.assertEqual(frames.dtype, torch.float32)

    def test_ten_seconds_is_exactly_240_frames(self):
        camera = camera_doc([
            shot("shot_01", 0, 1.5, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 1.5, 6.5, static_camera((0, 1.5, 4), (0, 1.5, 0))),
            shot("shot_03", 6.5, 10, static_camera((2, 1.5, 2), (0, 1.5, 0))),
        ])
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2))])
        analysis, frames = render(scene_doc, camera, duration=10, width=64, height=36)
        self.assertEqual(frames.shape[0], 240)
        self.assertEqual(len(analysis["frames"]), 240)
        self.assertEqual([len(item["frames"]) for item in analysis["shots"]], [36, 120, 84])
        text = spatial_text(analysis)
        self.assertIn("frames: 240 at 24 fps", text)

    def test_frames_without_a_shot_are_background(self):
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 9, 10, static_camera((0, 1.5, 4), (0, 1.5, 0))),
        ])
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2))])
        analysis, frames = render(scene_doc, camera, duration=10, width=64, height=36)
        self.assertIsNone(analysis["frames"][120]["shot"])
        empty_scene = scene()
        _, empty_frames = render(empty_scene, camera, duration=10, width=64, height=36)
        self.assertTrue(np.array_equal(frames[120], empty_frames[120]))
        self.assertFalse(np.array_equal(frames[0], frames[120]))


class SceneRendering(unittest.TestCase):
    def test_ellipsoid_uses_local_axes_at_multiple_yaws(self):
        from spatial_director.projection import scene_entities
        for angle in (0, 37, 90, 180, 270):
            entity = scene_entities(scene(objects=[box('e', 'Ellipsoid', (2, 0, 3), (4, 1, 1),
                                                        orientation_deg=angle, primitive_type='sphere')]), [])[0]
            mesh = build_mesh([entity])
            offsets = mesh.vertices - np.asarray(entity.center)
            local_x = offsets @ np.asarray(entity.right)
            local_z = offsets @ np.asarray(entity.forward)
            np.testing.assert_allclose([local_x.min(), local_x.max(), local_z.min(), local_z.max()],
                                       [-2, 2, -.5, .5], atol=1e-6)
            normalized = (local_x / 2) ** 2 + (offsets[:, 1] / .5) ** 2 + (local_z / .5) ** 2
            np.testing.assert_allclose(normalized, 1, atol=1e-6)

    def test_floor_and_characters_are_drawn(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 3)))])
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 3), picture="<Picture 1>")])
        _, frames = render(scene_doc, camera, duration=1)
        _, empty = render(scene(), camera, duration=1)
        changed = int((diff(frames[0], empty[0]) > 0.02).sum())
        self.assertGreater(changed, 100)
        self.assertGreater(float(frames[0, -10:, :, :].mean()), float(frames[0, :10, :, :].mean()))

    def test_opposite_cameras_put_the_character_on_opposite_sides(self):
        scene_doc = scene(characters=[character("west", "West", (-1.0, 0, 0))])
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.4, -4), (0, 1.4, 0))),
            shot("shot_02", 1, 2, static_camera((0, 1.4, 4), (0, 1.4, 0))),
        ])
        analysis, frames = render(scene_doc, camera, duration=2)
        _, empty = render(scene(), camera, duration=2)
        front_mask = diff(frames[0], empty[0]) > 0.02
        back_mask = diff(frames[24], empty[24]) > 0.02
        front_x = np.nonzero(front_mask)[1].mean()
        back_x = np.nonzero(back_mask)[1].mean()
        self.assertGreater(front_x, 80)
        self.assertLess(back_x, 80)

    def test_the_map_side_of_the_world_stays_that_way_in_the_image(self):
        # Camera at +z looking along -z: the SceneForge plan's +x (page right) must be the image's right.
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.2, 5), (0, 1.2, 0)))])
        _, empty = render(scene(), camera, duration=1, width=160, height=90)
        _, east = render(scene(objects=[box("east", "East marker", (1, 0, 0), (0.4, 1.6, 0.4))]),
                        camera, duration=1, width=160, height=90)
        _, west = render(scene(objects=[box("west", "West marker", (-1, 0, 0), (0.4, 1.6, 0.4))]),
                        camera, duration=1, width=160, height=90)
        east_x = np.nonzero(diff(east[0], empty[0]) > 0.02)[1].mean()
        west_x = np.nonzero(diff(west[0], empty[0]) > 0.02)[1].mean()
        self.assertGreater(east_x, 80)
        self.assertLess(west_x, 80)

    def test_close_up_covers_more_of_the_frame(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0))])
        close = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, -2), (0, 1.4, 0)))])
        wide = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, -10), (0, 1.4, 0)))])
        _, close_frames = render(scene_doc, close, duration=1)
        _, far_frames = render(scene_doc, wide, duration=1)
        _, close_empty = render(scene(), close, duration=1)
        _, far_empty = render(scene(), wide, duration=1)
        close_pixels = int((diff(close_frames[0], close_empty[0]) > 0.02).sum())
        far_pixels = int((diff(far_frames[0], far_empty[0]) > 0.02).sum())
        self.assertGreater(close_pixels, far_pixels * 3)

    @patch("spatial_director.projection._prepare_metric", side_effect=lambda shot, *args: (shot.keyframes, "ok", None))
    def test_solid_occluder_hides_the_character(self, _placement):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 4)))])
        with_character = scene(
            objects=[box("blocker", "Lab wall panel", (0, 0, 2), (3.0, 3.0, 0.2))],
            characters=[character("niza", "Niza", (0, 0, 4))],
        )
        without_character = scene(objects=[box("blocker", "Lab wall panel", (0, 0, 2), (3.0, 3.0, 0.2))])
        _, hidden = render(with_character, camera, duration=1)
        _, plain = render(without_character, camera, duration=1)
        self.assertLess(float(diff(hidden[0], plain[0]).max()), 1e-5)
        in_front = scene(
            objects=[box("blocker", "Lab wall panel", (0, 0, 2), (3.0, 3.0, 0.2))],
            characters=[character("niza", "Niza", (0, 0, 1))],
        )
        _, visible = render(in_front, camera, duration=1)
        self.assertGreater(int((diff(visible[0], plain[0]) > 0.02).sum()), 50)

    def test_outline_uses_visible_depth_and_face_normals(self):
        image = np.ones((3, 4, 3), dtype=np.float32)
        surface = np.array([[1, 1, 2, 2]] * 3, dtype=np.int32)
        depth = np.array([[1, 1, 2, 2]] * 3, dtype=np.float32)
        normals = np.zeros((3, 4, 3), dtype=np.float32)
        normals[:, :, 2] = 1
        _outline(image, depth, surface, normals)
        self.assertTrue(np.all(image[:, 1] == 1))
        self.assertTrue(np.all(image[:, 2] < 0.1))
        self.assertTrue(np.all(image[:, 0] == 1))
        self.assertTrue(np.all(image[:, 3] == 1))

        image.fill(1)
        surface.fill(1)
        depth.fill(1)
        normals[:, 2:, :] = (1, 0, 0)
        _outline(image, depth, surface, normals)
        self.assertTrue(np.all(image[:, 1] < 0.1))
        self.assertTrue(np.all(image[:, 2] == 1))
        self.assertTrue(np.all(image[:, (0, 3)] == 1))

    def test_cylinder_and_sphere_primitives_are_meshed(self):
        scene_doc = scene(objects=[
            box("cyl", "Tank", (0, 0, 3), (1, 2, 1), primitive_type="cylinder"),
            box("sph", "Dome", (2.5, 0, 3), (1, 1, 1), primitive_type="sphere"),
        ])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, -1), (0, 1.4, 3)))])
        analysis, frames = render(scene_doc, camera, duration=1)
        mesh = build_mesh(analysis["entities"])
        self.assertEqual(len(mesh.triangles), 64 + 256)
        _, empty = render(scene(), camera, duration=1)
        self.assertGreater(int((diff(frames[0], empty[0]) > 0.02).sum()), 100)

    def test_character_colours_are_stable_and_distinct(self):
        scene_doc = scene(characters=[
            character("niza", "Niza", (-1, 0, 2)),
            character("chara", "Chara", (0, 0, 2)),
            character("irma", "Irma", (1, 0, 2)),
            character("tair", "Tair", (2, 0, 2)),
        ])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)))])
        analysis, _ = analyze(scene_doc, camera, duration=1)
        palette = character_palette(analysis["entities"])
        self.assertEqual(palette, character_palette(analysis["entities"]))
        self.assertEqual(len(set(palette.values())), 4)

    def test_mannequin_is_built_from_limbs(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2))])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)))])
        analysis, _ = analyze(scene_doc, camera, duration=1)
        mesh = build_mesh(analysis["entities"])
        self.assertEqual(len(mesh.triangles), 156)
        self.assertEqual(len(build_mesh(analysis["entities"]).vertices), len(mesh.vertices))


class CameraMotion(unittest.TestCase):
    def test_static_camera_keeps_every_frame_the_same(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 3))])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 3)))])
        _, frames = render(scene_doc, camera, duration=1)
        self.assertTrue(np.array_equal(frames[0], frames[23]))

    def test_camera_motion_changes_frames_gradually(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 3))])
        camera = camera_doc([shot("shot_01", 0, 2, [
            {"time_s": 0, "position_m": [0, 1.4, 0], "look_at_m": [0, 1.4, 3], "fov_y_deg": 34},
            {"time_s": 2, "position_m": [1.2, 1.4, 0], "look_at_m": [0, 1.4, 3], "fov_y_deg": 34},
        ])])
        _, frames = render(scene_doc, camera, duration=2)
        steps = [float(np.abs(frames[index + 1] - frames[index]).mean()) for index in range(47)]
        self.assertGreater(float(np.abs(frames[0] - frames[47]).mean()), 0.005)
        self.assertLess(max(steps), 0.02)
        self.assertGreater(max(steps), 0.0)

    def test_cut_between_shots_changes_the_frame(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0))])
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.4, -3), (0, 1.4, 0))),
            shot("shot_02", 1, 2, static_camera((0, 1.4, 3), (0, 1.4, 0))),
        ])
        analysis, frames = render(scene_doc, camera, duration=2)
        self.assertEqual(analysis["frames"][23]["shot_id"], "shot_01")
        self.assertEqual(analysis["frames"][24]["shot_id"], "shot_02")
        changed = diff(frames[23], frames[24])
        self.assertGreater(float(changed.max()), 0.1)
        self.assertGreater(int((changed > 0.05).sum()), 100)

    def test_render_uses_the_same_camera_positions_as_the_projection(self):
        camera = camera_doc([shot("shot_01", 0, 2, [
            {"time_s": 0, "position_m": [0, 1.4, 0], "look_at_m": [0, 1.4, 3], "fov_y_deg": 34},
            {"time_s": 2, "position_m": [1.2, 1.4, 0], "look_at_m": [0, 1.4, 3], "fov_y_deg": 34},
        ])])
        analysis, _ = analyze(scene(), camera, duration=2)
        self.assertEqual(analysis["frames"][0]["position"], (0, 1.4, 0))
        self.assertAlmostEqual(analysis["frames"][24]["position"][0], 0.6)
        self.assertAlmostEqual(analysis["frames"][47]["position"][0], 1.2 * 47 / 48)


if __name__ == "__main__":
    unittest.main()
