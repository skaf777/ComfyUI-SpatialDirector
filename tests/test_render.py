"""Checks of the camera contract, the projection maths and the computed composition.

Run from the custom node folder:
    python -m unittest discover -s tests
"""

import json
import math
import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import (SCENE_SCHEMA, analyze, box, camera_doc, character, keyframe, scene, shot,
                            static_camera, storyboard, summaries)
from spatial_director.camera import CAMERA_SCHEMA, CameraError, read_camera
from spatial_director.composition import diagnostics, spatial_text
from spatial_director.packet import artistic_prompt, parse_packet, resolved_scene_json
from spatial_director.projection import BARREL_DISTORTION, FOV_TANGENT_SCALE, CameraPose, ProjectionError, analyze_scene, project_point, read_scene

PACKET_PATH = os.environ.get("SPATIALDIRECTOR_TAKE_PACKET", r"J:\SceneForge\runtime\take-packet-lab03.txt")


def cross(first, second):
    return (first[1] * second[2] - first[2] * second[1],
            first[2] * second[0] - first[0] * second[2],
            first[0] * second[1] - first[1] * second[0])


class ProjectionMath(unittest.TestCase):
    def test_point_straight_ahead_is_the_frame_centre(self):
        pose = CameraPose((0, 1, 0), (0, 1, 5), 34)
        x, y, depth = project_point(pose, (0, 1, 5), 16 / 9)
        self.assertAlmostEqual(x, 0.5)
        self.assertAlmostEqual(y, 0.5)
        self.assertAlmostEqual(depth, 5)

    def test_vertical_fov_sets_the_frame_edges(self):
        pose = CameraPose((0, 1, 0), (0, 1, 5), 34)
        half = 5 * math.tan(math.radians(17)) * FOV_TANGENT_SCALE * (1 + BARREL_DISTORTION)
        self.assertAlmostEqual(project_point(pose, (0, 1 + half, 5), 16 / 9)[1], 0.0)
        self.assertAlmostEqual(project_point(pose, (0, 1 - half, 5), 16 / 9)[1], 1.0)

    def test_aspect_ratio_sets_the_side_edges(self):
        aspect = 16 / 9
        pose = CameraPose((0, 1, 0), (0, 1, 5), 34)
        half = 5 * math.tan(math.radians(17)) * FOV_TANGENT_SCALE * (1 + BARREL_DISTORTION) * aspect
        right_edge = tuple(pose.target[axis] + pose.right[axis] * half for axis in range(3))
        left_edge = tuple(pose.target[axis] - pose.right[axis] * half for axis in range(3))
        self.assertAlmostEqual(project_point(pose, right_edge, aspect)[0], 1.0)
        self.assertAlmostEqual(project_point(pose, left_edge, aspect)[0], 0.0)

    def test_right_of_the_camera_is_right_of_the_frame(self):
        # Looking along +z the camera's right is -x, so -x has to land right of the frame centre.
        pose = CameraPose((0, 1, 0), (0, 1, 5), 34)
        self.assertEqual(pose.right, (-1.0, 0.0, 0.0))
        self.assertGreater(project_point(pose, (-1, 1, 5), 16 / 9)[0], 0.5)
        self.assertLess(project_point(pose, (1, 1, 5), 16 / 9)[0], 0.5)

    def test_opposite_camera_angles_swap_the_screen_sides(self):
        point = (-1, 1, 0)
        front = CameraPose((0, 1, -4), (0, 1, 0), 34)
        back = CameraPose((0, 1, 4), (0, 1, 0), 34)
        self.assertGreater(project_point(front, point, 16 / 9)[0], 0.5)
        self.assertLess(project_point(back, point, 16 / 9)[0], 0.5)

    def test_the_map_side_of_the_world_is_the_frame_side(self):
        # SceneForge draws +x to the right of the plan; a camera at +z looking along -z keeps that order.
        aspect = 16 / 9
        pose = CameraPose((0, 1.2, 5), (0, 1.2, 0), 34)
        self.assertLess(project_point(pose, (-1, 1.2, 0), aspect)[0], 0.5)
        self.assertGreater(project_point(pose, (1, 1.2, 0), aspect)[0], 0.5)

    def test_camera_frame_is_right_handed_for_four_headings(self):
        headings = {
            (0, 1, 5): ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
            (0, 1, -5): ((0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)),
            (5, 1, 0): ((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)),
            (-5, 1, 0): ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        }
        for eye, (forward, right) in headings.items():
            with self.subTest(eye=eye):
                pose = CameraPose(eye, (0, 1, 0), 34)
                self.assertEqual(tuple(round(value, 9) for value in pose.forward), forward)
                self.assertEqual(tuple(round(value, 9) for value in pose.right), right)
                self.assertEqual(tuple(round(value, 9) for value in pose.up), (0.0, 1.0, 0.0))
                self.assertEqual(tuple(round(value, 9) for value in cross(pose.right, pose.up)),
                                 tuple(round(-value, 9) for value in pose.forward))
                beside_right = tuple(pose.position[axis] + pose.right[axis] * 2 + pose.forward[axis] * 5
                                     for axis in range(3))
                beside_left = tuple(pose.position[axis] - pose.right[axis] * 2 + pose.forward[axis] * 5
                                    for axis in range(3))
                self.assertGreater(project_point(pose, beside_right, 16 / 9)[0], 0.5)
                self.assertLess(project_point(pose, beside_left, 16 / 9)[0], 0.5)

    def test_point_behind_the_camera_has_no_screen_position(self):
        pose = CameraPose((0, 1, 0), (0, 1, 5), 34)
        self.assertIsNone(project_point(pose, (0, 1, -1), 16 / 9))

    def test_vertical_look_has_no_frame_rotation(self):
        with self.assertRaises(ProjectionError):
            CameraPose((0, 1, 0), (0, 2, 0), 34)


class FramesAndCuts(unittest.TestCase):
    def test_frame_counts_follow_24_fps(self):
        scene_doc = scene()
        analysis, _ = analyze(scene_doc, camera_doc([shot("shot_01", 0, 1.5, static_camera((0, 1.5, 0), (0, 1.5, 4)))]))
        self.assertEqual(len(analysis["shots"][0]["frames"]), 36)
        analysis, _ = analyze(scene_doc, camera_doc([shot("shot_01", 0, 10, static_camera((0, 1.5, 0), (0, 1.5, 4)))]))
        self.assertEqual(len(analysis["shots"][0]["frames"]), 240)

    def test_keyframes_are_interpolated_linearly(self):
        camera = camera_doc([shot("shot_01", 0, 2, [
            keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 30),
            keyframe(2, (4, 1.5, 0), (0, 1.5, 4), 50),
        ])])
        analysis, _ = analyze(scene(), camera)
        frame = analysis["shots"][0]["frames"][24]
        self.assertAlmostEqual(frame["time_s"], 1.0)
        self.assertAlmostEqual(frame["position"][0], 2.0)
        self.assertAlmostEqual(frame["fov_y_deg"], 40.0)

    def test_camera_is_held_outside_the_keyframes(self):
        camera = camera_doc([shot("shot_01", 0, 4, [
            keyframe(1, (0, 1.5, 0), (0, 1.5, 4)),
            keyframe(3, (2, 1.5, 0), (0, 1.5, 4)),
        ])])
        analysis, _ = analyze(scene(), camera)
        frames = analysis["shots"][0]["frames"]
        self.assertEqual(frames[0]["position"], (0, 1.5, 0))
        self.assertEqual(frames[-1]["position"], (2, 1.5, 0))
        self.assertTrue(any("camera is held beyond them" in note for note in analysis["notes"]))

    def test_cuts_are_instant_and_not_interpolated(self):
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 5))),
            shot("shot_02", 1, 2, static_camera((0, 1.5, 10), (0, 1.5, 5))),
        ])
        analysis, _ = analyze(scene(), camera)
        first, second = analysis["shots"]
        self.assertTrue(all(frame["position"] == (0, 1.5, 0) for frame in first["frames"]))
        self.assertTrue(all(frame["position"] == (0, 1.5, 10) for frame in second["frames"]))
        self.assertEqual(len(first["frames"]), 24)
        self.assertEqual(len(second["frames"]), 24)
        text = spatial_text(analysis)
        self.assertIn("CUT at 1.00 s", text)
        self.assertEqual(text.count("CUT"), 1)

    def test_global_frame_scale_owns_every_frame_once(self):
        camera = camera_doc([
            shot("shot_01", 0, 1.5, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 1.5, 6.5, static_camera((0, 1.5, 4), (0, 1.5, 0))),
            shot("shot_03", 6.5, 10, static_camera((2, 1.5, 2), (0, 1.5, 0))),
        ])
        analysis, _ = analyze(scene(), camera, duration=10)
        self.assertEqual(analysis["frame_count"], 240)
        self.assertEqual(len(analysis["frames"]), 240)
        self.assertEqual([len(item["frames"]) for item in analysis["shots"]], [36, 120, 84])
        self.assertEqual(sum(len(item["frames"]) for item in analysis["shots"]), 240)
        self.assertEqual(analysis["frames"][35]["shot_id"], "shot_01")
        self.assertEqual(analysis["frames"][36]["shot_id"], "shot_02")
        self.assertEqual(analysis["frames"][239]["shot_id"], "shot_03")

    def test_gap_frames_have_no_shot(self):
        camera = camera_doc([
            shot("shot_01", 0, 2, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 5, 10, static_camera((0, 1.5, 4), (0, 1.5, 0))),
        ])
        analysis, _ = analyze(scene(), camera, duration=10)
        self.assertEqual(analysis["frame_count"], 240)
        self.assertIsNone(analysis["frames"][72]["shot"])
        self.assertIsNone(analysis["frames"][72]["position"])
        self.assertTrue(any("no shot covers 2-5 s" in note for note in analysis["notes"]))

    def test_shot_coverage_is_compared_with_the_take(self):
        camera = camera_doc([shot("shot_01", 0, 5, static_camera((0, 1.5, 0), (0, 1.5, 4)))])
        analysis, _ = analyze(scene(), camera, duration=10)
        self.assertTrue(any("shots end at 5 s, before the take's 10 s" in note for note in analysis["notes"]))

    def test_sixty_fps_is_not_used(self):
        analysis, _ = analyze(scene(), camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))]))
        self.assertEqual(analysis["fps"], 24)
        self.assertEqual(len(analysis["shots"][0]["frames"]), 24)


class Composition(unittest.TestCase):
    def test_thirds_give_left_centre_and_right(self):
        scene_doc = scene(characters=[
            character("left", "Left", (-2, 0, 4)),
            character("centre", "Centre", (0, 0, 4)),
            character("right", "Right", (2, 0, 4)),
        ])
        # Looking along -z keeps world +x on the frame's right, as the SceneForge plan draws it.
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 8), (0, 1.4, 4)))])
        analysis, _ = analyze(scene_doc, camera)
        found = summaries(analysis["shots"][0])
        self.assertEqual(found["left"]["regions"], ["left"])
        self.assertEqual(found["centre"]["regions"], ["centre"])
        self.assertEqual(found["right"]["regions"], ["right"])
        bbox = found["left"]["bbox"]
        self.assertLess(bbox[2], 0.5)
        self.assertGreater(found["right"]["bbox"][0], 0.5)

    def test_opposite_cameras_swap_left_and_right(self):
        scene_doc = scene(characters=[
            character("west", "West", (-1.5, 0, 0)),
            character("east", "East", (1.5, 0, 0)),
        ])
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.4, -4), (0, 1.4, 0))),
            shot("shot_02", 1, 2, static_camera((0, 1.4, 4), (0, 1.4, 0))),
        ])
        analysis, _ = analyze(scene_doc, camera)
        front = summaries(analysis["shots"][0])
        back = summaries(analysis["shots"][1])
        # The front camera looks along +z and the back one along -z, so each sees the other's right.
        self.assertEqual(front["west"]["regions"], ["right"])
        self.assertEqual(front["east"]["regions"], ["left"])
        self.assertEqual(back["west"]["regions"], ["left"])
        self.assertEqual(back["east"]["regions"], ["right"])

    def test_depth_bands_come_from_camera_depth(self):
        scene_doc = scene(characters=[
            character("near", "Near", (-0.7, 0, 1.5)),
            character("middle", "Middle", (0, 0, 4)),
            character("far", "Far", (0.7, 0, 8)),
        ])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 8)))])
        analysis, _ = analyze(scene_doc, camera)
        found = summaries(analysis["shots"][0])
        self.assertEqual(found["near"]["bands"], ["foreground"])
        self.assertEqual(found["middle"]["bands"], ["midground"])
        self.assertEqual(found["far"]["bands"], ["background"])

    def test_close_up_fills_the_frame(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 0.84, -2), (0, 0.84, 0)))])
        analysis, _ = analyze(scene_doc, camera)
        summary = summaries(analysis["shots"][0])["niza"]
        self.assertEqual(summary["visible"], 24)
        self.assertLess(summary["bbox"][1], 0.0)
        self.assertGreater(summary["bbox"][3], 1.0)
        self.assertIn("Niza <Picture 1>", spatial_text(analysis))

    def test_screen_extent_follows_the_projection(self):
        scene_doc = scene(objects=[box("panel", "Panel", (0, 1.0, 4), (0.5, 0.5, 0.01))])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))])
        analysis, _ = analyze(scene_doc, camera)
        bbox = summaries(analysis["shots"][0])["panel"]["bbox"]
        pose = CameraPose((0, 1.5, 0), (0, 1.5, 4), 34)
        near = 4 - 0.005
        left = project_point(pose, (.25, 1.5, near), 16 / 9)
        right = project_point(pose, (-.25, 1.5, near), 16 / 9)
        bottom = project_point(pose, (0, 1.0, near), 16 / 9)
        self.assertAlmostEqual(bbox[2] - bbox[0], right[0] - left[0], places=3)
        self.assertAlmostEqual(bbox[3] - bbox[1], bottom[1] - .5, places=3)

    def test_wide_shot_makes_the_same_body_small(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0))])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, -10), (0, 1.4, 0)))])
        analysis, _ = analyze(scene_doc, camera)
        summary = summaries(analysis["shots"][0])["niza"]
        height = summary["bbox"][3] - summary["bbox"][1]
        self.assertGreater(height, 0.2)
        self.assertLess(height, 0.35)
        self.assertEqual(summary["bands"], ["background"])

    @patch("spatial_director.projection._prepare_metric", side_effect=lambda shot, *args: (shot.keyframes, "ok", None))
    def test_solid_occluder_hides_the_character(self, _placement):
        scene_doc = scene(
            objects=[box("blocker", "Lab wall panel", (0, 0, 2), (2.5, 3.0, 0.2))],
            characters=[character("niza", "Niza", (0, 0, 4), picture="<Picture 1>")],
        )
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 4)))])
        analysis, _ = analyze(scene_doc, camera)
        summary = summaries(analysis["shots"][0])["niza"]
        self.assertEqual(summary["visible"], 0)
        self.assertEqual(summary["occluded"], 24)
        text = spatial_text(analysis)
        self.assertIn("Niza <Picture 1>: not visible: fully occluded by Lab wall panel in 24/24 frames", text)
        self.assertNotIn("Niza <Picture 1>: centre", text)

    def test_narrow_occluder_leaves_the_character_visible(self):
        scene_doc = scene(
            objects=[box("post", "Narrow post", (0, 0, 2), (0.1, 3.0, 0.2))],
            characters=[character("niza", "Niza", (0, 0, 4), picture="<Picture 1>")],
        )
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 4)))])
        analysis, _ = analyze(scene_doc, camera)
        summary = summaries(analysis["shots"][0])["niza"]
        self.assertEqual(summary["visible"], 24)
        self.assertEqual(summary["occluded"], 0)
        self.assertEqual(summary["blocked"], 24)
        self.assertAlmostEqual(summary["max_blocked"], 5 / 15, places=6)
        text = spatial_text(analysis)
        self.assertIn("Niza <Picture 1>: centre", text)
        self.assertIn("partly occluded in 24/24 frames", text)

    def test_character_behind_the_camera_is_not_visible(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, -3), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 4)))])
        analysis, _ = analyze(scene_doc, camera)
        summary = summaries(analysis["shots"][0])["niza"]
        self.assertEqual(summary["behind"], 24)
        self.assertIn("Niza <Picture 1>: not visible: behind the camera in 24/24 frames", spatial_text(analysis))

    def test_character_outside_the_frame_is_not_visible(self):
        scene_doc = scene(characters=[character("niza", "Niza", (6, 0, 3), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 3)))])
        analysis, _ = analyze(scene_doc, camera)
        summary = summaries(analysis["shots"][0])["niza"]
        self.assertEqual(summary["outside"], 24)
        self.assertIn("outside the frame in 24/24 frames", spatial_text(analysis))

    def test_character_not_present_in_the_take_is_named(self):
        scene_doc = scene(characters=[character("irma", "Irma", (0, 0, 3), picture="<Picture 3>", present=False)])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 3)))])
        analysis, _ = analyze(scene_doc, camera)
        self.assertIn("Irma <Picture 3>: not present in the take", spatial_text(analysis))

    def test_only_objects_inside_the_camera_field_are_listed(self):
        scene_doc = scene(objects=[
            box("table", "Central research workstation", (0, 0, 4), (3.2, 0.95, 1.5)),
            box("behind", "Service cabinet", (0, 0, -5), (1, 2, 1)),
        ], characters=[character("niza", "Niza", (0, 0, 5), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.4, 0), (0, 1.4, 5)))])
        analysis, _ = analyze(scene_doc, camera)
        text = spatial_text(analysis, full_spatial_context=False)
        self.assertIn("Central research workstation", text)
        self.assertNotIn("Service cabinet", text)
        self.assertEqual(summaries(analysis["shots"][0])["behind"]["behind"], 24)


class CameraContract(unittest.TestCase):
    def test_prompt_keeps_the_storyboard_text_and_drops_the_block(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))])
        text = "Line one.\n\nLine two.\n\n[CAMERA JSON]\n" + json.dumps(camera) + "\n[/CAMERA JSON]\n\nAfter."
        camera, prompt = read_camera(text)
        self.assertEqual(prompt, "Line one.\n\nLine two.\n\nAfter.")
        self.assertNotIn("CAMERA JSON", prompt)
        self.assertEqual(camera.shots[0].shot_id, "shot_01")

    def test_missing_block_raises(self):
        with self.assertRaises(CameraError) as caught:
            read_camera("Just an artistic answer.")
        self.assertIn("CAMERA JSON", str(caught.exception))

    def test_unclosed_block_raises(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))])
        text = "Text.\n\n[CAMERA JSON]\n" + json.dumps(camera)
        with self.assertRaises(CameraError) as caught:
            read_camera(text)
        self.assertIn("is not closed", str(caught.exception))

    def test_broken_json_raises(self):
        with self.assertRaises(CameraError) as caught:
            read_camera("Text.\n[CAMERA JSON]\n{ \"schema\": \n[/CAMERA JSON]")
        self.assertIn("not valid JSON", str(caught.exception))

    def test_missing_shots_raise(self):
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard({"schema": CAMERA_SCHEMA, "duration_s": 10}))
        self.assertIn("no shots", str(caught.exception))

    def test_missing_keyframes_raise(self):
        camera = camera_doc([{"shot_id": "shot_01", "start_s": 0, "end_s": 1, "mode": "metric"}])
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera))
        self.assertIn("no keyframes", str(caught.exception))

    def test_missing_fov_raises(self):
        key = keyframe(0, (0, 1.5, 0), (0, 1.5, 4))
        del key["fov_y_deg"]
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera_doc([shot("shot_01", 0, 1, [key])])))
        self.assertIn("fov_y_deg", str(caught.exception))

    def test_missing_aspect_defaults_to_16_9_and_is_noted(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))], aspect=None)
        parsed, _ = read_camera(storyboard(camera))
        self.assertAlmostEqual(parsed.aspect, 16 / 9)
        self.assertTrue(any("aspect_ratio is missing" in note for note in parsed.notes))

    def test_other_aspect_is_used_and_noted(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))], aspect="4:3")
        parsed, _ = read_camera(storyboard(camera))
        self.assertAlmostEqual(parsed.aspect, 4 / 3)
        self.assertTrue(any("not 16:9" in note for note in parsed.notes))

    def test_unknown_schema_is_noted_but_read(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))],
                            schema="spatialdirector.camera/0")
        parsed, _ = read_camera(storyboard(camera))
        self.assertTrue(any("expected spatialdirector.camera/1" in note for note in parsed.notes))

    def test_unknown_fields_are_noted(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))])
        camera["style"] = "wide"
        camera["shots"][0]["easing"] = "ease-in"
        parsed, _ = read_camera(storyboard(camera))
        self.assertTrue(any("style" in note for note in parsed.notes))
        self.assertTrue(any("easing" in note for note in parsed.notes))

    def test_unsupported_mode_is_reported_and_not_projected(self):
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 1, 2, static_camera((0, 1.5, 0), (0, 1.5, 4)), mode="handheld"),
        ])
        analysis, _ = analyze(scene(characters=[character("niza", "Niza", (0, 0, 3))]), camera)
        self.assertTrue(analysis["shots"][0]["evaluated"])
        self.assertFalse(analysis["shots"][1]["evaluated"])
        self.assertTrue(all(frame["position"] is None for frame in analysis["shots"][1]["frames"]))
        self.assertEqual(analysis["shots"][1]["frames"][0]["entities"], {})
        self.assertTrue(any("mode 'handheld' is not supported" in note for note in analysis["notes"]))
        self.assertIn("not evaluated: mode not supported", spatial_text(analysis))

    def test_keyframes_are_sorted_and_duplicates_dropped(self):
        camera = camera_doc([shot("shot_01", 0, 2, [
            keyframe(2, (2, 1.5, 0), (0, 1.5, 4)),
            keyframe(0, (0, 1.5, 0), (0, 1.5, 4)),
            keyframe(0, (9, 9, 9), (0, 1.5, 4)),
        ])])
        parsed, _ = read_camera(storyboard(camera))
        self.assertEqual([key.time_s for key in parsed.shots[0].keyframes], [0.0, 2.0])
        self.assertTrue(any("out of order" in note for note in parsed.notes))
        self.assertTrue(any("duplicate keyframe" in note for note in parsed.notes))

    def test_zero_duration_is_noted(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))])
        analysis, _ = analyze(scene(), camera, duration=0)
        self.assertTrue(any("DURATION is 0 or missing" in note for note in analysis["notes"]))


class SceneInput(unittest.TestCase):
    def test_scene_without_geometry_is_not_invented(self):
        analysis, _ = analyze(scene(), camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))]))
        self.assertIn("- no geometry in SCENE_JSON", spatial_text(analysis))
        self.assertTrue(any("holds no box" in note for note in analysis["notes"]))

    def test_invalid_scene_json_raises(self):
        with self.assertRaises(ProjectionError) as caught:
            read_scene("{not json")
        self.assertIn("SCENE_JSON is not valid JSON", str(caught.exception))

    def test_entity_without_size_is_named_in_the_notes(self):
        broken = box("broken", "Unmeasured prop", (0, 0, 3), (1, 1, 1))
        del broken["size"]
        analysis, _ = analyze(scene(objects=[broken]),
                              camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))]))
        self.assertTrue(any("Unmeasured prop: size is missing" in note for note in analysis["notes"]))

    def test_unknown_primitive_is_measured_as_a_box_and_noted(self):
        analysis, _ = analyze(scene(objects=[box("cone", "Glass cone", (0, 0, 3), (1, 1, 1), primitive_type="cone")]),
                              camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))]))
        self.assertTrue(any("Glass cone: primitive_type 'cone'" in note for note in analysis["notes"]))
        self.assertIn("Glass cone", spatial_text(analysis))

    def test_duplicate_names_are_told_apart_by_id(self):
        scene_doc = scene(objects=[
            box("obj_a", "Tall plant chamber", (-1, 0, 3), (0.5, 1.7, 0.5)),
            box("obj_b", "Tall plant chamber", (1, 0, 3), (0.5, 1.7, 0.5)),
        ])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 3)))])
        analysis, _ = analyze(scene_doc, camera)
        text = spatial_text(analysis)
        self.assertIn("Tall plant chamber (obj_a)", text)
        self.assertIn("Tall plant chamber (obj_b)", text)


class Lab03Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(PACKET_PATH):
            raise unittest.SkipTest(f"no take packet at {PACKET_PATH}")
        with open(PACKET_PATH, encoding="utf-8") as file:
            cls.text = file.read()
        packet, cls.scene_dict, sections = parse_packet(cls.text)
        cls.prompt_text = artistic_prompt(**sections)
        cls.scene = read_scene(resolved_scene_json(cls.scene_dict))

    def camera(self):
        return {
            "schema": CAMERA_SCHEMA,
            "duration_s": 10,
            "aspect_ratio": "16:9",
            "shots": [{
                "shot_id": "shot_01",
                "start_s": 0,
                "end_s": 1.5,
                "mode": "metric",
                "keyframes": [
                    {"time_s": 0, "position_m": [0.2, 1.72, -3.05], "look_at_m": [-1.16, 1.44, 0.6],
                     "fov_y_deg": 34},
                    {"time_s": 1.5, "position_m": [0.32, 1.71, -2.92], "look_at_m": [-1.16, 1.44, 0.62],
                     "fov_y_deg": 34},
                ],
            }],
        }

    def test_prompt_is_unchanged_and_the_camera_block_is_gone(self):
        text = self.prompt_text + "\n\n[CAMERA JSON]\n\n" + json.dumps(self.camera()) + "\n\n[/CAMERA JSON]"
        camera, prompt = read_camera(text)
        self.assertEqual(prompt, self.prompt_text)
        analysis = analyze_scene(self.scene, camera, 10.0)
        report = diagnostics(analysis, len(text), len(prompt), len(json.dumps(camera.document)))
        self.assertIn("scene_schema: sceneforge.resolved_spatial_scene/1", report)
        self.assertIn("geometry: objects 16, walls 0, openings 0, characters 4", report)

    def test_lab03_composition_uses_the_agreed_staging(self):
        camera, _ = read_camera(storyboard(self.camera()))
        analysis = analyze_scene(self.scene, camera, 10.0)
        shot_analysis = analysis["shots"][0]
        self.assertEqual(len(shot_analysis["frames"]), 36)
        self.assertEqual(shot_analysis["frames"][0]["position"], (0.2, 1.72, -3.05))
        found = summaries(shot_analysis)
        self.assertEqual(found["niza"]["visible"], 36)
        self.assertAlmostEqual(found["niza"]["bbox"][0], min(
            frame["entities"]["niza"]["bbox"][0] for frame in shot_analysis["frames"]))
        text = spatial_text(analysis)
        for name, picture in (("Niza", "<Picture 1>"), ("Chara", "<Picture 2>"),
                              ("Irma", "<Picture 3>"), ("Tair", "<Picture 4>")):
            self.assertIn(f"{name} {picture}", text)
        self.assertIn("SHOT shot_01", text)
        self.assertIn("36 frames at 24 fps", text)


if __name__ == "__main__":
    unittest.main()
