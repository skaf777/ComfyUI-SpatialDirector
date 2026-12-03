"""Checks of the subject_relative camera mode: deterministic world conversion for all orientations.

Run from the custom node folder:
    python -m unittest discover -s tests
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import analyze, camera_doc, character, scene, storyboard
from spatial_director.camera import CameraError, read_camera
from spatial_director.render import render_frames

ORIENTATIONS = (0, 90, 180, 270)
X, Z, EYE, DISTANCE = 1.5, -2.0, 1.58, 3.0


def subject_key(time_s, distance, angle=0.0, fov=34.0):
    return {"time_s": time_s, "distance_m": distance, "vertical_angle_deg": angle, "fov_y_deg": fov}


def subject_shot(shot_id, start, end, char_id, view, side=None, keyframes=None):
    subject = {"char_id": char_id, "view": view}
    if side is not None:
        subject["side"] = side
    return {"shot_id": shot_id, "start_s": start, "end_s": end, "mode": "subject_relative",
            "subject": subject, "keyframes": keyframes or [subject_key(0, DISTANCE)]}


def subject_scene(orientation=0, char_id="niza", **overrides):
    item = character(char_id, char_id.capitalize(), (X, 0, Z), orientation_deg=orientation)
    item.update(overrides)
    return scene(characters=[item])


def first_frame(scene_doc, camera, duration=1):
    analysis, _ = analyze(scene_doc, camera, duration)
    return analysis, analysis["frames"][0]


def facing(orientation):
    radians = math.radians(orientation)
    return math.sin(radians), math.cos(radians)


def left_axis(orientation):
    radians = math.radians(orientation)
    return math.cos(radians), -math.sin(radians)


class OrientationConversion(unittest.TestCase):
    def test_frontal_camera_stands_in_front_for_all_four_orientations(self):
        for orientation in ORIENTATIONS:
            with self.subTest(orientation=orientation):
                analysis, frame = first_frame(
                    subject_scene(orientation),
                    camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal")]),
                )
                sin_yaw, cos_yaw = facing(orientation)
                position, look_at = frame["position"], frame["target"]
                self.assertAlmostEqual(position[0], X + sin_yaw * DISTANCE, places=3)
                self.assertAlmostEqual(position[1], EYE, places=3)
                self.assertAlmostEqual(position[2], Z + cos_yaw * DISTANCE, places=3)
                self.assertAlmostEqual(look_at[0], X, places=3)
                self.assertAlmostEqual(look_at[1], EYE, places=3)
                self.assertAlmostEqual(look_at[2], Z, places=3)
                ahead = (position[0] - X) * sin_yaw + (position[2] - Z) * cos_yaw
                self.assertAlmostEqual(ahead, DISTANCE, places=3)
                self.assertGreater(ahead, 0)

    def test_back_camera_stands_behind_for_all_four_orientations(self):
        for orientation in ORIENTATIONS:
            with self.subTest(orientation=orientation):
                _, frame = first_frame(
                    subject_scene(orientation),
                    camera_doc([subject_shot("shot_01", 0, 1, "niza", "back")]),
                )
                sin_yaw, cos_yaw = facing(orientation)
                position = frame["position"]
                self.assertAlmostEqual(position[0], X - sin_yaw * DISTANCE, places=3)
                self.assertAlmostEqual(position[2], Z - cos_yaw * DISTANCE, places=3)
                ahead = (position[0] - X) * sin_yaw + (position[2] - Z) * cos_yaw
                self.assertAlmostEqual(ahead, -DISTANCE, places=3)

    def test_profile_camera_uses_the_requested_side(self):
        for orientation in ORIENTATIONS:
            for side, sign in (("left", 1.0), ("right", -1.0)):
                with self.subTest(orientation=orientation, side=side):
                    _, frame = first_frame(
                        subject_scene(orientation),
                        camera_doc([subject_shot("shot_01", 0, 1, "niza", "profile", side)]),
                    )
                    left_x, left_z = left_axis(orientation)
                    position = frame["position"]
                    self.assertAlmostEqual(position[0], X + left_x * sign * DISTANCE, places=3)
                    self.assertAlmostEqual(position[2], Z + left_z * sign * DISTANCE, places=3)
                    self.assertAlmostEqual(position[1], EYE, places=3)

    def test_three_quarter_camera_sits_halfway_to_the_side(self):
        for orientation in ORIENTATIONS:
            for side, sign in (("left", 1.0), ("right", -1.0)):
                with self.subTest(orientation=orientation, side=side):
                    _, frame = first_frame(
                        subject_scene(orientation),
                        camera_doc([subject_shot("shot_01", 0, 1, "niza", "three_quarter", side)]),
                    )
                    sin_yaw, cos_yaw = facing(orientation)
                    left_x, left_z = left_axis(orientation)
                    position = frame["position"]
                    self.assertAlmostEqual(
                        position[0], X + (sin_yaw + left_x * sign) / math.sqrt(2) * DISTANCE, places=3)
                    self.assertAlmostEqual(
                        position[2], Z + (cos_yaw + left_z * sign) / math.sqrt(2) * DISTANCE, places=3)
                    self.assertAlmostEqual(position[1], EYE, places=3)


class VerticalAngleAndDistance(unittest.TestCase):
    def test_distance_is_measured_to_the_eye_point(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 4.0, 30.0)])])
        _, frame = first_frame(subject_scene(0), camera)
        position, look_at = frame["position"], frame["target"]
        distance = math.dist(position, look_at)
        self.assertAlmostEqual(distance, 4.0, places=3)
        self.assertAlmostEqual(position[1], EYE + 2.0, places=3)
        self.assertAlmostEqual(position[2], Z + 4.0 * math.cos(math.radians(30)), places=3)

    def test_negative_vertical_angle_puts_the_camera_below_the_eyes(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 2.0, -20.0)])])
        _, frame = first_frame(subject_scene(0), camera)
        self.assertLess(frame["position"][1], EYE)
        self.assertAlmostEqual(frame["position"][1], EYE + 2.0 * math.sin(math.radians(-20)), places=3)

    def test_eye_height_comes_from_the_character(self):
        item = character("niza", "Niza", (X, 0, Z))
        item["eye_height_m"] = 1.4
        _, frame = first_frame(scene(characters=[item]),
                               camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal")]))
        self.assertAlmostEqual(frame["position"][1], 1.4, places=3)
        self.assertAlmostEqual(frame["target"][1], 1.4, places=3)

    def test_missing_eye_height_falls_back_to_the_character_height(self):
        item = character("niza", "Niza", (X, 0, Z))
        item["eye_height_m"] = None
        analysis, frame = first_frame(scene(characters=[item]),
                                      camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal")]))
        self.assertAlmostEqual(frame["position"][1], item["height_m"], places=3)
        self.assertTrue(any("eye_height_m is missing" in note for note in analysis["notes"]))

    def test_vertical_look_is_rejected(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 2.0, 90.0)])])
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera))
        self.assertIn("vertical_angle_deg", str(caught.exception))


class MotionAndOutput(unittest.TestCase):
    def test_following_subject_camera_document_matches_corrected_track(self):
        from unittest.mock import patch
        from spatial_director.camera import Keyframe
        camera = camera_doc([subject_shot('s', 0, .5, 'niza', 'frontal')], duration=.5)
        camera['character_actions'] = [dict(char_id='niza', action='turn', angle_deg=90, start_s=0, end_s=.4)]

        def correction(shot, entity, entities, keys, *args):
            shifted = [Keyframe(k.time_s, (k.position_m[0], k.position_m[1] + .1, k.position_m[2]),
                                (k.look_at_m[0], k.look_at_m[1] + .1, k.look_at_m[2]), k.fov_y_deg)
                       for k in keys]
            return shifted, (0, 0, .1), False

        with patch('spatial_director.projection._trajectory_valid', return_value=False), \
             patch('spatial_director.projection._search_correction', side_effect=correction):
            analysis, _ = analyze(subject_scene(0), camera, duration=.5)
        self.assertEqual(analysis['placement']['s']['status'], 'corrected')
        self.assertTrue(analysis['placement']['s']['follow'])
        keys = analysis['camera_document']['shots'][0]['keyframes']
        for frame, key in zip(analysis['frames'], keys):
            self.assertEqual(key['time_s'], frame['time_s'])
            for actual, expected in zip(key['position_m'] + key['look_at_m'], frame['position'] + frame['target']):
                self.assertAlmostEqual(actual, expected, places=12)
            self.assertAlmostEqual(key['fov_y_deg'], frame['fov_y_deg'], places=12)

    def test_static_camera_has_one_pose_in_every_frame(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "three_quarter", "left")], duration=1)
        analysis, _ = analyze(subject_scene(20), camera, duration=1)
        positions = {frame["position"] for frame in analysis["frames"]}
        self.assertEqual(len(positions), 1)
        self.assertEqual(len(analysis["frames"]), 24)

    def test_moving_camera_interpolates_between_relative_keyframes(self):
        camera = camera_doc([subject_shot("shot_01", 0, 2, "niza", "frontal",
                                          keyframes=[subject_key(0, 3.0, 0.0, 34.0),
                                                     subject_key(2, 1.5, 20.0, 44.0)])], duration=2)
        analysis, _ = analyze(subject_scene(0), camera, duration=2)
        frames = analysis["frames"]
        keyframes = analysis["camera_document"]["shots"][0]["keyframes"]
        start_key, end_key = keyframes[0]["position_m"], keyframes[1]["position_m"]
        for axis in range(3):
            self.assertAlmostEqual(frames[24]["position"][axis],
                                   (start_key[axis] + end_key[axis]) / 2, places=3)
            self.assertAlmostEqual(frames[47]["position"][axis],
                                   start_key[axis] + (end_key[axis] - start_key[axis]) * 47 / 48, places=3)
        self.assertAlmostEqual(frames[24]["fov_y_deg"], 39.0, places=6)
        eye = frames[0]["target"]
        self.assertAlmostEqual(math.dist(frames[0]["position"], eye), 3.0, places=3)
        self.assertGreater(math.dist(frames[0]["position"], eye), math.dist(frames[47]["position"], eye))

    def test_camera_json_gets_the_computed_world_coordinates(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "profile", "left")])
        analysis, _ = analyze(subject_scene(0), camera)
        keyframe = analysis["camera_document"]["shots"][0]["keyframes"][0]
        frame = analysis["frames"][0]
        self.assertEqual(keyframe["position_m"], list(frame["position"]))
        self.assertEqual(keyframe["look_at_m"], list(frame["target"]))
        self.assertEqual(keyframe["distance_m"], DISTANCE)
        self.assertEqual(keyframe["vertical_angle_deg"], 0)
        self.assertEqual(analysis["camera_document"]["shots"][0]["subject"]["char_id"], "niza")

    def test_metric_camera_document_is_not_rewritten(self):
        camera = camera_doc([{"shot_id": "shot_01", "start_s": 0, "end_s": 1, "mode": "metric",
                              "keyframes": [{"time_s": 0, "position_m": [0, 1.5, 0],
                                             "look_at_m": [0, 1.5, 3], "fov_y_deg": 34}]}])
        analysis, _ = analyze(scene(), camera)
        self.assertEqual(analysis["camera_document"], camera)

    def test_prompt_still_drops_the_camera_block(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal")])
        parsed, prompt = read_camera(storyboard(camera, prompt="Artistic text."))
        self.assertEqual(prompt, "Artistic text.")
        self.assertEqual(parsed.shots[0].mode, "subject_relative")
        self.assertEqual(parsed.shots[0].subject["view"], "frontal")


class ContractValidation(unittest.TestCase):
    def test_unknown_view_is_rejected(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "front")])
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera))
        self.assertIn("view must be one of", str(caught.exception))

    def test_three_quarter_needs_a_side(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "three_quarter")])
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera))
        self.assertIn("needs side", str(caught.exception))

    def test_side_has_no_effect_on_a_frontal_view(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal", "left")])
        parsed, _ = read_camera(storyboard(camera))
        self.assertTrue(any("has no effect" in note for note in parsed.notes))

    def test_missing_subject_character_is_named(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "absent", "frontal")])
        with self.assertRaises(CameraError) as caught:
            analyze(subject_scene(0), camera)
        self.assertIn("absent", str(caught.exception))
        self.assertIn("SCENE_JSON", str(caught.exception))

    def test_subject_relative_shot_must_have_a_subject(self):
        camera = camera_doc([{"shot_id": "shot_01", "start_s": 0, "end_s": 1, "mode": "subject_relative",
                              "keyframes": [subject_key(0, 2)]}])
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera))
        self.assertIn("subject", str(caught.exception))

    def test_non_positive_distance_is_rejected(self):
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 0.0)])])
        with self.assertRaises(CameraError) as caught:
            read_camera(storyboard(camera))
        self.assertIn("distance_m", str(caught.exception))


class SubjectRendering(unittest.TestCase):
    def test_subject_relative_frames_render_the_character(self):
        camera = camera_doc([subject_shot("shot_01", 0, 0.5, "niza", "three_quarter", "left",
                                          keyframes=[subject_key(0, 2.0, 5.0)])], duration=0.5)
        analysis, _ = analyze(subject_scene(0), camera, duration=0.5)
        frames = render_frames(analysis, width=160, height=90).numpy()
        self.assertEqual(frames.shape, (12, 90, 160, 3))
        without_character = dict(analysis)
        without_character["entities"] = []
        empty = render_frames(without_character, width=160, height=90).numpy()
        changed = int((abs(frames[0] - empty[0]).max(axis=-1) > 0.02).sum())
        self.assertGreater(changed, 100)

    def test_fully_relative_take_still_has_24_fps_frames(self):
        camera = camera_doc([subject_shot("shot_01", 0, 10, "niza", "frontal",
                                          keyframes=[subject_key(0, 3.0), subject_key(10, 2.0)])], duration=10)
        analysis, _ = analyze(subject_scene(0), camera, duration=10)
        self.assertEqual(analysis["frame_count"], 240)
        self.assertEqual(len(analysis["shots"][0]["frames"]), 240)


if __name__ == "__main__":
    unittest.main()
