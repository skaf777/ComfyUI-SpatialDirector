"""Checks of smart subject_relative camera placement and the mannequin face landmarks.

Run from the custom node folder:
    python -m unittest discover -s tests
"""

import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import analyze, box, camera_doc, character, scene
from spatial_director.camera import CAMERA_SCHEMA, Keyframe
from spatial_director.packet import parse_packet, resolved_scene_json
from spatial_director.projection import (CameraPose, _apply_correction, analyze_frame, _face_visible, face_landmarks, face_parts, project_point,
                                         scene_entities, subject_camera_keyframe)
from spatial_director.render import render_frames

PACKET_PATH = os.environ.get("SPATIALDIRECTOR_TAKE_PACKET", r"J:\SceneForge\runtime\take-packet-lab03.txt")


def subject_key(time_s, distance, angle=0.0, fov=34.0):
    return {"time_s": time_s, "distance_m": distance, "vertical_angle_deg": angle, "fov_y_deg": fov}


def subject_shot(shot_id, start, end, char_id, view, side=None, keyframes=None):
    subject = {"char_id": char_id, "view": view}
    if side is not None:
        subject["side"] = side
    return {"shot_id": shot_id, "start_s": start, "end_s": end, "mode": "subject_relative",
            "subject": subject, "keyframes": keyframes or [subject_key(0, 3.0)]}


def subject_scene(characters=(), objects=()):
    return scene(characters=list(characters), objects=list(objects))


def subject_char(char_id="niza", position=(0, 0, 0), orientation=0):
    return character(char_id, char_id.capitalize(), position, orientation_deg=orientation)


def analysis_for(scene_doc, camera, duration=1):
    analysis, _ = analyze(scene_doc, camera, duration)
    return analysis


def eye_point(entity):
    return (entity.center[0], entity.center[1] - entity.half[1] + entity.eye_height, entity.center[2])


class FaceLandmarks(unittest.TestCase):
    def test_face_points_follow_all_four_orientations(self):
        for orientation in (0, 90, 180, 270):
            with self.subTest(orientation=orientation):
                entity = scene_entities(scene(characters=[subject_char(orientation=orientation)]), [])[0]
                points = face_landmarks(entity)
                forward, left = entity.forward, entity.right
                left_eye, right_eye = points["left_eye"], points["right_eye"]
                nose, mouth = points["nose"], points["mouth"]
                eye_center = tuple((left_eye[i] + right_eye[i]) / 2 for i in range(3))
                self.assertAlmostEqual(sum((left_eye[i] - eye_center[i]) * left[i] for i in range(3)),
                                       0.05, places=6)
                self.assertAlmostEqual(sum((right_eye[i] - eye_center[i]) * left[i] for i in range(3)),
                                       -0.05, places=6)
                self.assertAlmostEqual(sum((nose[i] - eye_center[i]) * forward[i] for i in range(3)),
                                       0.036, places=6)
                self.assertAlmostEqual(sum((eye_center[i] - entity.center[i]) * forward[i] for i in range(3)),
                                       0.088, places=6)
                self.assertAlmostEqual(sum((mouth[i] - entity.center[i]) * forward[i] for i in range(3)),
                                       0.088, places=6)
                self.assertAlmostEqual(eye_center[1] - mouth[1], 0.45 * 0.14 * 1.68, places=6)
                self.assertAlmostEqual(mouth[1], eye_center[1] - 0.45 * 0.14 * 1.68, places=6)
                self.assertLess(mouth[1], eye_center[1])
                self.assertGreater(sum((nose[i] - eye_center[i]) * forward[i] for i in range(3)), 0)

    def test_face_parts_are_on_one_side_of_the_head(self):
        for orientation in (0, 90, 180, 270):
            with self.subTest(orientation=orientation):
                entity = scene_entities(scene(characters=[subject_char(orientation=orientation)]), [])[0]
                nose = face_landmarks(entity)["nose"]
                self.assertGreater(sum((nose[i] - entity.center[i]) * entity.forward[i] for i in range(3)), 0)
                for kind, x, y, z, size in face_parts(entity):
                    self.assertGreater(z, 0)
                    self.assertGreater(z + size[2] / 2, 0)

    def test_mannequin_renders_eyes_and_mouth_in_front_only(self):
        scene_doc = subject_scene([subject_char()])
        frontal = camera_doc([subject_shot("shot_01", 0, 0.5, "niza", "frontal",
                                           keyframes=[subject_key(0, 1.0)])], duration=0.5)
        back = camera_doc([subject_shot("shot_01", 0, 0.5, "niza", "back",
                                        keyframes=[subject_key(0, 1.0)])], duration=0.5)
        frontal_analysis = analysis_for(scene_doc, frontal, 0.5)
        back_analysis = analysis_for(scene_doc, back, 0.5)
        frontal_frame = render_frames(frontal_analysis, width=320, height=180).numpy()[0]
        back_frame = render_frames(back_analysis, width=320, height=180).numpy()[0]
        entity = frontal_analysis["entities"][0]
        points = face_landmarks(entity)
        self._assert_dark(frontal_analysis, points, frontal_frame, True)
        self._assert_dark(back_analysis, points, back_frame, False)

    def test_three_quarter_face_keeps_eyes_and_mouth_readable(self):
        scene_doc = subject_scene([subject_char()])
        camera = camera_doc([subject_shot("shot_01", 0, 0.5, "niza", "three_quarter", "left",
                                          keyframes=[subject_key(0, 1.0)])], duration=0.5)
        analysis = analysis_for(scene_doc, camera, 0.5)
        frame = analysis["frames"][0]
        frames = render_frames(analysis, width=320, height=180).numpy()
        pose = CameraPose(frame["position"], frame["target"], frame["fov_y_deg"])
        points = face_landmarks(analysis["entities"][0])
        sampled = {}
        for name in ("left_eye", "right_eye", "mouth", "nose"):
            projected = project_point(pose, points[name], 16 / 9)
            x = min(319, max(0, int(projected[0] * 320)))
            y = min(179, max(0, int(projected[1] * 180)))
            sampled[name] = float(frames[0, y, x].max())
        self.assertTrue(all(sampled[name] < 0.25 for name in ("left_eye", "right_eye", "mouth")), sampled)
        self.assertGreater(sampled["nose"], 0.1)

    def _assert_dark(self, analysis, points, frame, expected):
        state = analysis["frames"][0]
        pose = CameraPose(state["position"], state["target"], state["fov_y_deg"])
        sampled = []
        for name in ("left_eye", "right_eye", "mouth"):
            projected = project_point(pose, points[name], 16 / 9)
            self.assertIsNotNone(projected)
            x = min(319, max(0, int(projected[0] * 320)))
            y = min(179, max(0, int(projected[1] * 180)))
            sampled.append(float(frame[y, x].max()))
        if expected:
            self.assertTrue(all(value < 0.25 for value in sampled), sampled)
        else:
            self.assertTrue(all(value > 0.2 for value in sampled), sampled)


class FovCompensation(unittest.TestCase):
    def setUp(self):
        self.entity = scene_entities(subject_scene([subject_char()]), [])[0]

    def corrected(self, distance, fov, scale):
        eye = (0, 1.58, 0)
        key = Keyframe(0, (0, 1.58, distance), eye, fov)
        keys, clamped = _apply_correction(self.entity, [key], scale, 0, 0)
        return keys[0], clamped

    def assert_same_vertical_coverage(self, distance, fov, key):
        corrected_distance = math.dist(key.position_m, key.look_at_m)
        before = 2 * distance * math.tan(math.radians(fov) / 2)
        after = 2 * corrected_distance * math.tan(math.radians(key.fov_y_deg) / 2)
        # Keyframe positions and FOV are rounded to 0.001 m and 0.01 degrees.
        self.assertAlmostEqual(before, after, delta=0.0002)

    def test_approach_preserves_vertical_coverage(self):
        key, clamped = self.corrected(1.3, 32, .6)
        self.assertFalse(clamped)
        self.assertAlmostEqual(math.dist(key.position_m, key.look_at_m), .78)
        self.assertAlmostEqual(key.fov_y_deg, 51.09, places=2)
        self.assert_same_vertical_coverage(1.3, 32, key)

    def test_retreat_preserves_vertical_coverage(self):
        key, clamped = self.corrected(1.3, 32, 1.5)
        self.assertFalse(clamped)
        self.assertLess(key.fov_y_deg, 32)
        self.assert_same_vertical_coverage(1.3, 32, key)

    def test_unchanged_distance_keeps_fov(self):
        key, clamped = self.corrected(1.3, 32, 1)
        self.assertFalse(clamped)
        self.assertEqual(key.fov_y_deg, 32)
        self.assert_same_vertical_coverage(1.3, 32, key)

    def test_fov_limits_and_zero_distance(self):
        for scale, expected in ((.1, 120), (10, 5), (0, 120)):
            with self.subTest(scale=scale):
                key, clamped = self.corrected(1.3, 32, scale)
                self.assertTrue(clamped)
                self.assertEqual(key.fov_y_deg, expected)

    def test_projected_visibility_uses_corrected_fov(self):
        person = subject_char()
        blocker = character("tair", "Tair", (0, 0, 1.5), orientation_deg=180)
        doc = subject_scene([person, blocker])
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                         keyframes=[subject_key(0, 3.0, fov=34)])], duration=1)
        analysis = analysis_for(doc, camera)
        self.assertEqual(analysis["placement"]["shot_01"]["status"], "corrected")
        frame = analysis["frames"][0]
        key = analysis["shots"][0]["shot"].keyframes[0]
        self.assertGreater(key.fov_y_deg, 34)
        self.assertEqual(frame["fov_y_deg"], key.fov_y_deg)
        pose = CameraPose(frame["position"], frame["target"], key.fov_y_deg)
        expected = analyze_frame(pose, analysis["entities"], analysis["aspect"])["niza"]
        narrow = analyze_frame(CameraPose(frame["position"], frame["target"], 34),
                               analysis["entities"], analysis["aspect"])["niza"]
        self.assertEqual(frame["entities"]["niza"], expected)
        self.assertNotEqual(expected["bbox"], narrow["bbox"])
        self.assertNotEqual(expected["samples"], narrow["samples"])


class SmartPlacement(unittest.TestCase):
    def test_free_frontal_camera_is_unchanged(self):
        analysis = analysis_for(subject_scene([subject_char()]),
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 2.5)])], duration=1))
        self.assertEqual(analysis["frames"][0]["position"], (0, 1.58, 2.5))
        self.assertEqual(analysis["frames"][0]["fov_y_deg"], 34)
        self.assertFalse(any("corrected" in note for note in analysis["notes"]))

    def test_face_blocked_by_another_character_is_fixed_by_approaching(self):
        subject = subject_char()
        blocker = character("tair", "Tair", (0, 0, 1.5), orientation_deg=180)
        scene_doc = subject_scene([subject, blocker])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 3.0)])], duration=1))
        frame = analysis["frames"][0]
        self.assertLess(math.dist(frame["position"], frame["target"]), 1.5)
        self.assertLess(frame["position"][2], 1.3)
        self.assertTrue(any("blocked" in note and "corrected" in note for note in analysis["notes"]))
        entity = next(item for item in scene_entities(scene_doc, []) if item.key == "niza")
        self.assertTrue(_face_visible(frame["position"], face_landmarks(entity),
                                      scene_entities(scene_doc, []), entity.key))
        self.assertEqual({state["position"] for state in analysis["frames"]},
                         {frame["position"]})

    def test_face_blocked_by_an_object_is_fixed(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("panel", "Panel", (0, 0, 1.5), (2.0, 2.5, 0.3))])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 3.0)])]))
        frame = analysis["frames"][0]
        self.assertLess(math.dist(frame["position"], frame["target"]), 1.5)
        self.assertTrue(any("blocked" in note for note in analysis["notes"]))

    def test_camera_inside_geometry_is_moved_out(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("shell", "Camera shell", (0, 1.58, 3.0), (1.0, 1.0, 1.0))])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 3.0)])]))
        frame = analysis["frames"][0]
        self.assertGreater(math.hypot(frame["position"][0], frame["position"][1] - 1.58,
                                      frame["position"][2] - 3.0), 0.5)
        self.assertTrue(any("blocked" in note for note in analysis["notes"]))

    def test_lateral_shift_is_used_when_approaching_cannot_pass(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("post", "Thin post", (0, 0, 0.3), (0.03, 2.2, 0.2))])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 3.0)])]))
        frame = analysis["frames"][0]
        self.assertGreater(abs(frame["position"][0]), 0.5)
        self.assertLess(frame["position"][2], 3.1)
        self.assertTrue(any("lateral " in note and "corrected" in note for note in analysis["notes"]))
        entity = next(item for item in scene_entities(scene_doc, []) if item.key == "niza")
        entities = scene_entities(scene_doc, [])
        self.assertTrue(_face_visible(frame["position"], face_landmarks(entity), entities, entity.key))
        self.assertLess(abs(frame["position"][0]) / 3.0, math.tan(math.radians(60)))

    def test_height_correction_is_used_when_distance_and_side_cannot_help(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("wall", "Low wall", (0, 0, 0.6), (10.0, 1.60, 0.2))])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 3.0)])]))
        frame = analysis["frames"][0]
        self.assertGreater(frame["position"][1], 2.2)
        self.assertLess(abs(frame["position"][0]), 0.05)
        self.assertTrue(any("height " in note and "corrected" in note for note in analysis["notes"]))

    def test_occlusion_between_keyframes_is_detected_and_fixed(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("beam", "Cross beam", (0, 1.55, 1.5), (10.0, 0.10, 0.2))])
        camera = camera_doc([subject_shot("shot_01", 0, 2, "niza", "frontal", keyframes=[
            subject_key(0, 3.0, -25.0), subject_key(2, 3.0, 25.0)])], duration=2)
        entity = next(item for item in scene_entities(scene_doc, []) if item.key == "niza")
        entities = scene_entities(scene_doc, [])
        landmarks = face_landmarks(entity)
        self.assertTrue(_face_visible((0, 1.58 + 3 * math.sin(math.radians(-25)), 3.0),
                                      landmarks, entities, entity.key))
        self.assertTrue(_face_visible((0, 1.58 + 3 * math.sin(math.radians(25)), 3.0),
                                      landmarks, entities, entity.key))
        self.assertFalse(_face_visible((0, 1.58, 3.0), landmarks, entities, entity.key))
        analysis = analysis_for(scene_doc, camera, 2)
        self.assertTrue(any("blocked" in note for note in analysis["notes"]))
        for frame in analysis["frames"]:
            self.assertTrue(_face_visible(frame["position"], landmarks, entities, entity.key))
            self.assertLess(frame["position"][2], 1.4)
        positions = [frame["position"] for frame in analysis["frames"]]
        steps = [math.dist(positions[index], positions[index + 1]) for index in range(len(positions) - 1)]
        self.assertLess(max(steps), 0.05)

    def test_impossible_placement_keeps_the_authored_camera_and_is_reported(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("cage", "Closed cage", (0, 0.9, 0), (3.0, 3.0, 3.0))])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                                         keyframes=[subject_key(0, 3.0)])]))
        frame = analysis["frames"][0]
        self.assertEqual(frame["position"], (0, 1.58, 3.0))
        self.assertTrue(any("no camera placement" in note for note in analysis["notes"]))
        self.assertTrue(any("kept unchanged" in note for note in analysis["notes"]))

    def test_back_view_skips_the_face_check(self):
        scene_doc = subject_scene([subject_char()],
                                  [box("panel", "Panel", (0, 0, -1.5), (2.0, 2.5, 0.3))])
        analysis = analysis_for(scene_doc,
                                camera_doc([subject_shot("shot_01", 0, 1, "niza", "back",
                                                         keyframes=[subject_key(0, 2.0)])]))
        self.assertEqual(analysis["frames"][0]["position"], (0, 1.58, -2.0))


class Lab03Subject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(PACKET_PATH):
            raise unittest.SkipTest(f"no take packet at {PACKET_PATH}")
        with open(PACKET_PATH, encoding="utf-8") as file:
            text = file.read()
        packet, cls.scene_dict, _ = parse_packet(text)
        cls.scene = json.loads(resolved_scene_json(cls.scene_dict))
        entities = scene_entities(cls.scene, [])
        cls.entities = entities
        cls.niza = next(entity for entity in entities if entity.key == "niza")
        cls.tair = next(entity for entity in entities if entity.key == "tair")

    def camera(self):
        return {"schema": CAMERA_SCHEMA, "duration_s": 10, "aspect_ratio": "16:9",
                "shots": [{"shot_id": "shot_01", "start_s": 0, "end_s": 10, "mode": "subject_relative",
                           "subject": {"char_id": "niza", "view": "frontal"},
                           "keyframes": [{"time_s": 0, "distance_m": 2.4,
                                          "vertical_angle_deg": 0, "fov_y_deg": 34}]}]}

    def test_niza_frontal_past_tair_is_found(self):
        authored, look_at = subject_camera_keyframe(self.niza, {"char_id": "niza", "view": "frontal"},
                                                    type("Key", (), {"distance_m": 2.4,
                                                                     "vertical_angle_deg": 0.0})())
        self.assertEqual(authored, (-1.16, 1.58, -1.4))
        analysis, _ = analyze(self.scene, self.camera(), 10)
        frame = analysis["frames"][0]
        self.assertLess(math.dist(frame["position"], frame["target"]), 2.0)
        self.assertGreater(frame["position"][2], -1.0)
        self.assertTrue(_face_visible(frame["position"], face_landmarks(self.niza), self.entities, "niza"))
        self.assertTrue(any("blocked" in note and "corrected" in note for note in analysis["notes"]))
        self.assertEqual(analysis["frame_count"], 240)
        self.assertEqual({state["position"] for state in analysis["frames"]}, {frame["position"]})
        self.assertEqual((self.tair.center[0], self.tair.center[2]), (-1.2, -1.0))


if __name__ == "__main__":
    unittest.main()
