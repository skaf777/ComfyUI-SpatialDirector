"""Cameras near, inside and across a large moving OBJECT subject never stop the take."""

import os
import sys
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.dirname(__file__)]

from scene_fixtures import analyze, camera_doc, keyframe, scene, shot
from spatial_director import projection


def vessel():
    # 220 x 55 x 80 m, centred on the origin, like a ship on a SPACE Blocking Map.
    return {"char_id": "ship", "object_id": "o", "name": "Ship", "subject_type": "OBJECT", "primitive_type": "box",
            "position": {"x": 0, "y": -27.5, "z": 0}, "base_y": -27.5, "size": {"x": 220, "y": 55, "z": 80},
            "orientation_deg": 0, "present_in_take": True, "moves_during_take": True,
            "occlusion_geometry": {"mode": "solid"}}


def take(first, last, yaw=0, mode="metric", **shot_fields):
    document = {**scene(characters=[vessel()]), "scene_type": "SPACE"}
    keys = [keyframe(0, *first), keyframe(4, *last)]
    camera = camera_doc([{**shot("s1", 0, 4, keys, mode), **shot_fields}], duration=4)
    camera["object_tracks"] = [{"char_id": "ship", "keyframes": [
        {"time_s": 0, "center_m": [0, 0, 0], "yaw_deg": 0, "pitch_deg": 0, "roll_deg": 0},
        {"time_s": 4, "center_m": [120, 0, 0], "yaw_deg": yaw, "pitch_deg": 0, "roll_deg": 0}]}]
    analysis, _ = analyze(document, camera, duration=4)
    return analysis


class MovingObjectCamera(unittest.TestCase):
    def test_a_camera_beside_the_hull_is_left_alone(self):
        analysis = take(((0, 10, 70), (0, 0, 0)), ((120, 10, 70), (120, 0, 0)))
        self.assertEqual(analysis["placement"]["s1"]["status"], "ok")

    def test_a_camera_inside_the_hull_is_moved_out_and_keeps_its_aim(self):
        analysis = take(((0, 0, 5), (60, 0, 0)), ((120, 0, 5), (180, 0, 0)))
        self.assertEqual(analysis["placement"]["s1"]["status"], "corrected")
        self.assertEqual(tuple(analysis["frames"][0]["target"]), (60, 0, 0))
        for frame in analysis["frames"]:
            ship = next(e for e in frame["scene_entities"] if e.key == "ship")
            offset = [abs(p - c) for p, c in zip(frame["position"], ship.center)]
            self.assertTrue(any(value > half for value, half in zip(offset, ship.half)))
        key = analysis["camera_document"]["shots"][0]["keyframes"][0]
        self.assertEqual([round(v, 6) for v in key["position_m"]],
                         [round(v, 6) for v in analysis["frames"][0]["position"]])

    def test_a_turning_hull_sweeping_over_the_camera_is_seen(self):
        analysis = take(((60, 0, 80), (60, 0, 0)), ((60, 0, 80), (60, 0, 0)), yaw=180)
        self.assertNotEqual(analysis["placement"]["s1"]["status"], "ok")

    def test_an_impossible_placement_keeps_the_camera_instead_of_failing(self):
        with patch.object(projection, "_escape_moving_objects", return_value=None):
            analysis = take(((0, 0, 5), (60, 0, 0)), ((120, 0, 5), (180, 0, 0)))
        self.assertEqual(len(analysis["frames"]), 96)
        self.assertEqual(analysis["placement"]["s1"]["status"], "no_placement")
        self.assertEqual(tuple(analysis["frames"][0]["position"]), (0, 0, 5))


if __name__ == "__main__":
    unittest.main()
