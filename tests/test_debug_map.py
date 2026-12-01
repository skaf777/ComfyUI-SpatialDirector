"""Checks of the DEBUG_DATA payload SpatialDirector Render hands to SpatialDirector Debug Map.

The payload must be the staging, the colours and the cameras that were actually computed: no measured value may
differ from the analysis, an authored camera must stay readable after Smart Camera Placement, and an unresolved
shot must carry a status instead of coordinates.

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

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera
from spatial_director.camera import CAMERA_SCHEMA
from spatial_director.debug_map import (DEBUG_SCHEMA, STATUS_CORRECTED, STATUS_NO_PLACEMENT, STATUS_NOT_CHECKED,
                                        STATUS_NOT_EVALUATED, STATUS_OK, STATUSES, DebugDataError, debug_json,
                                        debug_payload, read_debug_data)
from spatial_director.packet import parse_packet, resolved_scene_json
from spatial_director.projection import read_scene
from spatial_director.render import character_colors

PACKET_PATH = os.environ.get("SPATIALDIRECTOR_TAKE_PACKET", r"J:\SceneForge\runtime\take-packet-lab03.txt")

# The staging agreed for LAB-03: picture, x, z, height, orientation for each character.
LAB03_CHARACTERS = {
    "niza": ("<Picture 1>", -1.16, 1, 1.68, 180),
    "chara": ("<Picture 2>", 1.2, -1, 1.68, 0),
    "irma": ("<Picture 3>", 1.2, 1, 1.7, 180),
    "tair": ("<Picture 4>", -1.2, -1, 1.86, 0),
}


def subject_key(time_s, distance, angle=0.0, fov=34.0):
    return {"time_s": time_s, "distance_m": distance, "vertical_angle_deg": angle, "fov_y_deg": fov}


def subject_shot(shot_id, start, end, char_id, view, side=None, keyframes=None):
    subject = {"char_id": char_id, "view": view}
    if side is not None:
        subject["side"] = side
    return {"shot_id": shot_id, "start_s": start, "end_s": end, "mode": "subject_relative",
            "subject": subject, "keyframes": keyframes or [subject_key(0, 3.0)]}


def payload_for(scene_doc, camera, duration=2, scene_text=""):
    analysis, _ = analyze(scene_doc, camera, duration)
    return debug_payload(analysis, scene_text), analysis


def shot_entry(payload, shot_id):
    return next(entry for entry in payload["shots"] if entry["shot_id"] == shot_id)


class PayloadShape(unittest.TestCase):
    def test_payload_names_every_part_of_the_map(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)))], duration=1)
        payload, analysis = payload_for(scene_doc, camera, 1, '{"schema": "kept"}')
        self.assertEqual(payload["schema"], DEBUG_SCHEMA)
        self.assertEqual(payload["scene_json"], '{"schema": "kept"}')
        self.assertEqual(payload["fps"], 24)
        self.assertEqual(payload["duration_s"], 1)
        self.assertEqual(payload["frame_count"], 24)
        self.assertAlmostEqual(payload["aspect_ratio"], 16 / 9)
        self.assertEqual(payload["aspect_text"], "16:9")
        self.assertEqual(payload["scene_schema"], analysis["scene_schema"])
        self.assertEqual(payload["camera_schema"], analysis["camera_schema"])
        self.assertEqual(len(payload["entities"]), 1)
        self.assertEqual(len(payload["shots"]), 1)
        self.assertEqual(len(payload["frames"]), 24)
        for status in (STATUS_OK, STATUS_CORRECTED, STATUS_NO_PLACEMENT, STATUS_NOT_CHECKED, STATUS_NOT_EVALUATED):
            self.assertIn(status, STATUSES)

    def test_entities_are_the_projected_boxes(self):
        scene_doc = scene(objects=[box("panel", "Panel", (1, 0, 2), (2.0, 1.0, 0.4), orientation_deg=90)],
                          characters=[character("niza", "Niza", (0, 0, 2), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)))], duration=1)
        payload, analysis = payload_for(scene_doc, camera, 1)
        entities = {entry["key"]: entry for entry in payload["entities"]}
        for entity in analysis["entities"]:
            entry = entities[entity.key]
            self.assertEqual(entry["name"], entity.name)
            self.assertEqual(entry["kind"], entity.kind)
            self.assertEqual(entry["primitive"], entity.primitive)
            self.assertEqual(entry["center"], [round(value, 4) for value in entity.center])
            self.assertEqual(entry["half"], [round(value, 4) for value in entity.half])
            self.assertEqual(entry["forward"], [round(value, 4) for value in entity.forward])
            self.assertEqual(entry["right"], [round(value, 4) for value in entity.right])
        panel = entities["panel"]
        self.assertAlmostEqual(panel["half"][0], 1.0)
        self.assertAlmostEqual(panel["half"][2], 0.2)
        self.assertAlmostEqual(panel["forward"][0], 1.0, places=4)
        self.assertAlmostEqual(panel["right"][2], -1.0, places=4)

    def test_character_colours_are_the_mannequin_colours(self):
        scene_doc = scene(characters=[character("niza", "Niza", (-1, 0, 2), picture="<Picture 1>"),
                                      character("tair", "Tair", (1, 0, 2), picture="<Picture 4>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, -1), (0, 1.5, 2)))], duration=1)
        payload, analysis = payload_for(scene_doc, camera, 1)
        colours = character_colors(analysis["entities"])
        pictures = {entity.key: entity.picture for entity in analysis["entities"]}
        characters = {entry["key"]: entry for entry in payload["entities"] if entry["kind"] == "character"}
        self.assertEqual(set(characters), set(colours))
        for key, (name, rgb) in colours.items():
            self.assertEqual(characters[key]["color_name"], name)
            self.assertEqual(characters[key]["rgb"], [round(channel, 4) for channel in rgb])
            self.assertEqual(characters[key]["picture"], pictures[key])
        self.assertNotEqual(characters["niza"]["color_name"], characters["tair"]["color_name"])

    def test_character_eye_point_is_the_camera_target_point(self):
        scene_doc = scene(characters=[character("niza", "Niza", (2.5, 0, -1.5), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (2.5, 1.5, -1.5)))], duration=1)
        payload, analysis = payload_for(scene_doc, camera, 1)
        entity = analysis["entities"][0]
        eye = payload["entities"][0]["eye_point"]
        self.assertAlmostEqual(eye[0], 2.5, places=4)
        self.assertAlmostEqual(eye[1], entity.eye_height, places=4)
        self.assertAlmostEqual(eye[2], -1.5, places=4)

    def test_objects_and_walls_are_not_given_a_character_colour(self):
        wall = {"id": "w1", "name": "North wall", "primitive_type": "wall",
                "position": {"x": 0, "y": 0, "z": 3}, "size": {"x": 4, "y": 3, "z": 0.2},
                "orientation_deg": 0}
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 3)))], duration=1)
        payload, _ = payload_for(scene(walls=[wall]), camera, 1)
        self.assertNotIn("rgb", payload["entities"][0])
        self.assertNotIn("eye_point", payload["entities"][0])


class CameraTimeline(unittest.TestCase):
    def test_frames_are_the_analysed_camera_poses(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2))])
        camera = camera_doc([shot("shot_01", 0, 2, [keyframe(0, (0, 1.5, 0), (0, 1.5, 2), 30),
                                                    keyframe(2, (2, 1.5, 0), (0, 1.5, 2), 50)])], duration=2)
        payload, analysis = payload_for(scene_doc, camera, 2)
        self.assertEqual(len(payload["frames"]), analysis["frame_count"])
        for slot, frame in zip(payload["frames"], analysis["frames"]):
            self.assertEqual(slot[0], 1)
            self.assertEqual(slot[1:4], [round(value, 4) for value in frame["position"]])
            self.assertEqual(slot[4:7], [round(value, 4) for value in frame["target"]])
            self.assertAlmostEqual(slot[7], round(frame["fov_y_deg"], 2))

    def test_a_cut_changes_the_camera_instantly(self):
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 5))),
            shot("shot_02", 1, 2, static_camera((0, 1.5, 10), (0, 1.5, 5))),
        ])
        payload, _ = payload_for(scene(), camera, 2)
        self.assertEqual({slot[0] for slot in payload["frames"][:24]}, {1})
        self.assertEqual({slot[0] for slot in payload["frames"][24:]}, {2})
        self.assertEqual(payload["frames"][23][1:4], [0.0, 1.5, 0.0])
        self.assertEqual(payload["frames"][24][1:4], [0.0, 1.5, 10.0])
        first, second = payload["shots"]
        self.assertEqual((first["frame_start"], first["frame_end_exclusive"]), (0, 24))
        self.assertEqual((second["frame_start"], second["frame_end_exclusive"]), (24, 48))

    def test_a_gap_has_no_camera_and_no_invented_coordinates(self):
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 1.5, 2, static_camera((0, 1.5, 4), (0, 1.5, 0))),
        ])
        payload, _ = payload_for(scene(), camera, 2)
        self.assertIsNone(payload["frames"][30])
        self.assertIsNotNone(payload["frames"][36])

    def test_a_shot_outside_the_take_has_no_frame_range(self):
        camera = camera_doc([
            shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4))),
            shot("shot_02", 4, 5, static_camera((0, 1.5, 4), (0, 1.5, 0))),
        ])
        payload, _ = payload_for(scene(), camera, 2)
        outside = shot_entry(payload, "shot_02")
        self.assertIsNone(outside["frame_start"])
        self.assertIsNone(outside["frame_end_exclusive"])
        self.assertEqual(outside["status"], STATUS_NOT_CHECKED)


class PlacementStatus(unittest.TestCase):
    def test_a_metric_shot_is_reported_as_checked(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2))])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)))], duration=1)
        payload, _ = payload_for(scene_doc, camera, 1)
        entry = shot_entry(payload, "shot_01")
        self.assertEqual(entry["status"], STATUS_OK)
        self.assertFalse(entry["corrected"])
        self.assertIsNone(entry["placement_note"])
        self.assertEqual(entry["authored_keyframes"], entry["actual_keyframes"])

    def test_a_free_subject_camera_is_reported_as_fine(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0))])
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 2.5)])], duration=1)
        payload, _ = payload_for(scene_doc, camera, 1)
        entry = shot_entry(payload, "shot_01")
        self.assertEqual(entry["status"], STATUS_OK)
        self.assertFalse(entry["corrected"])
        self.assertIsNone(entry["placement_note"])
        self.assertEqual(entry["authored_keyframes"], entry["actual_keyframes"])
        self.assertEqual(entry["subject"], {"char_id": "niza", "view": "frontal", "side": None})

    def test_a_corrected_shot_keeps_the_authored_camera(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0)),
                                      character("tair", "Tair", (0, 0, 1.5), orientation_deg=180)])
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 3.0)])], duration=1)
        payload, analysis = payload_for(scene_doc, camera, 1)
        entry = shot_entry(payload, "shot_01")
        self.assertEqual(entry["status"], STATUS_CORRECTED)
        self.assertTrue(entry["corrected"])
        self.assertIn("corrected", entry["placement_note"])
        self.assertEqual(len(entry["authored_keyframes"]), 1)
        self.assertAlmostEqual(entry["authored_keyframes"][0]["position_m"][2], 3.0)
        actual = entry["actual_keyframes"][0]
        frame = analysis["frames"][0]
        self.assertEqual(actual["position_m"], [round(value, 4) for value in frame["position"]])
        self.assertEqual(actual["look_at_m"], [round(value, 4) for value in frame["target"]])
        self.assertLess(actual["position_m"][2], 1.5)

    def test_an_impossible_placement_is_red_and_keeps_the_authored_camera(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0))],
                          objects=[box("cage", "Closed cage", (0, 0.9, 0), (3.0, 3.0, 3.0))])
        camera = camera_doc([subject_shot("shot_01", 0, 1, "niza", "frontal",
                                          keyframes=[subject_key(0, 3.0)])], duration=1)
        payload, _ = payload_for(scene_doc, camera, 1)
        entry = shot_entry(payload, "shot_01")
        self.assertEqual(entry["status"], STATUS_NO_PLACEMENT)
        self.assertFalse(entry["corrected"])
        self.assertIn("no camera placement", entry["placement_note"])
        self.assertEqual(entry["authored_keyframes"], entry["actual_keyframes"])
        self.assertEqual(entry["actual_keyframes"][0]["position_m"], [0.0, 1.58, 3.0])

    def test_an_unsupported_mode_has_a_status_and_no_coordinates(self):
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)), mode="handheld")],
                            duration=1)
        payload, _ = payload_for(scene(), camera, 1)
        entry = shot_entry(payload, "shot_01")
        self.assertEqual(entry["status"], STATUS_NOT_EVALUATED)
        self.assertFalse(entry["evaluated"])
        self.assertEqual(entry["actual_keyframes"], [])
        self.assertEqual(entry["authored_keyframes"], [])
        self.assertTrue(all(slot is None for slot in payload["frames"]))

    def test_a_shot_without_frames_in_the_take_is_not_checked(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 0))])
        camera = camera_doc([subject_shot("shot_01", 2, 3, "niza", "frontal")], duration=1)
        payload, _ = payload_for(scene_doc, camera, 1)
        entry = shot_entry(payload, "shot_01")
        self.assertEqual(entry["status"], STATUS_NOT_CHECKED)
        self.assertIsNone(entry["placement_note"])


class Reader(unittest.TestCase):
    def test_the_written_json_reads_back_as_the_same_document(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 2)))], duration=1)
        analysis, _ = analyze(scene_doc, camera, 1)
        text = debug_json(analysis, "scene text")
        self.assertEqual(read_debug_data(text), debug_payload(analysis, "scene text"))
        self.assertEqual(json.loads(text)["schema"], DEBUG_SCHEMA)

    def test_empty_data_raises(self):
        with self.assertRaises(DebugDataError) as caught:
            read_debug_data("")
        self.assertIn("DEBUG_DATA is empty", str(caught.exception))

    def test_broken_json_raises(self):
        with self.assertRaises(DebugDataError) as caught:
            read_debug_data('{"schema": ')
        self.assertIn("not valid JSON", str(caught.exception))

    def test_a_foreign_schema_raises(self):
        with self.assertRaises(DebugDataError) as caught:
            read_debug_data('{"schema": "spatialdirector.rendered_edit/1"}')
        self.assertIn(DEBUG_SCHEMA, str(caught.exception))

    def test_a_non_object_raises(self):
        with self.assertRaises(DebugDataError) as caught:
            read_debug_data("[]")
        self.assertIn("JSON object", str(caught.exception))


class Lab03DebugMap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(PACKET_PATH):
            raise unittest.SkipTest(f"no take packet at {PACKET_PATH}")
        with open(PACKET_PATH, encoding="utf-8") as file:
            text = file.read()
        _, cls.scene_dict, _ = parse_packet(text)
        cls.scene_json = resolved_scene_json(cls.scene_dict)
        cls.scene = read_scene(cls.scene_json)

    def camera(self):
        return {"schema": CAMERA_SCHEMA, "duration_s": 10, "aspect_ratio": "16:9",
                "shots": [
                    {"shot_id": "shot_01", "start_s": 0, "end_s": 1.5, "mode": "subject_relative",
                     "subject": {"char_id": "niza", "view": "frontal"},
                     "keyframes": [{"time_s": 0, "distance_m": 2.4,
                                    "vertical_angle_deg": 0, "fov_y_deg": 34}]},
                    {"shot_id": "shot_02", "start_s": 1.5, "end_s": 4, "mode": "subject_relative",
                     "subject": {"char_id": "chara", "view": "three_quarter", "side": "left"},
                     "keyframes": [{"time_s": 1.5, "distance_m": 2.2,
                                    "vertical_angle_deg": -3, "fov_y_deg": 38}]},
                    {"shot_id": "shot_03", "start_s": 4, "end_s": 10, "mode": "metric",
                     "keyframes": [{"time_s": 4, "position_m": [0.0, 1.6, 2.2],
                                    "look_at_m": [0.0, 1.2, -1.0], "fov_y_deg": 40}]},
                ]}

    def payload(self):
        analysis, _ = analyze(self.scene, self.camera(), 10)
        return debug_payload(analysis, self.scene_json), analysis

    def test_the_map_is_the_lab03_staging(self):
        payload, analysis = self.payload()
        self.assertEqual(payload["scene_json"], self.scene_json)
        characters = {entry["key"]: entry for entry in payload["entities"] if entry["kind"] == "character"}
        self.assertEqual(set(characters), set(LAB03_CHARACTERS))
        for char_id, (picture, x, z, height, orientation) in LAB03_CHARACTERS.items():
            entry = characters[char_id]
            self.assertEqual(entry["picture"], picture)
            self.assertAlmostEqual(entry["center"][0], x, places=4)
            self.assertAlmostEqual(entry["center"][2], z, places=4)
            self.assertAlmostEqual(entry["half"][1] * 2, height, places=4)
            forward = entry["forward"]
            radians = math.radians(orientation)
            self.assertAlmostEqual(forward[0], round(math.sin(radians), 4), places=4)
            self.assertAlmostEqual(forward[2], round(math.cos(radians), 4), places=4)
        objects = [entry for entry in payload["entities"] if entry["kind"] == "object"]
        self.assertEqual(len(objects), len(self.scene_dict["geometry"]["objects"]))
        table = next(entry for entry in objects if entry["name"] == "Central research workstation")
        self.assertAlmostEqual(table["half"][0] * 2, 3.2, places=4)
        self.assertAlmostEqual(table["half"][2] * 2, 1.5, places=4)

    def test_the_four_colours_match_the_previs(self):
        payload, analysis = self.payload()
        colours = character_colors(analysis["entities"])
        characters = [entry for entry in payload["entities"] if entry["kind"] == "character"]
        self.assertEqual(len({entry["color_name"] for entry in characters}), 4)
        for entry in characters:
            name, rgb = colours[entry["key"]]
            self.assertEqual(entry["color_name"], name)
            self.assertEqual(entry["rgb"], [round(channel, 4) for channel in rgb])

    def test_shot_statuses_and_authored_cameras(self):
        payload, _ = self.payload()
        first, second, third = payload["shots"]
        self.assertEqual([entry["index"] for entry in payload["shots"]], [1, 2, 3])
        self.assertEqual(first["status"], STATUS_CORRECTED)
        self.assertTrue(first["corrected"])
        self.assertEqual(second["status"], STATUS_OK)
        self.assertFalse(second["corrected"])
        self.assertEqual(third["status"], STATUS_NOT_CHECKED)
        self.assertEqual(first["authored_keyframes"][0]["position_m"], [-1.16, 1.58, -1.4])
        self.assertEqual(first["actual_keyframes"][0]["position_m"], [-1.16, 1.58, -0.68])
        self.assertEqual(second["authored_keyframes"], second["actual_keyframes"])
        self.assertEqual(second["actual_keyframes"][0]["position_m"], [2.754, 1.465, 0.554])
        self.assertEqual(third["authored_keyframes"], third["actual_keyframes"])
        self.assertEqual((first["frame_start"], first["frame_end_exclusive"]), (0, 36))
        self.assertEqual((third["frame_start"], third["frame_end_exclusive"]), (96, 240))

    def test_the_timeline_follows_the_edit(self):
        payload, analysis = self.payload()
        self.assertEqual(payload["frame_count"], 240)
        self.assertEqual(len(payload["frames"]), 240)
        self.assertEqual(payload["frames"][35][0], 1)
        self.assertEqual(payload["frames"][36][0], 2)
        self.assertEqual(payload["frames"][239][0], 3)
        for slot, frame in zip(payload["frames"], analysis["frames"]):
            self.assertEqual(slot[1:4], [round(value, 4) for value in frame["position"]])

    def test_the_render_outputs_are_untouched(self):
        analysis, _ = analyze(self.scene, self.camera(), 10)
        before = json.dumps(analysis["camera_document"], ensure_ascii=False, indent=2)
        frames_before = [[frame["position"], frame["target"], frame["shot_id"]] for frame in analysis["frames"]]
        text = debug_json(analysis, self.scene_json)
        self.assertEqual(json.dumps(analysis["camera_document"], ensure_ascii=False, indent=2), before)
        self.assertEqual([[frame["position"], frame["target"], frame["shot_id"]]
                          for frame in analysis["frames"]], frames_before)
        self.assertEqual(read_debug_data(text), debug_payload(analysis, self.scene_json))


if __name__ == "__main__":
    unittest.main()
