"""Checks of the render-locked COMPILER_INPUT built from the actually rendered edit.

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

from scene_fixtures import analyze, camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.camera import read_camera
from spatial_director.compiler import RENDERED_SCHEMA, compiler_input
from spatial_director.composition import spatial_text
from spatial_director.packet import artistic_prompt, parse_packet, resolved_scene_json
from spatial_director.projection import analyze_scene
from spatial_director.render import character_colors

PACKET_PATH = os.environ.get("SPATIALDIRECTOR_TAKE_PACKET", r"J:\SceneForge\runtime\take-packet-lab03.txt")


def parsed_compiler(text):
    start = text.index("[RENDERED EDIT JSON]") + len("[RENDERED EDIT JSON]")
    end = text.index("[/RENDERED EDIT JSON]")
    document = json.loads(text[start:end].strip())
    spatial_start = text.index("[SPATIAL_TEXT]") + len("[SPATIAL_TEXT]")
    spatial_end = text.index("[/SPATIAL_TEXT]")
    prompt = text[:text.index("[RENDERED EDIT JSON]")].rstrip("\n")
    return prompt, document, text[spatial_start:spatial_end].strip("\n")


def compile_for(scene_doc, camera, duration=2, prompt="Artistic prompt."):
    parsed, text = read_camera(storyboard(camera, prompt=prompt))
    analysis = analyze_scene(scene_doc, parsed, duration)
    spatial = spatial_text(analysis)
    return compiler_input(text, analysis, spatial), analysis, text, spatial


class CompilerInput(unittest.TestCase):
    def test_prompt_and_spatial_report_are_unchanged(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2), picture="<Picture 1>")])
        camera = camera_doc([shot("shot_01", 0, 2, [
            keyframe(0, (0, 1.5, 0), (0, 1.5, 2)), keyframe(2, (0.5, 1.5, 0), (0, 1.5, 2))])], duration=2)
        text, analysis, prompt, spatial = compile_for(scene_doc, camera, 2, "The artistic prompt.")
        self.assertTrue(text.startswith("The artistic prompt.\n\n[RENDERED EDIT JSON]"))
        parsed_prompt, document, parsed_spatial = parsed_compiler(text)
        self.assertEqual(parsed_prompt, prompt)
        self.assertEqual(parsed_spatial, spatial)
        self.assertIn("[SPATIAL_TEXT]", text)
        self.assertTrue(text.endswith("[/SPATIAL_TEXT]"))

    def test_timeline_and_camera_come_from_the_analysis(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2), picture="<Picture 1>")])
        camera = camera_doc([
            shot("shot_01", 0, 1, [keyframe(0, (0.2, 1.6, -1.5), (0, 1.5, 1), 34)]),
            {"shot_id": "shot_02", "start_s": 1, "end_s": 2, "mode": "subject_relative",
             "subject": {"char_id": "niza", "view": "frontal"},
             "keyframes": [{"time_s": 1, "distance_m": 2.0, "vertical_angle_deg": 0, "fov_y_deg": 34}]},
        ], duration=2)
        text, analysis, _, _ = compile_for(scene_doc, camera, 2)
        _, document, _ = parsed_compiler(text)
        self.assertEqual(document["schema"], RENDERED_SCHEMA)
        self.assertEqual(document["duration_s"], 2)
        self.assertEqual(document["fps"], 24)
        self.assertEqual(document["frame_count"], 48)
        first, second = document["shots"]
        self.assertEqual((first["frame_start"], first["frame_end_exclusive"]), (0, 24))
        self.assertEqual((second["frame_start"], second["frame_end_exclusive"]), (24, 48))
        self.assertEqual(first["status"], "rendered")
        self.assertEqual(second["status"], "rendered")
        self.assertEqual(first["keyframes"][0]["position_m"], [0.2, 1.6, -1.5])
        self.assertEqual(first["keyframes"][0]["look_at_m"], [0, 1.5, 1])
        self.assertEqual(first["keyframes"][0]["fov_y_deg"], 34)
        subject_key = second["keyframes"][0]
        resolved = analysis["shots"][1]["shot"].keyframes[0]
        self.assertEqual(subject_key["position_m"], list(resolved.position_m))
        self.assertEqual(subject_key["look_at_m"], list(resolved.look_at_m))
        self.assertEqual(subject_key["fov_y_deg"], resolved.fov_y_deg)

    def test_unresolved_shots_keep_their_status_without_coordinates(self):
        scene_doc = scene(characters=[character("niza", "Niza", (0, 0, 2))])
        camera = camera_doc([
            shot("shot_01", 0, 1, [keyframe(0, (0, 1.5, 0), (0, 1.5, 2))]),
            shot("shot_02", 1, 2, [keyframe(1, (0, 1.5, 0), (0, 1.5, 2))], mode="handheld"),
            shot("shot_03", 3, 4, [keyframe(3, (0, 1.5, 0), (0, 1.5, 2))]),
        ], duration=2)
        text, _, _, _ = compile_for(scene_doc, camera, 2)
        _, document, _ = parsed_compiler(text)
        first, second, third = document["shots"]
        self.assertEqual(first["status"], "rendered")
        self.assertEqual(second["status"], "not_evaluated")
        self.assertEqual(second["keyframes"], [])
        self.assertEqual((second["frame_start"], second["frame_end_exclusive"]), (24, 48))
        self.assertEqual(third["status"], "outside_take")
        self.assertIsNone(third["frame_start"])
        self.assertIsNone(third["frame_end_exclusive"])
        self.assertEqual(third["keyframes"], [])

    def test_proxy_map_matches_the_renderer_palette_and_pictures(self):
        scene_doc = scene(characters=[
            character("niza", "Niza", (-1, 0, 2), picture="<Picture 1>"),
            character("chara", "Chara", (0, 0, 2), picture="<Picture 2>"),
            character("irma", "Irma", (1, 0, 2), picture="<Picture 3>"),
            character("tair", "Tair", (2, 0, 2)),
        ])
        camera = camera_doc([shot("shot_01", 0, 1, [keyframe(0, (0, 1.5, -1), (0, 1.5, 2))])], duration=1)
        text, analysis, _, _ = compile_for(scene_doc, camera, 1)
        _, document, _ = parsed_compiler(text)
        colors = character_colors(analysis["entities"])
        proxies = {item["char_id"]: item for item in document["proxy_map"]}
        self.assertEqual(set(proxies), {"niza", "chara", "irma", "tair"})
        for char_id, (name, rgb) in colors.items():
            self.assertEqual(proxies[char_id]["color_name"], name)
            self.assertEqual(proxies[char_id]["rgb"], [rgb[0], rgb[1], rgb[2]])
        self.assertEqual(proxies["niza"]["picture_label"], "<Picture 1>")
        self.assertEqual(proxies["chara"]["picture_label"], "<Picture 2>")
        self.assertIsNone(proxies["tair"]["picture_label"])
        self.assertEqual(proxies["niza"]["name"], "Niza")

    def test_every_frame_belongs_to_exactly_one_shot(self):
        camera = camera_doc([
            shot("shot_01", 0, 1.5, [keyframe(0, (0, 1.5, 0), (0, 1.5, 3))]),
            shot("shot_02", 1.5, 6.5, [keyframe(1.5, (0, 1.5, 3), (0, 1.5, 0))]),
            shot("shot_03", 6.5, 10, [keyframe(6.5, (2, 1.5, 2), (0, 1.5, 0))]),
        ], duration=10)
        text, _, _, _ = compile_for(scene(), camera, 10)
        _, document, _ = parsed_compiler(text)
        covered = []
        for entry in document["shots"]:
            self.assertNotIn(None, (entry["frame_start"], entry["frame_end_exclusive"]))
            covered.extend(range(entry["frame_start"], entry["frame_end_exclusive"]))
        self.assertEqual(covered, list(range(240)))
        self.assertEqual(document["frame_count"], 240)


class Lab03Compiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(PACKET_PATH):
            raise unittest.SkipTest(f"no take packet at {PACKET_PATH}")
        with open(PACKET_PATH, encoding="utf-8") as file:
            text = file.read()
        packet, cls.scene_dict, sections = parse_packet(text)
        cls.scene = json.loads(resolved_scene_json(cls.scene_dict))
        cls.prompt = artistic_prompt(**sections)

    def camera(self):
        return {"schema": "spatialdirector.camera/1", "duration_s": 10, "aspect_ratio": "16:9",
                "shots": [
                    {"shot_id": "shot_01", "start_s": 0, "end_s": 1.5, "mode": "subject_relative",
                     "subject": {"char_id": "niza", "view": "frontal"},
                     "keyframes": [{"time_s": 0, "distance_m": 2.4,
                                    "vertical_angle_deg": 0, "fov_y_deg": 34},
                                   {"time_s": 1.5, "distance_m": 1.6,
                                    "vertical_angle_deg": 4, "fov_y_deg": 34}]},
                    {"shot_id": "shot_02", "start_s": 1.5, "end_s": 4, "mode": "subject_relative",
                     "subject": {"char_id": "chara", "view": "three_quarter", "side": "left"},
                     "keyframes": [{"time_s": 1.5, "distance_m": 2.2,
                                    "vertical_angle_deg": -3, "fov_y_deg": 38}]},
                    {"shot_id": "shot_03", "start_s": 4, "end_s": 10, "mode": "metric",
                     "keyframes": [{"time_s": 4, "position_m": [0.0, 1.6, 2.2],
                                    "look_at_m": [0.0, 1.2, -1.0], "fov_y_deg": 40}]},
                ]}

    def test_lab03_compiler_input(self):
        parsed, prompt = read_camera(storyboard(self.camera(), prompt=self.prompt))
        analysis = analyze_scene(self.scene, parsed, 10)
        spatial = spatial_text(analysis)
        text = compiler_input(prompt, analysis, spatial)
        scene_json = text.split("[SCENE JSON]", 1)[1].split("[/SCENE JSON]", 1)[0]
        self.assertEqual(json.loads(scene_json), self.scene)
        parsed_prompt, document, parsed_spatial = parsed_compiler(text)
        self.assertEqual(parsed_prompt, self.prompt)
        self.assertEqual(parsed_spatial, spatial)
        self.assertEqual(document["schema"], RENDERED_SCHEMA)
        self.assertEqual(document["duration_s"], 10)
        self.assertEqual(document["fps"], 24)
        self.assertEqual(document["frame_count"], 240)
        self.assertEqual([entry["frame_start"] for entry in document["shots"]], [0, 36, 96])
        self.assertEqual([entry["frame_end_exclusive"] for entry in document["shots"]], [36, 96, 240])
        self.assertTrue(all(entry["status"] == "rendered" for entry in document["shots"]))
        corrected = document["shots"][0]["keyframes"][0]
        self.assertEqual(corrected["position_m"], [-1.16, 1.58, -0.68])
        self.assertEqual(corrected["look_at_m"], [-1.16, 1.58, 1.0])
        self.assertLess(math.dist(corrected["position_m"], corrected["look_at_m"]), 2.0)
        self.assertEqual(document["shots"][1]["keyframes"][0]["position_m"], [2.754, 1.465, 0.554])
        proxies = {item["char_id"]: item for item in document["proxy_map"]}
        self.assertEqual(set(proxies), {"niza", "chara", "irma", "tair"})
        self.assertEqual(proxies["niza"]["picture_label"], "<Picture 1>")
        self.assertEqual(proxies["chara"]["picture_label"], "<Picture 2>")
        self.assertEqual(proxies["irma"]["picture_label"], "<Picture 3>")
        self.assertEqual(proxies["tair"]["picture_label"], "<Picture 4>")
        colors = character_colors(analysis["entities"])
        for char_id, (name, rgb) in colors.items():
            self.assertEqual(proxies[char_id]["color_name"], name)
            self.assertEqual(proxies[char_id]["rgb"], list(rgb))
        self.assertEqual(len({item["color_name"] for item in document["proxy_map"]}), 4)
        json.dumps(document)


if __name__ == "__main__":
    unittest.main()
