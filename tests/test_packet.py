"""Checks of the SpatialDirector Packet parsing and text against the LAB-03 packet SceneForge wrote.

Run from the custom node folder:
    python -m unittest discover -s tests
"""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spatial_director.packet import (PACKET_SCHEMA, SCENE_SCHEMA, PacketError, artistic_prompt, diagnostics,
                                     packet_duration, parse_packet, resolved_scene_json, spatial_brief,
                                     storyboard_input)

PACKET_PATH = os.environ.get("SPATIALDIRECTOR_TAKE_PACKET", r"J:\SceneForge\runtime\take-packet-lab03.txt")

# The staging agreed for LAB-03: picture, x, z, height, orientation for each character.
LAB03_CHARACTERS = {
    "niza": ("<Picture 1>", -1.16, 1, 1.68, 180),
    "chara": ("<Picture 2>", 1.2, -1, 1.68, 0),
    "irma": ("<Picture 3>", 1.2, 1, 1.7, 180),
    "tair": ("<Picture 4>", -1.2, -1, 1.86, 0),
}


def minimal_packet(scene=None, **fields):
    packet = {"schema": PACKET_SCHEMA, "project_id": "p", "scene_id": "s", "shot_id": "sh", "take_id": "t",
              "duration_s": 4, "resolved_spatial_scene": scene if scene is not None else {"schema": SCENE_SCHEMA}}
    packet.update(fields)
    return packet


def packet_text(packet, lock="A room.", take="A take."):
    return ("[SCENE LOCK]\n\n" + lock + "\n\n[TAKE PROMPT]\n\n" + take + "\n\n[TAKE PACKET JSON]\n\n"
            + json.dumps(packet, indent=2) + "\n\n[/TAKE PACKET JSON]\n")


class Lab03Packet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.path.isfile(PACKET_PATH):
            raise unittest.SkipTest(f"no take packet at {PACKET_PATH}")
        with open(PACKET_PATH, encoding="utf-8") as file:
            cls.text = file.read()
        cls.packet, cls.scene, cls.sections = parse_packet(cls.text)
        cls.prompt = artistic_prompt(**cls.sections)
        cls.brief = spatial_brief(cls.packet, cls.scene)
        cls.report = diagnostics(cls.packet, cls.scene, cls.sections)

    def test_prompt_is_the_artistic_text_verbatim(self):
        lock = self.text.split("[SCENE LOCK]", 1)[1].split("[TAKE PROMPT]", 1)[0].strip("\n")
        take = self.text.split("[TAKE PROMPT]", 1)[1].split("[TAKE PACKET JSON]", 1)[0].strip("\n")
        self.assertEqual(self.sections["lock"], lock)
        self.assertEqual(self.sections["take"], take)
        self.assertEqual(self.prompt, f"[SCENE LOCK]\n\n{lock}\n\n[TAKE PROMPT]\n\n{take}")
        self.assertNotIn("TAKE PACKET JSON", self.prompt)
        self.assertNotIn('"schema"', self.prompt)

    def test_scene_json_is_the_resolved_scene(self):
        scene = json.loads(resolved_scene_json(self.scene))
        self.assertEqual(scene, self.packet["resolved_spatial_scene"])
        self.assertEqual(scene["schema"], SCENE_SCHEMA)
        self.assertEqual(len(scene["geometry"]["objects"]), 16)
        self.assertEqual(len(scene["characters"]), 4)

    def test_characters_keep_coordinates_and_pictures(self):
        characters = {item["char_id"]: item for item in self.scene["characters"]}
        self.assertEqual(set(characters), set(LAB03_CHARACTERS))
        for char_id, (picture, x, z, height, orientation) in LAB03_CHARACTERS.items():
            item = characters[char_id]
            self.assertEqual(item["picture"], picture)
            self.assertEqual((item["position"]["x"], item["position"]["y"], item["position"]["z"]), (x, 0, z))
            self.assertEqual(item["base_y"], 0)
            self.assertEqual(item["height_m"], height)
            self.assertEqual(item["orientation_deg"], orientation)
            self.assertTrue(item["present_in_take"])

    def test_table_keeps_coordinates_and_size(self):
        table = next(item for item in self.scene["geometry"]["objects"]
                     if item["name"] == "Central research workstation")
        self.assertEqual((table["position"]["x"], table["position"]["y"], table["position"]["z"]), (0, 0, 0))
        self.assertEqual((table["size"]["x"], table["size"]["y"], table["size"]["z"]), (3.2, 0.95, 1.5))
        self.assertEqual((table["base_y"], table["top_y"], table["orientation_deg"]), (0, 0.95, 0))

    def test_duration(self):
        self.assertEqual(packet_duration(self.packet), 10.0)
        self.assertIn("duration_s: 10", self.report)

    def test_brief_holds_the_geometry(self):
        self.assertIn("schema: " + SCENE_SCHEMA, self.brief)
        self.assertIn("units: meters", self.brief)
        self.assertIn("facing: 0 = +z, 90 = +x, 180 = -z, 270 = -x", self.brief)
        self.assertIn("OBJECTS (16)", self.brief)
        self.assertIn("CHARACTERS (4)", self.brief)
        self.assertIn("MOVEMENT IN TAKE (0)", self.brief)
        for item in self.scene["geometry"]["objects"]:
            self.assertIn(item["id"], self.brief)
            self.assertIn(item["name"], self.brief)
        for char_id, (picture, x, z, height, orientation) in LAB03_CHARACTERS.items():
            self.assertIn(char_id, self.brief)
            self.assertIn(picture, self.brief)
            self.assertIn(f"position ({x:g}, 0, {z:g})", self.brief)
            self.assertIn(f"height_m {height:g}", self.brief)
            self.assertIn(f"orientation_deg {orientation}", self.brief)
        self.assertIn("eye_height_m 1.58", self.brief)
        self.assertNotIn('"sync"', self.brief)
        self.assertNotIn("storyboard_initial", self.brief)

    def test_diagnostics_report_the_packet(self):
        self.assertIn("take_packet_schema: " + PACKET_SCHEMA, self.report)
        self.assertIn("take_id: shot-14-t1", self.report)
        self.assertIn("frame_check: verified=true", self.report)
        self.assertIn("geometry: walls 0, openings 0, objects 16", self.report)
        self.assertIn("characters: 4 total, 4 present, 0 moving", self.report)
        self.assertIn("<Picture 1> Niza", self.report)
        self.assertIn("LIMITATIONS (0)\nnone", self.report)
        self.assertIn("walls: no wall primitives in the resolved scene.", self.report)
        self.assertIn("openings: no opening primitives in the resolved scene.", self.report)

    def test_limitations_are_shown(self):
        scene = dict(self.scene)
        scene["limitations"] = ["Персонаж niza: изменение дубля не применено."]
        report = diagnostics(self.packet, scene, self.sections)
        self.assertIn("LIMITATIONS (1)", report)
        self.assertIn("- Персонаж niza: изменение дубля не применено.", report)

    def test_crlf_paste_gives_the_same_result(self):
        packet, scene, sections = parse_packet(self.text.replace("\n", "\r\n"))
        self.assertEqual(sections, self.sections)
        self.assertEqual(artistic_prompt(**sections), self.prompt)
        self.assertEqual(scene, self.scene)

    def test_storyboard_input_keeps_prompt_and_brief(self):
        combined = storyboard_input(self.prompt, self.brief)
        self.assertEqual(combined, self.prompt + "\n\n[SPATIAL BRIEF]\n\n" + self.brief + "\n[/SPATIAL BRIEF]")
        self.assertTrue(combined.startswith("[SCENE LOCK]\n\n"))
        self.assertEqual(combined.count("[SPATIAL BRIEF]"), 1)
        self.assertTrue(combined.endswith("\n[/SPATIAL BRIEF]"))
        self.assertIn("\n\n[TAKE PROMPT]\n\n", combined)
        self.assertIn("\n\n[SPATIAL BRIEF]\n\nSPATIAL BRIEF\n", combined)
        self.assertIn(self.prompt, combined)
        self.assertIn(self.brief, combined)
        self.assertNotIn("TAKE PACKET JSON", combined)

    def test_storyboard_input_without_spatial_brief_keeps_prompt(self):
        self.assertEqual(storyboard_input("[SCENE LOCK]\n\nA room.", "SPATIAL BRIEF"),
                         "[SCENE LOCK]\n\nA room.\n\n[SPATIAL BRIEF]\n\nSPATIAL BRIEF\n[/SPATIAL BRIEF]")


class PacketErrors(unittest.TestCase):
    def test_empty_text(self):
        with self.assertRaises(PacketError) as caught:
            parse_packet("")
        self.assertIn("take_packet is empty", str(caught.exception))

    def test_missing_json_block(self):
        text = "[SCENE LOCK]\n\nA room.\n\n[TAKE PROMPT]\n\nA take.\n"
        with self.assertRaises(PacketError) as caught:
            parse_packet(text)
        self.assertIn("[TAKE PACKET JSON]", str(caught.exception))

    def test_unterminated_json_block(self):
        text = packet_text(minimal_packet()).split("[/TAKE PACKET JSON]")[0]
        with self.assertRaises(PacketError) as caught:
            parse_packet(text)
        self.assertIn("[TAKE PACKET JSON]", str(caught.exception))

    def test_broken_json(self):
        text = packet_text(minimal_packet()).replace('"schema": "sceneforge.take_packet/1",', '"schema": ,')
        with self.assertRaises(PacketError) as caught:
            parse_packet(text)
        self.assertIn("not valid JSON", str(caught.exception))
        self.assertIn("line", str(caught.exception))

    def test_missing_resolved_scene(self):
        packet = minimal_packet()
        del packet["resolved_spatial_scene"]
        with self.assertRaises(PacketError) as caught:
            parse_packet(packet_text(packet))
        self.assertIn("resolved_spatial_scene", str(caught.exception))


class OptionalParts(unittest.TestCase):
    def parse(self, packet):
        return parse_packet(packet_text(packet))

    def test_scene_without_geometry_characters_or_walls(self):
        packet, scene, sections = self.parse(minimal_packet())
        self.assertEqual(packet_duration(packet), 4.0)
        brief = spatial_brief(packet, scene)
        self.assertIn("WALLS (0)\n(none)", brief)
        self.assertIn("OPENINGS (0)\n(none)", brief)
        self.assertIn("OBJECTS (0)\n(none)", brief)
        self.assertIn("CHARACTERS (0)\n(none)", brief)
        report = diagnostics(packet, scene, sections)
        self.assertIn("walls: no wall primitives", report)
        self.assertIn("objects: no object primitives", report)
        self.assertIn("characters: none in the resolved scene.", report)

    def test_missing_duration(self):
        packet = minimal_packet()
        del packet["duration_s"]
        packet, scene, sections = self.parse(packet)
        self.assertEqual(packet_duration(packet), 0.0)
        self.assertIn("duration_s is missing", diagnostics(packet, scene, sections))

    def test_unknown_schema_is_reported_not_rejected(self):
        packet, scene, sections = self.parse(minimal_packet(schema="sceneforge.take_packet/2"))
        self.assertIn("take_packet schema is sceneforge.take_packet/2", diagnostics(packet, scene, sections))

    def test_missing_prompt_sections(self):
        packet = minimal_packet()
        text = "[TAKE PACKET JSON]\n\n" + json.dumps(packet) + "\n\n[/TAKE PACKET JSON]\n"
        packet, scene, sections = parse_packet(text)
        self.assertEqual(artistic_prompt(**sections), "")
        report = diagnostics(packet, scene, sections)
        self.assertIn("prompt: scene_lock missing; take_prompt missing", report)

    def test_walls_and_openings_are_carried(self):
        wall = {"id": "w1", "name": "North wall", "primitive_type": "wall", "position": {"x": 0, "y": 0, "z": 4},
                "size": {"x": 8, "y": 3, "z": 0.2}, "base_y": 0, "top_y": 3, "orientation_deg": 0}
        opening = {"id": "o1", "name": "Door", "primitive_type": "door", "position": {"x": 1, "y": 0, "z": 4},
                   "size": {"x": 1, "y": 2.2, "z": 0.2}, "base_y": 0, "top_y": 2.2, "orientation_deg": 0,
                   "wall_id": "w1"}
        scene = {"schema": SCENE_SCHEMA, "geometry": {"walls": [wall], "openings": [opening], "objects": []},
                 "characters": []}
        packet, scene, sections = self.parse(minimal_packet(scene))
        brief = spatial_brief(packet, scene)
        self.assertIn("WALLS (1)\nw1 | North wall", brief)
        self.assertIn("OPENINGS (1)\no1 | Door", brief)
        self.assertIn("wall_id w1", brief)
        self.assertIn("geometry: walls 1, openings 1, objects 0", diagnostics(packet, scene, sections))

    def test_movement_and_missing_eye_height(self):
        character = {"char_id": "niza", "name": "Niza", "picture": "<Picture 1>", "position": {"x": 0, "y": 0, "z": 1},
                     "size": {"x": 0.5, "y": 1.68, "z": 0.4}, "height_m": 1.68, "eye_height_m": None,
                     "orientation_deg": 180, "present_in_take": True, "moves_during_take": True}
        movement = {"char_id": "niza", "moved_position": True, "turned": False,
                    "state_start_resolved": {"position": {"x": 0, "y": 0, "z": 1}, "orientation_deg": 180},
                    "state_end_resolved": None, "resolution": "unresolved"}
        scene = {"schema": SCENE_SCHEMA, "geometry": {}, "characters": [character], "movement_in_take": [movement]}
        packet, scene, sections = self.parse(minimal_packet(scene))
        brief = spatial_brief(packet, scene)
        self.assertIn("MOVEMENT IN TAKE (1)", brief)
        self.assertIn("niza | moved_position true | turned false", brief)
        self.assertIn("end n/a", brief)
        self.assertIn("eye_height_m n/a", brief)
        report = diagnostics(packet, scene, sections)
        self.assertIn("eye height not set: niza.", report)
        self.assertIn("movement end position unresolved: niza.", report)


if __name__ == "__main__":
    unittest.main()
