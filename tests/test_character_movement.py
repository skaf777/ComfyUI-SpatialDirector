"""Control tests for take-relative character movement.

Each test exercises the same public surface as SpatialDirector Render: a SCENE_JSON
document, a [CAMERA JSON] block and the analysis that the previs, ID buffers, compiler
and Debug Map consume.
"""
import json
import math
import os
import unittest

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera, storyboard
from spatial_director.character_motion import CharacterMotion, mannequin_radius
from spatial_director.compiler import compiler_input
from spatial_director.debug_map import debug_payload
from spatial_director.projection import FOV_TANGENT_SCALE, BARREL_DISTORTION, scene_entities
from spatial_director.render import render_frames
from spatial_director.render_context import RenderContext

PACKET_PATH = os.environ.get("SPATIALDIRECTOR_TAKE_PACKET", r"J:\SceneForge\runtime\take-packet-lab03.txt")


def moved(analysis, key):
    return [next(entity for entity in frame["scene_entities"] if entity.key == key).center
            for frame in analysis["frames"]]


def heading(analysis, key):
    return [math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360.0
            for entity in analysis["frames"][-1]["scene_entities"] if entity.key == key]


def sequence(*values):
    return list(values)


class MovementTests(unittest.TestCase):
    def test_move_through_free_space_is_smooth_and_complete(self):
        doc = scene(characters=[character("a", "A", (-2, 0, 0))])
        camera = camera_doc([shot("s", 0, 3, static_camera((0, 1.5, -5), (0, 1, 0), 55))], 3)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[0, 0],
                                            start_s=0, end_s=3)]
        analysis, _ = analyze(doc, camera, 3)
        result = analysis["character_motion"][0]
        self.assertEqual(result["status"], "completed")
        self.assertAlmostEqual(result["final_position_m"][0], 0.0, places=3)
        self.assertAlmostEqual(result["final_position_m"][2], 0.0, places=3)
        self.assertAlmostEqual(moved(analysis, "a")[-1][0], 0.0, places=2)
        self.assertAlmostEqual(heading(analysis, "a")[0], 90.0, places=1)
        steps = [math.dist(first, second) for first, second in zip(moved(analysis, "a"), moved(analysis, "a")[1:])]
        self.assertGreater(len(steps), 10)
        self.assertLess(max(steps), 0.15)
        self.assertEqual(result["clearance_gap_m"], 0.05)
        self.assertGreater(len(result["trajectory_m"]), 20)

    def test_table_detour_around_the_lab03_workstation(self):
        if not os.path.isfile(PACKET_PATH):
            self.skipTest("LAB-03 take packet unavailable")
        from spatial_director.camera import CAMERA_SCHEMA, read_camera
        from spatial_director.packet import parse_packet
        from spatial_director.projection import analyze_scene, read_scene
        with open(PACKET_PATH, encoding="utf-8") as file:
            _, scene_dict, _ = parse_packet(file.read())
        camera = {"schema": CAMERA_SCHEMA, "duration_s": 10, "aspect_ratio": "16:9",
                  "shots": [{"shot_id": "lab", "start_s": 0, "end_s": 5, "mode": "metric",
                             "keyframes": [{"time_s": 0, "position_m": [0.2, 1.72, -3.05],
                                            "look_at_m": [0, 1.2, 0], "fov_y_deg": 40}]}],
                  "character_actions": [{"char_id": "tair", "action": "move_to",
                                         "position_m": [1.4, -1.5], "start_s": 0, "end_s": 5}]}
        parsed, _ = read_camera(storyboard(camera))
        analysis = analyze_scene(read_scene(json.dumps(scene_dict)), parsed, 10.0)
        result = analysis["character_motion"][0]
        self.assertIn(result["status"], ("completed", "shortened"))
        table = next(entity for entity in analysis["entities"] if entity.name == "Central research workstation")
        self.assertGreater(result["path_length_m"], math.dist((-1.2, -1), (1.4, -1.5)))
        for point in result["path_m"]:
            clearance = max(abs(point[0] - table.center[0]) - table.half[0],
                            abs(point[1] - table.center[2]) - table.half[2])
            self.assertGreater(clearance, mannequin_radius(next(e for e in analysis["entities"] if e.key == "tair")))

    def test_wall_or_closed_room_uses_the_nearest_reachable_point(self):
        walls = [box("n", "north", (-2, 0, 1.1), (2.4, 2, 0.2)),
                 box("s", "south", (-2, 0, -1.1), (2.4, 2, 0.2)),
                 box("w", "west", (-3.1, 0, 0), (0.2, 2, 2.4)),
                 box("e", "east", (-0.9, 0, 0), (0.2, 2, 2.4))]
        doc = scene(walls=walls, characters=[character("a", "A", (-2, 0, 0))])
        camera = camera_doc([shot("s", 0, 3, static_camera((0, 1.5, -5), (0, 1, 0), 55))], 3)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[2, 0],
                                            start_s=0, end_s=3)]
        analysis, _ = analyze(doc, camera, 3)
        result = analysis["character_motion"][0]
        self.assertTrue(result["goal_adjusted"])
        self.assertIn(result["status"], ("completed", "adjusted", "shortened"))
        self.assertLess(result["final_position_m"][0], -1.0)

    def test_pinched_character_stays_in_place(self):
        walls = [box("l", "left", (-0.25, 0, 0), (0.2, 2, 2)),
                 box("r", "right", (0.25, 0, 0), (0.2, 2, 2))]
        doc = scene(walls=walls, characters=[character("a", "A", (0, 0, 0))])
        camera = camera_doc([shot("s", 0, 2, static_camera((0, 1.5, -4), (0, 1, 0), 55))], 2)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[0, 1.5],
                                            start_s=0, end_s=2)]
        analysis, _ = analyze(doc, camera, 2)
        result = analysis["character_motion"][0]
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(result["final_position_m"], result["initial_position_m"])
        self.assertIsNotNone(result["reason"])

    def test_nearest_reachable_goal_is_used(self):
        doc = scene(objects=[box("table", "table", (0, 0, 0), (1.2, 1, 1.2))],
                    characters=[character("a", "A", (-2, 0, 0))])
        camera = camera_doc([shot("s", 0, 4, static_camera((0, 1.5, -5), (0, 1, 0), 60))], 4)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[0, 0],
                                            start_s=0, end_s=3)]
        analysis, _ = analyze(doc, camera, 4)
        result = analysis["character_motion"][0]
        self.assertTrue(result["goal_adjusted"])
        self.assertIn(result["status"], ("completed", "adjusted"))
        self.assertGreater(math.dist(result["final_position_m"][::2], (0, 0)), 0.6)

    def test_approach_stops_at_the_requested_distance(self):
        doc = scene(characters=[character("a", "A", (-2, 0, 0)), character("b", "B", (1, 0, 0))])
        camera = camera_doc([shot("s", 0, 5, static_camera((0, 1.5, -5), (0, 1, 0), 60))], 5)
        camera["character_actions"] = [dict(char_id="a", action="approach", target_id="b",
                                            distance_m=1.0, start_s=0, end_s=5)]
        analysis, _ = analyze(doc, camera, 5)
        result = analysis["character_motion"][0]
        final = next(entity for entity in analysis["frames"][-1]["scene_entities"] if entity.key == "a")
        target = next(entity for entity in analysis["frames"][-1]["scene_entities"] if entity.key == "b")
        self.assertEqual(result["status"], "completed")
        self.assertAlmostEqual(math.hypot(final.center[0] - target.center[0],
                                          final.center[2] - target.center[2]), 1.0, places=2)
        self.assertAlmostEqual(math.degrees(math.atan2(final.forward[0], final.forward[2])) % 360, 90.0, places=1)

    def test_approach_to_a_static_object(self):
        doc = scene(objects=[box("console", "Console", (1, 0, 0), (0.6, 1, 0.6))],
                    characters=[character("a", "A", (-2, 0, 0))])
        camera = camera_doc([shot("s", 0, 5, static_camera((0, 1.5, -5), (0, 1, 0), 60))], 5)
        camera["character_actions"] = [dict(char_id="a", action="approach", target_id="console",
                                            distance_m=0.9, start_s=0, end_s=5)]
        analysis, _ = analyze(doc, camera, 5)
        result = analysis["character_motion"][0]
        self.assertIn(result["status"], ("completed", "adjusted"))
        self.assertGreater(result["covered_distance_m"], 0.5)

    def test_simultaneous_moves_keep_their_distance(self):
        doc = scene(characters=[character("a", "A", (-2, 0, -1)), character("b", "B", (0, 0, 1))])
        actions = [dict(char_id="a", action="move_to", position_m=[-1, 1.5], start_s=0, end_s=3),
                   dict(char_id="b", action="move_to", position_m=[1, -1.5], start_s=0, end_s=3)]
        camera = camera_doc([shot("s", 0, 3, static_camera((0, 1.5, -6), (0, 1, 0), 60))], 3)
        camera["character_actions"] = actions
        analysis, _ = analyze(doc, camera, 3)
        self.assertTrue(all(result["status"] != "blocked" for result in analysis["character_motion"]))
        motion = CharacterMotion(scene_entities(doc, []), actions, 3)
        radii = motion.radii
        for index in range(96 * 3 + 1):
            entities = {entity.key: entity for entity in motion.entities_at(index / 96.0)}
            distance = math.dist(entities["a"].center[::2], entities["b"].center[::2])
            self.assertGreaterEqual(distance, radii["a"] + radii["b"] - 1e-6)

    def test_static_camera_stays_static_while_a_character_passes(self):
        doc = scene(characters=[character("a", "A", (-2.5, 0, 0))])
        camera = camera_doc([shot("s", 0, 3, static_camera((0, 1.5, -6), (0, 1, 0), 60))], 3)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[2.5, 0],
                                            start_s=0, end_s=3)]
        analysis, _ = analyze(doc, camera, 3)
        self.assertEqual(analysis["placement"]["s"]["status"], "ok")
        self.assertEqual(len({frame["position"] for frame in analysis["frames"]}), 1)
        states = [frame["entities"]["a"]["state"] for frame in analysis["frames"]]
        self.assertIn("visible", states)
        self.assertGreater(len({frame["entities"]["a"]["bbox"][0] for frame in analysis["frames"]}), 10)

    def test_subject_camera_follows_a_moving_subject(self):
        doc = scene(characters=[character("a", "A", (-2, 0, 0))])
        camera = camera_doc([{"shot_id": "follow", "start_s": 0, "end_s": 3, "mode": "subject_relative",
                              "subject": {"char_id": "a", "view": "frontal"},
                              "keyframes": [{"time_s": 0, "distance_m": 3.0, "vertical_angle_deg": 0,
                                             "fov_y_deg": 50}]}], 3)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[0, 0],
                                            start_s=0, end_s=3)]
        analysis, _ = analyze(doc, camera, 3)
        shot = analysis["shots"][0]["shot"]
        self.assertTrue(analysis["placement"]["follow"]["follow"])
        self.assertGreater(len(shot.keyframes), 10)
        positions = [key.position_m for key in shot.keyframes]
        self.assertGreater(max(position[0] for position in positions) - min(position[0] for position in positions), 1.0)
        self.assertTrue(all(frame["entities"]["a"]["visible"] for frame in analysis["frames"]))

    def test_character_enters_and_leaves_a_static_frame(self):
        doc = scene(characters=[character("a", "A", (-3, 0, 0))])
        camera = camera_doc([shot("s", 0, 6, static_camera((0, 1.5, -4), (0, 1, 0), 20))], 6)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[3, 0],
                                            start_s=0, end_s=6)]
        analysis, _ = analyze(doc, camera, 6)
        states = [frame["entities"]["a"]["state"] for frame in analysis["frames"]]
        self.assertIn("outside", states)
        self.assertIn("visible", states)
        first_visible = states.index("visible")
        self.assertGreater(first_visible, 0)
        self.assertIn("outside", states[first_visible:])

    def test_turn_and_optical_projection_still_work(self):
        self.assertGreater(FOV_TANGENT_SCALE, 1.0)
        self.assertGreater(BARREL_DISTORTION, 0.0)
        doc = scene(characters=[character("a", "A", (0, 0, 3))])
        camera = camera_doc([shot("s", 0, 1, static_camera((0, 1.5, -1), (0, 1.2, 3), 50))], 1)
        camera["character_actions"] = [dict(char_id="a", action="turn", angle_deg=90, start_s=0, end_s=.5)]
        analysis, _ = analyze(doc, camera, 1)
        self.assertEqual(analysis["character_motion"][0]["status"], "completed")
        self.assertAlmostEqual(heading(analysis, "a")[0], 90.0, places=1)
        context = RenderContext(analysis, workers=1)
        first = context.buffers(analysis["frames"][0])[0].copy()
        last = context.buffers(analysis["frames"][-1])[0].copy()
        self.assertFalse((first == last).all())
        images = render_frames(analysis, width=96, height=54, context=context).numpy()
        self.assertFalse((images[0] == images[-1]).all())

    def test_dynamic_ots_follows_the_foreground(self):
        doc = scene(characters=[character("fg", "FG", (0, 0, 0), orientation_deg=0),
                                character("tg", "TG", (0, 0, 2.5), orientation_deg=180)])
        camera = camera_doc([{"shot_id": "ots", "start_s": 0, "end_s": 2, "mode": "ots",
                              "foreground_id": "fg", "target_id": "tg", "side": "auto",
                              "framing": "medium_closeup", "movement": "static"}], 2)
        camera["character_actions"] = [dict(char_id="fg", action="move_to", position_m=[0, 0.8],
                                            start_s=0, end_s=2)]
        analysis, _ = analyze(doc, camera, 2)
        record = analysis["placement"]["ots"]
        self.assertEqual(record["status"], "ok")
        self.assertEqual(record["movement"], "follow")
        self.assertGreater(len(analysis["shots"][0]["shot"].keyframes), 1)
        self.assertGreater(len({frame["position"][2] for frame in analysis["frames"]}), 2)

    def test_camera_never_intersects_a_moving_character(self):
        doc = scene(characters=[character("a", "A", (-2, 0, 0))])
        camera = camera_doc([shot("s", 0, 3, static_camera((0, 1.5, 0), (0, 1, 4), 60))], 3)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[2, 0],
                                            start_s=0, end_s=3)]
        analysis, _ = analyze(doc, camera, 3)
        self.assertEqual(analysis["placement"]["s"]["status"], "corrected")
        top = max(entity.center[1] + entity.half[1]
                  for frame in analysis["frames"] for entity in frame["scene_entities"] if entity.is_character)
        for frame in analysis["frames"]:
            self.assertGreater(frame["position"][1], top - 1e-6)

    def test_motion_invalidates_rendered_buffers(self):
        doc = scene(characters=[character("a", "A", (-1.5, 0, 0))])
        camera = camera_doc([shot("s", 0, 2, static_camera((0, 1.5, -3), (0, 1, 0), 50))], 2)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[1.5, 0],
                                            start_s=0, end_s=2)]
        analysis, _ = analyze(doc, camera, 2)
        context = RenderContext(analysis, workers=1)
        first = context.buffers(analysis["frames"][0])[0].copy()
        last = context.buffers(analysis["frames"][-1])[0].copy()
        self.assertFalse((first == last).all())

    def test_static_workflow_is_unchanged_without_actions(self):
        doc = scene(objects=[box("table", "table", (0, 0, 0), (1, 1, 1))],
                    characters=[character("a", "A", (0, 0, 2))])
        camera = camera_doc([shot("s", 0, 1, static_camera((0, 1.5, -2), (0, 1, 1), 50))], 1)
        analysis, _ = analyze(doc, camera, 1)
        self.assertEqual(analysis["character_motion"], [])
        self.assertNotIn("scene_entities", analysis["frames"][0])
        self.assertNotIn("character_signature", analysis["frames"][0])
        payload = debug_payload(analysis, "")
        self.assertEqual(payload["character_states"], [])
        self.assertEqual(payload["character_trajectories"], {})
        text = compiler_input("prompt", analysis, "spatial")
        self.assertNotIn("[RENDERED CHARACTER MOTION JSON]", text)

    def test_motion_records_are_carried_into_compiler_and_debug(self):
        doc = scene(characters=[character("a", "A", (-1, 0, 0))])
        camera = camera_doc([shot("s", 0, 2, static_camera((0, 1.5, -3), (0, 1, 0), 50))], 2)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[0.5, 0],
                                            start_s=0, end_s=2)]
        analysis, prompt = analyze(doc, camera, 2)
        context = RenderContext(analysis, workers=1)
        text = compiler_input(prompt, analysis, "spatial", context)
        start = text.index("[RENDERED CHARACTER MOTION JSON]") + len("[RENDERED CHARACTER MOTION JSON]")
        end = text.index("[/RENDERED CHARACTER MOTION JSON]")
        block = json.loads(text[start:end])
        self.assertEqual(block[0]["status"], "completed")
        self.assertTrue(block[0]["trajectory_m"])
        self.assertEqual(block[0]["final_position_m"], [0.5, block[0]["final_position_m"][1], 0.0])
        payload = debug_payload(analysis, "")
        self.assertEqual(len(payload["character_states"]), analysis["frame_count"])
        self.assertIn("a", payload["character_trajectories"])
        self.assertAlmostEqual(payload["character_states"][-1]["a"]["position_m"][0], 0.5, places=2)


class ContractTests(unittest.TestCase):
    def camera(self, actions, duration=1):
        camera = camera_doc([shot("s", 0, duration, static_camera((0, 1.5, -4), (0, 1, 0), 50))], duration)
        camera["character_actions"] = actions
        return camera

    def test_unknown_action_and_overlap_are_rejected(self):
        doc = scene(characters=[character("a", "A", (0, 0, 0))])
        with self.assertRaises(ValueError):
            analyze(doc, self.camera([dict(char_id="a", action="teleport", start_s=0, end_s=1)]), 1)
        with self.assertRaises(ValueError):
            analyze(doc, self.camera([dict(char_id="a", action="turn", angle_deg=90, start_s=0, end_s=.6),
                                      dict(char_id="a", action="turn", angle_deg=180, start_s=.5, end_s=1)]), 1)
        with self.assertRaises(ValueError):
            analyze(doc, self.camera([dict(char_id="a", action="move_to", position_m=[0], start_s=0, end_s=1)]), 1)
        with self.assertRaises(ValueError):
            analyze(doc, self.camera([dict(char_id="a", action="approach", target_id="a",
                                           distance_m=1, start_s=0, end_s=1)]), 1)
        with self.assertRaises(ValueError):
            analyze(doc, self.camera([dict(char_id="a", action="approach", target_id="a",
                                           distance_m=-1, start_s=0, end_s=1)]), 1)

    def test_turn_then_move_then_face_target(self):
        doc = scene(characters=[character("a", "A", (-2, 0, 0)), character("b", "B", (2, 0, 0))])
        camera = camera_doc([shot("s", 0, 4, static_camera((0, 1.5, -6), (0, 1, 0), 60))], 4)
        camera["character_actions"] = [
            dict(char_id="a", action="turn", angle_deg=90, start_s=0, end_s=.5),
            dict(char_id="a", action="move_to", position_m=[0, 0], start_s=.5, end_s=3.5),
            dict(char_id="a", action="face_target", target_id="b", start_s=3.5, end_s=4)]
        analysis, _ = analyze(doc, camera, 4)
        results = analysis["character_motion"]
        self.assertEqual([result["status"] for result in results], ["completed", "completed", "completed"])
        self.assertAlmostEqual(results[0]["final_orientation_deg"], 90.0, places=1)
        self.assertAlmostEqual(results[1]["final_orientation_deg"], 90.0, places=1)
        self.assertAlmostEqual(results[2]["final_orientation_deg"], 90.0, places=1)
        self.assertAlmostEqual(results[2]["final_position_m"][0], 0.0, places=2)

    def test_three_dimensional_position_and_short_approach(self):
        doc = scene(characters=[character("a", "A", (-1, 0, 0))])
        camera = camera_doc([shot("s", 0, 2, static_camera((0, 1.5, -5), (0, 1, 0), 60))], 2)
        camera["character_actions"] = [
            dict(char_id="a", action="move_to", position_m=[-0.5, 0.4, 0], start_s=0, end_s=2)]
        analysis, _ = analyze(doc, camera, 2)
        self.assertEqual(analysis["character_motion"][0]["status"], "completed")
        self.assertAlmostEqual(analysis["character_motion"][0]["final_position_m"][0], -0.5, places=2)
        doc = scene(characters=[character("a", "A", (-1, 0, 0)), character("b", "B", (2, 0, 0))])
        camera["character_actions"] = [dict(char_id="a", action="approach", target_id="b", distance_m=4.0,
                                            start_s=0, end_s=2)]
        analysis, _ = analyze(doc, camera, 2)
        self.assertEqual(analysis["character_motion"][0]["status"], "completed")
        self.assertAlmostEqual(analysis["character_motion"][0]["covered_distance_m"], 0.0, places=3)

    def test_motion_is_continuous_across_a_shot_cut(self):
        doc = scene(characters=[character("a", "A", (-1, 0, 0))])
        camera = camera_doc([shot("a", 0, 1, static_camera((0, 1.5, -4), (0, 1, 0), 50)),
                             shot("b", 1, 2, static_camera((0, 1.5, -4), (0, 1, 0), 50))], 2)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[1, 0],
                                            start_s=0, end_s=2)]
        analysis, _ = analyze(doc, camera, 2)
        before = analysis["frames"][23]["scene_entities"][0].center
        after = analysis["frames"][24]["scene_entities"][0].center
        self.assertLess(math.dist(before, after), 0.1)
        self.assertEqual(analysis["frames"][23]["shot_id"], "a")
        self.assertEqual(analysis["frames"][24]["shot_id"], "b")

    def test_static_buffer_cache_preserves_exact_composition(self):
        from spatial_director.rendered_composition import IsolatedMaskCache
        doc = scene(objects=[box("table", "table", (0, 0, 0), (1.0, 1, 1.0)),
                             box("console", "Console", (2.5, 0, 1.5), (0.6, 1.2, 0.6))],
                    characters=[character("a", "A", (0.5, 0, 2.5)), character("b", "B", (-2, 0, 0.5))])
        camera = camera_doc([shot("s", 0, 1.5, static_camera((0, 1.5, -4), (0, 1, 0), 50))], 1.5)
        camera["character_actions"] = [dict(char_id="a", action="move_to", position_m=[-1.5, 1.5],
                                            start_s=0, end_s=1.5),
                                       dict(char_id="b", action="move_to", position_m=[1.5, -1.0],
                                            start_s=0, end_s=1.5)]
        analysis, prompt = analyze(doc, camera, 1.5)
        cached = compiler_input(prompt, analysis, "spatial")
        original = IsolatedMaskCache.get
        IsolatedMaskCache.get = lambda self, pose_key, key, compute: compute()
        try:
            uncached = compiler_input(prompt, analysis, "spatial")
        finally:
            IsolatedMaskCache.get = original
        self.assertEqual(cached, uncached)


if __name__ == "__main__":
    unittest.main()
