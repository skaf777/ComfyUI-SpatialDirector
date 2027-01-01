"""BLOODSHOT switch: OFF changes nothing, ON exchanges one checked request with the service."""
import io as bytes_io
import json
import math
import socket
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from scene_fixtures import box, camera_doc, character, scene, shot, static_camera, storyboard
from spatial_director.bloodshot import client
from spatial_director.camera import read_camera

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bloodshot_service"))
import planner  # noqa: E402
import service  # noqa: E402

try:
    from spatial_director.bloodshot import nodes
except ModuleNotFoundError:
    nodes = None

SCENE = json.dumps(scene(objects=[box("t", "Tower", (8, 0, 20), (10, 60, 10))],
                         characters=[character("hero", "Hero", (0, 0, 0))]))
STORYBOARD = storyboard(camera_doc([shot("a", 0, 1, static_camera((0, 2, -5), (0, 1, 0)))], 1), "A chase.")
CAMERA = {"shots": [shot("b", 0, 1, static_camera((3, 2, -6), (0, 1, 0)))],
          "character_actions": [{"char_id": "hero", "action": "move_to", "position_m": [0, 1], "start_s": 0, "end_s": 1}]}


def archive(frames, meta):
    buffer = bytes_io.BytesIO()
    np.savez(buffer, frames=frames, meta=np.frombuffer(json.dumps(meta).encode(), np.uint8))
    return buffer.getvalue()


def answer(count=24, height=144, width=256, **meta):
    frames = np.zeros((count, height, width, 3), np.uint8)
    frames[-1] = 255
    return archive(frames, {"schema": client.RESULT_SCHEMA, "camera": CAMERA, "notes": ["ok"], **meta})


class Service:
    """A local HTTP service that records requests and returns a prepared answer."""

    def __init__(self, status=200, body=None):
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                data = answer() if body is None else body
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self.server.server_port}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()


class ClientTests(unittest.TestCase):
    def request(self):
        return client.build_request(STORYBOARD, SCENE, 1.0, 256, 144, " hit the tower ")

    def test_request_carries_the_scene_and_the_wish(self):
        with Service() as host:
            client.post(host.address, self.request())
        path, sent = host.seen[0]
        self.assertEqual(path, "/previs")
        self.assertEqual(sent["schema"], client.REQUEST_SCHEMA)
        self.assertEqual(sent["scene"], json.loads(SCENE))
        self.assertEqual((sent["storyboard"], sent["action"], sent["fps"]), (STORYBOARD, "hit the tower", 24))

    def test_wrong_answers_are_refused(self):
        request = self.request()
        for data in (b"not an archive", answer(count=23), answer(width=240), answer(schema="other/1"),
                     answer(camera={"shots": []})):
            with self.assertRaises(client.BloodshotError):
                client.read_result(data, request)

    def test_service_error_text_reaches_the_person(self):
        with Service(500, json.dumps({"error": "no route"}).encode()) as host:
            with self.assertRaisesRegex(client.BloodshotError, "no route"):
                client.post(host.address, self.request())

    def test_missing_and_silent_server(self):
        with self.assertRaisesRegex(client.BloodshotError, "SERVER"):
            client.post("  ", self.request())
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        with self.assertRaisesRegex(client.BloodshotError, "не отвечает"):
            client.post(f"127.0.0.1:{port}", self.request(), timeout=5)

    def test_waiting_can_be_cancelled(self):
        def cancel():
            raise KeyboardInterrupt
        with Service() as host, self.assertRaises(KeyboardInterrupt):
            client.post(host.address, self.request(), check_cancel=cancel)

    def test_storyboard_keeps_its_text_and_takes_the_rendered_camera(self):
        text = client.merge_storyboard(STORYBOARD, CAMERA, 1.0)
        camera, prompt = read_camera(text)
        self.assertEqual(prompt, "A chase.")
        self.assertEqual([item["shot_id"] for item in camera.document["shots"]], ["b"])
        self.assertEqual(camera.document["character_actions"], CAMERA["character_actions"])
        self.assertEqual(client.merge_storyboard(STORYBOARD, None, 1.0), STORYBOARD)


TAKE_SCENE = {"scene_type": "SURFACE", "geometry": {"walls": [], "openings": [], "objects": [
    {"id": "tower", "name": "Tower", "primitive_type": "box", "position": {"x": 0, "y": 0, "z": 30},
     "size": {"x": 10, "y": 40, "z": 10}, "orientation_deg": 0}]},
    "characters": [{"char_id": "ship", "object_id": "o", "name": "Ship", "subject_type": "OBJECT",
                    "position": {"x": 0, "y": 10, "z": 0}, "size": {"x": 4, "y": 2, "z": 6}, "orientation_deg": 0,
                    "present_in_take": True}]}


class GeometryTests(unittest.TestCase):
    def test_geometry_is_wound_outwards_and_bodies_are_local(self):
        items = {item["id"]: item for item in client.scene_geometry(TAKE_SCENE)}
        for item in items.values():
            points, triangles = np.array(item["mesh"]["v"]), np.array(item["mesh"]["t"])
            a, b, c = (points[triangles[:, n]] for n in range(3))
            volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
            self.assertGreater(volume, 0, item["id"])
        self.assertEqual(items["tower"]["solids"][0]["shape"], "box")
        self.assertEqual(items["tower"]["solids"][0]["half"], [5, 20, 5])
        ship = np.array(items["ship"]["mesh"]["v"])
        self.assertTrue(np.allclose(ship.max(axis=0), [2, 1, 3]) and np.allclose(ship.min(axis=0), [-2, -1, -3]))


class ServiceTests(unittest.TestCase):
    """The parts of bloodshot_service that need neither the engine nor a language model."""

    def setUp(self):
        document = client.build_request(STORYBOARD, json.dumps(TAKE_SCENE), 1.0, 256, 144)
        self.take = service.read_take(json.loads(json.dumps(document)))

    def script(self, **changes):
        actor = {"id": "ship", "moves": "fly", "body": "ship", "speed_mps": 40, "turning": "sharp", "start_s": 0,
                 "already_moving": True, "route": [[0, 11, 60]], "chases": "", "ending": "stop", "crash_into": ""}
        shot = {"view": "follow", "subject": "ship", "look_at": "", "distance_m": 20, "height_m": 4, "fov_deg": 50,
                "orbit_deg_per_s": 0, "position": [0, 0, 0]}
        return {"idea": "", "actors": [{**actor, **changes}], "events": [], "cuts": [], "shots": [shot]}

    def test_storyboard_shots_keep_their_ids_and_times(self):
        self.assertEqual([(s["shot_id"], s["start_s"], s["end_s"]) for s in self.take["shots"]], [("a", 0.0, 1.0)])
        self.assertIn("at [0, 2, -5] looking at [0, 1, 0]", self.take["shots"][0]["camera"])

    def directed(self, camera, rows):
        """A take of one second whose only shot has this storyboard camera; the actor moves along `rows`."""
        document = camera_doc([{"shot_id": "a", "start_s": 0, "end_s": 1, **camera}], 1)
        scene = {**TAKE_SCENE, "characters": [*TAKE_SCENE["characters"],
                 {**TAKE_SCENE["characters"][0], "char_id": "other", "position": {"x": 20, "y": 10, "z": 0}}]}
        take = service.read_take(client.build_request(storyboard(document, "x"), json.dumps(scene), 1.0, 256, 144))
        plan = planner.build(take, self.script())
        notes = planner.follow_storyboard(take, plan, {"bodies": [rows, rows], "hits": []})
        return plan["shots"][0], notes

    def test_the_storyboard_camera_is_run_as_it_is(self):
        rows = [[0, 11, n * 0.2, 0, 0, 1, 0, 1, 0] for n in range(24)]
        keys = [{"time_s": 0, "position_m": [0, 13, -20], "look_at_m": [0, 11, 0], "fov_y_deg": 50},
                {"time_s": 1, "position_m": [4, 12, -15], "look_at_m": [0, 11, 5], "fov_y_deg": 40}]
        shot, notes = self.directed({"mode": "metric", "keyframes": keys}, rows)
        self.assertEqual((shot["view"], shot["aim"], notes), (3, True, []))
        self.assertEqual(shot["keys"][1], [1, 4, 12, -15, 0, 11, 5, 40])

    def test_a_storyboard_camera_that_loses_the_actor_gives_way(self):
        away = [{"time_s": 0, "position_m": [900, 13, -20], "look_at_m": [950, 11, 0], "fov_y_deg": 50}]
        shot, notes = self.directed({"mode": "metric", "keyframes": away}, [[0, 11, n, 0, 0, 1, 0, 1, 0] for n in range(24)])
        self.assertEqual((shot["name"], len(notes)), ("follow", 1))

    def test_a_subject_camera_stands_where_spatialdirector_puts_it(self):
        from spatial_director.projection import scene_entities, subject_camera_keyframe
        ship = scene_entities(TAKE_SCENE, [])[-1]
        rows = [[*ship.center, 0, 0, 1, 0, 1, 0]] * 24
        for view, side in (("frontal", None), ("three_quarter", "left"), ("profile", "right"), ("back", None)):
            subject = {"char_id": "ship", "view": view, "side": side}
            keys = [{"time_s": 0, "distance_m": 15, "vertical_angle_deg": 10, "fov_y_deg": 50}]
            shot, _ = self.directed({"mode": "subject_relative", "subject": subject, "keyframes": keys}, rows)
            key = type("Key", (), {"distance_m": 15, "vertical_angle_deg": 10})
            for a, b in zip(shot["keys"][0][1:4], subject_camera_keyframe(ship, subject, key)[0]):
                self.assertAlmostEqual(a, b, places=2)

    def test_a_close_view_of_a_face_is_not_a_lost_person(self):
        man = {"human": True, "center": [0, 0.9, 0], "half": [0.3, 0.9, 0.25]}
        plan = {"actors": [{"actor": man}]}
        motion = {"bodies": [[[0, 0.9, 0, 0, 0, 1, 0, 1, 0]] * 24]}
        keys = [[0, 0, 1.65, 1.7, 0, 1.65, 0, 24]]
        shot = {"start": 0, "end": 1, "subject": 0}
        self.assertEqual(planner._judge(keys, shot, {"fps": 24, "width": 16, "height": 9}, plan, motion, [])[:2], (1, 1))

    def test_people_turn_when_the_storyboard_says(self):
        man = {"char_id": "man", "object_id": "m", "name": "Man", "subject_type": "HUMAN", "posture": "standing", "eye_height_m": 1.15,
               "position": {"x": 40, "y": 0.45, "z": 0}, "size": {"x": 0.5, "y": 0.85, "z": 0.5}, "orientation_deg": 0, "present_in_take": True}
        document = camera_doc([shot("a", 0, 1, static_camera((40, 1, -5), (40, 1, 0)))], 1)
        document["character_actions"] = [{"char_id": "man", "action": "turn", "angle_deg": 90, "start_s": 0.1, "end_s": 0.9}]
        scene = {**TAKE_SCENE, "characters": [*TAKE_SCENE["characters"], man]}
        take = service.read_take(client.build_request(storyboard(document, "x"), json.dumps(scene), 1.0, 256, 144))
        script = self.script()
        script["events"] = [{"type": "face", "actor": "man", "target": "ship", "time_s": 0.5}]
        actor = planner.build(take, script)["actors"][1]
        self.assertGreater(actor["actor"]["half"][1], 0.8)   # standing in the take, though the map holds a sitting box
        faces = planner._faces(actor)
        self.assertEqual((faces[0], faces[1]), (1, 0.1))
        self.assertAlmostEqual(faces[2], 1040)

    def test_over_the_shoulder_keeps_its_people_and_side(self):
        shot, _ = self.directed({"mode": "ots", "foreground_id": "other", "target_id": "ship", "side": "left"}, [[0, 11, 0, 0, 0, 1, 0, 1, 0]] * 24)
        self.assertEqual((shot["view"], shot["subject"], shot["look"], shot["angle"]), (2, 1, 0, -1.0))

    def test_camera_height_counts_from_the_floor_or_from_a_craft(self):
        actor = {"moves": 3, "actor": {"human": True, "center": [0, 0.9, 0], "half": [0.3, 0.9, 0.3]}}
        self.assertAlmostEqual(0.9 * 1.45 + planner._height({"height_m": 1.5}, "follow", actor, 4, False), 1.5)
        self.assertEqual(planner._height({}, "follow", actor, 4, False), 0.0)
        craft = {"moves": 1, "actor": {"human": False, "center": [0, 30, 0], "half": [5, 1.5, 6]}}
        self.assertEqual(planner._height({"height_m": 8}, "follow", craft, 40, False), 8)

    def test_route_goes_around_a_tower_and_a_crash_goes_into_it(self):
        plan = planner.build(self.take, self.script())
        route = plan["actors"][0]["route"]
        self.assertGreater(len(route), 2)
        for a, b in zip(route, route[1:]):
            self.assertTrue(planner.sees(plan["solids"], a, b), (a, b))
        crash = planner.build(self.take, self.script(crash_into="tower"))["actors"][0]["route"]
        self.assertTrue(planner.inside(plan["solids"][0], crash[-1]))

    def test_a_crash_starts_the_explosions_it_causes(self):
        script = self.script(crash_into="tower")
        script["events"] = [{"type": "explode", "target": "tower", "time_s": 0.1, "after_crash_of": ""}]
        plan = planner.build(self.take, script)
        self.assertEqual(plan["gone"]["tower"], planner.NEVER)
        self.assertTrue(planner.link_events(plan, {"bodies": [[]], "hits": [{"actor": 0, "time": 0.6, "prop": 0, "wrecked": True}]}))
        self.assertEqual(plan["gone"]["tower"], 0.65)

    def test_a_sitter_who_walks_stands_up_and_keeps_what_is_in_the_pocket(self):
        person = {"char_id": "man", "object_id": "m", "name": "Man", "subject_type": "HUMAN", "eye_height_m": 1.15,
                  "position": {"x": 40, "y": 0.45, "z": 0}, "size": {"x": 0.5, "y": 0.85, "z": 0.5}, "orientation_deg": 0,
                  "present_in_take": True}
        pencil = {"char_id": "pencil", "object_id": "p", "name": "Pencil", "subject_type": "OBJECT",
                  "position": {"x": 40.1, "y": 1.0, "z": 0.05}, "size": {"x": 0.1, "y": 0.01, "z": 0.01}, "orientation_deg": 0,
                  "present_in_take": True}
        scene = {**TAKE_SCENE, "characters": [*TAKE_SCENE["characters"], person, pencil]}
        take = service.read_take(client.build_request("x", json.dumps(scene), 3.0, 256, 144))
        script = self.script()
        script["actors"] = [{"id": "man", "moves": "walk", "speed_mps": 1.4, "route": [[40, 0, 3]]}]
        script["events"] = [{"type": "reach", "actor": "man", "target": "tower", "time_s": 1}]
        man, item = planner.build(take, script)["actors"][1:]
        self.assertAlmostEqual(2 * man["actor"]["half"][1], 1.3 / 0.77, places=2)
        self.assertAlmostEqual(man["actor"]["center"][1], man["actor"]["half"][1], places=3)
        self.assertEqual((item["carrier"], item["moves"], man["carrier"], man["reach"][0]), (1, 0, -1, 1.0))
        for own, carrier in (({"moves": "walk", "chases": "man"}, 1), ({"moves": "fly", "route": [[42, 1, 3]]}, -1)):
            script["actors"] = [script["actors"][0], {"id": "pencil", **own}]
            self.assertEqual(planner.build(take, script)["actors"][2]["carrier"], carrier)
        script["actors"][0]["speed_mps"], script["events"] = "2.5", [{"type": "fall", "actor": "man", "target": "", "time_s": "2"}]
        man = planner.build(take, script)["actors"][1]
        self.assertEqual((man["speed"], man["fall"]), (2.5, 2.0))
        script["actors"][0]["moves"], script["events"] = "still", []
        self.assertAlmostEqual(planner.build(take, script)["actors"][1]["actor"]["half"][1], 0.425)

    def test_a_wall_breaks_where_the_actor_goes_through(self):
        wall = {"id": "wall", "name": "Wall", "primitive_type": "box", "position": {"x": 0, "y": 0, "z": 20},
                "size": {"x": 8, "y": 14, "z": 0.2}, "orientation_deg": 0}
        scene = {**TAKE_SCENE, "geometry": {"walls": [], "openings": [], "objects": [*TAKE_SCENE["geometry"]["objects"], wall]}}
        take = service.read_take(client.build_request("x", json.dumps(scene), 2.0, 256, 144))
        script = self.script(moves="drive", route=[[0, 0, 23]], smashes=["wall"])
        plan = planner.build(take, script)
        self.assertEqual(len(plan["actors"][0]["route"]), 2)   # straight through, not around
        track = [[0, 11, n * 0.5, 0, 0, 1, 0, 1, 0] for n in range(48)]
        self.assertTrue(planner.break_slabs(take, plan, {"bodies": [track], "hits": []}))
        self.assertAlmostEqual(plan["quiet"]["wall"], 34 / 24, places=2)
        hole = plan["extra"][0]
        for piece in plan["pieces"]:
            self.assertGreater(piece["v"][2], 0)
            self.assertAlmostEqual(abs(math.sin(piece["turn"])) if len(piece["mesh"]["v"]) > 8 else 1.0, 1.0)
        boxes = [dict(box) for box in hole["solids"]]
        self.assertTrue(planner.sees(boxes, [0, 11, 15], [0, 11, 25]))
        self.assertFalse(planner.sees(boxes, [3.8, 11, 15], [3.8, 11, 25]))
        with self.assertRaisesRegex(planner.PlanError, "too thick"):
            planner.build(take, self.script(smashes=["tower"]))
        with self.assertRaisesRegex(planner.PlanError, "does not meet"):
            planner.build(take, self.script(moves="drive", route=[[0, 0, 8]], smashes=["wall"]))

    def test_a_moving_camera_gives_way_to_another_actor(self):
        self.assertTrue(planner._covered([0, 0, -20], [0, 0, 0], [([1, 0, -19], 3)]))
        self.assertFalse(planner._covered([0, 0, -20], [0, 0, 0], [([0, 0, 15], 3)]))

    def test_impossible_scenarios_are_refused_with_a_reason(self):
        with self.assertRaisesRegex(planner.PlanError, "nobody"):
            planner.build(self.take, {**self.script(), "actors": [{"id": "nobody"}]})
        with self.assertRaisesRegex(planner.PlanError, "1 shots are required"):
            planner.build(self.take, {**self.script(), "shots": self.script()["shots"] * 2})

    def test_motion_becomes_a_readable_camera_block(self):
        plan = planner.build(self.take, self.script())
        lenses = [[0, 15, -20 + n, 0, 11, n, 50] for n in range(24)]
        bodies = [[[0, 11, n, math.sin(n / 20), 0, math.cos(n / 20), 0, 1, 0] for n in range(24)]]
        camera = planner.camera_document(self.take, plan, {"lenses": lenses, "bodies": bodies, "hits": []})
        keys = camera["object_tracks"][0]["keyframes"]
        self.assertEqual((keys[0]["time_s"], keys[0]["center_m"]), (0, [0, 11, 0]))
        self.assertAlmostEqual(keys[-1]["yaw_deg"], math.degrees(23 / 20), places=1)
        read_camera(client.merge_storyboard(STORYBOARD, camera, 1.0))

    def test_packed_answer_is_what_the_node_reads(self):
        with tempfile.TemporaryDirectory() as name:
            part = Path(name) / "part"
            part.write_bytes(bytes(range(256)) * (24 * 144))
            data = service.pack([part], (24, 144, 256), CAMERA, ["привет"])
        document = {"duration_s": 1.0, "fps": 24, "width": 256, "height": 144}
        frames, camera, notes = client.read_result(data, document)
        self.assertEqual((int(frames[0, 0, 3, 2]), notes, camera["shots"][0]["shot_id"]), (3, ["привет"], "b"))


@unittest.skipIf(nodes is None, "ComfyUI API is not available in this interpreter")
class NodeTests(unittest.TestCase):
    def test_off_changes_nothing_and_needs_no_server(self):
        text, data, _ = nodes.SpatialDirectorBloodshotDirector.execute(STORYBOARD, SCENE, 1.0).args
        self.assertIs(text, STORYBOARD)
        self.assertEqual(nodes.SpatialDirectorBloodshotSwitch.check_lazy_status(data), ["clay"])
        clay = object()
        self.assertIs(nodes.SpatialDirectorBloodshotSwitch.execute(data, clay).args[0], clay)
        with self.assertRaisesRegex(ValueError, "CLAY"):
            nodes.SpatialDirectorBloodshotSwitch.execute(data)

    def test_on_returns_aligned_frames_without_requesting_clay(self):
        with Service() as host:
            text, data, info = nodes.SpatialDirectorBloodshotDirector.execute(
                STORYBOARD, SCENE, 1.0, True, host.address, "", 256, 144).args
        self.assertIn('"shot_id": "b"', text)
        self.assertIn("ok", info)
        self.assertEqual(nodes.SpatialDirectorBloodshotSwitch.check_lazy_status(data), [])
        frames = nodes.SpatialDirectorBloodshotSwitch.execute(data).args[0]
        self.assertEqual(tuple(frames.shape), (39, 144, 256, 3))
        self.assertEqual((float(frames[22].max()), float(frames[23].min()), float(frames[38].min())), (0.0, 1.0, 1.0))

    def test_switch_is_off_by_default(self):
        inputs = {item.id: item for item in nodes.SpatialDirectorBloodshotDirector.define_schema().inputs}
        self.assertFalse(inputs["bloodshot"].default)


if __name__ == "__main__":
    unittest.main()
