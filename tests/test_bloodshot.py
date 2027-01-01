"""BLOODSHOT switch: OFF changes nothing, ON exchanges one checked request with the service."""
import io as bytes_io
import json
import math
import re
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
import cinema  # noqa: E402
import figure  # noqa: E402
import openings  # noqa: E402
import planner  # noqa: E402
import sculptor  # noqa: E402
import service  # noqa: E402
import survey  # noqa: E402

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
        shot = {"purpose": "", "subject": "ship", "with": "", "size": "wide", "end_size": "wide", "angle": "three_quarter_back",
                "side": "any", "height": "eye", "move": "follow"}
        return {"idea": "", "actors": [{**actor, **changes}], "events": [], "cuts": [], "shots": [shot]}

    def test_storyboard_shots_keep_their_ids_and_times(self):
        self.assertEqual([(s["shot_id"], s["start_s"], s["end_s"]) for s in self.take["shots"]], [("a", 0.0, 1.0)])
        self.assertEqual(self.take["shots"][0]["camera"], "shows the place, nobody is in the middle of the frame")

    def said(self, camera):
        """The storyboard camera of a one-second take in the words the language model reads."""
        document = camera_doc([{"shot_id": "a", "start_s": 0, "end_s": 1, **camera}], 1)
        scene = {**TAKE_SCENE, "characters": [*TAKE_SCENE["characters"],
                 {**TAKE_SCENE["characters"][0], "char_id": "other", "position": {"x": 20, "y": 10, "z": 0}}]}
        return service.read_take(client.build_request(storyboard(document, "x"), json.dumps(scene), 1.0, 256, 144))["shots"][0]["camera"]

    def test_the_storyboard_camera_becomes_words_without_numbers(self):
        keys = [{"time_s": 0, "position_m": [0, 13, -30], "look_at_m": [0, 11, 0], "fov_y_deg": 50},
                {"time_s": 1, "position_m": [0, 12, -12], "look_at_m": [0, 11, 0], "fov_y_deg": 40}]
        words = self.said({"mode": "metric", "keyframes": keys})
        for part in ("(ship)", "size wide", "end_size", "angle back", "height eye", "move push_in"):
            self.assertIn(part, words)
        self.assertIsNone(re.search(r"\d", words.split("(ship)")[1]))
        for view, side, angle in (("frontal", None, "front"), ("three_quarter", "left", "three_quarter, side left"), ("profile", "right", "side, side right"), ("back", None, "back")):
            keys = [{"time_s": 0, "distance_m": 15, "vertical_angle_deg": 10, "fov_y_deg": 50}]
            subject = {"char_id": "ship", "view": view, **({"side": side} if side else {})}
            self.assertIn("angle " + angle, self.said({"mode": "subject_relative", "subject": subject, "keyframes": keys}))
        words = self.said({"mode": "ots", "foreground_id": "other", "target_id": "ship", "side": "left"})
        for part in ("(other), with", "(ship), angle over_shoulder", "side left", "move still"):
            self.assertIn(part, words)

    def filmed(self, rows, props=(), **words):
        """(camera keys, field of view, notes) of one shot of a standing or walking man."""
        man = {"id": "man", "human": True, "center": rows[0][:3], "half": [0.3, 0.9, 0.2], "yaw": 0}
        other = {"id": "other", "human": True, "center": [0, 0.9, 3], "half": [0.3, 0.9, 0.2], "yaw": 180}
        actors = {"man": man, "other": other}
        take = {"fps": 24, "width": 1344, "height": 768, "space": False, "props": list(props)}
        secs = (len(rows) - 1) / 24
        shot = {"start": 0.0, "end": secs, "subject": 0, "words": cinema.read({"subject": "man", **words}, actors, {p["id"] for p in props})}
        plan = {"actors": [{"id": a["id"], "actor": a, "carrier": -1} for a in (man, other)], "gone": {}, "quiet": {}, "extra": [], "shots": [shot],
                "solids": [dict(solid, prop=n) for n, p in enumerate(props) for solid in p["solids"]]}
        motion = {"bodies": [rows, [[0, 0.9, 3, 0, 0, -1, 0, 1, 0]] * len(rows)]}
        notes = cinema.place(take, plan, motion, planner.sees, planner.inside)
        return shot["keys"], shot["fov"], notes

    def test_a_shot_size_decides_what_fills_the_frame(self):
        stands = [[0, 0.9, 0, 0, 0, 1, 0, 1, 0]] * 49
        for size, share in (("wide", 2.5), ("full", 1.28), ("medium", 0.64), ("close", 0.4)):
            keys, field, notes = self.filmed(stands, size=size, end_size=size, angle="side", move="still")
            span = 2 * math.dist(keys[0][1:4], keys[0][4:7]) * math.tan(math.radians(field) / 2)
            self.assertAlmostEqual(span / 1.8, share, delta=0.06 * share)
            self.assertEqual((keys[0][1:], notes), (keys[-1][1:], []))   # a tripod does not breathe

    def test_moving_in_is_slow_and_has_no_sudden_start(self):
        keys, _, _ = self.filmed([[0, 0.9, 0, 0, 0, 1, 0, 1, 0]] * 241, size="full", end_size="close", angle="front", move="push_in")
        steps = [math.dist(a[1:4], b[1:4]) / (b[0] - a[0]) for a, b in zip(keys, keys[1:])]
        self.assertLess(max(steps), 1.0)
        self.assertLess(max(abs(b - a) for a, b in zip([0, *steps], [*steps, 0])), 0.06)
        self.assertEqual(len({key[7] for key in keys}), 1)   # one lens, no zoom

    def test_a_camera_travels_with_a_runner_and_over_a_shoulder(self):
        runs = [[0, 0.9, n * 0.2, 0, 0, 1, 0, 1, 0] for n in range(49)]
        keys, _, _ = self.filmed(runs, size="full", end_size="full", angle="back", move="follow")
        gaps = [key[3] - 0.2 * 24 * key[0] for key in keys]
        self.assertLess(max(gaps), -2)
        self.assertLess(max(gaps) - min(gaps), 0.05)
        keys, _, _ = self.filmed([[0, 0.9, 0, 0, 0, 1, 0, 1, 0]] * 25, size="medium", angle="over_shoulder", side="right", **{"with": "other"})
        self.assertTrue(keys[0][1] < -0.3 and -1.2 < keys[0][3] < -0.5 and keys[0][6] == 3)

    def test_a_camera_does_not_stand_behind_a_wall(self):
        wall = {"id": "wall", "low": [1, 0, -4], "high": [1.2, 3, 4], "solids": [{"center": [1.1, 1.5, 0], "half": [0.1, 1.5, 4], "yaw": 0.0}]}
        for side in ("left", "right"):
            keys, _, notes = self.filmed([[0, 0.9, 0, 0, 0, 1, 0, 1, 0]] * 25, [wall], size="full", angle="side", side=side)
            self.assertLess(keys[0][1], 0.8)
            self.assertEqual(notes, [])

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
        self.assertTrue(cinema.covered([0, 0, -20], [0, 0, 0], [([1, 0, -19], 3)]))
        self.assertFalse(cinema.covered([0, 0, -20], [0, 0, 0], [([0, 0, 15], 3)]))

    def test_models_keep_the_size_and_the_place_of_the_map(self):
        parts = [{"shape": "arc", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1, "from_deg": 70, "to_deg": 290, "thickness": 0.2, "round": 0.8},
                 {"shape": "cylinder", "x": 0.5, "y": 0.2, "z": 0.5, "w": 0.9, "h": 0.4, "d": 0.9}]
        prop = {"id": "sofa", "name": "Sofa", "kind": "prop", "center": [5, 0.5, -3], "half": [1.2, 0.5, 0.8], "yaw": 90.0}
        for front in ("+z", "+x"):
            mesh = np.array(sculptor.mesh_of({"front": front, "parts": parts}, prop)["v"])
            self.assertTrue(np.allclose(mesh.max(axis=0), [5.8, 1, -1.8], atol=1e-3) and np.allclose(mesh.min(axis=0), [4.2, 0, -4.2], atol=1e-3))
        corner = {"shape": "outline", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1, "points": [[0, 0], [1, 0], [1, 0.4], [0.4, 0.4], [0.4, 1], [0, 1]]}
        lathe = {"shape": "lathe", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1, "points": [[1, 0], [0.3, 0.5], [1, 1]]}
        for shape in sculptor.SHAPES:
            part = {"outline": corner, "lathe": lathe}.get(shape) or dict(parts[0], shape=shape)
            points, triangles = sculptor.build([part], [2, 1, 1])
            if shape != "plant":
                self.assertGreater(sculptor._volume(points, triangles), 0, shape)
        self.assertIsNone(sculptor.checked({"seen": True, "parts": [dict(corner, points=[[0, 0], [1, 1], [1, 0], [0, 1]])]}))

    def test_a_set_is_modelled_once_and_plain_shapes_stay_without_it(self):
        dot = __import__("base64").b64encode(sculptor.png(bytes(64 * 36), 64, 36)).decode()
        self.take.update(photos=[["png", dot]], decor_seed=0)
        plain, asked = json.dumps(self.take["props"]), []

        def ask(messages, form):
            asked.append(messages)
            if "known" in form["properties"]:
                return json.dumps({"known": [], "extra": []})
            part = {"shape": "cylinder", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1}
            return json.dumps({"things": [{"id": key, "seen": True, "look": "", "same_as": "", "front": "+z", "glass": False, "parts": [part]}
                                          for key in form["properties"]["things"]["items"]["properties"]["id"]["enum"]]})

        with tempfile.TemporaryDirectory() as name:
            run = lambda take: sculptor.dress(take, take["photos"], take["decor_seed"], Path(name), ask, lambda meshes: "AA==", lambda text: None)
            self.assertIn("не нашёл, откуда снято", run(self.take)[1])
            self.assertEqual(len(asked), 3)   # the photograph, a model and one look at it
            self.assertEqual(asked[0][1]["content"][0]["type"], "image_url")
            made, self.take["props"] = self.take["props"], json.loads(plain)
            self.assertIn("из прошлого раза", run(self.take)[0])
            self.assertEqual((len(asked), self.take["props"][0]["mesh"]), (3, made[0]["mesh"]))
            self.take["decor_seed"] = 1
            run(self.take)
            self.assertEqual(len(asked), 6)

            class Blind:
                def write(self, *args):
                    raise service.ServiceError("картинки выключены")

            self.take.update(props=json.loads(plain), notes=[], decor_seed=2)
            service.dress(None, Blind(), self.take, Path(name), lambda text: None)
        self.assertEqual(json.dumps(self.take["props"]), plain)
        self.assertIn("картинки выключены", self.take["notes"][0])

    def test_doors_and_windows_are_holes_in_a_wall(self):
        for yaw, size in ((0.0, [5, 2, 0.1]), (90.0, [5, 2, 0.1]), (0.0, [0.1, 2, 5])):
            wall = {"id": "w", "kind": "wall", "solids": [{"shape": "box", "center": [1, 2, 3], "half": size, "yaw": yaw}], "mesh": {"v": [], "t": []}}
            door = {"center": [1, 1, 3], "half": [1, 1, 0.1] if (yaw == 0) == (size[0] == 5) else [0.1, 1, 1], "yaw": 0.0}
            far = {"center": [1, 1, 9], "half": [1, 1, 0.1], "yaw": 0.0} if door["half"][0] == 1 else {"center": [9, 1, 3], "half": [0.1, 1, 1], "yaw": 0.0}
            openings.carve({"props": [wall], "openings": [door, far]})
            across = (lambda a, y: [[1 + a, y, 2], [1 + a, y, 4]]) if door["half"][0] == 1 else (lambda a, y: [[0, y, 3 + a], [2, y, 3 + a]])
            open_to = lambda a, y: planner.sees(wall["solids"], *across(a, y))
            self.assertEqual([open_to(0, 1), open_to(0, 3), open_to(3, 1), open_to(-3, 1)], [True, False, False, False])
            self.assertEqual(len(wall["mesh"]["t"]), 12 * len(wall["solids"]))

    def test_a_photograph_tells_where_it_was_taken_and_where_things_stand(self):
        box = lambda x, z, w, h, d, kind="prop": {"kind": kind, "center": [x, h / 2, z], "half": [w / 2, h / 2, d / 2], "yaw": 0.0}
        things = {"a": box(-3, 1, 1, 1.3, 1, "human"), "b": box(0, 0, 0.6, 1.3, 0.6, "human"), "c": box(3, 1, 1, 0.8, 1), "d": box(1.5, 2, 1, 0.5, 1)}
        true = [3.0, 2.2, 7.0, math.radians(205), -0.2, 0.0]
        basis = survey.axes(true)

        def frame(item):
            places = [survey.seen_at(true, basis, p) for p in survey.corners(item)]
            return [min(p[0] for p in places), min(p[1] for p in places), max(p[0] for p in places), max(p[1] for p in places)]

        view, error, _ = survey.photographer({key: frame(item) for key, item in things.items()}, things, 2.2)
        self.assertLess(error, 0.01)
        self.assertLess(math.dist(view[:3], true[:3]), 0.3)
        sofa = box(0.5, -4, 2, 1, 1)
        item = {"name": "sofa", "look": "", "frame": frame(sofa), "stands": "floor", "base_visible": True, "width_m": 2.2, "height_m": 1, "depth_m": 1,
                "faces": "camera", "seat_of": "", "at": "", "behind": ""}
        found = survey.locate(item, view, 2.2, 0.0, {}, 0.0, 1)
        self.assertLess(math.dist(found["center"], sofa["center"]), 0.9)
        # A wall between the camera and that place keeps the thing in the room.
        wall = {"center": [0, 2, -2], "half": [20, 2, 0.1], "yaw": 0.0}
        survey.push(found, view, 0.0, [wall], 0.0)
        self.assertGreater(found["center"][2], -2)

    def test_a_long_bed_runs_along_its_wall_and_the_horizon_is_traced(self):
        import scenery, sculptor, survey
        view = [0.0, 1.6, 6.0, 3.14159, 0.0, 0.0]   # looks to the north
        basis, wall = survey.axes(view), {"id": "w", "kind": "wall", "center": [0, 1, 0], "half": [5, 1, 0.1], "yaw": 0.0}
        door = {"id": "d", "center": [2, 1, 0], "half": [0.6, 1, 0.1], "yaw": 0.0}
        chair = {"id": "c", "kind": "prop", "center": [-2, 0.5, 0.5], "half": [0.5, 0.5, 0.3], "yaw": 0.0}
        item = {"name": "клумба", "look": "bed", "along": "w", "beyond": False, "foot": [-1.1, 0.2, 1.1, 0.2], "base_m": 0.4, "depth_m": 1.0, "regular": False,
                "kinds": [{"look": "bush", "width_m": 1.0, "height_m": 1.0}], "replaces": []}
        row = scenery.stretch(item, view, basis, 2.2, 0.0, {"w": wall}, (0, 4), 0.0, [chair], [door])
        self.assertEqual(3, len(row["row"]["spans"]))   # free of the door and of the chair
        self.assertTrue(row["center"][2] > 0.1)          # on the side of the people
        self.assertAlmostEqual(5.0, row["half"][0], delta=0.1)
        self.assertTrue(scenery.assemble(row, [{"parts": [{"shape": "plant", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1}]}], sculptor.build))
        for x, _, z in row["mesh"]["v"]:
            self.assertFalse(1.5 < x < 2.5 and z > 0 and abs(x - 2) < 0.1)
        other = dict(json.loads(json.dumps(row)), id="x")
        self.assertEqual(1, len(scenery.join([row, other])))
        tower, hill = ({"name": name, "outline": line} for name, line in (("tower", [(0.1, 0.0), (0.1, -0.3), (0.2, -0.3), (0.2, 0.0)]), ("hill", [(-0.5, 0.0), (0.1, -0.1), (0.6, 0.0)])))
        near, far = scenery.distance([tower, hill], view, basis, 0.0, 20)
        self.assertEqual(["hill", "tower"], [near["name"], far["name"]])   # the lower one was seen, so it stands in front
        top = max((survey.seen_at(view, basis, p) for p in far["mesh"]["v"]), key=lambda p: -p[1])
        self.assertAlmostEqual(-0.3, top[1], delta=0.02)
        self.assertTrue(0.09 < top[0] < 0.21)

    def test_people_taken_for_each_other_are_told_apart_by_the_geometry(self):
        import survey
        def person(key, x, yaw):
            return {"id": key, "kind": "human", "human": True, "center": [x, 0.9, 6.0], "half": [0.25, 0.9, 0.25], "yaw": yaw, "ground": 0.0}
        table = {"id": "table", "kind": "prop", "center": [1.5, 0.3, 7.5], "half": [0.4, 0.3, 0.4], "yaw": 0.0}
        things = {"table": table, **{p["id"]: p for p in (person("west", -2.5, 90.0), person("middle", 0.0, 0.0), person("east", 2.5, -90.0))}}
        true = [-0.3, 1.8, 1.0, 0.05, -0.1, 0.1]   # from behind, to the south: east is on the left
        basis, frames = survey.axes(true), {}
        for key, item in things.items():
            places = [survey.seen_at(true, basis, p) for p in survey.corners(item)]
            frames[key] = [min(p[0] for p in places), min(p[1] for p in places), max(p[0] for p in places), max(p[1] for p in places)]
        frames["west"], frames["east"] = frames["east"], frames["west"]
        view, error, names = survey.photographer(frames, things, 1.78, 0.0, {"middle": "away"})
        self.assertEqual(("east", "west"), (names["west"], names["east"]))
        self.assertLess(math.dist(view[:3], true[:3]), 1.0)
        self.assertLess(error, 0.03)

    def test_furniture_among_the_characters_is_part_of_the_set(self):
        import sculptor
        rail = {"id": "rail", "name": "Railing", "kind": "object", "human": False, "center": [0, 0.5, 9], "half": [5, 0.5, 0.04], "yaw": 0.0,
                "right": [-1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, 1], "mesh": {"v": [], "t": []}}
        sculptor._put(rail, sculptor.checked({"glass": True, "parts": []}), [])
        self.assertTrue(rail["glass"] and rail["sculpted"] and len(rail["solids"]) > 3)
        self.assertAlmostEqual(5.0, max(p[0] for p in rail["mesh"]["v"]), delta=0.01)

    def test_where_nobody_runs_the_camera_of_the_storyboard_is_kept(self):
        keys = [{"time_s": 0, "position_m": [0, 1.7, -4], "look_at_m": [0, 1, 0], "fov_y_deg": 50}, {"time_s": 2, "position_m": [2, 1.2, 1], "look_at_m": [0, 1.2, 0], "fov_y_deg": 26}]
        raw = {"mode": "metric", "keyframes": keys}
        take = {"fps": 24, "duration_s": 2.0, "shots": [{"start_s": 0.0, "end_s": 2.0, "raw": raw}],
                "props": [{"id": "column", "photo": True, "far": False, "solids": [{"center": [0, 1, -2], "half": [0.3, 1, 0.3], "yaw": 0.0}]},
                          {"id": "sofa", "photo": True, "far": False, "solids": [{"center": [8, 1, -2], "half": [0.3, 1, 0.3], "yaw": 0.0}]}]}
        actor = {"moves": 0, "speed": 0.0, "smashes": [], "crash": None, "chase": -1, "fall": planner.NEVER, "gone": planner.NEVER, "actor": {"human": True}}
        plan = {"actors": [actor], "shots": [{}], "quiet": {}}
        path = cinema.keep_storyboard(take, plan, planner.sees, planner.inside)[0]
        self.assertEqual(49, len(path))
        for row, key in ((path[0], keys[0]), (path[-1], keys[-1])):
            for got, wanted in zip(row, [*key["position_m"], *key["look_at_m"], key["fov_y_deg"]]):
                self.assertAlmostEqual(wanted, got, delta=0.02)
        self.assertEqual({"column"}, set(plan["quiet"]))   # what a photograph added does not stand in front of the lens
        actor.update(moves=3, speed=6.0)
        self.assertEqual({}, cinema.keep_storyboard(take, plan, planner.sees, planner.inside))

    def test_glass_becomes_a_frame(self):
        model = sculptor.checked({"seen": True, "glass": True, "parts": [{"shape": "box", "x": 0.5, "y": 0.5, "z": 0.5, "w": 1, "h": 1, "d": 1}]})
        rail = {"id": "rail", "kind": "prop", "center": [0, 0.55, 9], "half": [6, 0.55, 0.04], "yaw": 0.0}
        sculptor._put(rail, model, [])
        self.assertTrue(rail["clear"])
        points = np.array(rail["mesh"]["v"])
        self.assertTrue(np.allclose(points.max(axis=0), [6, 1.1, 9.04], atol=1e-3))
        self.assertTrue(planner.sees(sculptor.solids_of(model, rail), [0.0, 0.6, 12], [0.0, 0.6, 5], grow=0.0))

    def test_somebody_at_seat_height_sits(self):
        man = {"human": True, "center": [0, 0.9, 0], "half": [0.25, 0.43, 0.25], "ground": 0.0}
        self.assertEqual({"ground": 0.0}, planner._seated(man))
        light, dark = figure.sitting(0.43, -0.43, -0.9)
        points = np.array(light[0] + dark[0])
        self.assertAlmostEqual(points[:, 1].min() + 0.9, 0.0, places=6)
        self.assertAlmostEqual(points[:, 1].max(), 0.43, delta=0.01)
        self.assertLess(points[:, 2].min(), -0.45)   # knees and feet reach forward, which is minus z here

    def test_face_and_back_of_a_mannequin_cannot_be_mixed_up(self):
        face, hair, chest, back = (np.array(mesh[0]) for mesh in figure.body(1.75))   # forward is minus z
        self.assertLess(face[:, 2].max(), 0.001)
        self.assertLess(hair[:, 2].min(), 0.0)           # the crown reaches over the forehead,
        self.assertGreater(hair[:, 2].max(), 0.05)       # the back of the head is all hair
        self.assertLess(face[:, 2].min(), hair[:, 2].min() - 0.015)   # the nose is what sticks out most
        self.assertLess(chest[:, 2].max(), 0.001)
        self.assertGreater(back[:, 2].min(), -0.001)
        for points, triangles in figure.body(1.0):
            corners = np.array(points)[np.array(triangles)]
            self.assertGreater(np.einsum("ij,ij->i", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])).sum(), 0)   # wound outwards

    def test_people_carry_the_colours_that_the_prompt_names(self):
        from spatial_director.render import character_palette
        from spatial_director.projection import scene_entities
        scene = TAKE_SCENE
        palette = character_palette(scene_entities(scene, []))
        key = next(iter(palette))
        frames = np.zeros((1, 2, 1, 3), np.uint8)
        frames[0, 0] = 204                  # a lit face ...
        frames[0, 1] = [[0, 8 + 4, 8 + 2]]  # ... of the set, of the first actor, and half of each
        grey, full, edge = client._coloured(frames, [key], scene)[0, 0].astype(float)
        self.assertEqual([204] * 3, grey.tolist())
        np.testing.assert_allclose(full, np.array(palette[key]) * 255, atol=1)
        np.testing.assert_allclose(edge, (grey + full) / 2, atol=1)
        actor = lambda key, human, moves: {"id": key, "moves": moves, "actor": {"human": human}}
        plan = {"actors": [actor("chair", False, 0), actor("man", True, 0), actor("ship", False, 1)]}
        self.assertEqual({"man": 1, "ship": 2}, planner.painted({"tint": True}, plan))
        self.assertEqual({}, planner.painted({}, plan))   # a node that does not ask gets plain grey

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
        self.assertEqual(host.seen[0][1]["photos"], [])
        self.assertEqual(nodes.SpatialDirectorBloodshotSwitch.check_lazy_status(data), [])
        frames = nodes.SpatialDirectorBloodshotSwitch.execute(data).args[0]
        self.assertEqual(tuple(frames.shape), (39, 144, 256, 3))
        self.assertEqual((float(frames[22].max()), float(frames[23].min()), float(frames[38].min())), (0.0, 1.0, 1.0))

    def test_photos_travel_small_and_in_order(self):
        import torch
        wide, tall = torch.zeros((1, 1200, 2112, 3)), torch.ones((1, 900, 300, 3))
        with Service() as host:
            nodes.SpatialDirectorBloodshotDirector.execute(STORYBOARD, SCENE, 1.0, True, host.address, "", 256, 144, 3, {"photo_0": wide, "photo_1": tall, "photo_2": None})
        request = host.seen[0][1]
        from PIL import Image
        sizes = [Image.open(bytes_io.BytesIO(__import__("base64").b64decode(data))).size for _, data in request["photos"]]
        self.assertEqual((sizes, request["decor_seed"]), ([(1024, 582), (300, 900)], 3))

    def test_switch_is_off_by_default(self):
        inputs = {item.id: item for item in nodes.SpatialDirectorBloodshotDirector.define_schema().inputs}
        self.assertFalse(inputs["bloodshot"].default)


if __name__ == "__main__":
    unittest.main()
