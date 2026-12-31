"""BLOODSHOT switch: OFF changes nothing, ON exchanges one checked request with the service."""
import io as bytes_io
import json
import socket
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

from scene_fixtures import box, camera_doc, character, scene, shot, static_camera, storyboard
from spatial_director.bloodshot import client
from spatial_director.camera import read_camera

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
        with Service() as service:
            client.post(service.address, self.request())
        path, sent = service.seen[0]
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
        with Service(500, json.dumps({"error": "no route"}).encode()) as service:
            with self.assertRaisesRegex(client.BloodshotError, "no route"):
                client.post(service.address, self.request())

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
        with Service() as service, self.assertRaises(KeyboardInterrupt):
            client.post(service.address, self.request(), check_cancel=cancel)

    def test_storyboard_keeps_its_text_and_takes_the_rendered_camera(self):
        text = client.merge_storyboard(STORYBOARD, CAMERA, 1.0)
        camera, prompt = read_camera(text)
        self.assertEqual(prompt, "A chase.")
        self.assertEqual([item["shot_id"] for item in camera.document["shots"]], ["b"])
        self.assertEqual(camera.document["character_actions"], CAMERA["character_actions"])
        self.assertEqual(client.merge_storyboard(STORYBOARD, None, 1.0), STORYBOARD)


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
        with Service() as service:
            text, data, info = nodes.SpatialDirectorBloodshotDirector.execute(
                STORYBOARD, SCENE, 1.0, True, service.address, "", 256, 144).args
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
