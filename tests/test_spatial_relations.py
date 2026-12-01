import json
import unittest

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera
from spatial_director.compiler import compiler_input
from spatial_director.composition import spatial_text
from spatial_director.projection import _camera_clear, _face_visible
from spatial_director.render import build_mesh


class SpatialRelations(unittest.TestCase):
    def test_map_and_unknown_data_are_preserved(self):
        opening = box("door", "Passage", (0, 0, 3), (1, 2, 0.2))
        unknown = {"id": "unknown", "name": "Desk", "description": "near the west wall"}
        doc = scene(objects=[unknown], openings=[opening])
        doc["extra"] = {"original": [1, 2]}
        camera = camera_doc([shot("s", 0, 1, static_camera((0, 1, 0), (0, 1, 4)))], duration=1)
        analysis, _ = analyze(doc, camera, 1)
        text = spatial_text(analysis)
        compiled = compiler_input("prompt", analysis, text)
        encoded = compiled.split("[SCENE JSON]", 1)[1].split("[/SCENE JSON]", 1)[0]
        self.assertEqual(json.loads(encoded), doc)
        self.assertIn('"description": "near the west wall"', text)
        self.assertIn('opening, non-obstacle', text)

    def test_opening_does_not_block_character_or_camera(self):
        opening = box("door", "Passage", (0, 0, 2), (3, 3, 1))
        doc = scene(openings=[opening], characters=[character("a", "A", (0, 0, 4))])
        camera = camera_doc([shot("s", 0, 1, static_camera((0, 1.5, 0), (0, 1.5, 4)))], duration=1)
        analysis, _ = analyze(doc, camera, 1)
        record = analysis["frames"][0]["entities"]["a"]
        self.assertTrue(record["visible"])
        self.assertEqual(record["blocked"], 0)
        passage = next(e for e in analysis["entities"] if e.kind == "opening")
        self.assertTrue(_camera_clear(passage.center, [passage]))
        self.assertTrue(_face_visible((0, 1, 0), {"eye": (0, 1, 4)}, [passage], "a"))
        self.assertEqual(len(build_mesh([passage]).triangles), 0)

    def test_character_direction_camera_and_frame_are_independent(self):
        objects = [box("behind_person", "Behind person", (0, 0, 3), (0.2, 1, 0.2)),
                   box("behind_camera", "Behind camera", (0, 0, -2), (0.2, 1, 0.2)),
                   box("outside", "Outside", (20, 0, 3), (0.2, 1, 0.2))]
        doc = scene(objects=objects, characters=[character("a", "A", (0, 0, 4), orientation_deg=0)])
        camera = camera_doc([shot("s", 0, 1, static_camera((0, 1, 0), (0, 1, 4)))], duration=1)
        analysis, _ = analyze(doc, camera, 1)
        lines = spatial_text(analysis).splitlines()
        person_line = next(line for line in lines if line.startswith("- Behind person:"))
        camera_line = next(line for line in lines if "not in frame: Behind camera:" in line)
        outside_line = next(line for line in lines if "not in frame: Outside:" in line)
        self.assertIn("in frame in 24/24", person_line)
        self.assertIn("behind A", person_line)
        self.assertIn("behind the camera in 24/24", camera_line)
        self.assertIn("outside the frame in 24/24", outside_line)

    def test_near_clip_is_not_reported_as_behind_camera(self):
        doc = scene(objects=[box("x", "Near", (0, 0.5, 0.03), (0.01, 0.1, 0.01))])
        camera = camera_doc([shot("s", 0, 1, static_camera((0, 1, 0), (0, 1, 4)))], duration=1)
        analysis, _ = analyze(doc, camera, 1)
        text = spatial_text(analysis)
        self.assertIn("inside the near clip in 24/24", text)
        self.assertNotIn("behind the camera", text)

    def test_moving_camera_reports_both_states(self):
        doc = scene(objects=[box("x", "X", (0, 0, 2), (0.2, 1, 0.2))])
        camera = camera_doc([shot("s", 0, 1, [keyframe(0, (0, 1, 0), (0, 1, 4)),
                                                 keyframe(0.5, (0, 1, 4), (0, 1, 8))])], duration=1)
        analysis, _ = analyze(doc, camera, 1)
        text = spatial_text(analysis)
        self.assertIn("in frame in", text)
        self.assertIn("behind the camera in", text)


if __name__ == "__main__":
    unittest.main()
