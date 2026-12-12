"""Tests of SpatialDirector Vision Director: labels, OFF behaviour, analysis and errors."""

import json
import os
import shutil
import tempfile
import unittest

import torch

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import library as store
from spatial_director.cinematic_keyframes import vision_director
from spatial_director.cinematic_keyframes.vision_director import VisionDirectorError


def response_text(analysis=True, bindings=True):
    parts = ["Chara works at the bench."]
    if analysis:
        parts.append("[KEYFRAME ANALYSIS]")
        parts.append(json.dumps({
            "schema": "spatialdirector.keyframe_analysis/1",
            "cards": [{
                "card_id": "K01",
                "description": "Chara in a close three-quarter view at the bench.",
                "characters": ["chara"],
                "identity_status": "identified",
                "shot_size": "MCU",
                "view_angle": "three-quarter",
                "foreground": [],
                "main_subjects": ["chara"],
                "environment": "laboratory",
                "expression": "concentrated",
            }],
        }))
        parts.append("[/KEYFRAME ANALYSIS]")
    if bindings:
        parts.append("[KEYFRAME BINDINGS]")
        parts.append(json.dumps({"schema": "spatialdirector.keyframe_bindings/1",
                                 "bindings": [{"shot_id": "shot_01", "card_id": "K01",
                                               "anchor": "shot_start", "reason": "fits"}]}))
        parts.append("[/KEYFRAME BINDINGS]")
    return "\n\n".join(parts)


class Recorder:
    def __init__(self, text=None):
        self.text = text or response_text()
        self.payload = None
        self.api_key = None

    def __call__(self, base_url, payload, api_key, timeout):
        self.payload = payload
        self.api_key = api_key
        return ({"choices": [{"message": {"content": self.text}, "finish_reason": "stop"}]}, [])


class DirectorTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_vision_director_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root
        self.manifest = store.add_images("G1", [
            {"filename": "a.png", "data": PNG},
            {"filename": "b.png", "data": PNG},
        ])
        self.scene = json.dumps({"characters": [
            {"char_id": "chara", "name": "Chara", "picture": 1},
        ]})

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def run_director(self, *, recorder=None, library=None, reference=None, **overrides):
        recorder = recorder or Recorder()
        arguments = dict(
            system_prompt="EXTERNAL DIRECTOR SKILL",
            keyframe_skill="EXTERNAL KEYFRAME SKILL",
            storyboard_input="Direct the lab scene.",
            scene_json=self.scene,
            shot_library_json=library if library is not None else json.dumps(self.manifest),
            reference_images=[reference if reference is not None else torch.zeros(1, 32, 48, 3)],
            provider="OpenAI Compatible / Local",
            base_url="http://localhost:1234/v1",
            model="qwen-vl",
            api_key="secret",
            temperature=0.5,
            top_p=0.8,
            top_k=10,
            max_tokens=2048,
            seed=3,
            thinking="AUTO",
            timeout=30,
            image_analysis_size="512 px",
            image_quality=90,
            chat=recorder,
        )
        arguments.update(overrides)
        return vision_director.direct(**arguments), recorder

    def image_parts(self, payload):
        content = payload["messages"][1]["content"]
        return [part for part in content if part.get("type") == "image_url"]

    def text_parts(self, payload):
        content = payload["messages"][1]["content"]
        return [part.get("text") for part in content if part.get("type") == "text"]


class ActiveGalleryTests(DirectorTestCase):
    def test_references_and_gallery_are_separate_numbering_systems(self):
        result, recorder = self.run_director()
        texts = self.text_parts(recorder.payload)
        self.assertIn("<Picture 1>", texts)
        self.assertIn("<Cinematic Keyframe K01>", texts)
        self.assertIn("<Cinematic Keyframe K02>", texts)
        self.assertNotIn("<Picture 2>", texts)
        self.assertEqual(len(self.image_parts(recorder.payload)), 3)
        # A label is placed immediately before its image.
        content = recorder.payload["messages"][1]["content"]
        for index, part in enumerate(content):
            if part.get("type") == "image_url":
                self.assertEqual(content[index - 1]["type"], "text")

    def test_both_external_skills_form_the_system_message(self):
        _, recorder = self.run_director()
        system = recorder.payload["messages"][0]["content"]
        self.assertEqual(system, "EXTERNAL DIRECTOR SKILL\n\nEXTERNAL KEYFRAME SKILL")
        self.assertEqual(recorder.payload["top_k"], 10)
        self.assertEqual(recorder.payload["seed"], 3)

    def test_the_analysis_is_stored_and_removed_from_the_storyboard(self):
        result, _ = self.run_director()
        self.assertNotIn("KEYFRAME ANALYSIS", result.storyboard_result)
        self.assertIn("[KEYFRAME BINDINGS]", result.storyboard_result)
        self.assertIn("KEYFRAME ANALYSIS", result.raw_response)
        snapshot = json.loads(result.shot_library_json)
        card = snapshot["cards"][0]
        self.assertEqual(card["analysis_status"], "COMPLETE")
        self.assertEqual(card["analysis"]["shot_size"], "MCU")
        self.assertEqual(card["description"],
                         "Chara in a close three-quarter view at the bench.")
        self.assertEqual(snapshot["analysis_revision"], 1)
        self.assertIn("Analysis entries stored: 1", result.diagnostics)
        self.assertNotIn("secret", result.diagnostics)

    def test_the_response_keeps_the_gallery_switch(self):
        result, _ = self.run_director()
        self.assertTrue(json.loads(result.shot_library_json)["enabled"])

    def test_a_missing_keyframe_skill_is_an_error_when_the_gallery_is_active(self):
        with self.assertRaises(VisionDirectorError) as caught:
            self.run_director(keyframe_skill="")
        self.assertIn("keyframe_skill is empty", str(caught.exception))

    def test_a_character_map_that_contradicts_the_references_is_an_error(self):
        scene = json.dumps({"characters": [{"char_id": "chara", "name": "Chara",
                                            "picture": 4}]})
        with self.assertRaises(VisionDirectorError) as caught:
            self.run_director(scene_json=scene)
        self.assertIn("contradicts", str(caught.exception))

    def test_a_missing_gallery_file_is_an_error_not_a_silent_drop(self):
        card = self.manifest["cards"][0]
        store.image_path("G1", card).unlink()
        with self.assertRaises(VisionDirectorError) as caught:
            self.run_director()
        self.assertIn("never skipped silently", str(caught.exception))

    def test_an_empty_system_prompt_is_an_error(self):
        with self.assertRaises(VisionDirectorError) as caught:
            self.run_director(system_prompt="")
        self.assertIn("no built-in directing prompt", str(caught.exception))


class OffGalleryTests(DirectorTestCase):
    def off_library(self):
        return json.dumps({**self.manifest, "enabled": False})

    def test_off_sends_no_gallery_image_and_no_keyframe_skill(self):
        result, recorder = self.run_director(library=self.off_library())
        texts = self.text_parts(recorder.payload)
        self.assertNotIn("<Cinematic Keyframe K01>", texts)
        self.assertEqual(len(self.image_parts(recorder.payload)), 1)
        self.assertEqual(recorder.payload["messages"][0]["content"], "EXTERNAL DIRECTOR SKILL")
        self.assertFalse(json.loads(result.shot_library_json)["enabled"])

    def test_off_still_directs_and_does_not_store_analysis(self):
        result, _ = self.run_director(library=self.off_library())
        self.assertNotIn("KEYFRAME ANALYSIS", result.storyboard_result)
        stored = store.load_manifest("G1")
        self.assertEqual([card["analysis_status"] for card in stored["cards"]],
                         ["PENDING", "PENDING"])
        self.assertEqual(stored["analysis_revision"], 0)
        self.assertTrue(any("inactive" in note for note in result.notes))

    def test_an_empty_gallery_behaves_like_off(self):
        empty = store.create_library("EMPTY")
        empty = {**empty, "present": True, "enabled": True}
        result, recorder = self.run_director(library=json.dumps(empty))
        self.assertEqual(self.text_parts(recorder.payload).count("<Picture 1>"), 1)
        self.assertFalse(any("<Cinematic Keyframe" in text
                             for text in self.text_parts(recorder.payload)))
        self.assertEqual(recorder.payload["messages"][0]["content"], "EXTERNAL DIRECTOR SKILL")

    def test_no_gallery_json_is_off(self):
        result, recorder = self.run_director(library="")
        self.assertFalse(any("<Cinematic Keyframe" in text
                             for text in self.text_parts(recorder.payload)))
        self.assertFalse(json.loads(result.shot_library_json)["enabled"])


if __name__ == "__main__":
    unittest.main()
