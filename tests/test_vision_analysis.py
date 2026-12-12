"""Tests of the [KEYFRAME ANALYSIS] contract, validation, cache key and persistence."""

import json
import os
import shutil
import tempfile
import unittest

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import library as store
from spatial_director.cinematic_keyframes import vision_analysis as va


class CharacterMapTests(unittest.TestCase):
    def test_the_map_is_read_from_the_scene_document(self):
        scene = {"characters": [
            {"char_id": "chara", "name": "Chara", "picture": 1},
            {"char_id": "irma", "name": "Irma", "picture": "<Picture 2>"},
        ]}
        mapping, notes = va.character_map(json.dumps(scene))
        self.assertEqual(mapping["chara"], {"name": "Chara", "picture": 1})
        self.assertEqual(mapping["irma"]["picture"], 2)
        self.assertEqual(notes, [])

    def test_a_broken_scene_json_is_reported_not_guessed(self):
        mapping, notes = va.character_map("{not json")
        self.assertEqual(mapping, {})
        self.assertTrue(notes)


class BlockTests(unittest.TestCase):
    def test_the_block_is_found_parsed_and_removed(self):
        text = ("Story.\n\n[KEYFRAME ANALYSIS]\n"
                '{"schema": "spatialdirector.keyframe_analysis/1", "cards": []}\n'
                "[/KEYFRAME ANALYSIS]\n\n[CAMERA JSON]\n{}\n[/CAMERA JSON]")
        block = va.find_analysis_block(text)
        self.assertTrue(block.found)
        document, error = va.parse_analysis_block(block.json_text)
        self.assertEqual(error, "")
        self.assertEqual(document["cards"], [])
        clean = va.strip_analysis_block(text)
        self.assertNotIn("KEYFRAME ANALYSIS", clean)
        self.assertIn("[CAMERA JSON]", clean)
        self.assertTrue(clean.startswith("Story."))

    def test_fenced_json_is_accepted(self):
        document, error = va.parse_analysis_block(
            '```json\n{"schema": "spatialdirector.keyframe_analysis/1", "cards": []}\n```')
        self.assertEqual(error, "")
        self.assertEqual(document["cards"], [])

    def test_broken_json_is_reported(self):
        _, error = va.parse_analysis_block("{not json")
        self.assertIn("not valid JSON", error)

    def test_an_unclosed_block_is_removed_and_not_analysed(self):
        text = 'Story.\n\n[KEYFRAME ANALYSIS]\n{"schema": "spatialdirector.keyframe_analysis/1"}'
        clean = va.strip_analysis_block(text)
        self.assertNotIn("KEYFRAME ANALYSIS", clean)
        self.assertEqual(clean, "Story.")
        result = va.analyze_response(text, [], {})
        self.assertFalse(result.ok)
        self.assertIn("closing tag", result.errors[0])


class ValidationTests(unittest.TestCase):
    def cards(self):
        return [{"card_id": "id1", "code": "K01", "sha256": "a" * 64},
                {"card_id": "id2", "code": "K02", "sha256": "b" * 64}]

    def document(self, cards):
        return {"schema": va.ANALYSIS_SCHEMA, "cards": cards}

    def test_a_complete_analysis_is_accepted_and_has_an_unresolved_identity(self):
        result = va.validate_analysis(self.document([{
            "card_id": "K01", "description": "A close shot.",
            "characters": ["chara", "ghost"], "identity_status": "identified",
            "shot_size": "MCU", "view_angle": "three-quarter",
            "foreground": [], "main_subjects": ["chara"],
            "environment": "laboratory", "expression": "tense",
        }]), self.cards(), {"chara": {"name": "Chara", "picture": 1}})
        self.assertTrue(result.ok)
        self.assertEqual(len(result.entries), 1)
        analysis = result.entries[0]["analysis"]
        self.assertEqual(analysis["description"], "A close shot.")
        self.assertEqual(analysis["characters"], ["chara", "ghost"])
        self.assertEqual(analysis["identity_status"], "unresolved")
        self.assertEqual(analysis["unresolved_characters"], ["ghost"])
        self.assertTrue(any("ghost" in note for note in result.notes))

    def test_an_unknown_card_is_not_stored(self):
        result = va.validate_analysis(self.document([{"card_id": "K09", "description": "x"}]),
                                      self.cards(), {})
        self.assertEqual(result.entries, [])
        self.assertTrue(any("not in the sent gallery" in note for note in result.notes))

    def test_an_unknown_identity_in_foreground_or_main_subjects_is_unresolved(self):
        result = va.validate_analysis(self.document([{
            "card_id": "K01", "description": "x", "characters": ["chara"],
            "foreground": ["stranger"], "main_subjects": ["chara"],
        }]), self.cards(), {"chara": {"name": "Chara", "picture": 1}})
        analysis = result.entries[0]["analysis"]
        self.assertEqual(analysis["identity_status"], "unresolved")
        self.assertEqual(analysis["unresolved_characters"], ["stranger"])

    def test_a_repeated_card_is_stored_once(self):
        result = va.validate_analysis(self.document([
            {"card_id": "K01", "description": "one"},
            {"card_id": "K01", "description": "two"},
        ]), self.cards(), {})
        self.assertEqual(len(result.entries), 1)
        self.assertTrue(any("repeated" in note for note in result.notes))

    def test_an_image_hash_mismatch_is_not_stored(self):
        result = va.validate_analysis(self.document([{
            "card_id": "K01", "description": "x", "image_sha256": "f" * 64}]),
            self.cards(), {})
        self.assertEqual(result.entries, [])
        self.assertTrue(any("sha256" in note for note in result.notes))

    def test_a_wrong_schema_is_refused(self):
        document = {"schema": "other/1", "cards": []}
        result = va.validate_analysis(document, self.cards(), {})
        self.assertFalse(result.ok)
        self.assertIn("schema", result.errors[0])

    def test_the_cache_key_changes_when_one_input_changes(self):
        base = dict(image_sha256="a", reference_hashes=["r1"], character_mapping={"c": 1},
                    provider="DeepSeek", model="m", external_analysis_skill_hash="s",
                    image_analysis_size="1024 px", image_quality=90)
        first = va.analysis_cache_key(**base)
        self.assertNotEqual(first, va.analysis_cache_key(**{**base, "image_sha256": "b"}))
        self.assertNotEqual(first, va.analysis_cache_key(**{**base, "model": "other"}))
        self.assertNotEqual(first,
                            va.analysis_cache_key(**{**base, "external_analysis_skill_hash": "t"}))
        self.assertNotEqual(first, va.analysis_cache_key(**{**base, "reference_hashes": ["r2"]}))
        self.assertEqual(first, va.analysis_cache_key(**base))

    def test_an_absent_block_is_not_an_error(self):
        result = va.analyze_response("just a storyboard", self.cards(), {})
        self.assertTrue(result.ok)
        self.assertTrue(any("no [KEYFRAME ANALYSIS]" in note for note in result.notes))


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_vision_analysis_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root
        self.manifest = store.add_images("G1", [{"filename": "a.png", "data": PNG}])
        self.card = self.manifest["cards"][0]

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def test_persist_updates_the_card_and_the_analysis_revision(self):
        result = va.validate_analysis({"schema": va.ANALYSIS_SCHEMA, "cards": [{
            "card_id": "K01", "description": "An over-the-shoulder view.",
            "characters": [], "identity_status": "not_applicable"}]},
            [self.card], {})
        stored, notes, count = va.persist_analysis("G1", result.entries)
        self.assertEqual(count, 1)
        self.assertEqual(notes, [])
        self.assertEqual(stored["analysis_revision"], 1)
        self.assertEqual(stored["content_revision"], 1)
        self.assertEqual(stored["cards"][0]["analysis_status"], "COMPLETE")
        self.assertEqual(stored["cards"][0]["description"], "An over-the-shoulder view.")
        self.assertEqual(stored["cards"][0]["analysis"]["description"],
                         "An over-the-shoulder view.")

    def test_a_deleted_card_is_not_recreated(self):
        store.delete_cards("G1", [self.card["card_id"]])
        stored, notes, count = va.persist_analysis("G1", [{
            "card_id": self.card["card_id"], "image_sha256": self.card["sha256"],
            "analysis": {"description": "late"}, "description": "late", "cache_key": "k"}])
        self.assertEqual(count, 0)
        self.assertEqual(stored["cards"], [])
        self.assertTrue(any("removed" in note for note in notes))


if __name__ == "__main__":
    unittest.main()
