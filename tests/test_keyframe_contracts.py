"""Tests of the keyframe contracts and the compact catalog."""

import json
import re
import unittest

from keyframe_fixtures import card, library_document
from spatial_director.cinematic_keyframes import contracts
from spatial_director.cinematic_keyframes.catalog import (append_catalog, catalog_text,
                                                          available_codes)


class BlockTests(unittest.TestCase):
    def test_a_block_is_found_and_its_json_extracted(self):
        text = "art\n\n[KEYFRAME BINDINGS]\n{\"bindings\": []}\n[/KEYFRAME BINDINGS]"
        block = contracts.find_block(text)
        self.assertTrue(block.found)
        self.assertEqual(json.loads(block.json_text), {"bindings": []})

    def test_no_block_is_not_an_error(self):
        block = contracts.find_block("art only")
        self.assertFalse(block.found)
        self.assertEqual(block.start, -1)

    def test_stripping_keeps_the_artistic_text_and_the_camera_block(self):
        text = "art one\n\n[CAMERA JSON]\n{}\n[/CAMERA JSON]\n\n[KEYFRAME BINDINGS]\n{}\n[/KEYFRAME BINDINGS]"
        stripped = contracts.strip_block(text)
        self.assertIn("art one", stripped)
        self.assertIn("[CAMERA JSON]", stripped)
        self.assertNotIn("KEYFRAME BINDINGS", stripped)

    def test_stripping_joins_the_surrounding_text_without_a_gap(self):
        text = "before\n[KEYFRAME BINDINGS]\n{}\n[/KEYFRAME BINDINGS]\nafter"
        self.assertEqual(contracts.strip_block(text), "before\n\nafter")

    def test_stripping_text_without_a_block_is_idempotent(self):
        text = "\n\nart only\n\n"
        self.assertEqual(contracts.strip_block(text), "art only")
        self.assertEqual(contracts.strip_block(contracts.strip_block(text)), "art only")

    def test_fenced_json_is_accepted(self):
        document, error = contracts.parse_block_json("```json\n{\"bindings\": []}\n```")
        self.assertEqual(error, "")
        self.assertEqual(document, {"bindings": []})

    def test_broken_json_names_the_defect(self):
        document, error = contracts.parse_block_json("{not json")
        self.assertIsNone(document)
        self.assertIn("not valid JSON", error)

    def test_an_empty_block_is_reported(self):
        document, error = contracts.parse_block_json("   ")
        self.assertIsNone(document)
        self.assertIn("empty", error)


class BindingDocumentTests(unittest.TestCase):
    def test_a_binding_keeps_the_stable_card_id(self):
        binding = contracts.shape_binding({"shot_id": "shot_01", "card_id": "K01",
                                           "anchor": "shot_start", "reason": "fit"})
        self.assertEqual(binding.card_id, "K01")
        self.assertEqual(binding.as_dict()["anchor"], "shot_start")

    def test_a_binding_without_a_shot_is_refused(self):
        with self.assertRaises(contracts.KeyframeContractError):
            contracts.shape_binding({"card_id": "K01"})

    def test_a_binding_without_a_card_is_refused(self):
        with self.assertRaises(contracts.KeyframeContractError):
            contracts.shape_binding({"shot_id": "shot_01"})

    def test_an_unknown_anchor_is_kept_for_the_resolver_to_reject(self):
        binding = contracts.shape_binding({"shot_id": "shot_01", "card_id": "K01",
                                           "anchor": "MidShot"})
        self.assertEqual(binding.anchor, "midshot")

    def test_the_schema_is_checked(self):
        with self.assertRaises(contracts.KeyframeContractError):
            contracts.read_binding_document({"schema": "other/1", "bindings": []})

    def test_bindings_must_be_a_list(self):
        with self.assertRaises(contracts.KeyframeContractError):
            contracts.read_binding_document({"bindings": {}})

    def test_an_empty_string_is_an_empty_document(self):
        document = contracts.load_bindings("")
        self.assertEqual(document.bindings, [])
        self.assertTrue(document.enabled)

    def test_a_round_trip_keeps_every_field(self):
        original = contracts.BindingDocument(
            bindings=[contracts.Binding("shot_02", "K03", "shot_start", "reaction")],
            library_id="LAB03", library_revision=7, storyboard_sha256="abc")
        restored = contracts.load_bindings(original.dump())
        self.assertEqual(restored.bindings, original.bindings)
        self.assertEqual(restored.library_revision, 7)
        self.assertEqual(restored.storyboard_sha256, "abc")

    def test_a_malformed_entry_is_dropped_not_guessed(self):
        text = json.dumps({"schema": contracts.BINDINGS_SCHEMA,
                           "bindings": [{"shot_id": "shot_01"}, "junk",
                                        {"shot_id": "shot_02", "card_id": "K02"}]})
        document = contracts.load_bindings(text)
        self.assertEqual([binding.shot_id for binding in document.bindings], ["shot_02"])

    def test_a_wrong_schema_string_is_refused(self):
        with self.assertRaises(contracts.KeyframeContractError):
            contracts.load_bindings(json.dumps({"schema": "other/1", "bindings": []}))

    def test_the_storyboard_hash_changes_with_one_character(self):
        self.assertNotEqual(contracts.sha256_text("a"), contracts.sha256_text("b"))
        self.assertEqual(contracts.sha256_text("a"), contracts.sha256_text("a"))


class CatalogTests(unittest.TestCase):
    def cards(self):
        return [
            card("K01", "Irma over Chara's shoulder."),
            card("K02", "Chara close, three quarter.", enabled=False),
            card("K03", "Wide laboratory from the south entrance."),
        ]

    def test_disabled_cards_are_not_offered(self):
        text = catalog_text(library_document(self.cards()))
        self.assertIn("K01 \u2014 Irma over Chara's shoulder.", text)
        self.assertIn("K03 \u2014 Wide laboratory", text)
        self.assertNotIn("K02", text)
        self.assertEqual(available_codes(library_document(self.cards())), ["K01", "K03"])

    def test_the_catalog_carries_no_paths_or_filenames(self):
        text = catalog_text(library_document(self.cards()))
        self.assertNotIn(".png", text)
        self.assertNotIn("images/", text)
        self.assertNotIn("thumbnails", text)
        self.assertIn("[AVAILABLE CINEMATIC KEYFRAMES]", text)
        self.assertIn("[/AVAILABLE CINEMATIC KEYFRAMES]", text)

    def test_the_catalog_contains_no_built_in_instructions(self):
        # Behavioural instructions come only from the external SKILL inputs.
        text = catalog_text(library_document(self.cards()))
        self.assertNotIn("[KEYFRAME BINDINGS]", text)
        self.assertNotIn("shot_start", text)
        self.assertNotIn("Select suitable", text)
        self.assertNotIn("Return selected", text)

    def test_the_card_list_carries_only_codes_and_descriptions(self):
        text = catalog_text(library_document(self.cards()))
        lines = [line for line in text.splitlines() if re.match(r"^K\d{2} \u2014 ", line)]
        self.assertEqual(lines, ["K01 \u2014 Irma over Chara's shoulder.",
                                 "K03 \u2014 Wide laboratory from the south entrance."])

    def test_the_catalog_states_the_library(self):
        text = catalog_text(library_document(self.cards(), library_id="BRIDGE01"))
        self.assertIn("Library: BRIDGE01", text)

    def test_no_enabled_card_makes_no_catalog(self):
        text = catalog_text(library_document([card("K01", "x", enabled=False)]))
        self.assertEqual(text, "")

    def test_a_missing_library_makes_no_catalog(self):
        self.assertEqual(catalog_text({"present": False, "cards": []}), "")

    def test_the_request_is_never_reordered_or_trimmed_inside(self):
        request = "  First line.\n\nSecond line.  "
        joined = append_catalog(request, "[CATALOG]")
        self.assertTrue(joined.startswith("  First line."))
        self.assertIn("Second line.", joined)
        self.assertTrue(joined.rstrip().endswith("[CATALOG]"))

    def test_appending_nothing_changes_nothing(self):
        self.assertEqual(append_catalog("request", ""), "request")

    def test_a_multiline_description_stays_one_line(self):
        text = catalog_text(library_document([card("K01", "line one\nline two")]))
        self.assertIn("K01 \u2014 line one line two", text)


if __name__ == "__main__":
    unittest.main()
