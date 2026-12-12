"""Tests of the storyboard split: extract, validate, remove, never leak into the prompt."""

import json
import unittest

from keyframe_fixtures import binding, card, library_json, storyboard
from spatial_director.camera import split_camera
from spatial_director.cinematic_keyframes.resolver import (STATUS_DISABLED, STATUS_ERROR,
                                                           STATUS_NO_BINDINGS, STATUS_OK,
                                                           STATUS_PARTIAL, resolve)

CARDS = [
    card("K01", "Irma over Chara's shoulder."),
    card("K02", "Chara close, three quarter."),
    card("K03", "Wide laboratory from the south entrance."),
    card("K04", "Tair close."),
    card("K05", "Niza over Tair's shoulder.", enabled=False),
]


class ResolverTests(unittest.TestCase):
    def resolve(self, bindings, **kwargs):
        library = kwargs.pop("library", library_json(CARDS))
        enabled = kwargs.pop("enabled", True)
        camera = kwargs.pop("camera", True)
        return resolve(storyboard(bindings, camera=camera), library, enabled)

    def test_the_lab03_selection_is_accepted(self):
        result = self.resolve([binding("shot_01", "K01"), binding("shot_02", "K02"),
                               binding("shot_03", "K03")])
        self.assertEqual(result.status, STATUS_OK)
        self.assertEqual([(item.shot_id, item.card_id) for item in result.accepted],
                         [("shot_01", "K01"), ("shot_02", "K02"), ("shot_03", "K03")])
        self.assertEqual(result.bindings.library_id, "LAB03")
        self.assertEqual(result.bindings.library_revision, 4)

    def test_the_service_block_is_removed_from_the_storyboard(self):
        result = self.resolve([binding("shot_01", "K01")])
        self.assertNotIn("KEYFRAME BINDINGS", result.clean_storyboard)
        self.assertNotIn("card_id", result.clean_storyboard)
        self.assertIn("Chara watches Irma", result.clean_storyboard)

    def test_the_camera_block_survives_untouched(self):
        original = storyboard([binding("shot_01", "K01")])
        _, camera_before = split_camera(original)
        result = resolve(original, library_json(CARDS), True)
        _, camera_after = split_camera(result.clean_storyboard)
        self.assertEqual(json.loads(camera_before), json.loads(camera_after))

    def test_the_clean_storyboard_renders_the_same_camera_json(self):
        result = self.resolve([binding("shot_02", "K02")])
        _, camera_text = split_camera(result.clean_storyboard)
        document = json.loads(camera_text)
        self.assertEqual([shot["shot_id"] for shot in document["shots"]],
                         ["shot_01", "shot_02", "shot_03"])

    def test_an_unknown_card_is_excluded_and_never_replaced(self):
        result = self.resolve([binding("shot_01", "K09")])
        self.assertEqual(result.accepted, [])
        self.assertEqual(result.rejected[0]["status"], "REJECTED")
        self.assertIn("unknown card", result.rejected[0]["reason"])
        self.assertEqual(result.status, STATUS_PARTIAL)

    def test_a_disabled_card_is_excluded(self):
        result = self.resolve([binding("shot_03", "K05")])
        self.assertEqual(result.rejected[0]["status"], "DISABLED")

    def test_an_unknown_shot_is_excluded(self):
        result = self.resolve([binding("shot_99", "K01")])
        self.assertEqual(result.rejected[0]["status"], "NO_MATCH")
        self.assertIn("CAMERA JSON", result.rejected[0]["reason"])

    def test_two_cards_for_one_shot_keep_the_first_and_report_a_conflict(self):
        result = self.resolve([binding("shot_01", "K01"), binding("shot_01", "K02")])
        self.assertEqual([item.card_id for item in result.accepted], ["K01"])
        self.assertEqual(result.rejected[0]["status"], "CONFLICT")

    def test_a_repeated_binding_is_rejected_once(self):
        result = self.resolve([binding("shot_01", "K01"), binding("shot_01", "K01")])
        self.assertEqual(len(result.accepted), 1)
        self.assertEqual(result.rejected[0]["status"], "REJECTED")
        self.assertIn("repeated", result.rejected[0]["reason"])

    def test_only_shot_start_is_supported(self):
        result = self.resolve([binding("shot_01", "K01", anchor="shot_middle")])
        self.assertEqual(result.accepted, [])
        self.assertIn("anchor", result.rejected[0]["reason"])

    def test_an_empty_binding_list_is_valid(self):
        result = self.resolve([])
        self.assertEqual(result.status, STATUS_OK)
        self.assertIn("Accepted bindings: 0", result.diagnostics)
        self.assertNotIn("KEYFRAME BINDINGS", result.clean_storyboard)

    def test_no_block_passes_the_storyboard_through_unchanged(self):
        original = storyboard(None)
        result = resolve(original, library_json(CARDS), True)
        self.assertEqual(result.status, STATUS_NO_BINDINGS)
        self.assertEqual(result.clean_storyboard, original)
        self.assertEqual(result.bindings.bindings, [])

    def test_a_broken_block_is_removed_and_reported(self):
        text = 'art\n\n[KEYFRAME BINDINGS]\n{not json\n[/KEYFRAME BINDINGS]\n[CAMERA JSON]\n{}\n[/CAMERA JSON]'
        result = resolve(text, library_json(CARDS), True)
        self.assertEqual(result.status, STATUS_ERROR)
        self.assertNotIn("KEYFRAME BINDINGS", result.clean_storyboard)
        self.assertIn("[CAMERA JSON]", result.clean_storyboard)
        self.assertEqual(result.bindings.bindings, [])

    def test_an_unclosed_block_is_removed_and_not_trusted(self):
        text = 'art\n\n[KEYFRAME BINDINGS]\n{"schema": "spatialdirector.keyframe_bindings/1", "bindings": []}'
        result = resolve(text, library_json(CARDS), True)
        self.assertEqual(result.status, STATUS_ERROR)
        self.assertNotIn("KEYFRAME BINDINGS", result.clean_storyboard)
        self.assertIn("closing tag", result.diagnostics)

    def test_a_wrong_schema_is_reported(self):
        text = ('art\n[KEYFRAME BINDINGS]\n'
                '{"schema": "other/1", "bindings": [{"shot_id": "shot_01", "card_id": "K01"}]}\n'
                '[/KEYFRAME BINDINGS]')
        result = resolve(text, library_json(CARDS), True)
        self.assertEqual(result.status, STATUS_ERROR)
        self.assertIn("schema", result.diagnostics)

    def test_a_missing_library_excludes_every_binding(self):
        result = resolve(storyboard([binding("shot_01", "K01")]), "{}", True)
        self.assertEqual(result.accepted, [])
        self.assertIn("SHOT_LIBRARY_JSON", result.diagnostics)
        self.assertIn("unknown card id", result.rejected[0]["reason"])

    def test_disabled_mode_removes_the_service_block_and_returns_empty_bindings(self):
        original = storyboard([binding("shot_01", "K01")])
        result = resolve(original, library_json(CARDS), False)
        self.assertEqual(result.status, STATUS_DISABLED)
        self.assertNotIn("[KEYFRAME BINDINGS]", result.clean_storyboard)
        self.assertIn("[CAMERA JSON]", result.clean_storyboard)
        self.assertFalse(result.bindings.enabled)
        self.assertEqual(result.bindings.bindings, [])

    def test_the_gallery_switch_off_also_removes_the_service_block(self):
        document = library_json(CARDS)
        payload = json.loads(document)
        payload["enabled"] = False
        result = resolve(storyboard([binding("shot_01", "K01")]), json.dumps(payload), True)
        self.assertEqual(result.status, STATUS_DISABLED)
        self.assertNotIn("[KEYFRAME BINDINGS]", result.clean_storyboard)
        self.assertEqual(result.bindings.bindings, [])

    def test_resolving_twice_is_stable(self):
        original = storyboard([binding("shot_01", "K01"), binding("shot_02", "K02")])
        first = resolve(original, library_json(CARDS), True)
        second = resolve(first.clean_storyboard, library_json(CARDS), True)
        self.assertEqual(second.clean_storyboard, first.clean_storyboard)
        self.assertEqual(second.status, STATUS_NO_BINDINGS)
        self.assertEqual(resolve(original, library_json(CARDS), True).bindings.dump(),
                         first.bindings.dump())

    def test_the_diagnostics_name_the_accepted_and_rejected_cards(self):
        result = self.resolve([binding("shot_01", "K01"), binding("shot_02", "K99")])
        self.assertIn("shot_01 \u2190 K01", result.diagnostics)
        self.assertIn("K99", result.diagnostics)
        self.assertIn("Accepted bindings: 1", result.diagnostics)
        self.assertIn("Rejected bindings: 1", result.diagnostics)

    def test_a_storyboard_without_a_camera_block_keeps_the_bindings_and_says_so(self):
        result = self.resolve([binding("shot_01", "K01")], camera=False)
        self.assertEqual(len(result.accepted), 1)
        self.assertIn("not cross-checked", result.diagnostics)

    def test_the_bindings_document_is_a_service_contract(self):
        result = self.resolve([binding("shot_01", "K01")])
        document = json.loads(result.bindings_json)
        self.assertEqual(document["schema"], "spatialdirector.keyframe_bindings/1")
        self.assertEqual(len(document["storyboard_sha256"]), 64)
        self.assertEqual(document["bindings"][0]["anchor"], "shot_start")

    def test_accepted_bindings_carry_the_stable_snapshot_identifiers(self):
        document = json.loads(self.resolve([binding("shot_01", "K01")]).bindings_json)
        entry = document["bindings"][0]
        self.assertEqual(entry["card_uuid"], "k01-id")
        self.assertNotIn("image_sha256", entry)  # the fixture records no image hash
        self.assertEqual(document["library_content_revision"], 0)

    def test_the_hash_is_of_the_clean_storyboard(self):
        from spatial_director.cinematic_keyframes import contracts
        result = self.resolve([binding("shot_01", "K01")])
        self.assertEqual(result.bindings.storyboard_sha256,
                         contracts.sha256_text(result.clean_storyboard))


if __name__ == "__main__":
    unittest.main()
