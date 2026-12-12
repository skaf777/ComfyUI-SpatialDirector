"""Tests of the binding validator: real frame indices, proved contradictions, honest UNVERIFIED."""

import os
import shutil
import tempfile
import unittest

from keyframe_fixtures import (LAB03_SHOTS, PNG, card, debug_json, debug_payload)
from spatial_director.cinematic_keyframes import library as store
from spatial_director.cinematic_keyframes.contracts import (STATUS_APPLIED, STATUS_CONFLICT,
                                                            STATUS_DISABLED, STATUS_NO_MATCH,
                                                            STATUS_REJECTED, STATUS_UNVERIFIED,
                                                            STATUS_VERIFIED, Binding)
from spatial_director.cinematic_keyframes.validator import report, validate

H3_FRAMES = 243  # 240 render frames on the 17n+5 grid


class ValidatorTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_keyframe_validator_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root
        self.manifest = store.add_images("LAB03", [
            {"filename": "a.png", "data": PNG, "description": "Irma over Chara's shoulder."},
            {"filename": "b.png", "data": PNG, "description": "Chara close, three quarter."},
            {"filename": "c.png", "data": PNG, "description": "Wide laboratory."},
            {"filename": "d.png", "data": PNG, "description": "Disabled card."},
        ])
        store.update_card("LAB03", self.manifest["cards"][3]["card_id"], enabled=False)
        self.manifest = store.load_manifest("LAB03")

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def codes(self):
        return {card["code"]: card["card_id"] for card in self.manifest["cards"]}

    def with_metadata(self, code, metadata):
        store.update_card("LAB03", self.codes()[code], metadata=metadata)
        self.manifest = store.load_manifest("LAB03")

    def validate(self, bindings, debug=None, facts="", h3=H3_FRAMES):
        return validate(bindings, self.manifest, debug if debug is not None else debug_json(),
                        facts, h3_frame_count=h3)

    def plan(self, result, shot_id):
        return next(plan for plan in result.plans if plan.shot_id == shot_id)


class RoutingTests(ValidatorTestCase):
    def test_the_lab03_routing_uses_the_real_frame_start(self):
        result = self.validate([Binding("shot_01", "K01"), Binding("shot_02", "K02"),
                                Binding("shot_03", "K03")])
        self.assertEqual([(plan.shot_id, plan.frame_index) for plan in result.plans],
                         [("shot_01", 0), ("shot_02", 80), ("shot_03", 168)])
        self.assertTrue(all(plan.status == STATUS_APPLIED for plan in result.plans))
        self.assertTrue(all(plan.spatial == STATUS_UNVERIFIED for plan in result.plans))

    def test_the_start_time_is_the_shot_time_not_a_recalculated_one(self):
        result = self.validate([Binding("shot_02", "K02")])
        plan = self.plan(result, "shot_02")
        self.assertAlmostEqual(plan.start_s, 3.333, places=6)
        self.assertAlmostEqual(plan.end_s, 7.0, places=6)

    def test_a_shot_missing_from_debug_data_is_no_match(self):
        result = self.validate([Binding("shot_99", "K01")])
        self.assertEqual(result.plans[0].status, STATUS_NO_MATCH)
        self.assertIsNone(result.plans[0].frame_index)

    def test_a_recorded_snapshot_sha256_prevents_a_photograph_substitution(self):
        card = self.manifest["cards"][0]
        result = self.validate([Binding("shot_01", "K01", image_sha256="0" * 64)])
        self.assertEqual(result.plans[0].status, STATUS_REJECTED)
        self.assertIn("sha256 changed", result.plans[0].reason)
        accepted = self.validate([Binding("shot_01", "K01", image_sha256=card["sha256"])])
        self.assertEqual(accepted.plans[0].status, STATUS_APPLIED)

    def test_a_recorded_snapshot_uuid_prevents_a_k_code_reassignment(self):
        result = self.validate([Binding("shot_01", "K01", card_uuid="not-the-card")])
        self.assertEqual(result.plans[0].status, STATUS_REJECTED)
        self.assertIn("different card UUID", result.plans[0].reason)

    def test_a_frame_beyond_the_h3_latent_is_rejected(self):
        debug = debug_json(shots=[
            {"shot_id": "shot_01", "start_s": 0.0, "end_s": 1.0, "mode": "metric",
             "frame_start": 250, "frame_end_exclusive": 260, "subject": None, "ots": None}])
        result = self.validate([Binding("shot_01", "K01")], debug=debug, h3=243)
        self.assertEqual(result.plans[0].status, STATUS_REJECTED)
        self.assertIn("outside", result.plans[0].reason)

    def test_the_render_frames_fit_inside_the_h3_grid(self):
        # 240 render frames at 24 fps, 243 H3 frames: every shot cut is addressable unchanged.
        result = self.validate([Binding("shot_03", "K03")], h3=243)
        self.assertEqual(result.plans[0].frame_index, 168)
        self.assertEqual(result.plans[0].status, STATUS_APPLIED)

    def test_two_bindings_on_one_frame_conflict(self):
        # A real take never gives two shots the same frame_start. The guard stays for a
        # DEBUG_DATA whose shots carry no frame range, where the overlap check cannot run.
        shots = [dict(LAB03_SHOTS[0]), dict(LAB03_SHOTS[1])]
        shots[0]["frame_end_exclusive"] = None
        shots[1]["frame_start"] = shots[0]["frame_start"]
        shots[1]["frame_end_exclusive"] = None
        debug = debug_json(shots=shots)
        result = self.validate([Binding("shot_01", "K01"), Binding("shot_02", "K02")], debug=debug)
        self.assertEqual(self.plan(result, "shot_01").status, STATUS_APPLIED)
        self.assertEqual(self.plan(result, "shot_02").status, STATUS_CONFLICT)


class CardStateTests(ValidatorTestCase):
    def test_a_disabled_card_is_not_attached(self):
        result = self.validate([Binding("shot_01", "K04")])
        self.assertEqual(result.plans[0].status, STATUS_DISABLED)

    def test_a_card_deleted_after_parsing_is_rejected(self):
        store.delete_cards("LAB03", [self.codes()["K01"]])
        self.manifest = store.load_manifest("LAB03")
        result = self.validate([Binding("shot_01", "K01")])
        self.assertEqual(result.plans[0].status, STATUS_REJECTED)
        self.assertIn("no longer exists", result.plans[0].reason)

    def test_a_changed_image_is_rejected(self):
        card_entry = store.find_card(self.manifest, "K01")
        store.image_path("LAB03", card_entry).write_bytes(PNG + b"tampered")
        result = self.validate([Binding("shot_01", "K01")])
        self.assertEqual(result.plans[0].status, STATUS_REJECTED)
        self.assertIn("sha256", result.plans[0].reason)

    def test_a_missing_image_is_rejected(self):
        store.image_path("LAB03", store.find_card(self.manifest, "K01")).unlink()
        result = self.validate([Binding("shot_01", "K01")])
        self.assertEqual(result.plans[0].status, STATUS_REJECTED)
        self.assertIn("missing", result.plans[0].reason)


class TakeIntegrityTests(ValidatorTestCase):
    def test_unreadable_debug_data_rejects_every_binding_without_crashing(self):
        result = self.validate([Binding("shot_01", "K01")], debug="{not json")
        self.assertEqual(result.plans[0].status, STATUS_NO_MATCH)
        self.assertTrue(result.notes)

    def test_an_empty_debug_data_rejects_every_binding(self):
        result = self.validate([Binding("shot_01", "K01")], debug="")
        self.assertEqual(result.plans[0].status, STATUS_NO_MATCH)

    def test_two_takes_sharing_frames_are_not_one_take(self):
        shots = [dict(LAB03_SHOTS[0]), dict(LAB03_SHOTS[1])]
        shots[1]["frame_start"] = 40
        result = self.validate([Binding("shot_01", "K01")], debug=debug_json(shots=shots))
        self.assertEqual(result.plans[0].status, STATUS_NO_MATCH)
        self.assertTrue(any("share frames" in note for note in result.notes))

    def test_repeated_shot_ids_are_refused(self):
        shots = [dict(LAB03_SHOTS[0]), dict(LAB03_SHOTS[0])]
        shots[1]["frame_start"] = 80
        shots[1]["frame_end_exclusive"] = 160
        result = self.validate([Binding("shot_01", "K01")], debug=debug_json(shots=shots))
        self.assertTrue(any("repeats shot" in note for note in result.notes))

    def test_an_unreadable_fact_contract_does_not_block_the_take(self):
        result = self.validate([Binding("shot_01", "K01")], facts="{not a contract")
        self.assertEqual(result.plans[0].status, STATUS_APPLIED)


class SpatialCheckTests(ValidatorTestCase):
    def test_a_card_without_metadata_is_unverified_not_verified(self):
        result = self.validate([Binding("shot_01", "K01")])
        self.assertEqual(result.plans[0].spatial, STATUS_UNVERIFIED)
        self.assertIn("no structured spatial metadata", result.plans[0].reason)

    def test_a_matching_ots_binding_is_verified(self):
        self.with_metadata("K01", {"shot_modes": ["ots"], "ots_foreground": "Chara",
                                   "ots_target": "Irma"})
        result = self.validate([Binding("shot_01", "K01")])
        self.assertEqual(result.plans[0].spatial, STATUS_VERIFIED)
        self.assertEqual(result.plans[0].status, STATUS_APPLIED)

    def test_a_wrong_ots_target_is_a_proved_conflict(self):
        self.with_metadata("K01", {"ots_target": "Niza"})
        result = self.validate([Binding("shot_01", "K01")])
        self.assertEqual(result.plans[0].spatial, STATUS_CONFLICT)
        self.assertEqual(result.plans[0].status, STATUS_CONFLICT)
        self.assertIn("target", result.plans[0].reason)

    def test_an_ots_card_on_a_non_ots_shot_is_a_conflict(self):
        self.with_metadata("K01", {"ots_target": "Irma"})
        result = self.validate([Binding("shot_03", "K01")])
        self.assertEqual(result.plans[0].status, STATUS_CONFLICT)
        self.assertIn("over-the-shoulder", result.plans[0].reason)

    def test_a_declared_shot_mode_that_the_shot_contradicts_is_a_conflict(self):
        self.with_metadata("K02", {"shot_modes": ["ots"]})
        result = self.validate([Binding("shot_02", "K02")])
        self.assertEqual(result.plans[0].status, STATUS_CONFLICT)

    def test_a_matching_shot_mode_is_verified(self):
        self.with_metadata("K02", {"shot_modes": ["subject_relative"]})
        result = self.validate([Binding("shot_02", "K02")])
        self.assertEqual(result.plans[0].spatial, STATUS_VERIFIED)

    def test_a_character_the_shot_does_not_show_is_a_conflict(self):
        self.with_metadata("K02", {"characters": ["Irma", "Niza"]})
        result = self.validate([Binding("shot_02", "K02")])
        self.assertEqual(result.plans[0].status, STATUS_CONFLICT)
        self.assertIn("none of them", result.plans[0].reason)

    def test_a_character_the_shot_shows_is_verified(self):
        self.with_metadata("K02", {"characters": ["Chara"]})
        result = self.validate([Binding("shot_02", "K02")])
        self.assertEqual(result.plans[0].spatial, STATUS_VERIFIED)

    def test_an_unknown_character_name_stays_unverified(self):
        self.with_metadata("K02", {"characters": ["Nobody"]})
        result = self.validate([Binding("shot_02", "K02")])
        self.assertEqual(result.plans[0].spatial, STATUS_UNVERIFIED)
        self.assertEqual(result.plans[0].status, STATUS_APPLIED)

    def test_a_wall_level_shot_without_cast_is_unverified(self):
        self.with_metadata("K03", {"characters": ["Chara"]})
        result = self.validate([Binding("shot_03", "K03")])
        self.assertEqual(result.plans[0].spatial, STATUS_UNVERIFIED)
        self.assertIn("which characters", result.plans[0].reason)


class ReportTests(ValidatorTestCase):
    def test_the_report_prints_the_resolved_timeline(self):
        result = self.validate([Binding("shot_01", "K01"), Binding("shot_02", "K02"),
                                Binding("shot_03", "K03")])
        text = report(result, library=self.manifest, available=3, selected=3)
        self.assertIn("SPATIALDIRECTOR CINEMATIC KEYFRAMES", text)
        self.assertIn("Library: LAB03", text)
        self.assertIn("Applied guides: 3", text)
        self.assertIn("00.000 s | Frame 000 | shot_01 | K01 | APPLIED", text)
        self.assertIn("03.333 s | Frame 080 | shot_02 | K02 | APPLIED", text)
        self.assertIn("07.000 s | Frame 168 | shot_03 | K03 | APPLIED", text)
        self.assertIn("Original AV latent: preserved", text)
        self.assertIn("Spatial contract: unchanged", text)
        self.assertIn("spatial UNVERIFIED", text)

    def test_the_report_marks_a_rejection(self):
        result = self.validate([Binding("shot_99", "K01")])
        text = report(result, library=self.manifest, available=3, selected=1)
        self.assertIn("Rejected guides: 1", text)
        self.assertIn("NO_MATCH", text)

    def test_a_preservation_override_is_printed(self):
        result = self.validate([])
        text = report(result, library=self.manifest, available=3, selected=0,
                      preservation={"references": "CHANGED"})
        self.assertIn("Original references: CHANGED", text)


if __name__ == "__main__":
    unittest.main()
