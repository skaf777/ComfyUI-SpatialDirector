"""Tests of the native MiniMax H3 attachment.

The call goes through the stock ``MiniMaxH3AddGuide``; only the VAE is a stand-in, so the real
latent grid, the real resizing and the real conditioning metadata are exercised without the H3
weights.
"""

import os
import shutil
import tempfile
import unittest

import torch

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import h3_adapter, library as store
from spatial_director.cinematic_keyframes.contracts import STATUS_APPLIED, STATUS_CONFLICT
from spatial_director.cinematic_keyframes.validator import GuidePlan

WIDTH, HEIGHT = 384, 224
TEXT_LEN = 10


class FakeVideoVAE:
    latent_channels = 24

    def __init__(self):
        self.calls = []

    def encode(self, pixels):
        self.calls.append(tuple(int(v) for v in pixels.shape))
        frames, height, width = pixels.shape[0], pixels.shape[1], pixels.shape[2]
        latent_t = 1 if frames == 1 else (((frames - 5) // 17) * 5 + 2)
        return torch.zeros(1, 24, latent_t, height // 16, width // 16)


def empty_latent(length=240, width=WIDTH, height=HEIGHT):
    from comfy_extras.nodes_minimax_h3 import _empty_av_latent

    latent, frames = _empty_av_latent(width, height, length)
    return latent, frames


def conditioning(refs=None):
    metadata = {"minimax_refs": refs if refs is not None else [{"kind": "image", "latent_h": 14,
                                                                "latent_w": 24}]}
    return [[torch.zeros(1, TEXT_LEN, 5120), metadata]]


class AdapterTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_keyframe_adapter_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root
        self.manifest = store.add_images("LAB03", [
            {"filename": "a.png", "data": PNG, "description": "over shoulder"},
            {"filename": "b.png", "data": PNG, "description": "close up"},
            {"filename": "c.png", "data": PNG, "description": "wide"},
        ])
        self.vae = FakeVideoVAE()

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def plan(self, code, frame_index, shot_id=None):
        card = store.find_card(self.manifest, code)
        return GuidePlan(shot_id=shot_id or f"shot_{frame_index:02d}", card_key=code, code=code,
                         card_id=card["card_id"], card=card, frame_index=frame_index,
                         status=STATUS_APPLIED, image_file=card["image_file"],
                         sha256=card["sha256"])


class GridTests(AdapterTestCase):
    def test_the_render_frame_count_is_on_the_h3_grid_unchanged(self):
        latent, frames = empty_latent(240)
        self.assertEqual(frames, 243)
        self.assertEqual(h3_adapter.latent_frame_count(h3_adapter.video_latent(latent)), 243)

    def test_the_latent_size_is_reported_in_pixels(self):
        latent, _ = empty_latent(240)
        size = h3_adapter.latent_size(latent)
        self.assertEqual((size["frames"], size["height"], size["width"]), (243, HEIGHT, WIDTH))
        self.assertEqual(size["latent_t"], 72)

    def test_a_non_h3_latent_is_refused(self):
        with self.assertRaises(h3_adapter.GuideError):
            h3_adapter.video_latent({"samples": torch.zeros(1, 4, 8, 8)})

    def test_frame_243_is_outside_the_grid(self):
        latent, _ = empty_latent(240)
        with self.assertRaises(h3_adapter.GuideError):
            h3_adapter.add_guide(conditioning(), latent, 243, self.vae, torch.zeros(1, 224, 384, 3))


class AttachTests(AdapterTestCase):
    def test_one_native_guide_at_a_shot_start(self):
        latent, _ = empty_latent(240)
        positive = h3_adapter.add_guide(conditioning(), latent, 80, self.vae,
                                        h3_adapter.load_image(
                                            store.image_path("LAB03", store.find_card(self.manifest, "K02"))))
        keyframes = positive[0][1]["minimax_keyframes"]
        self.assertEqual([kf["resolved_frame_index"] for kf in keyframes], [80])
        self.assertEqual(tuple(keyframes[0]["latent"].shape[:3]), (1, 24, 1))

    def test_three_guides_keep_the_lab03_timeline(self):
        latent, _ = empty_latent(240)
        positive = conditioning()
        plans = [self.plan("K01", 0, "shot_01"), self.plan("K02", 80, "shot_02"),
                 self.plan("K03", 168, "shot_03")]
        positive, applied, notes = h3_adapter.attach_guides(positive, latent, self.vae, plans,
                                                            library_name="LAB03")
        self.assertEqual(len(applied), 3)
        self.assertEqual(notes, [])
        self.assertEqual([kf["resolved_frame_index"]
                          for kf in positive[0][1]["minimax_keyframes"]], [0, 80, 168])

    def test_existing_references_survive(self):
        latent, _ = empty_latent(240)
        references = [{"kind": "image", "latent_h": 14, "latent_w": 24}]
        positive = conditioning(references)
        before = h3_adapter.conditioning_signature(positive)
        positive, applied, _ = h3_adapter.attach_guides(
            positive, latent, self.vae, [self.plan("K01", 0)], library_name="LAB03")
        self.assertEqual(len(applied), 1)
        self.assertIs(positive[0][1]["minimax_refs"], references)
        self.assertEqual(h3_adapter.preservation(positive, before)["references"], "preserved")

    def test_the_text_embedding_is_not_touched(self):
        latent, _ = empty_latent(240)
        positive = conditioning()
        tensor = positive[0][0]
        positive, _, _ = h3_adapter.attach_guides(positive, latent, self.vae,
                                                  [self.plan("K01", 0)], library_name="LAB03")
        self.assertIs(positive[0][0], tensor)

    def test_guides_are_applied_in_time_order_regardless_of_the_binding_order(self):
        latent, _ = empty_latent(240)
        plans = [self.plan("K03", 168, "shot_03"), self.plan("K01", 0, "shot_01")]
        positive, applied, _ = h3_adapter.attach_guides(conditioning(), latent, self.vae, plans,
                                                        library_name="LAB03")
        self.assertEqual([plan.code for plan in applied], ["K01", "K03"])
        self.assertEqual([kf["resolved_frame_index"]
                          for kf in positive[0][1]["minimax_keyframes"]], [0, 168])

    def test_a_missing_image_is_rejected_not_attached(self):
        latent, _ = empty_latent(240)
        plan = self.plan("K01", 0)
        store.image_path("LAB03", plan.card).unlink()
        positive, applied, notes = h3_adapter.attach_guides(conditioning(), latent, self.vae, [plan],
                                                            library_name="LAB03")
        self.assertEqual(applied, [])
        self.assertEqual(plan.status, "REJECTED")
        self.assertTrue(notes)


class ExistingGuideTests(AdapterTestCase):
    def test_a_structure_control_guide_is_read_with_its_span(self):
        latent, _ = empty_latent(240)
        positive = conditioning()
        positive, _, _ = h3_adapter.attach_guides(positive, latent, self.vae,
                                                  [self.plan("K01", 0)], library_name="LAB03")
        guides = h3_adapter.existing_guides(positive)
        self.assertEqual(guides, [{"resolved_frame_index": 0, "frames": 1}])

    def test_an_equal_single_frame_anchor_is_a_conflict(self):
        guides = [{"resolved_frame_index": 80, "frames": 1}]
        conflict, note = h3_adapter.guide_conflict(80, guides)
        self.assertTrue(conflict)
        self.assertEqual(note, "")

    def test_a_multi_frame_guide_starting_on_the_same_frame_is_a_conflict(self):
        conflict, _ = h3_adapter.guide_conflict(0, [{"resolved_frame_index": 0, "frames": 243}])
        self.assertTrue(conflict)

    def test_a_still_inside_a_clip_guide_is_applied_with_an_additive_note(self):
        conflict, note = h3_adapter.guide_conflict(80, [{"resolved_frame_index": 0, "frames": 243}])
        self.assertEqual(conflict, "")
        self.assertIn("additive", note)

    def test_a_conflict_keeps_the_existing_guide_and_skips_the_new_one(self):
        latent, _ = empty_latent(240)
        positive = conditioning()
        positive, _, _ = h3_adapter.attach_guides(positive, latent, self.vae,
                                                  [self.plan("K02", 80, "shot_02")],
                                                  library_name="LAB03")
        # A second card on the same frame is a conflict, never a silent replacement.
        plan = self.plan("K03", 80, "shot_03")
        positive, applied, notes = h3_adapter.attach_guides(positive, latent, self.vae, [plan],
                                                            library_name="LAB03")
        self.assertEqual(applied, [])
        self.assertEqual(plan.status, STATUS_CONFLICT)
        self.assertEqual(len(positive[0][1]["minimax_keyframes"]), 1)
        self.assertTrue(notes)

    def test_a_clip_guide_at_zero_does_not_delete_the_cinematic_guides(self):
        latent, _ = empty_latent(240)
        video = h3_adapter.video_latent(latent)
        clip = torch.zeros(1, 24, video.shape[2], video.shape[3], video.shape[4])
        positive = [[torch.zeros(1, TEXT_LEN, 5120),
                     {"minimax_keyframes": [{"resolved_frame_index": 0, "latent": clip}]}]]
        plan = self.plan("K02", 80, "shot_02")
        positive, applied, notes = h3_adapter.attach_guides(positive, latent, self.vae, [plan],
                                                            library_name="LAB03")
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(positive[0][1]["minimax_keyframes"]), 2)
        self.assertTrue(any("additive" in note for note in notes))


class OutputTests(AdapterTestCase):
    def test_node_output_and_bare_conditioning_are_both_read(self):
        from comfy_api.latest import io

        positive = conditioning()
        self.assertIs(h3_adapter.extract_native_output(io.NodeOutput(positive)), positive)
        self.assertIs(h3_adapter.extract_native_output(positive), positive)
        self.assertIs(h3_adapter.extract_native_output((positive,)), positive)

    def test_a_disabled_plan_is_never_attached(self):
        latent, _ = empty_latent(240)
        plan = self.plan("K01", 0)
        plan.status = "REJECTED"
        positive, applied, _ = h3_adapter.attach_guides(conditioning(), latent, self.vae, [plan],
                                                        library_name="LAB03")
        self.assertEqual(applied, [])
        self.assertNotIn("minimax_keyframes", positive[0][1])

    def test_the_loaded_image_is_a_comfy_batch(self):
        card = store.find_card(self.manifest, "K01")
        image = h3_adapter.load_image(store.image_path("LAB03", card), card["sha256"])
        self.assertEqual(image.ndim, 4)
        self.assertEqual(tuple(image.shape[-1:]), (3,))
        self.assertGreaterEqual(float(image.min()), 0.0)
        self.assertLessEqual(float(image.max()), 1.0)

    def test_a_hash_mismatch_is_refused_before_encoding(self):
        card = store.find_card(self.manifest, "K01")
        with self.assertRaises(h3_adapter.GuideError):
            h3_adapter.load_image(store.image_path("LAB03", card), "0" * 64)


if __name__ == "__main__":
    unittest.main()
