"""Tests for SpatialDirector Aligned Previs.

The packing checks use the real ``comfy.ldm.minimax.model.PackedLayout`` and the real
``MiniMaxH3._cond_latents``; only the CLIP, the video VAE and the audio VAE are stand-ins so the
test does not need the 32B text encoder or the H3 weights.
"""

import asyncio
import unittest
from unittest import mock

import torch

from spatial_director import aligned_previs
from spatial_director.aligned_previs import (SpatialDirectorAlignedPrevis, aligned_pixels,
                                             console_report, verify_aligned_packing)

TEXT_LEN = 12
WIDTH, HEIGHT = 384, 224          # 24 x 14 latent, 12 x 7 patch rows per latent frame
PREVIS_W, PREVIS_H = 320, 180     # SpatialDirector previs aspect
PROMPT = "A lab at night. <Picture 1> and <Video 1>. Soft speech."


def target_geometry(length=15):
    from comfy_extras.nodes_minimax_h3 import temporal_shape

    frames, latent_t, audio_t = temporal_shape(length)
    return frames, latent_t, audio_t


class FakeVideoVAE:
    latent_channels = 24

    def __init__(self):
        self.shapes = []

    def encode(self, pixels):
        self.shapes.append(tuple(int(v) for v in pixels.shape))
        frames, height, width = pixels.shape[0], pixels.shape[1], pixels.shape[2]
        if frames == 1:
            latent_t = 1                      # a single image latent, as the H3 VAE does
        elif frames <= 5:
            latent_t = 2
        else:
            latent_t = ((frames - 5) // 17) * 5 + 2
        return torch.zeros(1, 24, latent_t, height // 16, width // 16)


class FakeAudioVAE:
    audio_sample_rate = 32000

    def encode(self, waveform):
        samples = int(waveform.shape[-2])
        return torch.zeros(1, 32, 2, max(1, samples // 1000))


class FakeClip:
    def __init__(self, text_len=TEXT_LEN):
        self.text_len = text_len
        self.prompts = []
        self.ref_items = []

    def tokenize(self, prompt, minimax_ref_items=None, **kwargs):
        self.prompts.append(prompt)
        self.ref_items.append(minimax_ref_items)
        return {"prompt": prompt, "refs": minimax_ref_items}

    def encode_from_tokens_scheduled(self, tokens):
        return [[torch.zeros(1, self.text_len, 5120), {"tokens": tokens}]]


def previs(frames, height=PREVIS_H, width=PREVIS_W, value=None):
    if value is not None:
        return torch.full((frames, height, width, 3), float(value))
    steps = torch.arange(frames, dtype=torch.float32) / max(1, frames - 1)
    return steps.view(-1, 1, 1, 1).expand(frames, height, width, 3).contiguous()


def audio():
    return {"waveform": torch.zeros(1, 2, 32000), "sample_rate": 32000}


def run(clip, vae, videos, *, images=None, audios=None, video_audios=None, audio_vae=None,
        width=WIDTH, height=HEIGHT, length=15, index=1, on=True, prompt=PROMPT):
    return SpatialDirectorAlignedPrevis.execute(
        clip=clip, prompt=prompt, width=width, height=height, length=length,
        ref_image_size="match", vae=vae, audio_vae=audio_vae, ref_images=images,
        ref_videos=videos, ref_video_audios=video_audios, ref_audios=audios,
        aligned_previs=on, previs_video_index=index)


def refs_of(result):
    return result.result[0][0][1]["minimax_refs"]


def layout_of(refs, latent, text_len=TEXT_LEN, control_index=None, keyframes=None):
    return verify_aligned_packing(refs, control_index, text_len, latent["samples"].unbind()[0],
                                  latent["samples"].unbind()[1], keyframes=keyframes)


class OffModeTests(unittest.TestCase):
    def test_off_is_the_stock_reference_node(self):
        from comfy_extras.nodes_minimax_h3 import MiniMaxH3ReferenceToVideo

        frames = previs(22)
        images = {"ref_image_1": torch.rand(1, 200, 300, 3)}
        audios = {"ref_audio_1": audio()}
        soundtracks = {"ref_video_audio_1": audio()}

        stock_clip, stock_vae, stock_audio_vae = FakeClip(), FakeVideoVAE(), FakeAudioVAE()
        stock = MiniMaxH3ReferenceToVideo.execute(
            clip=stock_clip, prompt=PROMPT, width=WIDTH, height=HEIGHT, length=15,
            ref_image_size="match", vae=stock_vae, audio_vae=stock_audio_vae, ref_images=images,
            ref_videos={"ref_video_1": frames}, ref_video_audios=soundtracks, ref_audios=audios)

        clip, vae, audio_vae = FakeClip(), FakeVideoVAE(), FakeAudioVAE()
        mine = run(clip, vae, {"ref_video_1": frames}, images=images, audios=audios,
                   video_audios=soundtracks, audio_vae=audio_vae, on=False)

        self.assertTrue(torch.equal(stock.result[0][0][0], mine.result[0][0][0]))
        self.assertTrue(torch.equal(stock.result[1]["samples"].unbind()[0],
                                    mine.result[1]["samples"].unbind()[0]))
        self.assertEqual(vae.shapes, stock_vae.shapes)
        self.assertEqual(clip.prompts, stock_clip.prompts)

        stock_refs, my_refs = refs_of(stock), refs_of(mine)
        self.assertEqual([block["kind"] for block in stock_refs], [block["kind"] for block in my_refs])
        for a, b in zip(stock_refs, my_refs):
            self.assertEqual(a["kind"], b["kind"])
            if "latent" in a:
                self.assertTrue(torch.equal(a["latent"], b["latent"]))
            else:
                self.assertTrue(torch.equal(a["audio_latent"], b["audio_latent"]))
            self.assertEqual(a.get("latent_h"), b.get("latent_h"))
            self.assertEqual(a.get("latent_t"), b.get("latent_t"))
            self.assertEqual(a.get("ref_audio_t"), b.get("ref_audio_t"))

    def test_off_ignores_the_previs_index_and_touches_nothing(self):
        frames = previs(22)
        vae = FakeVideoVAE()
        result = run(FakeClip(), vae, {"ref_video_1": frames}, index=3, on=False)
        # the stock node keeps its own reference canvas adaptation: 320x180 -> 320x192
        self.assertEqual(vae.shapes, [(22, 192, 320, 3)])
        control = [block for block in refs_of(result) if block["kind"] == "video"][0]
        self.assertEqual(control["latent"].shape[2], 7)
        self.assertEqual(control["latent"].shape[3], 192 // 16)


class TemporalAlignmentTests(unittest.TestCase):
    def test_target_follows_the_h3_grid(self):
        frames, latent_t, audio_t = target_geometry(15)
        self.assertEqual((frames, latent_t, audio_t), (22, 7, 37))
        from comfy_extras.nodes_minimax_h3 import align_frame_count, video_latent_t

        self.assertEqual(align_frame_count(240), 243)
        self.assertEqual(video_latent_t(243), 72)

    def test_requested_240_frames_become_243_frames_and_72_latents(self):
        vae = FakeVideoVAE()
        result = run(FakeClip(), vae, {"ref_video_1": previs(240)}, length=240)
        self.assertEqual(vae.shapes[0][0], 243)
        latent = result.result[1]["samples"].unbind()[0]
        self.assertEqual(tuple(latent.shape[2:]),
                         (72, HEIGHT // 16, WIDTH // 16))

    def test_exact_source_length_is_not_touched(self):
        vae = FakeVideoVAE()
        run(FakeClip(), vae, {"ref_video_1": previs(22)}, length=15)
        self.assertEqual(vae.shapes[0][0], 22)

    def test_longer_previs_is_trimmed_at_the_end(self):
        vae = FakeVideoVAE()
        run(FakeClip(), vae, {"ref_video_1": previs(30)}, length=15)
        self.assertEqual(vae.shapes[0][0], 22)

    def test_short_previs_is_padded_with_the_last_frame(self):
        frames = previs(20)
        out = aligned_pixels(frames, 22, WIDTH, HEIGHT)
        self.assertEqual(tuple(out.shape), (22, HEIGHT, WIDTH, 3))
        self.assertTrue(torch.equal(out[19], out[20]))
        self.assertTrue(torch.equal(out[20], out[21]))
        self.assertFalse(torch.equal(out[18], out[19]))

    def test_padding_keeps_the_edit_and_the_frame_order(self):
        frames = torch.zeros(20, PREVIS_H, PREVIS_W, 3)
        frames[10:] = 1.0                    # a hard cut between previs frames 9 and 10
        out = aligned_pixels(frames, 22, WIDTH, HEIGHT)
        means = out.mean(dim=(1, 2, 3))
        for index in range(10):
            self.assertAlmostEqual(float(means[index]), 0.0, places=5)
        for index in range(10, 22):
            self.assertAlmostEqual(float(means[index]), 1.0, places=5)

    def test_massive_padding_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            aligned_pixels(previs(4), 22, WIDTH, HEIGHT)
        self.assertIn("H3 grid snap", str(raised.exception))


class LatentGeometryTests(unittest.TestCase):
    def test_control_latent_covers_the_target_latent(self):
        result = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)})
        control = [block for block in refs_of(result) if block["kind"] == "video"][0]
        target = result.result[1]["samples"].unbind()[0]
        self.assertEqual(tuple(control["latent"].shape), tuple(target.shape))
        self.assertEqual(control["latent_t"], target.shape[2])
        self.assertEqual(control["latent_h"], target.shape[3])
        self.assertEqual(control["latent_w"], target.shape[4])

    def test_control_is_encoded_once_at_the_target_resolution(self):
        frames = previs(20)
        vae = FakeVideoVAE()
        run(FakeClip(), vae, {"ref_video_1": frames})
        # one encode, at the padded frame count and the generation resolution
        self.assertEqual(vae.shapes, [(22, HEIGHT, WIDTH, 3)])

    def test_the_target_latent_is_the_stock_empty_latent(self):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        result = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)})
        expected, _ = _empty_av_latent(WIDTH, HEIGHT, 15)
        produced = result.result[1]["samples"].unbind()
        wanted = expected["samples"].unbind()
        self.assertTrue(torch.equal(produced[0], wanted[0]))
        self.assertTrue(torch.equal(produced[1], wanted[1]))


class PackedLayoutTests(unittest.TestCase):
    def setUp(self):
        self.frames = previs(22)
        self.result = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": self.frames})
        self.refs = refs_of(self.result)
        self.latent = self.result.result[1]

    def test_layout_is_the_real_packed_layout(self):
        from comfy.ldm.minimax.model import PackedLayout

        report = layout_of(self.refs, self.latent, control_index=0)
        self.assertIsInstance(report["layout"], PackedLayout)
        self.assertEqual(report["layout"].position_ids.dtype, torch.float64)
        self.assertEqual([segment[2] for segment in report["layout"].segments],
                         ["text", "ref_img", "audio", "video"])

    def test_spatial_rope_coordinates_match(self):
        report = layout_of(self.refs, self.latent, control_index=0)
        layout = report["layout"]
        control_rows = layout.img_pos[:report["control_tokens"]]
        target_rows = torch.arange(*layout.segments[-1][:2])
        control = layout.position_ids[control_rows]
        target = layout.position_ids[target_rows]
        self.assertEqual(control.shape, target.shape)
        self.assertTrue(torch.equal(control[:, 1:], target[:, 1:]))

    def test_temporal_offset_is_constant_and_positive(self):
        report = layout_of(self.refs, self.latent, control_index=0)
        layout = report["layout"]
        control = layout.position_ids[layout.img_pos[:report["control_tokens"]]]
        target = layout.position_ids[torch.arange(*layout.segments[-1][:2])]
        delta = target[:, 0] - control[:, 0]
        self.assertGreater(float(delta[0]), 0.0)
        self.assertTrue(torch.allclose(delta, delta[:1], atol=1e-9, rtol=0))
        self.assertAlmostEqual(report["temporal_offset"], float(delta[0]), places=9)

    def test_control_tokens_are_conditioning_only(self):
        report = layout_of(self.refs, self.latent, control_index=0)
        layout = report["layout"]
        control_tokens = report["control_tokens"]
        control_rows = layout.img_pos[:control_tokens]
        target_rows = torch.arange(*layout.segments[-1][:2])
        self.assertFalse(bool(layout.img_update[:control_tokens].any()))
        self.assertTrue(bool(layout.img_update[-report["target_tokens"]:].all()))
        self.assertLess(int(control_rows.max()), int(target_rows.min()))
        self.assertEqual(int((~layout.img_update).sum()), report["condition_video_rows"])

    def test_conditioning_rows_match_the_encoded_latents(self):
        from comfy.model_base import MiniMaxH3

        report = layout_of(self.refs, self.latent, control_index=0)
        payload = MiniMaxH3._cond_latents(None, self.refs)
        rows = sum(z.shape[2] * (z.shape[3] // 2) * (z.shape[4] // 2)
                   for z in payload["cond_video_latents"])
        self.assertEqual(rows, report["condition_video_rows"])
        self.assertEqual(rows, report["control_tokens"])

    def test_the_real_extra_conds_builds_the_same_payload(self):
        from comfy.model_base import BaseModel, MiniMaxH3

        video, audio = self.latent["samples"].unbind()
        stub = object.__new__(MiniMaxH3)
        stub.diffusion_model = mock.Mock()
        stub.diffusion_model.preprocess_text_embeds.side_effect = lambda x, **kw: x
        stub.get_dtype_inference = lambda: torch.float32
        stub.latent_shapes = None
        with mock.patch.object(BaseModel, "extra_conds", return_value={}):
            built = MiniMaxH3.extra_conds(
                stub, cross_attn=torch.zeros(1, TEXT_LEN, 4096),
                latent_shapes=(tuple(video.shape), tuple(audio.shape)),
                minimax_refs=self.refs, device="cpu", seed=0)
        payload = built["minimax_payload"].cond
        mine = layout_of(self.refs, self.latent, control_index=0)
        self.assertEqual(payload["layout"].segments, mine["layout"].segments)
        self.assertTrue(torch.equal(payload["layout"].position_ids, mine["layout"].position_ids))
        self.assertTrue(torch.equal(payload["layout"].img_update, mine["layout"].img_update))
        self.assertEqual(len(payload["cond_video_latents"]), len(self.refs))
        self.assertIs(payload["refs"], self.refs)
        self.assertEqual(payload["audio_scale"], 1.0)

    def test_target_audio_keeps_the_stock_structure(self):
        report = layout_of(self.refs, self.latent, control_index=0)
        layout = report["layout"]
        self.assertEqual(report["audio_rows"], target_geometry(15)[2] * 2)
        self.assertTrue(bool(layout.audio_update[-report["audio_rows"]:].all()))
        self.assertEqual(int(layout.audio_pos.numel()), report["audio_rows"])

    def test_a_broken_control_is_rejected(self):
        broken = [dict(block) for block in self.refs]
        broken[0] = dict(broken[0], latent=broken[0]["latent"][:, :, :3])
        broken[0]["latent_t"] = 3
        with self.assertRaises(ValueError) as raised:
            layout_of(broken, self.latent, control_index=0)
        self.assertIn("[SpatialDirector Aligned Previs]", str(raised.exception))


class ReferencePreservationTests(unittest.TestCase):
    def test_images_keep_their_own_reference_latents(self):
        images = {"ref_image_1": torch.rand(1, 200, 300, 3), "ref_image_2": torch.rand(1, 128, 128, 3)}
        vae = FakeVideoVAE()
        result = run(FakeClip(), vae, {"ref_video_1": previs(22)}, images=images)
        refs = refs_of(result)
        self.assertEqual([block["kind"] for block in refs], ["image", "image", "video"])
        for block in refs[:2]:
            self.assertEqual(block["latent"].shape[1], 24)
            self.assertNotIn("latent_t", block)
        # the control block is the aligned one
        self.assertEqual(tuple(refs[2]["latent"].shape[2:]), (7, HEIGHT // 16, WIDTH // 16))

    def test_other_reference_videos_keep_the_stock_treatment(self):
        result = run(FakeClip(), FakeVideoVAE(),
                     {"ref_video_1": previs(22), "ref_video_2": previs(22)}, index=2)
        refs = refs_of(result)
        self.assertEqual([block["kind"] for block in refs], ["video", "video"])
        stock_block, control = refs
        self.assertEqual(stock_block["latent"].shape[3], 12)   # 320x192 stock canvas
        self.assertEqual(stock_block["latent"].shape[4], 20)
        self.assertEqual(control["latent"].shape[3], HEIGHT // 16)

    def test_audio_references_are_preserved(self):
        result = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)},
                     audios={"ref_audio_1": audio(), "ref_audio_2": audio()},
                     video_audios={"ref_video_audio_1": None}, audio_vae=FakeAudioVAE())
        refs = refs_of(result)
        self.assertEqual([block["kind"] for block in refs], ["video", "audio", "audio"])
        for block in refs[1:]:
            self.assertGreater(block["ref_audio_t"], 0)
        report = layout_of(refs, result.result[1], control_index=0)
        self.assertGreater(int(report["layout"].audio_pos.numel()), report["audio_rows"])

    def test_control_video_is_not_duplicated(self):
        result = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)},
                     images={"ref_image_1": torch.rand(1, 200, 300, 3)})
        refs = refs_of(result)
        videos = [block for block in refs if block["kind"] in ("video", "video_audio")]
        self.assertEqual(len(videos), 1)
        self.assertIs(videos[0], refs[-1])
        self.assertNotIn("minimax_keyframes", result.result[0][0][1])

    def test_prompt_is_passed_unchanged(self):
        clip = FakeClip()
        run(clip, FakeVideoVAE(), {"ref_video_1": previs(22)})
        self.assertEqual(clip.prompts, [PROMPT])

    def test_qwen_sees_two_fps_of_the_aligned_sequence(self):
        clip = FakeClip()
        run(clip, FakeVideoVAE(), {"ref_video_1": previs(22)})
        items = clip.ref_items[0]
        self.assertEqual([item["type"] for item in items], ["video"])
        self.assertEqual(items[0]["data"].shape[0], 2)      # frames 0 and 12 of 22
        self.assertEqual(items[0]["timestamps"], [0.0, 0.5])
        self.assertEqual(tuple(items[0]["data"].shape[1:]), (HEIGHT, WIDTH, 3))


class SceneAgnosticTests(unittest.TestCase):
    def test_arbitrary_environment_and_cast_produce_the_same_packing(self):
        torch.manual_seed(7)
        scene_a = torch.rand(22, PREVIS_H, PREVIS_W, 3)
        scene_b = torch.rand(22, PREVIS_H, PREVIS_W, 3)
        first = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": scene_a})
        second = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": scene_b})
        one = layout_of(refs_of(first), first.result[1], control_index=0)
        two = layout_of(refs_of(second), second.result[1], control_index=0)
        self.assertTrue(torch.equal(one["layout"].position_ids, two["layout"].position_ids))
        self.assertEqual(one["control_tokens"], two["control_tokens"])
        self.assertEqual(one["temporal_offset"], two["temporal_offset"])

    def test_repeated_runs_leave_the_inputs_alone(self):
        frames = previs(22)
        images = {"ref_image_1": torch.rand(1, 200, 300, 3)}
        snapshot = (frames.clone(), images["ref_image_1"].clone())
        clip = FakeClip()
        first = run(clip, FakeVideoVAE(), {"ref_video_1": frames}, images=images)
        second = run(clip, FakeVideoVAE(), {"ref_video_1": frames}, images=images)
        self.assertTrue(torch.equal(frames, snapshot[0]))
        self.assertTrue(torch.equal(images["ref_image_1"], snapshot[1]))
        self.assertTrue(torch.equal(first.result[0][0][0], second.result[0][0][0]))
        self.assertTrue(torch.equal(first.result[1]["samples"].unbind()[0],
                                    second.result[1]["samples"].unbind()[0]))
        first_refs, second_refs = refs_of(first), refs_of(second)
        self.assertIsNot(first_refs, second_refs)
        self.assertIsNot(first_refs[-1], second_refs[-1])
        self.assertTrue(torch.equal(first_refs[-1]["latent"], second_refs[-1]["latent"]))


class ConfigurationErrorTests(unittest.TestCase):
    def test_on_without_a_reference_video_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            run(FakeClip(), FakeVideoVAE(), {})
        self.assertIn("no reference video", str(raised.exception))

    def test_on_without_a_vae_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            run(FakeClip(), None, {"ref_video_1": previs(22)})
        self.assertIn("video VAE", str(raised.exception))

    def test_index_outside_the_connected_videos_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)}, index=2)
        self.assertIn("PREVIS VIDEO INDEX", str(raised.exception))

    def test_soundtrack_on_the_control_previs_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)},
                video_audios={"ref_video_audio_1": audio()}, audio_vae=FakeAudioVAE())
        self.assertIn("ref_video_audio_1", str(raised.exception))

    def test_a_different_aspect_ratio_is_an_error(self):
        with self.assertRaises(ValueError) as raised:
            run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22, height=300, width=320)})
        self.assertIn("aspect", str(raised.exception))

    def test_a_small_aspect_difference_only_warns(self):
        result = run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22, height=200, width=320)})
        control = [block for block in refs_of(result) if block["kind"] == "video"][0]
        self.assertEqual(tuple(control["latent"].shape[2:]), (7, HEIGHT // 16, WIDTH // 16))


class DiagnosticsTests(unittest.TestCase):
    def test_report_has_the_documented_lines(self):
        verification = {"control_latent": (1, 24, 7, 14, 24), "target_latent": (1, 24, 7, 14, 24),
                        "control_tokens": 588, "target_tokens": 588, "temporal_offset": 145.0}
        text = console_report(1, 20, 22, 2, (320, 180), (384, 224), verification, 1)
        for label in ("[SpatialDirector Aligned Previs]", "  Control reference: Video 1",
                      "  Source frames: 20", "  Target frames: 22", "  Padded frames: 2",
                      "  Source resolution: 320x180", "  Target resolution: 384x224",
                      "  Control latent shape: (1, 24, 7, 14, 24)",
                      "  Target latent shape: (1, 24, 7, 14, 24)",
                      "  Control token count: 588", "  Target token count: 588",
                      "  Spatial RoPE match: PASS", "  Temporal offset: 145.000000",
                      "  Temporal RoPE match: PASS", "  Reference count: 1",
                      "  Audio conditioning: preserved", "  Status: ALIGNED"):
            self.assertIn(label, text)

    def test_report_is_logged(self):
        with mock.patch.object(aligned_previs.logging, "info") as info:
            run(FakeClip(), FakeVideoVAE(), {"ref_video_1": previs(22)})
        reports = [entry for entry in info.call_args_list
                   if entry.args[0].startswith("[SpatialDirector Aligned Previs]\n")]
        self.assertEqual(len(reports), 1)
        self.assertIn("  Status: ALIGNED", reports[0].args[0])


def load_node_pack():
    """Load the pack's ``__init__.py`` the way ComfyUI does, reusing the already imported package."""
    import importlib.util
    import sys
    from pathlib import Path

    import spatial_director
    from spatial_director import aligned_previs as real_aligned
    from spatial_director import nodes as real_nodes
    from spatial_director import structure_control as real_structure

    root = Path(__file__).resolve().parent.parent
    name = "spatialdirector_pack_under_test"
    spec = importlib.util.spec_from_file_location(name, root / "__init__.py",
                                                 submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    aliases = {name: module, name + ".spatial_director": spatial_director,
               name + ".spatial_director.nodes": real_nodes,
               name + ".spatial_director.structure_control": real_structure,
               name + ".spatial_director.aligned_previs": real_aligned}
    sys.modules.update(aliases)
    try:
        spec.loader.exec_module(module)
    finally:
        for key in aliases:
            sys.modules.pop(key, None)
    return module


class InstalledComfyUITests(unittest.TestCase):
    def test_the_node_is_registered_next_to_the_existing_ones(self):
        package = load_node_pack()
        extension = asyncio.run(package.comfy_entrypoint())
        nodes = asyncio.run(extension.get_node_list())
        identifiers = [node.define_schema().node_id for node in nodes]
        self.assertIn("SpatialDirectorAlignedPrevis", identifiers)
        for existing in ("SpatialDirectorPacket", "SpatialDirectorRender",
                         "SpatialDirectorDebugMap", "SpatialDirectorH3Compiler",
                         "SpatialDirectorStructureControl"):
            self.assertIn(existing, identifiers)
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_the_schema_keeps_the_stock_contract(self):
        schema = SpatialDirectorAlignedPrevis.define_schema()
        self.assertEqual(len(schema.outputs), 2)
        self.assertEqual(schema.outputs[0].display_name, "positive")
        self.assertEqual(schema.outputs[0].get_io_type(), "CONDITIONING")
        self.assertEqual(schema.outputs[1].get_io_type(), "LATENT")
        inputs = [argument.id for argument in schema.inputs]
        for required in ("clip", "vae", "audio_vae", "prompt", "width", "height", "length",
                         "ref_image_size", "aligned_previs", "previs_video_index",
                         "ref_images", "ref_videos", "ref_video_audios", "ref_audios"):
            self.assertIn(required, inputs)
        self.assertEqual(schema.category, "SpatialDirector")

    def test_the_installed_h3_api_still_matches(self):
        import comfy_extras.nodes_minimax_h3 as h3
        from comfy.ldm.minimax.model import PackedLayout
        from comfy.model_base import MiniMaxH3

        for helper in ("align_frame_count", "temporal_shape", "video_latent_t", "_empty_av_latent",
                       "_resize", "adapt_canvas", "_encode_ref_audio", "CANVAS_MULTIPLE",
                       "REF_IMAGE_SHORT_EDGE", "FPS"):
            self.assertTrue(hasattr(h3, helper), helper)
        self.assertTrue(callable(MiniMaxH3._cond_latents))
        layout = PackedLayout(5, 7, 14, 24, 37, keyframes=None, refs=None)
        self.assertEqual([segment[2] for segment in layout.segments], ["text", "audio", "video"])
        self.assertEqual(int(layout.img_update.sum()), 7 * 84)


if __name__ == "__main__":
    unittest.main()
