import unittest
from unittest import mock

import torch
from comfy.nested_tensor import NestedTensor
from comfy.ldm.minimax.model import PackedLayout
from comfy.model_base import MiniMaxH3

from spatial_director.structure_control import SpatialDirectorStructureControl


class FakeVAE:
    def __init__(self):
        self.pixels = None

    def encode(self, pixels):
        self.pixels = pixels
        frames, h, w, _ = pixels.shape
        return torch.zeros(1, 24, 2 + 5 * ((frames - 5) // 17), h // 16, w // 16)


def inputs():
    video = torch.zeros(1, 24, 7, 4, 6)
    audio = torch.zeros(1, 32, 2, 37)
    latent = {"samples": NestedTensor((video, audio))}
    image = torch.zeros(1, 24, 1, 4, 6)
    refs = [{"kind": "image", "latent_h": 4, "latent_w": 6, "latent": image} for _ in range(9)]
    refs.append({"kind": "video", "latent_t": 7, "latent_h": 4, "latent_w": 6,
                 "ref_audio_t": 0, "latent": video, "audio_latent": None})
    positive = [[torch.zeros(1, 10, 4), {"minimax_refs": refs, "minimax_token_tags": "tags", "other": "unchanged"}]]
    return latent, positive, refs


class StructureControlTests(unittest.TestCase):
    def test_off_is_exact_passthrough_without_optional_inputs(self):
        latent, positive, _ = inputs()
        model = object()
        result = SpatialDirectorStructureControl.execute(model, positive, latent, False, "missing.safetensors").result
        self.assertIs(result[0], model)
        self.assertIs(result[1], positive)

    def test_refs_and_guide_are_packed_together(self):
        latent, positive, refs = inputs()
        vae = FakeVAE()
        model = object()
        result = SpatialDirectorStructureControl.execute(model, positive, latent, True, "none", 1,
                                                          torch.zeros(22, 32, 32, 3), vae).result
        metadata = result[1][0][1]
        self.assertIs(result[0], model)
        self.assertIs(metadata["minimax_refs"], refs)
        self.assertEqual(metadata["minimax_token_tags"], "tags")
        self.assertEqual(metadata["other"], "unchanged")
        self.assertNotIn("minimax_keyframes", positive[0][1])
        self.assertEqual(tuple(vae.pixels.shape), (22, 64, 96, 3))
        keyframes = metadata["minimax_keyframes"]
        payload = MiniMaxH3._cond_latents(keyframes, refs)
        layout = PackedLayout(10, 7, 4, 6, 37, keyframes=keyframes, refs=refs)
        kinds = [segment[2] for segment in layout.segments]
        self.assertEqual(kinds, ["text", "cond"] + ["ref_img"] * 10 + ["audio", "video"])
        self.assertEqual(len(payload["cond_video_latents"]), 11)
        self.assertEqual(sum(z.shape[2] * (z.shape[3] // 2) * (z.shape[4] // 2)
                             for z in payload["cond_video_latents"]), int((~layout.img_update).sum()))
        cond = layout.segments[1][0]
        target = layout.segments[-1][0]
        self.assertTrue(torch.equal(layout.position_ids[cond:cond + 42], layout.position_ids[target:target + 42]))

    def test_existing_keyframe_and_lora_strength(self):
        latent, positive, _ = inputs()
        old = {"resolved_frame_index": 0, "latent": torch.zeros(1, 24, 1, 4, 6)}
        positive[0][1]["minimax_keyframes"] = [old]
        loader = mock.Mock()
        loader.load.return_value = ("patched",)
        module = mock.Mock()
        module.SolarRendererLoraLoader.return_value = loader
        with mock.patch("spatial_director.structure_control.importlib.util.module_from_spec", return_value=module), \
             mock.patch("spatial_director.structure_control.importlib.util.spec_from_file_location") as spec:
            spec.return_value.loader.exec_module.return_value = None
            result = SpatialDirectorStructureControl.execute("original", positive, latent, True, "control.safetensors", 0.6,
                                                              torch.zeros(22, 64, 96, 3), FakeVAE()).result
        self.assertEqual(result[0], "patched")
        loader.load.assert_called_once_with("original", "control.safetensors", 0.6)
        self.assertIs(result[1][0][1]["minimax_keyframes"][1], old)


if __name__ == "__main__":
    unittest.main()
