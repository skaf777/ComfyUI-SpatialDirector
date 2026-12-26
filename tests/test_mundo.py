import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from scene_fixtures import box, scene
from spatial_director.mundo import conditioning, pipeline, sampling, weights
from spatial_director.mundo.nodes import MundoH3Ref2VA, SpatialDirectorMundoPrevis


class MundoTests(unittest.TestCase):
    def test_previs_keeps_camera_cut_and_final_frame(self):
        source = json.dumps(scene(objects=[box("prop", "Prop", (0, 0, 3), (2, 2, 1))]))
        track = dict(track_id="prop", kind="object", picture_index=None, position=[0, 1, 3],
                     size=[2, 2, 1], right=[1, 0, 0], forward=[0, 0, 1], present=True)
        frames = [dict(frame_index=i, shot_index=int(i >= 2), character_poses=[], calibration={},
                       position=(0, 1, 0), target=target, fov_y_deg=50)
                  for i, target in enumerate(((0, 1, 4), (0, 1, 4), (4, 1, 0)))]
        packet = SimpleNamespace(unpack=lambda: dict(status="ready", tracks=[track], frames=frames))
        video, data = SpatialDirectorMundoPrevis.execute(source, packet).args
        self.assertEqual(len(video), 3)
        self.assertEqual(data["cut_frames"], [2])
        self.assertEqual(tuple(data["ids"].shape), tuple(video.shape[:3]))
        self.assertTrue(torch.equal(video[0], video[1]))
        self.assertFalse(torch.equal(video[1], video[2]))

    def test_examples_send_packet_scene_json_to_mundo_and_render(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        for filename in ("H3_Base_Studio_Mundo_Switch.json", "Mundo_LAB03_Test.json"):
            with self.subTest(filename=filename):
                graph = json.loads((examples / filename).read_text(encoding="utf-8"))
                nodes = {n["id"]: n for n in graph["nodes"]}
                links = {link[0]: link for link in graph["links"]}

                def source(node, port):
                    link = links[next(i["link"] for i in node["inputs"] if i["name"] == port)]
                    upstream = nodes[link[1]]
                    output = upstream["outputs"][link[2]]
                    self.assertIn(link[0], output["links"])
                    return upstream["id"], output["name"]

                mundo = next(n for n in nodes.values() if n["type"] == "SpatialDirectorMundoPrevis")
                packet, scene = source(mundo, "scene_json")
                render, world = source(mundo, "jit_world_data")
                self.assertEqual((nodes[packet]["type"], scene), ("SpatialDirectorPacket", "SCENE_JSON"))
                self.assertEqual((nodes[render]["type"], world), ("SpatialDirectorRender", "JIT_WORLD_DATA"))
                self.assertEqual(source(nodes[render], "scene_json"), (packet, scene))

    def test_posterior_uses_private_cpu_seed_and_fp16_roundtrip(self):
        mean = torch.full((1, 24, 2, 4, 4), 0.125)
        scale = torch.linspace(1.0, 3.0, 24)
        moments = torch.cat((mean, torch.full_like(mean, -2.0)), dim=1)
        before = torch.random.get_rng_state()
        noise = torch.randn(mean.shape, generator=torch.Generator("cpu").manual_seed(42))
        expected = ((mean + noise * torch.exp(torch.tensor(-1.0))).half().float() - 0.5) / scale.view(
            1, 24, 1, 1, 1
        )
        for _ in range(2):
            actual = conditioning.sample_moments(moments, torch.full((24,), 0.5), scale)
            self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_chat_and_vae_receive_the_same_order(self):
        clip = SimpleNamespace()
        calls = []

        def tokenize(text, minimax_ref_items=None):
            calls.append((text, minimax_ref_items))
            return {"qwen3vl_32b": [[len(calls)]]}

        clip.tokenize = tokenize
        clip.encode_from_tokens_scheduled = lambda tokens: [[tokens, {}]]
        video = torch.arange(124.0).view(124, 1, 1, 1).expand(-1, 480, 640, 3)
        tracks = [dict(picture_index=3, present=True, role="reference", track_id="actor")]
        pictures = {f"picture_{i}": torch.full((1, 480, 640, 3), i / 10) for i in (3, 5)}
        seen = []

        def encode_pixels(vae, frames):
            seen.append((len(frames), float(frames[0, 240, 320, 0])))
            return torch.zeros(1, 24, 37 if len(frames) == 124 else 1, 30, 40)

        with patch.object(conditioning, "posterior", side_effect=encode_pixels):
            cond, spans = conditioning.encode(
                clip,
                None,
                video,
                dict(ids=video[..., 0], tracks=tracks),
                "<Picture 3> in <Picture 5>",
                pictures,
            )
        prefix, (caption, items) = calls
        self.assertTrue(prefix[0].startswith("<|im_start|>system\n"))
        self.assertTrue(prefix[0].endswith("<|im_end|>\n<|im_start|>user\n"))
        self.assertEqual(caption, "<Picture 2> in <Picture 1><|im_end|>\n")
        self.assertEqual(items[0]["timestamps"], [i / 24 for i in range(0, 124, 12)])
        self.assertEqual(items[0]["data"][:, 0, 0, 0].tolist(), list(range(0, 124, 12)))
        self.assertEqual([x[0] for x in seen], [124, 1, 1])
        for item, (_, value) in zip(items[1:], seen[1:]):
            self.assertAlmostEqual(float(item["data"][0, 240, 320, 0]), value)
        self.assertEqual([p["mundo_role"] for p in spans], ["proxy", "context", "reference"])
        self.assertEqual(cond[0][0]["qwen3vl_32b"], [[1, 2]])

    def test_output_dimensions_and_proxy_duration(self):
        clip = MagicMock()
        clip.tokenize.return_value = {"qwen": [[1]]}
        clip.encode_from_tokens_scheduled.return_value = [[None, {}]]
        model = MagicMock()
        for source_length, length, guide_length in ((124, 22, 22), (124, 141, 124),
                                                     (111, 124, 111), (240, 243, 240)):
            video = torch.zeros(1).expand(source_length, 480, 640, 3)
            cuts = [111] if source_length == 240 else []
            with (patch.object(pipeline.MiniMaxH3SigmaShift, "execute",
                               return_value=SimpleNamespace(result=[model])),
                  patch.object(conditioning, "posterior", return_value=torch.zeros(1, 24, 2, 30, 40)) as vae):
                _, _, latent, sampler, _ = pipeline.prepare(
                    model, clip, object(), video, {"ids": video[..., 0], "tracks": [], "cut_frames": cuts},
                    "", {}, None, 0, width=320, height=224, length=length)
            v, a = latent["samples"].unbind()
            self.assertEqual(list(v.shape), [1, 24, (length - 5) // 17 * 5 + 2, 14, 20])
            self.assertEqual(sampler.extra_options["video_size"], v.numel())
            self.assertEqual(sampler.extra_options["audio_size"], a.numel())
            self.assertEqual(len(vae.call_args.args[1]), guide_length)
            self.assertIn(f"target contains {length} frames", clip.tokenize.call_args_list[-2].args[0])
            if cuts:
                self.assertIn("indices 111", clip.tokenize.call_args_list[-2].args[0])
            frames = clip.tokenize.call_args.kwargs["minimax_ref_items"][0]
            self.assertEqual(frames["timestamps"], [i / 24 for i in range(0, guide_length, 12)])

    def test_sparse_picture_order_and_simultaneous_replacement(self):
        tracks = [
            dict(picture_index=3, present=True, role="reference", track_id="actor"),
            dict(picture_index=6, present=True, role="context", track_id="wall"),
        ]
        plan = conditioning.picture_plan(tracks, {"picture_3": 3, "picture_6": 6, "picture_9": 9})
        self.assertEqual(
            [(e["source"], e["internal"], e["track_ids"]) for e in plan],
            [(6, 1, ["wall"]), (9, 2, []), (3, 3, ["actor"])],
        )
        self.assertEqual(
            conditioning.remap_prompt("Frame 6: <Picture 6> + <Picture 3>", plan),
            "Frame 6: <Picture 1> + <Picture 3>",
        )
        with self.assertRaisesRegex(ValueError, "unconnected"):
            conditioning.remap_prompt("<Picture 1>", plan)

    def test_dual_schedule_against_velocity_solver(self):
        vs, aus = sampling.schedule()

        def advance(x, sigma, i, pred, history):
            s, sn = sigma[i : i + 2].to(x)
            x0 = x + s * pred
            if len(history) >= 2 and sn > 0:
                sp, last = history[-1]
                lam = lambda v: ((1 - v) / v).log()
                out = (sn / s) * x + (1 - sn / s) * (
                    x0 + (lam(sn) - lam(s)) / (2 * (lam(s) - lam(sp))) * (x0 - last)
                )
            else:
                out = x + (sigma[i] - sigma[i + 1]).to(x) * pred
            history.append((s, x0))
            return out

        start = torch.tensor([[[0.1, -0.3, 0.7, 0.2]]])
        v, a = start.split(2, -1)
        history_v, history_a = [], []
        calls = 0

        def model(x, sigma):
            nonlocal calls, v, a
            i = calls
            xv, xa = x.split(2, -1)
            torch.testing.assert_close(xv, v, rtol=3e-5, atol=1e-6)
            torch.testing.assert_close(xa * (aus[i] / vs[i]), a, rtol=3e-5, atol=1e-6)
            pv, pa = (v * 0.3 + i * 0.01).sin(), (a * 0.7 - i * 0.02).cos()
            result = torch.cat([v + vs[i] * pv, 4 * (a + aus[i] * pa)], dim=-1)
            v = advance(v, vs, i, pv, history_v)
            a = advance(a, aus, i, pa, history_a)
            calls += 1
            return result

        result = sampling.sample(model, start, vs.float(), video_size=2, audio_size=2)
        self.assertEqual(calls, 32)
        torch.testing.assert_close(result, torch.cat([v, a * 4], dim=-1), atol=1e-6, rtol=3e-5)

    def test_official_checkpoint_contract(self):
        tensors = {"reference_view_embedding": torch.arange(5376.0)}
        block = SimpleNamespace(get_submodule=lambda name: SimpleNamespace(in_features=4, out_features=8))
        model = SimpleNamespace(blocks=[block] * 50, hidden_size=5376)
        for i in range(50):
            for target in weights.TARGETS:
                name = f"lora_unet_blocks_{i}_{target.replace('.', '_')}"
                tensors[name + ".alpha"] = torch.tensor(128.0)
                tensors[name + ".lora_down.weight"] = torch.zeros(128, 4)
                tensors[name + ".lora_up.weight"] = torch.zeros(8, 128)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "mundo_lora.safetensors")
            save_file(tensors, path)
            with safe_open(path, framework="pt") as f:
                weights.validate_checkpoint(f, model)
            tensors.pop("lora_unet_blocks_49_mlp_fc2.alpha")
            save_file(tensors, path)
            with safe_open(path, framework="pt") as f, self.assertRaisesRegex(ValueError, "49_mlp_fc2.alpha"):
                weights.validate_checkpoint(f, model)

    def test_schema_without_weights(self):
        with patch.object(weights, "files", return_value=[]):
            schema = MundoH3Ref2VA.define_schema()
        self.assertEqual(schema.node_id, "MundoH3Ref2VA")
        self.assertEqual(len(schema.outputs), 5)

    def test_strength_scales_bypass_and_subject_embedding_together(self):
        model = MagicMock()
        model.get_injections.return_value = []
        handle = MagicMock()
        handle.__enter__.return_value = handle
        handle.keys.return_value = ["reference_view_embedding", "layer"]
        handle.get_tensor.return_value = torch.ones(3)
        branch = MagicMock()
        with (patch.object(weights, "files", return_value=["mundo.safetensors"]),
              patch.object(weights.folder_paths, "get_full_path", return_value="mundo.safetensors"),
              patch.object(weights, "safe_open", return_value=handle),
              patch.object(weights, "validate_checkpoint"),
              patch.object(weights.comfy.sd, "load_bypass_lora_for_models", return_value=(branch, None)) as load,
              patch.object(weights, "bind_reference_embedding") as bind):
            weights.load(model, "mundo.safetensors", [], .65)
        self.assertEqual(load.call_args.args[3], .65)
        torch.testing.assert_close(bind.call_args.args[1], torch.full((3,), .65))

    def test_strength_zero_skips_checkpoint_and_binding(self):
        model = MagicMock()
        with (patch.object(weights, "files", side_effect=AssertionError),
              patch.object(weights, "load", side_effect=AssertionError),
              patch.object(conditioning, "encode", return_value=("cond", [])),
              patch.object(pipeline.MiniMaxH3SigmaShift, "execute",
                           return_value=SimpleNamespace(result=[model])) as shift,
              patch.object(pipeline, "_empty_av_latent", return_value=("latent", 124)),
              patch.object(sampling, "sampler", return_value=("sampler", "sigmas"))):
            result = pipeline.prepare(model, object(), object(), object(), {}, "", {}, None, 0)
        shift.assert_called_once_with(model, 12.0, 3.0)
        self.assertEqual(result[1:], ("cond", "latent", "sampler", "sigmas"))
