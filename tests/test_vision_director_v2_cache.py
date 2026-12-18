"""Tests of the persistent response cache of SpatialDirector Vision Director V2.

Every HTTP request is replaced at ``vision_client.post_chat``; every test uses temporary gallery
and user/cache directories. No real model, server or network is involved.
"""

import io
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from keyframe_fixtures import PNG, storyboard
from spatial_director.cinematic_keyframes import (director_cache, library as store,
                                                   vision_analysis, vision_client,
                                                   vision_director)
from spatial_director.cinematic_keyframes.contracts import build_keyframe_data, load_keyframe_data
from spatial_director.cinematic_keyframes.resolver import resolve
from spatial_director.cinematic_keyframes.unified_nodes import (
    SpatialDirectorVisionDirectorV2,
)

LIBRARY = "CACHELIB"
SCENE = json.dumps({"characters": [{"char_id": "chara", "name": "Chara", "picture": 1}]})

ANALYSIS = {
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
}


def response_text(*, analysis=True, bindings=True, camera=True, body="Chara works at the bench.",
                  extra=""):
    base = storyboard(
        [{"shot_id": "shot_01", "card_id": "K01", "anchor": "shot_start", "reason": "fits"}]
        if bindings else None,
        camera=camera,
        body=body + extra,
    )
    if analysis and camera:
        block = ("[KEYFRAME ANALYSIS]\n"
                 + json.dumps(ANALYSIS, ensure_ascii=False)
                 + "\n[/KEYFRAME ANALYSIS]")
        if bindings:
            base = base.replace("[KEYFRAME BINDINGS]", block + "\n\n[KEYFRAME BINDINGS]")
        else:
            base += "\n\n" + block
    return base


def partial_response_text():
    base = storyboard(
        [
            {"shot_id": "shot_01", "card_id": "K01", "anchor": "shot_start", "reason": "fits"},
            {"shot_id": "shot_02", "card_id": "K99", "anchor": "shot_start",
             "reason": "unknown card"},
        ],
        camera=True,
        body="Chara works at the bench.",
    )
    block = ("[KEYFRAME ANALYSIS]\n"
             + json.dumps(ANALYSIS, ensure_ascii=False)
             + "\n[/KEYFRAME ANALYSIS]")
    return base.replace("[KEYFRAME BINDINGS]", block + "\n\n[KEYFRAME BINDINGS]")


class HttpRecorder:
    def __init__(self, text=None, *, finish_reason="stop", include_finish=True, on_call=None,
                 error=None):
        self.text = response_text() if text is None else text
        self.finish_reason = finish_reason
        self.include_finish = include_finish
        self.on_call = on_call
        self.error = error
        self.calls = 0
        self.payload = None
        self.api_key = None
        self.lock = threading.Lock()

    def __call__(self, base_url, payload, api_key, timeout):
        with self.lock:
            self.calls += 1
            self.payload = payload
            self.api_key = api_key
        if self.on_call:
            self.on_call()
        if self.error is not None:
            raise self.error
        choice = {"message": {"content": self.text}}
        if self.include_finish:
            choice["finish_reason"] = self.finish_reason
        return ({"choices": [choice]}, [])


class CacheTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_v2_cache_")
        self.library_root = os.path.join(self.root, "libraries")
        self.cache_root = os.path.join(self.root, "vision_director_v2_cache_v1")
        self.previous_library = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        self.previous_cache = os.environ.get("SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.library_root
        os.environ["SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT"] = self.cache_root
        self.manifest = store.add_images(LIBRARY, [
            {"filename": "k01.png", "data": PNG, "description": "K01 description"},
            {"filename": "k02.png", "data": PNG, "description": "K02 description"},
            {"filename": "k03.png", "data": PNG, "description": "K03 description"},
        ])
        self.images = [
            (torch.arange(1 * 4 * 4 * 3, dtype=torch.float32).reshape(1, 4, 4, 3) + index)
            for index in range(9)
        ]

    def tearDown(self):
        if self.previous_library is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous_library
        if self.previous_cache is None:
            os.environ.pop("SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT"] = self.previous_cache
        shutil.rmtree(self.root, ignore_errors=True)

    def arguments(self, **overrides):
        values = dict(
            system_prompt="EXTERNAL DIRECTOR SKILL",
            keyframe_skill="EXTERNAL KEYFRAME SKILL",
            storyboard_input="Direct the lab scene.",
            scene_json=SCENE,
            library=LIBRARY,
            enabled=False,
            provider="OpenAI Compatible / Local",
            base_url="http://localhost:1234/v1",
            model="qwen-vl",
            api_key="secret-api-key",
            temperature=0.5,
            top_p=0.8,
            top_k=10,
            max_tokens=2048,
            seed=3,
            thinking="AUTO",
            timeout=30,
            image_analysis_size="512 px",
            image_quality=90,
            max_request_mb=0.0,
        )
        for index, image in enumerate(self.images, 1):
            values[f"image_{index}"] = image
        values.update(overrides)
        return values

    def run_director(self, recorder=None, **overrides):
        recorder = recorder or HttpRecorder()
        arguments = self.arguments(**overrides)
        with mock.patch.object(vision_client, "post_chat", recorder):
            result = SpatialDirectorVisionDirectorV2.execute(**arguments)
        return result, recorder

    def cache_files(self):
        root = Path(self.cache_root)
        if not root.is_dir():
            return []
        return sorted(path for path in root.iterdir()
                      if path.is_file() and len(path.name) == 69 and path.name.endswith(".json"))

    def cache_text(self):
        return "\n".join(path.read_text(encoding="utf-8") for path in self.cache_files())

    def stored_key(self):
        files = self.cache_files()
        self.assertEqual(len(files), 1)
        return files[0].stem

    def assert_cache_status(self, result, status):
        self.assertIn(f"[SpatialDirector Vision Director V2] CACHE {status}",
                      result.args[2])

    def make_valid_payload(self, marker="x", size=0):
        return {
            "storyboard_result": "Story " + marker + (" " * size),
            "raw_response": "raw " + marker + (" " * size),
            "usage": {
                "references": 0,
                "cinematic_keyframes": 0,
                "request_bytes": 10,
                "request_limit_bytes": 1024,
                "image_analysis_size": "512 px",
            },
            "finish_reason": "stop",
        }


class FirstRunAndHitTests(CacheTestCase):
    def test_first_execute_miss_then_repeat_hit_with_new_tensors(self):
        recorder = HttpRecorder()
        first, _ = self.run_director(recorder)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(first, "MISS")
        self.assert_cache_status(first, "STORED")
        self.assertEqual(len(self.cache_files()), 1)
        self.assertRegex(self.cache_files()[0].name, r"^[0-9a-f]{64}\.json$")

        cloned = [image.clone() for image in self.images]
        second_recorder = HttpRecorder()
        second, _ = self.run_director(second_recorder, **{
            f"image_{index}": image for index, image in enumerate(cloned, 1)
        })
        self.assertEqual(second_recorder.calls, 0)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(second, "HIT")
        self.assertIn("API requests: none", second.args[2])
        self.assertEqual(first.args[0], second.args[0])
        self.assertEqual(first.args[3], second.args[3])
        self.assertEqual(first.args[1], second.args[1])
        payload = json.loads(second.args[1])
        self.assertFalse(payload["enabled"])
        self.assertFalse(payload["bindings"]["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        # HIT must not claim the images were sent or analyses stored in this run.
        self.assertNotIn("References sent:", second.args[2])
        self.assertIn("References in original request", second.args[2])
        self.assertIn("Analysis entries persisted: 0", second.args[2])

    def test_new_cache_instance_restart_and_eviction_hit(self):
        recorder = HttpRecorder()
        self.run_director(recorder)
        self.assertEqual(recorder.calls, 1)
        self.assertIsNot(director_cache.get_v2_director_cache(),
                         director_cache.get_v2_director_cache())
        # A fresh execute call with a new cache instance and freshly allocated tensors.
        again = HttpRecorder()
        result, _ = self.run_director(again, **{
            f"image_{index}": image.clone() for index, image in enumerate(self.images, 1)
        })
        self.assertEqual(again.calls, 0)
        self.assert_cache_status(result, "HIT")
        self.assertEqual(recorder.calls, 1)

    def test_first_miss_matches_legacy_direct_outputs(self):
        recorder = HttpRecorder()
        result, _ = self.run_director(recorder)
        baseline_recorder = HttpRecorder()
        manifest = store.copy_manifest_for_runtime(LIBRARY, enabled=False)
        manifest["enabled"] = False
        direct_args = dict(
            system_prompt="EXTERNAL DIRECTOR SKILL",
            keyframe_skill="EXTERNAL KEYFRAME SKILL",
            storyboard_input="Direct the lab scene.",
            scene_json=SCENE,
            shot_library_json=json.dumps(manifest, ensure_ascii=False),
            reference_images=self.images,
            provider="OpenAI Compatible / Local",
            base_url="http://localhost:1234/v1",
            model="qwen-vl",
            api_key="secret-api-key",
            temperature=0.5,
            top_p=0.8,
            top_k=10,
            max_tokens=2048,
            seed=3,
            thinking="AUTO",
            timeout=30,
            image_analysis_size="512 px",
            image_quality=90,
            max_request_mb=0.0,
            chat=baseline_recorder,
        )
        baseline = vision_director.direct(**direct_args)
        expected_clean = resolve(baseline.storyboard_result,
                                 json.dumps(manifest, ensure_ascii=False),
                                 enabled=False).clean_storyboard
        self.assertEqual(result.args[0], expected_clean)
        self.assertEqual(result.args[3], baseline.raw_response)
        self.assertFalse(json.loads(result.args[1])["enabled"])
        self.assertIn("SPATIALDIRECTOR VISION DIRECTOR", result.args[2])
        self.assertIn("CACHE MISS", result.args[2])
        self.assertIn("CACHE STORED", result.args[2])

    def test_off_gallery_changes_analysis_unused_photo_and_skill_still_hit(self):
        recorder = HttpRecorder()
        first, _ = self.run_director(recorder, enabled=False)
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(len(self.cache_files()), 1)

        card = store.find_card(self.manifest, "K01")
        store.save_analysis(LIBRARY, [{
            "card_id": card["card_id"], "image_sha256": card["sha256"],
            "analysis": {"description": "analysed"}, "description": "analysed",
            "cache_key": "key",
        }])
        store.update_card(LIBRARY, card["card_id"], description="renamed description")
        store.add_images(LIBRARY, [{"filename": "unused.png", "data": PNG,
                                    "description": "unused extra photo"}])
        second_recorder = HttpRecorder()
        second, _ = self.run_director(
            second_recorder, enabled=False, keyframe_skill="OTHER KEYFRAME SKILL")
        self.assertEqual(second_recorder.calls, 0)
        self.assert_cache_status(second, "HIT")
        self.assertEqual(first.args[0], second.args[0])
        payload = json.loads(second.args[1])
        self.assertFalse(payload["enabled"])
        self.assertFalse(payload["bindings"]["enabled"])
        self.assertEqual(len(payload["manifest"]["cards"]), 4)
        self.assertFalse(payload["manifest"]["enabled"])
        self.assertEqual(len(self.cache_files()), 1)

    def test_external_sampler_seed_is_not_an_input(self):
        recorder = HttpRecorder()
        self.run_director(recorder, **{"sampler_seed": 999, "comfy_seed": 123})
        self.assertEqual(recorder.calls, 1)
        again = HttpRecorder()
        result, _ = self.run_director(again, **{"sampler_seed": 555})
        self.assertEqual(again.calls, 0)
        self.assert_cache_status(result, "HIT")


class KeySensitivityTests(CacheTestCase):
    def test_each_real_input_change_misses_and_repeats_hit(self):
        recorder = HttpRecorder()
        base_result, _ = self.run_director(recorder)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(base_result, "STORED")

        def same_sum_changed(image):
            changed = image.clone()
            changed[0, 0, 0, 0] = changed[0, 0, 0, 0] + 1.0
            changed[0, 0, 0, 1] = changed[0, 0, 0, 1] - 1.0
            return changed

        variants = [
            {"system_prompt": "OTHER SYSTEM"},
            {"storyboard_input": "Another staging request."},
            {"scene_json": json.dumps({"characters": [
                {"char_id": "chara", "name": "Chara", "picture": 1},
                {"char_id": "irma", "name": "Irma", "picture": 2},
            ]})},
            {"image_1": self.images[1], "image_2": self.images[0]},
            {"image_1": same_sum_changed(self.images[0])},
            {"image_1": self.images[0].to(torch.float16)},
            {"image_1": torch.zeros(1, 4, 8, 3)},
            {"seed": 99},
            {"model": "other-vl"},
            {"base_url": "http://localhost:9876/v1"},
            {"api_key": "another-secret"},
            {"provider": "DeepSeek"},
            {"temperature": 0.6},
            {"top_p": 0.75},
            {"top_k": 0},
            {"max_tokens": 4096},
            {"thinking": "ON"},
            {"timeout": 31},
            {"image_analysis_size": "768 px"},
            {"image_quality": 85},
            {"max_request_mb": 1.0},
        ]
        expected_calls = 1
        for overrides in variants:
            before = expected_calls
            variant_recorder = HttpRecorder()
            result, _ = self.run_director(variant_recorder, **overrides)
            expected_calls += 1
            self.assertEqual(variant_recorder.calls, 1,
                             f"variant did not miss: {sorted(overrides)}")
            self.assert_cache_status(result, "MISS")
            self.assert_cache_status(result, "STORED")

            repeat_recorder = HttpRecorder()
            repeated, _ = self.run_director(repeat_recorder, **overrides)
            self.assertEqual(repeat_recorder.calls, 0,
                             f"variant did not hit on repeat: {sorted(overrides)}")
            self.assert_cache_status(repeated, "HIT")
        self.assertGreaterEqual(len(self.cache_files()), len(variants) + 1)
        self.assertEqual(before + 1, expected_calls)


class ActiveGalleryCacheTests(CacheTestCase):
    def test_on_first_miss_stores_and_repeat_hit_keeps_current_snapshot(self):
        recorder = HttpRecorder(response_text())
        first, _ = self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(first, "MISS")
        self.assert_cache_status(first, "STORED")
        first_payload = json.loads(first.args[1])
        self.assertTrue(first_payload["enabled"])
        self.assertEqual(len(first_payload["bindings"]["bindings"]), 1)
        self.assertEqual(store.load_manifest(LIBRARY)["analysis_revision"], 1)

        hit_recorder = HttpRecorder()
        with mock.patch.object(vision_client, "post_chat", hit_recorder), \
             mock.patch.object(vision_client, "tensor_data_url",
                               side_effect=AssertionError("JPEG encoder called on HIT")), \
             mock.patch.object(vision_client, "bytes_data_url",
                               side_effect=AssertionError("gallery encoder called on HIT")), \
             mock.patch.object(vision_analysis, "persist_analysis",
                               side_effect=AssertionError("persist_analysis called on HIT")), \
             mock.patch.object(store, "save_analysis",
                               side_effect=AssertionError("save_analysis called on HIT")), \
             mock.patch.object(vision_director, "direct",
                               side_effect=AssertionError("direct called on HIT")):
            fresh_args = self.arguments(enabled=True)
            fresh_args.update({
                f"image_{index}": image.clone() for index, image in enumerate(self.images, 1)
            })
            second = SpatialDirectorVisionDirectorV2.execute(**fresh_args)
        self.assertEqual(hit_recorder.calls, 0)
        self.assert_cache_status(second, "HIT")
        self.assertEqual(first.args[0], second.args[0])
        self.assertEqual(first.args[3], second.args[3])
        self.assertEqual(first.args[1], second.args[1])
        self.assertEqual(store.load_manifest(LIBRARY)["analysis_revision"], 1)

    def test_on_revision_or_description_change_hits_and_uses_current_snapshot(self):
        recorder = HttpRecorder()
        first, _ = self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 1)
        card = store.find_card(store.load_manifest(LIBRARY), "K01")
        store.update_card(LIBRARY, card["card_id"], description="owner edited description")
        store.save_analysis(LIBRARY, [{
            "card_id": card["card_id"], "image_sha256": card["sha256"],
            "analysis": {"description": "owner analysis"},
            "description": "owner edited description", "cache_key": "owner",
        }])
        revision_before = store.load_manifest(LIBRARY)["analysis_revision"]
        self.assertEqual(revision_before, 2)

        hit_recorder = HttpRecorder()
        with mock.patch.object(vision_analysis, "persist_analysis",
                               side_effect=AssertionError("analysis overwritten on HIT")):
            second, _ = self.run_director(hit_recorder, enabled=True)
        self.assertEqual(hit_recorder.calls, 0)
        self.assert_cache_status(second, "HIT")
        self.assertEqual(first.args[0], second.args[0])
        payload = json.loads(second.args[1])
        current_card = next(card for card in payload["manifest"]["cards"]
                            if card["code"] == "K01")
        self.assertEqual(current_card["description"], "owner edited description")
        self.assertEqual(payload["manifest"]["analysis_revision"], 2)
        self.assertEqual(store.load_manifest(LIBRARY)["analysis_revision"], revision_before)
        self.assertEqual(len(payload["bindings"]["bindings"]), 1)

    def test_off_and_on_use_separate_entries_and_off_stays_disabled(self):
        recorder = HttpRecorder()
        off_first, _ = self.run_director(recorder, enabled=False)
        self.assertEqual(recorder.calls, 1)
        on_result, _ = self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 2)
        self.assert_cache_status(on_result, "MISS")
        off_again, _ = self.run_director(HttpRecorder(), enabled=False)
        self.assertEqual(recorder.calls, 2)
        self.assert_cache_status(off_again, "HIT")
        self.assertFalse(json.loads(off_again.args[1])["enabled"])
        on_again, _ = self.run_director(HttpRecorder(), enabled=True)
        self.assertEqual(recorder.calls, 2)
        self.assert_cache_status(on_again, "HIT")
        self.assertTrue(json.loads(on_again.args[1])["enabled"])
        self.assertEqual(off_first.args[0], off_again.args[0])
        self.assertEqual(on_result.args[0], on_again.args[0])
        self.assertEqual(len(self.cache_files()), 2)

    def test_on_changed_active_image_bytes_miss_with_new_key(self):
        recorder = HttpRecorder()
        self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 1)
        from PIL import Image

        buffer = io.BytesIO()
        Image.new("RGB", (6, 5), (10, 200, 30)).save(buffer, "PNG")
        new_data = buffer.getvalue()
        manifest = store.load_manifest(LIBRARY)
        card = store.find_card(manifest, "K01")
        store.image_path(LIBRARY, card).write_bytes(new_data)
        card["sha256"] = store.sha256_bytes(new_data)
        store.save_manifest(LIBRARY, manifest)
        second, _ = self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 2)
        self.assert_cache_status(second, "MISS")
        self.assertEqual(len(self.cache_files()), 2)

    def test_tampered_or_deleted_active_card_never_hits_and_keeps_standard_error(self):
        recorder = HttpRecorder()
        self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 1)
        card = store.find_card(store.load_manifest(LIBRARY), "K01")
        path = store.image_path(LIBRARY, card)
        path.write_bytes(PNG + b"tampered")
        with mock.patch.object(vision_client, "post_chat", recorder):
            with self.assertRaises(ValueError) as caught:
                SpatialDirectorVisionDirectorV2.execute(**self.arguments(enabled=True))
        self.assertEqual(recorder.calls, 1)
        self.assertIn("sha256", str(caught.exception).lower())

        path.unlink()
        with mock.patch.object(vision_client, "post_chat", recorder):
            with self.assertRaises(ValueError) as caught_missing:
                SpatialDirectorVisionDirectorV2.execute(**self.arguments(enabled=True))
        self.assertEqual(recorder.calls, 1)
        self.assertIn("missing", str(caught_missing.exception).lower())

    def test_on_snapshot_guard_change_during_request_is_not_stored(self):
        def mutate():
            store.add_images(LIBRARY, [{"filename": "late.png", "data": PNG}])

        recorder = HttpRecorder(response_text(), on_call=mutate)
        result, _ = self.run_director(recorder, enabled=True)
        self.assertEqual(recorder.calls, 1)
        self.assertIn("SNAPSHOT GUARD", result.args[2])
        self.assert_cache_status(result, "NOT STORED")
        self.assertEqual(self.cache_files(), [])

    def test_missing_bindings_and_partial_resolver_results_are_cacheable(self):
        recorder = HttpRecorder(response_text(bindings=False))
        first, _ = self.run_director(recorder, enabled=True)
        self.assert_cache_status(first, "STORED")
        self.assertEqual(recorder.calls, 1)
        second, _ = self.run_director(HttpRecorder(), enabled=True)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(second, "HIT")
        self.assertEqual(first.args[0], second.args[0])

        partial_recorder = HttpRecorder(partial_response_text())
        partial_args = self.arguments(enabled=True, seed=77)
        with mock.patch.object(vision_client, "post_chat", partial_recorder):
            partial_first = SpatialDirectorVisionDirectorV2.execute(**partial_args)
        self.assertEqual(partial_recorder.calls, 1)
        self.assertIn("PARTIAL", partial_first.args[2])
        self.assert_cache_status(partial_first, "STORED")
        with mock.patch.object(vision_client, "post_chat", HttpRecorder()):
            partial_second = SpatialDirectorVisionDirectorV2.execute(**partial_args)
        self.assertEqual(partial_recorder.calls, 1)
        self.assert_cache_status(partial_second, "HIT")


class EligibilityAndCorruptionTests(CacheTestCase):
    def test_length_and_content_filter_are_not_stored(self):
        for index, finish in enumerate(("length", "content_filter", "tool_calls")):
            seed = 10 + index
            recorder = HttpRecorder(response_text(), finish_reason=finish)
            result, _ = self.run_director(recorder, seed=seed)
            self.assertEqual(recorder.calls, 1)
            self.assert_cache_status(result, "NOT STORED")
            self.assertIn(f"finish_reason={finish}", result.args[2])
            self.assertEqual(self.cache_files(), [])
            # The bad answer is not read on the next execute.
            next_recorder = HttpRecorder()
            self.run_director(next_recorder, seed=seed)
            self.assertEqual(next_recorder.calls, 1)
            # Remove the valid follow-up entry so the next iteration starts clean.
            for path in self.cache_files():
                path.unlink()
        self.assertEqual(self.cache_files(), [])

    def test_missing_finish_reason_is_stored_only_with_structural_completeness(self):
        recorder = HttpRecorder(response_text(), include_finish=False)
        first, _ = self.run_director(recorder, seed=11)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(first, "STORED")
        second, _ = self.run_director(HttpRecorder(), seed=11)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(second, "HIT")

        broken = HttpRecorder(response_text(camera=False), include_finish=False)
        bad_args = self.arguments(seed=12)
        with mock.patch.object(vision_client, "post_chat", broken):
            bad_result = SpatialDirectorVisionDirectorV2.execute(**bad_args)
        self.assert_cache_status(bad_result, "NOT STORED")
        self.assertIn("[CAMERA JSON]", bad_result.args[2])
        self.assertEqual(len(self.cache_files()), 1)

    def test_broken_camera_and_service_blocks_are_not_stored(self):
        no_camera = response_text(camera=False)
        recorder = HttpRecorder(no_camera)
        result, _ = self.run_director(recorder, seed=20)
        self.assert_cache_status(result, "NOT STORED")
        self.assertIn("CAMERA JSON", result.args[2])
        self.assertEqual(self.cache_files(), [])

        invalid_camera = response_text().replace(
            "[CAMERA JSON]", "[CAMERA JSON]").replace(
            '"schema": "spatialdirector.camera/1"', '"schema": BROKEN')
        invalid_camera = invalid_camera.replace("\"schema\": BROKEN", "\"schema\": ")
        recorder2 = HttpRecorder(invalid_camera)
        result2, _ = self.run_director(recorder2, seed=21)
        self.assert_cache_status(result2, "NOT STORED")

        truncated = response_text().replace("[/KEYFRAME BINDINGS]", "")
        recorder3 = HttpRecorder(truncated)
        result3, _ = self.run_director(recorder3, seed=22)
        self.assert_cache_status(result3, "NOT STORED")
        self.assertEqual(self.cache_files(), [])

        truncated_analysis = response_text().replace("[/KEYFRAME ANALYSIS]", "")
        recorder4 = HttpRecorder(truncated_analysis)
        result4, _ = self.run_director(recorder4, seed=23)
        self.assert_cache_status(result4, "NOT STORED")
        self.assertEqual(self.cache_files(), [])

    def test_transport_error_is_not_stored_and_next_execute_requests_again(self):
        failing = HttpRecorder(error=vision_client.VisionClientError("HTTP 500: fake failure",
                                                                     status=500))
        with mock.patch.object(vision_client, "post_chat", failing):
            with self.assertRaises(vision_client.VisionClientError):
                SpatialDirectorVisionDirectorV2.execute(**self.arguments(seed=30))
        self.assertEqual(failing.calls, 1)
        self.assertEqual(self.cache_files(), [])

        good = HttpRecorder()
        result, _ = self.run_director(good, seed=30)
        self.assertEqual(good.calls, 1)
        self.assert_cache_status(result, "STORED")

    def test_empty_answer_is_not_stored(self):
        empty = HttpRecorder("   ")
        with mock.patch.object(vision_client, "post_chat", empty):
            with self.assertRaises(vision_client.VisionClientError):
                SpatialDirectorVisionDirectorV2.execute(**self.arguments(seed=31))
        self.assertEqual(empty.calls, 1)
        self.assertEqual(self.cache_files(), [])

    def test_api_key_in_answer_is_not_stored_or_leaked(self):
        leaked_text = response_text(extra=" secret-api-key")
        recorder = HttpRecorder(leaked_text)
        result, _ = self.run_director(recorder, seed=32)
        self.assert_cache_status(result, "NOT STORED")
        self.assertIn("authentication value", result.args[2])
        self.assertEqual(self.cache_files(), [])
        self.assertNotIn("secret-api-key", result.args[2])
        self.assertNotIn("secret-api-key", result.args[1])

    def test_corrupt_cache_entries_miss_never_use_damaged_data(self):
        recorder = HttpRecorder()
        first, _ = self.run_director(recorder)
        self.assertEqual(recorder.calls, 1)
        path = Path(self.cache_root) / (self.stored_key() + ".json")
        original_entry = json.loads(path.read_text(encoding="utf-8"))

        corruptions = []
        corruptions.append(("invalid json", "{not json"))
        entry = json.loads(json.dumps(original_entry))
        entry["schema"] = "spatialdirector.vision_director_v2.request/999"
        corruptions.append(("schema mismatch", json.dumps(entry)))
        entry = json.loads(json.dumps(original_entry))
        entry["key"] = "0" * 64
        corruptions.append(("key mismatch", json.dumps(entry)))
        entry = json.loads(json.dumps(original_entry))
        entry["payload"]["storyboard_result"] = "CORRUPTED STORYBOARD"
        corruptions.append(("checksum mismatch", json.dumps(entry)))
        entry = json.loads(json.dumps(original_entry))
        entry["payload_sha256"] = "f" * 64
        corruptions.append(("bad checksum digest", json.dumps(entry)))

        calls = 1
        for label, text in corruptions:
            path.write_text(text, encoding="utf-8")
            next_recorder = HttpRecorder()
            result, _ = self.run_director(next_recorder)
            calls += 1
            self.assertEqual(next_recorder.calls, 1, label)
            self.assert_cache_status(result, "MISS")
            self.assertIn("reason:", result.args[2], label)
            self.assertNotIn("CORRUPTED STORYBOARD", result.args[0], label)
            self.assertEqual(result.args[3], recorder.text, label)
        self.assertEqual(recorder.calls, 1)
        self.assertGreaterEqual(calls, 2)

    def test_write_failure_bypasses_without_duplicate_http(self):
        recorder = HttpRecorder()
        with mock.patch.object(director_cache, "atomic_write_json",
                               side_effect=PermissionError(13, "denied")):
            result, _ = self.run_director(recorder)
        self.assertEqual(recorder.calls, 1)
        self.assertIn("CACHE MISS", result.args[2])
        self.assertIn("CACHE NOT STORED", result.args[2])
        self.assertIn("write failed", result.args[2])
        self.assertEqual(self.cache_files(), [])
        self.assertTrue(result.args[0].strip())

    def test_hash_failure_is_bypass_and_still_runs_direct_once(self):
        recorder = HttpRecorder()
        with mock.patch.object(director_cache, "strict_tensor_signature",
                               side_effect=RuntimeError("cannot hash")):
            result, _ = self.run_director(recorder)
        self.assertEqual(recorder.calls, 1)
        self.assert_cache_status(result, "BYPASS")
        self.assertIn("hash unavailable", result.args[2])
        self.assertEqual(self.cache_files(), [])
        with mock.patch.object(director_cache, "strict_tensor_signature",
                               side_effect=RuntimeError("cannot hash")):
            again, recorder2 = self.run_director()
        self.assertEqual(recorder2.calls, 1)
        self.assertEqual(self.cache_files(), [])


class StorageAndConcurrencyTests(CacheTestCase):
    def test_directory_path_uses_comfy_user_directory_without_override(self):
        saved = os.environ.pop("SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT", None)
        try:
            import folder_paths
            with tempfile.TemporaryDirectory() as user_dir:
                with mock.patch.object(folder_paths, "get_user_directory",
                                       return_value=user_dir):
                    cache = director_cache.DirectorCache()
                    self.assertEqual(
                        cache.cache_dir(),
                        Path(user_dir) / "spatialdirector" /
                        "vision_director_v2_cache" / "v1")
        finally:
            if saved is not None:
                os.environ["SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT"] = saved

    def test_privacy_of_stored_file(self):
        recorder = HttpRecorder()
        self.run_director(recorder)
        text = self.cache_text()
        self.assertNotIn("secret-api-key", text)
        self.assertNotIn("data:image/jpeg", text)
        self.assertNotIn("base64", text)
        self.assertNotIn("Direct the lab scene.", text)
        self.assertNotIn("EXTERNAL DIRECTOR SKILL", text)
        self.assertNotIn("localhost:1234", text)
        entry = json.loads(text)
        self.assertEqual(set(entry), {"schema", "key", "payload", "payload_sha256"})
        self.assertEqual(set(entry["payload"]), {"storyboard_result", "raw_response",
                                                 "usage", "finish_reason"})
        self.assertEqual(set(entry["payload"]["usage"]), {
            "references", "cinematic_keyframes", "request_bytes", "request_limit_bytes",
            "image_analysis_size"})
        self.assertEqual(entry["key"], self.stored_key())
        self.assertEqual(len(entry["key"]), 64)

    def test_cache_limits_evict_oldest_own_entries_and_keep_foreign_files(self):
        root = Path(self.root) / "unit_cache"
        cache = director_cache.DirectorCache(root=root)
        keys = [director_cache.sha256_text(f"key-{index}") for index in range(4)]
        for index, key in enumerate(keys):
            ok, reason = cache.write(key, self.make_valid_payload(str(index)))
            self.assertTrue(ok, reason)
            path = cache.path_for(key)
            stamp = 1000000 + index * 100
            os.utime(path, (stamp, stamp))
        foreign_text = root / "notes.txt"
        foreign_text.write_text("keep me", encoding="utf-8")
        foreign_tmp = root / ".vd-other.tmp"
        foreign_tmp.write_text("keep me too", encoding="utf-8")
        foreign_name = root / ("A" * 64 + ".json")
        foreign_name.write_text("keep uppercase", encoding="utf-8")
        foreign_dir = root / ("b" * 64 + ".json")
        foreign_dir.mkdir()

        with mock.patch.object(director_cache, "MAX_CACHE_ENTRIES", 2), \
             mock.patch.object(director_cache, "MAX_CACHE_BYTES", 1024 * 1024):
            ok, reason = cache.write(keys[3], self.make_valid_payload("3b"))
            self.assertTrue(ok, reason)
        self.assertFalse(cache.path_for(keys[0]).exists())
        self.assertFalse(cache.path_for(keys[1]).exists())
        self.assertTrue(cache.path_for(keys[2]).exists() or
                        cache.path_for(keys[3]).exists())
        self.assertTrue(cache.path_for(keys[3]).exists())
        self.assertTrue(foreign_text.exists())
        self.assertTrue(foreign_tmp.exists())
        self.assertTrue(foreign_name.exists())
        self.assertTrue(foreign_dir.is_dir())

        total_cache = Path(self.root) / "bytes_cache"
        cache2 = director_cache.DirectorCache(root=total_cache)
        payload_size = len(director_cache.canonical_bytes(
            director_cache.make_entry(keys[0], self.make_valid_payload("a", size=300))))
        with mock.patch.object(director_cache, "MAX_CACHE_BYTES", payload_size * 2 + 64):
            for index in range(3):
                ok, reason = cache2.write(keys[index],
                                          self.make_valid_payload(str(index), size=300))
                self.assertTrue(ok, reason)
                path = cache2.path_for(keys[index])
                stamp = 2000000 + index * 100
                os.utime(path, (stamp, stamp))
            ok, _reason = cache2.write(keys[3], self.make_valid_payload("3", size=300))
            self.assertTrue(ok)
            present = [cache2.path_for(key) for key in keys if cache2.path_for(key).exists()]
            total = sum(path.stat().st_size for path in present)
            self.assertLessEqual(total, payload_size * 2 + 64)
            self.assertFalse(cache2.path_for(keys[0]).exists())

    def test_entry_size_limit_and_interrupted_atomic_write(self):
        root = Path(self.root) / "bounded"
        cache = director_cache.DirectorCache(root=root)
        key = director_cache.sha256_text("bounded-key")
        with mock.patch.object(director_cache, "MAX_ENTRY_BYTES", 120):
            ok, reason = cache.write(key, self.make_valid_payload("big", size=500))
        self.assertFalse(ok)
        self.assertIn("exceeds", reason)
        self.assertFalse(cache.path_for(key).exists())

        ok, _ = cache.write(key, self.make_valid_payload("good"))
        self.assertTrue(ok)
        original_text = cache.path_for(key).read_text(encoding="utf-8")
        with mock.patch.object(director_cache.os, "replace",
                               side_effect=OSError("interrupted replace")):
            ok, reason = cache.write(key, self.make_valid_payload("new"))
            self.assertFalse(ok)
            self.assertIn("write failed", reason)
        self.assertEqual(cache.path_for(key).read_text(encoding="utf-8"), original_text)
        leftovers = [path.name for path in root.iterdir() if path.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])
        payload, _reason = cache.read_result(key)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["storyboard_result"], "Story good")

    def test_parallel_execute_same_key_makes_one_http_request(self):
        recorder = HttpRecorder()
        slow_done = threading.Event()

        def slow_call():
            time.sleep(0.1)

        recorder.on_call = slow_call
        results = []
        errors = []
        barrier = threading.Barrier(2)

        def worker():
            try:
                barrier.wait(timeout=5)
                args = self.arguments()
                results.append(SpatialDirectorVisionDirectorV2.execute(**args))
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        threads = [threading.Thread(target=worker) for _ in range(2)]
        with mock.patch.object(vision_client, "post_chat", recorder):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=15)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(recorder.calls, 1)
        self.assertEqual(results[0].args[0], results[1].args[0])
        self.assertEqual(results[0].args[3], results[1].args[3])
        statuses = [result.args[2] for result in results]
        self.assertTrue(any("CACHE HIT" in text for text in statuses))
        self.assertTrue(any("CACHE MISS" in text for text in statuses))

    def test_parallel_different_keys_do_not_share_a_network_lock(self):
        class ParallelRecorder:
            def __init__(self):
                self.lock = threading.Lock()
                self.calls = 0
                self.active = 0
                self.max_active = 0

            def __call__(self, base_url, payload, api_key, timeout):
                with self.lock:
                    self.calls += 1
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    deadline = time.time() + 1.0
                    while time.time() < deadline:
                        with self.lock:
                            if self.calls >= 2:
                                break
                        time.sleep(0.01)
                finally:
                    with self.lock:
                        self.active -= 1
                return ({"choices": [{"message": {"content": response_text()},
                                      "finish_reason": "stop"}]}, [])

        recorder = ParallelRecorder()
        errors = []
        barrier = threading.Barrier(2)
        outputs = []

        def worker(storyboard_text):
            try:
                barrier.wait(timeout=5)
                args = self.arguments(storyboard_input=storyboard_text)
                outputs.append(SpatialDirectorVisionDirectorV2.execute(**args))
            except Exception as error:  # noqa: BLE001
                errors.append(error)

        threads = [
            threading.Thread(target=worker, args=("First take.",)),
            threading.Thread(target=worker, args=("Second take.",)),
        ]
        started = time.time()
        with mock.patch.object(vision_client, "post_chat", recorder):
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=15)
        elapsed = time.time() - started
        self.assertEqual(errors, [])
        self.assertEqual(len(outputs), 2)
        self.assertEqual(recorder.calls, 2)
        self.assertGreaterEqual(recorder.max_active, 2,
                                "different keys were serialized by a global lock")
        self.assertLess(elapsed, 3.0)


class DirectorResultMetadataTests(CacheTestCase):
    def test_finish_reason_is_carried_as_trailing_metadata(self):
        recorder = HttpRecorder(response_text(), finish_reason="length")
        args = dict(
            system_prompt="EXTERNAL DIRECTOR SKILL",
            keyframe_skill="EXTERNAL KEYFRAME SKILL",
            storyboard_input="Direct the lab scene.",
            scene_json=SCENE,
            shot_library_json=json.dumps(store.copy_manifest_for_runtime(LIBRARY,
                                                                         enabled=False)),
            reference_images=self.images,
            provider="OpenAI Compatible / Local",
            base_url="http://localhost:1234/v1",
            model="qwen-vl",
            api_key="secret-api-key",
            temperature=0.5,
            top_p=0.8,
            top_k=10,
            max_tokens=2048,
            seed=3,
            thinking="AUTO",
            timeout=30,
            image_analysis_size="512 px",
            image_quality=90,
            max_request_mb=0.0,
            chat=recorder,
        )
        result = vision_director.direct(**args)
        self.assertEqual(result.finish_reason, "length")
        default_result = vision_director.DirectorResult("a", "b", "c", "d")
        self.assertIsNone(default_result.finish_reason)
        self.assertEqual(list(vision_director.DirectorResult.__dataclass_fields__)[-1],
                         "finish_reason")
        self.assertIsNone(vision_client.completion_finish_reason(
            {"choices": [{"message": {"content": "x"}}]}))
        self.assertEqual(vision_client.completion_finish_reason(
            {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}),
            "stop")


if __name__ == "__main__":
    unittest.main()
