"""Tests of SpatialDirector Vision Director V2 and Keyframe Control V2."""

import asyncio
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from keyframe_fixtures import PNG, debug_json, storyboard
from test_aligned_previs import FakeVideoVAE
from test_cinematic_keyframes_integration import load_node_pack

from spatial_director.cinematic_keyframes import library as store
from spatial_director.cinematic_keyframes import vision_client
from spatial_director.cinematic_keyframes.contracts import (BINDINGS_SCHEMA, KEYFRAME_DATA_SCHEMA,
                                                            TIMELINE_SCHEMA, Binding,
                                                            BindingDocument,
                                                            build_keyframe_data,
                                                            load_keyframe_data)
from spatial_director.cinematic_keyframes.nodes import (SpatialDirectorCinematicKeyframeControl,
                                                        SpatialDirectorKeyframeResolver,
                                                        SpatialDirectorShotLibrary,
                                                        SpatialDirectorVisionDirector)
from spatial_director.cinematic_keyframes.unified_nodes import (SpatialDirectorKeyframeControlV2,
                                                                SpatialDirectorVisionDirectorV2)
from spatial_director.cinematic_keyframes.validator import validate

LIBRARY = "UNIFIED"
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


def response_text(*, analysis=True, bindings=True, cards=None):
    base = storyboard(
        [{"shot_id": "shot_01", "card_id": "K01", "anchor": "shot_start", "reason": "fits"}]
        if bindings else None,
        body="Chara works at the bench.",
    )
    if analysis:
        block = ("[KEYFRAME ANALYSIS]\n"
                 + json.dumps(ANALYSIS, ensure_ascii=False)
                 + "\n[/KEYFRAME ANALYSIS]")
        if bindings:
            base = base.replace("[KEYFRAME BINDINGS]", block + "\n\n[KEYFRAME BINDINGS]")
        else:
            base += "\n\n" + block
    return base


class Recorder:
    def __init__(self, text=None, on_call=None):
        self.text = text or response_text()
        self.payload = None
        self.api_key = None
        self.calls = 0
        self.on_call = on_call

    def __call__(self, base_url, payload, api_key, timeout):
        self.calls += 1
        self.payload = payload
        self.api_key = api_key
        if self.on_call:
            self.on_call()
        return ({"choices": [{"message": {"content": self.text}, "finish_reason": "stop"}]}, [])


class UnifiedTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_unified_keyframes_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        self.previous_cache = os.environ.get("SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root
        os.environ["SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT"] = os.path.join(
            self.root, "vision_director_v2_cache_v1")
        self.manifest = store.add_images(LIBRARY, [
            {"filename": f"{code.lower()}.png", "data": PNG, "description": description}
            for code, description in (
                ("K01", "Irma over Chara's shoulder."),
                ("K02", "Chara close, three quarter."),
                ("K03", "Wide laboratory from the south entrance."),
            )
        ])

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        if getattr(self, "previous_cache", None) is None:
            os.environ.pop("SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT"] = self.previous_cache
        shutil.rmtree(self.root, ignore_errors=True)

    def call_director(self, recorder=None, **overrides):
        recorder = recorder or Recorder()
        arguments = dict(
            system_prompt="EXTERNAL DIRECTOR SKILL",
            keyframe_skill="EXTERNAL KEYFRAME SKILL",
            storyboard_input="Direct the lab scene.",
            scene_json=SCENE,
            library=LIBRARY,
            enabled=True,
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
            image_1=torch.zeros(1, 32, 48, 3),
        )
        arguments.update(overrides)
        with mock.patch.object(vision_client, "post_chat", recorder):
            result = SpatialDirectorVisionDirectorV2.execute(**arguments)
        return result, recorder

    def text_parts(self, payload):
        content = payload["messages"][1]["content"]
        return [part.get("text") for part in content if part.get("type") == "text"]

    def image_parts(self, payload):
        content = payload["messages"][1]["content"]
        return [part for part in content if part.get("type") == "image_url"]

    def latency(self):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        return _empty_av_latent(384, 224, 240)[0]

    def packet(self, *, frames=(("shot_01", "K01"), ("shot_02", "K02"), ("shot_03", "K03")),
               library=None, enabled=True):
        manifest = library if library is not None else store.load_manifest(LIBRARY)
        manifest = {**manifest, "present": True, "enabled": True}
        bindings = []
        for shot_id, code in frames:
            card = store.find_card(manifest, code)
            self.assertIsNotNone(card, code)
            bindings.append(Binding(shot_id=shot_id, card_id=code, anchor="shot_start",
                                    reason="selected", card_uuid=card["card_id"],
                                    image_sha256=card["sha256"]))
        document = BindingDocument(
            bindings=bindings,
            library_id=manifest["library_id"],
            library_revision=int(manifest.get("revision") or 0),
            library_content_revision=int(manifest.get("content_revision") or 0),
            storyboard_sha256="c" * 64,
            enabled=True,
        )
        return build_keyframe_data(manifest, document, enabled=enabled)


class RegistrationAndSchemaTests(unittest.TestCase):
    def test_the_pack_registers_old_and_new_nodes(self):
        package = load_node_pack()
        extension = asyncio.run(package.comfy_entrypoint())
        identifiers = [node.define_schema().node_id for node in asyncio.run(extension.get_node_list())]
        for node_id in ("SpatialDirectorShotLibrary", "SpatialDirectorVisionDirector",
                        "SpatialDirectorKeyframeResolver",
                        "SpatialDirectorCinematicKeyframeControl",
                        "SpatialDirectorVisionDirectorV2",
                        "SpatialDirectorKeyframeControlV2"):
            self.assertIn(node_id, identifiers)
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_old_nodes_keep_their_contracts(self):
        self.assertEqual([output.display_name
                          for output in SpatialDirectorVisionDirector.define_schema().outputs],
                         ["STORYBOARD_RESULT", "SHOT_LIBRARY_JSON", "DIAGNOSTICS",
                          "RAW_RESPONSE"])
        self.assertEqual([output.display_name
                          for output in SpatialDirectorCinematicKeyframeControl.define_schema().outputs],
                         ["positive", "KEYFRAME_TIMELINE", "DIAGNOSTICS"])
        self.assertEqual([output.display_name
                          for output in SpatialDirectorShotLibrary.define_schema().outputs],
                         ["STORYBOARD_INPUT", "SHOT_LIBRARY_JSON"])
        self.assertEqual([argument.id
                          for argument in SpatialDirectorKeyframeResolver.define_schema().inputs],
                         ["storyboard_result", "shot_library_json", "enabled"])

    def test_vision_director_v2_schema(self):
        schema = SpatialDirectorVisionDirectorV2.define_schema()
        self.assertEqual(schema.node_id, "SpatialDirectorVisionDirectorV2")
        self.assertEqual(schema.display_name, "SpatialDirector Vision Director V2")
        self.assertEqual(schema.category, "SpatialDirector")
        self.assertEqual([output.display_name for output in schema.outputs],
                         ["STORYBOARD_RESULT", "KEYFRAME_DATA", "DIAGNOSTICS", "RAW_RESPONSE"])
        inputs = [argument.id for argument in schema.inputs]
        for required in ("system_prompt", "keyframe_skill", "storyboard_input", "scene_json",
                         "library", "enabled", "provider", "base_url", "model", "api_key",
                         "temperature", "top_p", "top_k", "max_tokens", "seed", "thinking",
                         "timeout", "image_analysis_size", "image_quality", "max_request_mb"):
            self.assertIn(required, inputs)
        for index in range(1, 10):
            self.assertIn(f"image_{index}", inputs)
        self.assertNotIn("shot_library_json", inputs)
        for output in schema.outputs:
            self.assertNotIn("SHOT_LIBRARY_JSON", output.display_name)
            self.assertNotIn("KEYFRAME_BINDINGS", output.display_name)

    def test_keyframe_control_v2_schema(self):
        schema = SpatialDirectorKeyframeControlV2.define_schema()
        self.assertEqual(schema.node_id, "SpatialDirectorKeyframeControlV2")
        self.assertEqual(schema.display_name, "SpatialDirector Keyframe Control V2")
        self.assertEqual(schema.category, "SpatialDirector")
        self.assertEqual([argument.id for argument in schema.inputs],
                         ["positive", "latent", "vae", "keyframe_data", "debug_data",
                          "spatial_facts_json", "photo_overrides"])
        self.assertEqual([output.display_name for output in schema.outputs],
                         ["positive", "KEYFRAME_TIMELINE", "DIAGNOSTICS"])


class VisionDirectorV2Tests(UnifiedTestCase):
    def test_active_gallery_directs_resolves_and_packages_keyframe_data(self):
        result, recorder = self.call_director()
        storyboard_result, keyframe_data, diagnostics, raw_response = result.args
        self.assertNotIn("KEYFRAME ANALYSIS", storyboard_result)
        self.assertNotIn("KEYFRAME BINDINGS", storyboard_result)
        self.assertIn("[CAMERA JSON]", storyboard_result)
        self.assertIn("KEYFRAME ANALYSIS", raw_response)
        self.assertIn("KEYFRAME BINDINGS", raw_response)

        payload = json.loads(keyframe_data)
        self.assertEqual(payload["schema"], KEYFRAME_DATA_SCHEMA)
        self.assertTrue(payload["enabled"])
        self.assertEqual(payload["manifest"]["library_id"], LIBRARY)
        self.assertEqual(len(payload["manifest"]["cards"]), 3)
        first = payload["manifest"]["cards"][0]
        self.assertEqual(first["analysis_status"], "COMPLETE")
        self.assertEqual(first["description"],
                         "Chara in a close three-quarter view at the bench.")
        self.assertEqual(first["analysis"]["shot_size"], "MCU")
        bindings = payload["bindings"]["bindings"]
        self.assertEqual(len(bindings), 1)
        card = store.find_card(self.manifest, "K01")
        self.assertEqual(bindings[0]["card_id"], "K01")
        self.assertEqual(bindings[0]["card_uuid"], card["card_id"])
        self.assertEqual(bindings[0]["image_sha256"], card["sha256"])
        self.assertEqual(payload["bindings"]["library_content_revision"],
                         payload["manifest"]["content_revision"])
        packet = load_keyframe_data(keyframe_data)
        self.assertEqual(packet.bindings.bindings[0].card_uuid, card["card_id"])

        self.assertNotIn("secret-api-key", keyframe_data)
        self.assertNotIn("secret-api-key", diagnostics)
        self.assertNotIn("secret-api-key", raw_response)
        self.assertIn("SPATIALDIRECTOR SHOT LIBRARY", diagnostics)
        self.assertIn("SPATIALDIRECTOR VISION DIRECTOR", diagnostics)
        self.assertIn("SPATIALDIRECTOR KEYFRAME RESOLVER", diagnostics)
        self.assertIn("SPATIALDIRECTOR KEYFRAME DATA", diagnostics)

        # The request carries the external skills and the gallery images as images.
        self.assertEqual(recorder.payload["messages"][0]["content"],
                         "EXTERNAL DIRECTOR SKILL\n\nEXTERNAL KEYFRAME SKILL")
        texts = self.text_parts(recorder.payload)
        self.assertIn("<Picture 1>", texts)
        for code in ("K01", "K02", "K03"):
            self.assertIn(f"<Cinematic Keyframe {code}>", texts)
        self.assertEqual(len(self.image_parts(recorder.payload)), 4)
        stored = store.load_manifest(LIBRARY)
        self.assertEqual(stored["analysis_revision"], 1)
        self.assertEqual(stored["cards"][0]["analysis_status"], "COMPLETE")

    def test_off_sends_no_gallery_image_and_no_keyframe_skill(self):
        result, recorder = self.call_director(enabled=False)
        storyboard_result, keyframe_data, diagnostics, raw_response = result.args
        self.assertNotIn("KEYFRAME ANALYSIS", storyboard_result)
        self.assertNotIn("KEYFRAME BINDINGS", storyboard_result)
        payload = json.loads(keyframe_data)
        self.assertFalse(payload["enabled"])
        self.assertFalse(payload["bindings"]["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        self.assertEqual(len(payload["manifest"]["cards"]), 3)
        self.assertNotIn("secret-api-key", diagnostics)
        self.assertIn("Effective keyframes: OFF", diagnostics)
        texts = self.text_parts(recorder.payload)
        self.assertFalse(any("<Cinematic Keyframe" in text for text in texts))
        self.assertEqual(len(self.image_parts(recorder.payload)), 1)
        self.assertEqual(recorder.payload["messages"][0]["content"], "EXTERNAL DIRECTOR SKILL")
        stored = store.load_manifest(LIBRARY)
        self.assertEqual([card["analysis_status"] for card in stored["cards"]],
                         ["PENDING", "PENDING", "PENDING"])
        self.assertEqual(stored["analysis_revision"], 0)
        # Gallery files and cards survive OFF.
        self.assertEqual(len(stored["cards"]), 3)
        for card in stored["cards"]:
            self.assertTrue(store.image_path(LIBRARY, card).is_file())

    def test_empty_gallery_behaves_like_off(self):
        store.create_library("EMPTY")
        result, recorder = self.call_director(library="EMPTY", enabled=True)
        payload = json.loads(result.args[1])
        self.assertFalse(payload["enabled"])
        self.assertFalse(payload["bindings"]["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        self.assertEqual(payload["manifest"]["cards"], [])
        texts = self.text_parts(recorder.payload)
        self.assertFalse(any("<Cinematic Keyframe" in text for text in texts))
        self.assertEqual(recorder.payload["messages"][0]["content"], "EXTERNAL DIRECTOR SKILL")

    def test_no_gallery_id_behaves_like_off(self):
        result, recorder = self.call_director(library="")
        payload = json.loads(result.args[1])
        self.assertFalse(payload["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        self.assertEqual(recorder.payload["messages"][0]["content"], "EXTERNAL DIRECTOR SKILL")

    def test_active_gallery_change_during_request_excludes_current_keyframes(self):
        def mutate():
            store.add_images(LIBRARY, [{"filename": "new.png", "data": PNG}])

        result, _ = self.call_director(Recorder(on_call=mutate))
        storyboard_result, keyframe_data, diagnostics, _raw = result.args
        self.assertNotIn("KEYFRAME BINDINGS", storyboard_result)
        payload = json.loads(keyframe_data)
        self.assertFalse(payload["enabled"])
        self.assertFalse(payload["bindings"]["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        # The package keeps the frozen sent gallery, not the newly added card.
        self.assertEqual(len(payload["manifest"]["cards"]), 3)
        self.assertIn("SNAPSHOT GUARD", diagnostics)
        self.assertIn("changed while the request was in flight", diagnostics)

    def test_description_change_during_request_does_not_exclude_keyframes(self):
        card = store.find_card(self.manifest, "K01")

        def mutate():
            store.update_card(LIBRARY, card["card_id"], description="edited while waiting")

        result, _ = self.call_director(Recorder(on_call=mutate))
        _storyboard_result, keyframe_data, diagnostics, _raw = result.args
        payload = json.loads(keyframe_data)
        self.assertTrue(payload["enabled"])
        self.assertEqual(len(payload["bindings"]["bindings"]), 1)
        self.assertNotIn("SNAPSHOT GUARD", diagnostics)

    def test_image_file_change_during_request_excludes_current_keyframes(self):
        card = store.find_card(self.manifest, "K01")

        def mutate():
            path = store.image_path(LIBRARY, card)
            path.write_bytes(PNG + b"\x00")

        result, _ = self.call_director(Recorder(on_call=mutate))
        payload = json.loads(result.args[1])
        self.assertFalse(payload["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        self.assertIn("SNAPSHOT GUARD", result.args[2])

    def test_deleted_card_during_request_excludes_current_keyframes(self):
        card = store.find_card(self.manifest, "K02")

        def mutate():
            store.delete_cards(LIBRARY, [card["card_id"]])

        result, _ = self.call_director(Recorder(on_call=mutate))
        payload = json.loads(result.args[1])
        self.assertFalse(payload["enabled"])
        self.assertEqual(payload["bindings"]["bindings"], [])
        self.assertIn("changed while the request was in flight", result.args[2])

    def test_vision_director_error_is_raised_as_value_error(self):
        with self.assertRaises(ValueError):
            self.call_director(system_prompt="", enabled=False)


class VisionDirectorV2FingerprintTests(UnifiedTestCase):
    def fingerprint(self, **overrides):
        arguments = dict(
            system_prompt="SYSTEM", keyframe_skill="SKILL", storyboard_input="take",
            scene_json="{}", library=LIBRARY, enabled=True, provider="OpenAI Compatible / Local",
            base_url="http://localhost:1234/v1", model="qwen-vl", api_key="secret",
            temperature=0.5, top_p=0.8, top_k=10, max_tokens=2048, seed=3, thinking="AUTO",
            timeout=30, image_analysis_size="512 px", image_quality=90, max_request_mb=0.0,
            image_1=torch.zeros(1, 32, 48, 3),
        )
        arguments.update(overrides)
        return SpatialDirectorVisionDirectorV2.fingerprint_inputs(**arguments)

    def test_analysis_and_description_changes_do_not_invalidate_the_fingerprint(self):
        before = self.fingerprint()
        card = store.find_card(self.manifest, "K01")
        store.save_analysis(LIBRARY, [{
            "card_id": card["card_id"], "image_sha256": card["sha256"],
            "analysis": {"description": "analysed"}, "description": "analysed",
            "cache_key": "key",
        }])
        store.update_card(LIBRARY, card["card_id"], description="renamed description")
        after = self.fingerprint()
        self.assertEqual(before, after)
        # The same applies to the legacy gallery signature.
        manifest = store.copy_manifest_for_runtime(LIBRARY, enabled=True)
        self.assertEqual(store.content_signature(manifest),
                         store.content_signature(store.copy_manifest_for_runtime(LIBRARY, True)))

    def test_gallery_content_and_reference_changes_invalidate_the_fingerprint(self):
        before = self.fingerprint()
        store.add_images(LIBRARY, [{"filename": "new.png", "data": PNG}])
        after_add = self.fingerprint()
        self.assertNotEqual(before, after_add)

        disabled = self.fingerprint(enabled=False)
        self.assertNotEqual(after_add, disabled)

        changed_story = self.fingerprint(storyboard_input="other take")
        self.assertNotEqual(after_add, changed_story)

        changed_system = self.fingerprint(system_prompt="OTHER SYSTEM")
        self.assertNotEqual(after_add, changed_system)

        changed_skill = self.fingerprint(keyframe_skill="OTHER SKILL")
        self.assertNotEqual(after_add, changed_skill)

        changed_seed = self.fingerprint(seed=99)
        self.assertNotEqual(after_add, changed_seed)

        changed_model = self.fingerprint(model="other-vl")
        self.assertNotEqual(after_add, changed_model)

        changed_image = self.fingerprint(image_1=torch.ones(1, 32, 48, 3))
        self.assertNotEqual(after_add, changed_image)

        changed_key = self.fingerprint(api_key="other-secret")
        self.assertNotEqual(after_add, changed_key)

    def test_fingerprint_is_deterministic(self):
        self.assertEqual(self.fingerprint(), self.fingerprint())


class KeyframeControlV2Tests(UnifiedTestCase):
    def positive(self):
        return [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]

    def run_control(self, keyframe_data, *, positive=None, latent=None, vae=None,
                    debug_data=None, photo_overrides=""):
        return SpatialDirectorKeyframeControlV2.execute(
            positive=positive if positive is not None else self.positive(),
            latent=latent if latent is not None else self.latency(),
            vae=vae if vae is not None else FakeVideoVAE(),
            keyframe_data=keyframe_data,
            debug_data=debug_json() if debug_data is None else debug_data,
            spatial_facts_json="", photo_overrides=photo_overrides,
        )

    def test_replace_one_shot_photo(self):
        packet = self.packet()
        original = self.run_control(packet)
        editor = original.ui["sd_photo_editor"][0]
        card = editor["cards"][2]
        edits = json.dumps({"scope": editor["scope"], "choices":{"1":card}})
        result = self.run_control(packet, photo_overrides=edits)
        rows = json.loads(result.args[1])["guides"]
        self.assertEqual([(r["code"], r["frame_index"]) for r in rows], [("K01",0),("K03",80),("K03",168)])
        self.assertEqual(rows[1]["photo_source"], "user")
        self.assertEqual(result.ui["sd_photo_editor"][0], editor)

    def test_packet_attaches_all_guides_to_real_shot_frames_and_emits_ui_timeline(self):
        positive = self.positive()
        vae = FakeVideoVAE()
        result = self.run_control(self.packet(), positive=positive, vae=vae)
        conditioning, timeline_json, diagnostics = result.args
        keyframes = conditioning[0][1]["minimax_keyframes"]
        self.assertEqual([keyframe["resolved_frame_index"] for keyframe in keyframes],
                         [0, 80, 168])
        timeline = json.loads(timeline_json)
        self.assertEqual(timeline["schema"], TIMELINE_SCHEMA)
        self.assertTrue(timeline["enabled"])
        self.assertEqual(timeline["applied_guides"], 3)
        self.assertEqual(timeline["rejected_guides"], 0)
        self.assertEqual(timeline["selected_cards"], 3)
        self.assertEqual([guide["frame_index"] for guide in timeline["guides"]], [0, 80, 168])
        self.assertEqual([guide["code"] for guide in timeline["guides"]], ["K01", "K02", "K03"])
        self.assertEqual([guide["start_s"] for guide in timeline["guides"]], [0.0, 3.333, 7.0])
        self.assertEqual(timeline["take"]["fps"], 24)
        self.assertEqual(timeline["take"]["frame_count"], 240)
        self.assertAlmostEqual(timeline["take"]["duration_s"], 10.0)
        self.assertIn("Applied guides: 3", diagnostics)
        self.assertIn("00.000 s | Frame 000 | shot_01 | K01", diagnostics)

        # The actual timeline travels as a UI result, not as a widget side-channel.
        self.assertIsInstance(result.ui, dict)
        self.assertEqual(result.ui["sd_keyframe_timeline"][0], timeline)
        self.assertEqual(result.ui["text"][0], diagnostics)
        self.assertEqual(len(vae.shapes), 3)

    def test_disabled_packet_returns_the_same_conditioning_object(self):
        positive = self.positive()
        result = self.run_control(self.packet(enabled=False), positive=positive)
        self.assertIs(result.args[0], positive)
        timeline = json.loads(result.args[1])
        self.assertFalse(timeline["enabled"])
        self.assertEqual(timeline["guides"], [])
        self.assertEqual(result.ui["sd_keyframe_timeline"][0], timeline)
        self.assertIn("DISABLED", result.args[2])

    def test_disabled_binding_document_returns_the_same_conditioning_object(self):
        positive = self.positive()
        payload = json.loads(self.packet())
        payload["enabled"] = True
        payload["bindings"]["enabled"] = False
        result = self.run_control(json.dumps(payload), positive=positive)
        self.assertIs(result.args[0], positive)
        self.assertFalse(json.loads(result.args[1])["enabled"])

    def test_empty_bindings_returns_the_same_conditioning_object(self):
        positive = self.positive()
        empty_manifest = {**store.load_manifest(LIBRARY), "present": True, "enabled": True}
        packet = build_keyframe_data(
            empty_manifest, BindingDocument(library_id=LIBRARY,
                                            library_content_revision=empty_manifest["content_revision"],
                                            enabled=True))
        result = self.run_control(packet, positive=positive)
        self.assertIs(result.args[0], positive)
        timeline = json.loads(result.args[1])
        self.assertTrue(timeline["enabled"])
        self.assertEqual(timeline["guides"], [])
        self.assertIn("NO BINDINGS", result.args[2])

    def test_damaged_packets_return_the_original_conditioning_and_diagnostics(self):
        positive = self.positive()
        broken_cases = ["", "{not json", "[]"]
        valid = json.loads(self.packet())
        mismatched = json.loads(json.dumps(valid))
        mismatched["bindings"]["library_id"] = "OTHER"
        broken_cases.append(json.dumps(mismatched))
        mismatched_revision = json.loads(json.dumps(valid))
        mismatched_revision["bindings"]["library_content_revision"] = 999
        broken_cases.append(json.dumps(mismatched_revision))
        wrong_schema = json.loads(json.dumps(valid))
        wrong_schema["schema"] = "spatialdirector.keyframe_data/9"
        broken_cases.append(json.dumps(wrong_schema))
        unverified = json.loads(json.dumps(valid))
        unverified["bindings"]["bindings"][0]["card_uuid"] = ""
        broken_cases.append(json.dumps(unverified))
        unverified_sha = json.loads(json.dumps(valid))
        unverified_sha["bindings"]["bindings"][0]["image_sha256"] = ""
        broken_cases.append(json.dumps(unverified_sha))
        for broken in broken_cases:
            result = self.run_control(broken, positive=positive)
            self.assertIs(result.args[0], positive, broken[:40])
            timeline = json.loads(result.args[1])
            self.assertFalse(timeline["enabled"])
            self.assertEqual(timeline["guides"], [])
            self.assertIn("ERROR", result.args[2])
            self.assertIn("sd_keyframe_timeline", result.ui)

    def test_wrong_card_uuid_is_rejected_and_no_guide_is_created(self):
        positive = self.positive()
        payload = json.loads(self.packet(frames=(("shot_01", "K01"),)))
        payload["bindings"]["bindings"][0]["card_uuid"] = "another-uuid"
        # Rebuilding canonical content keeps the package structurally valid.
        result = self.run_control(json.dumps(payload), positive=positive)
        self.assertIs(result.args[0], positive)
        timeline = json.loads(result.args[1])
        self.assertEqual(timeline["applied_guides"], 0)
        self.assertEqual(timeline["rejected_guides"], 1)
        self.assertEqual(timeline["guides"][0]["status"], "REJECTED")
        self.assertIn("different card UUID", timeline["guides"][0]["reason"])

    def test_wrong_image_sha_is_rejected_and_no_guide_is_created(self):
        positive = self.positive()
        payload = json.loads(self.packet(frames=(("shot_01", "K01"),)))
        payload["bindings"]["bindings"][0]["image_sha256"] = "0" * 64
        result = self.run_control(json.dumps(payload), positive=positive)
        self.assertIs(result.args[0], positive)
        timeline = json.loads(result.args[1])
        self.assertEqual(timeline["applied_guides"], 0)
        self.assertEqual(timeline["guides"][0]["status"], "REJECTED")
        self.assertIn("image sha256 changed", timeline["guides"][0]["reason"])

    def test_missing_shot_plan_in_debug_data_rejects_binding(self):
        positive = self.positive()
        payload = json.loads(self.packet(frames=(("shot_99", "K01"),)))
        result = self.run_control(json.dumps(payload), positive=positive)
        self.assertIs(result.args[0], positive)
        timeline = json.loads(result.args[1])
        self.assertEqual(timeline["guides"][0]["status"], "NO_MATCH")
        self.assertIn("not in DEBUG_DATA", timeline["guides"][0]["reason"])

    def test_manifest_off_in_an_enabled_packet_returns_the_original_conditioning(self):
        positive = self.positive()
        payload = json.loads(self.packet(frames=(("shot_01", "K01"),)))
        payload["manifest"]["enabled"] = False
        result = self.run_control(json.dumps(payload), positive=positive)
        self.assertIs(result.args[0], positive)
        self.assertFalse(json.loads(result.args[1])["enabled"])
        self.assertIn("DISABLED BY THE SHOT LIBRARY", result.args[2])

    def test_packet_from_vision_director_v2_feeds_control_without_conversion(self):
        # One real Vision Director V2 run followed by Keyframe Control V2.
        class TwoShotRecorder(Recorder):
            def __init__(self):
                super().__init__(text=response_text())

        result, _ = self.call_director(TwoShotRecorder())
        keyframe_data = result.args[1]
        control = self.run_control(keyframe_data)
        conditioning, timeline_json, diagnostics = control.args
        # The storyboard fixture binds only shot_01; everything else is preserved.
        timeline = json.loads(timeline_json)
        self.assertEqual(timeline["applied_guides"], 1)
        self.assertEqual(timeline["guides"][0]["card_id"],
                         store.find_card(self.manifest, "K01")["card_id"])
        self.assertEqual(conditioning[0][1]["minimax_keyframes"][0]["resolved_frame_index"], 0)
        self.assertIn("Applied guides: 1", diagnostics)


if __name__ == "__main__":
    unittest.main()
