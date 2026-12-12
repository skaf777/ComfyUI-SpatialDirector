"""End-to-end tests of the three nodes on the LAB-03 take, without a language model.

The routing half is deterministic: a fixed binding document is resolved to the real
``frame_start`` values of the take. The native half uses the stock MiniMax H3 guide node and the
real ``PackedLayout``, with stand-in VAEs and clips only.
"""

import asyncio
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from keyframe_fixtures import PNG, debug_json
from test_aligned_previs import FakeClip, FakeVideoVAE, previs, run

from spatial_director.cinematic_keyframes import h3_adapter, library as store
from spatial_director.cinematic_keyframes.catalog import CATALOG_OPEN
from spatial_director.cinematic_keyframes.contracts import (BINDINGS_SCHEMA, TIMELINE_SCHEMA,
                                                            load_bindings)
from spatial_director.cinematic_keyframes.nodes import (SpatialDirectorCinematicKeyframeControl,
                                                        SpatialDirectorKeyframeResolver,
                                                        SpatialDirectorShotLibrary)
from spatial_director.cinematic_keyframes.resolver import resolve
from spatial_director.cinematic_keyframes.server import register_routes
from spatial_director.cinematic_keyframes.validator import validate

CARDS = {
    "K01": "Irma over Chara's shoulder.",
    "K02": "Chara close, three quarter.",
    "K03": "Wide laboratory from the south entrance.",
    "K04": "Tair close.",
    "K05": "Niza over Tair's shoulder.",
}

LAB03_BINDINGS = {
    "schema": BINDINGS_SCHEMA,
    "bindings": [
        {"shot_id": "shot_01", "card_id": "K01", "anchor": "shot_start",
         "reason": "Irma speaks over Chara's shoulder."},
        {"shot_id": "shot_02", "card_id": "K02", "anchor": "shot_start",
         "reason": "Silent reaction of Chara."},
        {"shot_id": "shot_03", "card_id": "K03", "anchor": "shot_start",
         "reason": "The laboratory at the end of the take."},
    ],
}


class PackTests(unittest.TestCase):
    def test_the_three_nodes_are_registered_in_the_pack(self):
        package = load_node_pack()
        extension = asyncio.run(package.comfy_entrypoint())
        identifiers = [node.define_schema().node_id for node in asyncio.run(extension.get_node_list())]
        for node_id in ("SpatialDirectorShotLibrary", "SpatialDirectorVisionDirector",
                        "SpatialDirectorKeyframeResolver",
                        "SpatialDirectorCinematicKeyframeControl"):
            self.assertIn(node_id, identifiers)
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_the_shot_library_schema_is_two_outputs_and_three_inputs(self):
        schema = SpatialDirectorShotLibrary.define_schema()
        self.assertEqual([output.display_name for output in schema.outputs],
                         ["STORYBOARD_INPUT", "SHOT_LIBRARY_JSON"])
        self.assertEqual([argument.id for argument in schema.inputs],
                         ["storyboard_input", "library", "enabled"])
        self.assertEqual(schema.category, "SpatialDirector")

    def test_the_vision_director_schema_has_the_external_skills_and_four_outputs(self):
        from spatial_director.cinematic_keyframes.nodes import SpatialDirectorVisionDirector

        schema = SpatialDirectorVisionDirector.define_schema()
        inputs = [argument.id for argument in schema.inputs]
        for required in ("system_prompt", "keyframe_skill", "storyboard_input", "scene_json",
                         "shot_library_json", "provider", "base_url", "model", "api_key",
                         "temperature", "top_p", "top_k", "max_tokens", "seed", "thinking",
                         "timeout", "image_analysis_size"):
            self.assertIn(required, inputs)
        for index in range(1, 10):
            self.assertIn(f"image_{index}", inputs)
        self.assertEqual([output.display_name for output in schema.outputs],
                         ["STORYBOARD_RESULT", "SHOT_LIBRARY_JSON", "DIAGNOSTICS",
                          "RAW_RESPONSE"])

    def test_the_resolver_schema_is_three_outputs(self):
        schema = SpatialDirectorKeyframeResolver.define_schema()
        self.assertEqual([output.display_name for output in schema.outputs],
                         ["CLEAN_STORYBOARD_RESULT", "KEYFRAME_BINDINGS", "DIAGNOSTICS"])
        self.assertEqual([argument.id for argument in schema.inputs],
                         ["storyboard_result", "shot_library_json", "enabled"])

    def test_the_control_schema_keeps_the_h3_contract(self):
        schema = SpatialDirectorCinematicKeyframeControl.define_schema()
        self.assertEqual([output.display_name for output in schema.outputs],
                         ["positive", "KEYFRAME_TIMELINE", "DIAGNOSTICS"])
        inputs = [argument.id for argument in schema.inputs]
        self.assertEqual(inputs[:3], ["positive", "latent", "vae"])
        for required in ("shot_library_json", "keyframe_bindings", "debug_data",
                         "spatial_facts_json", "enabled"):
            self.assertIn(required, inputs)

    def test_the_routes_register_on_a_router(self):
        class Router:
            def __init__(self):
                self.registered = []

            def _make(self, method):
                def register(path):
                    def handler(function):
                        self.registered.append((method, path, function.__name__))
                        return function

                    return handler

                return register

            def get(self, path):
                return self._make("GET")(path)

            def post(self, path):
                return self._make("POST")(path)

        router = Router()
        self.assertTrue(register_routes(router))
        self.assertTrue(register_routes(router))
        paths = [path for _, path, _ in router.registered]
        for expected in ("/libraries", "/manifest", "/create", "/add", "/update", "/delete",
                         "/image"):
            self.assertIn("/spatial_director/shot_library" + expected, paths)


def load_node_pack():
    """Load the pack's ``__init__.py`` the way ComfyUI does, reusing the imported submodules."""
    import spatial_director
    import spatial_director.aligned_previs as aligned
    import spatial_director.cinematic_keyframes as keyframes
    import spatial_director.cinematic_keyframes.nodes as keyframe_nodes
    import spatial_director.cinematic_keyframes.server as keyframe_server
    import spatial_director.director_compiler as director_compiler
    import spatial_director.director_compiler.nodes as director_nodes
    import spatial_director.nodes as render_nodes
    import spatial_director.structure_control as structure

    root = Path(__file__).resolve().parent.parent
    name = "spatialdirector_keyframes_pack_under_test"
    spec = importlib.util.spec_from_file_location(name, root / "__init__.py",
                                                 submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    aliases = {
        name: module,
        name + ".spatial_director": spatial_director,
        name + ".spatial_director.nodes": render_nodes,
        name + ".spatial_director.aligned_previs": aligned,
        name + ".spatial_director.structure_control": structure,
        name + ".spatial_director.director_compiler": director_compiler,
        name + ".spatial_director.director_compiler.nodes": director_nodes,
        name + ".spatial_director.cinematic_keyframes": keyframes,
        name + ".spatial_director.cinematic_keyframes.nodes": keyframe_nodes,
        name + ".spatial_director.cinematic_keyframes.server": keyframe_server,
    }
    sys.modules.update(aliases)
    try:
        spec.loader.exec_module(module)
    finally:
        for key in aliases:
            sys.modules.pop(key, None)
    return module


class TakeTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_keyframes_e2e_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root
        self.manifest = store.add_images("LAB03", [
            {"filename": f"{code.lower()}.png", "data": PNG, "description": description}
            for code, description in CARDS.items()
        ])

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def library_json(self):
        return json.dumps(self.manifest, ensure_ascii=False)

    def storyboard(self):
        from keyframe_fixtures import storyboard

        return storyboard(LAB03_BINDINGS["bindings"])

    def latency(self):
        from comfy_extras.nodes_minimax_h3 import _empty_av_latent

        return _empty_av_latent(384, 224, 240)[0]


class LibraryNodeTests(TakeTestCase):
    def test_the_request_passes_through_without_built_in_instructions(self):
        result = SpatialDirectorShotLibrary.execute("Direct the take.", "LAB03", True)
        storyboard_input, manifest_json = result.args[0], result.args[1]
        self.assertEqual(storyboard_input, "Direct the take.")
        self.assertNotIn(CATALOG_OPEN, storyboard_input)
        self.assertEqual(json.loads(manifest_json)["schema"], "spatialdirector.shot_library/1")

    def test_the_manifest_names_cards_and_stays_inside_the_gallery(self):
        manifest_json = SpatialDirectorShotLibrary.execute("take", "LAB03", True).args[1]
        manifest = json.loads(manifest_json)
        self.assertEqual([card["code"] for card in manifest["cards"]],
                         ["K01", "K02", "K03", "K04", "K05"])
        self.assertNotIn("images/", manifest_json)
        self.assertNotIn(self.root, manifest_json)
        self.assertTrue(manifest["enabled"])

    def test_the_shared_switch_is_in_the_manifest(self):
        manifest_json = SpatialDirectorShotLibrary.execute("take", "LAB03", False).args[1]
        self.assertFalse(json.loads(manifest_json)["enabled"])

    def test_disabled_mode_passes_the_request_through(self):
        result = SpatialDirectorShotLibrary.execute("take", "LAB03", False)
        self.assertEqual(result.args[0], "take")

    def test_no_gallery_id_passes_the_request_through(self):
        result = SpatialDirectorShotLibrary.execute("take", "", True)
        self.assertEqual(result.args[0], "take")
        self.assertFalse(json.loads(result.args[1])["enabled"])

    def test_a_missing_gallery_is_reported_as_absent_not_an_error(self):
        result = SpatialDirectorShotLibrary.execute("take", "NOPE", True)
        self.assertEqual(result.args[0], "take")
        self.assertFalse(json.loads(result.args[1])["present"])


class FingerprintTests(TakeTestCase):
    def test_the_library_fingerprint_tracks_content_but_not_analysis(self):
        from spatial_director.cinematic_keyframes.nodes import SpatialDirectorVisionDirector

        before = SpatialDirectorShotLibrary.fingerprint_inputs("take", "LAB03", True)
        card = store.find_card(self.manifest, "K01")
        store.save_analysis("LAB03", [{
            "card_id": card["card_id"], "image_sha256": card["sha256"],
            "analysis": {"description": "analysed"}, "description": "analysed",
            "cache_key": "key",
        }])
        after_analysis = SpatialDirectorShotLibrary.fingerprint_inputs("take", "LAB03", True)
        self.assertEqual(before, after_analysis)
        # Vision Director's own cache key must not change either, or analysis would loop.
        library = json.dumps(store.load_manifest("LAB03"))
        vision_before = SpatialDirectorVisionDirector.fingerprint_inputs(
            "system", "skill", "take", "{}", library)
        vision_after = SpatialDirectorVisionDirector.fingerprint_inputs(
            "system", "skill", "take", "{}", json.dumps(store.load_manifest("LAB03")))
        self.assertEqual(vision_before, vision_after)

        store.add_images("LAB03", [{"filename": "new.png", "data": PNG}])
        after_add = SpatialDirectorShotLibrary.fingerprint_inputs("take", "LAB03", True)
        self.assertNotEqual(after_analysis, after_add)

    def test_the_switch_and_the_storyboard_are_part_of_the_fingerprint(self):
        first = SpatialDirectorShotLibrary.fingerprint_inputs("take", "LAB03", True)
        self.assertNotEqual(first, SpatialDirectorShotLibrary.fingerprint_inputs("take", "LAB03", False))
        self.assertNotEqual(first, SpatialDirectorShotLibrary.fingerprint_inputs("other", "LAB03", True))


class ResolverNodeTests(TakeTestCase):
    def test_the_lab03_block_is_extracted_and_removed(self):
        clean, bindings, diagnostics = SpatialDirectorKeyframeResolver.execute(
            self.storyboard(), self.library_json(), True).args
        self.assertNotIn("KEYFRAME BINDINGS", clean)
        self.assertIn("[CAMERA JSON]", clean)
        document = json.loads(bindings)
        self.assertEqual([entry["card_id"] for entry in document["bindings"]],
                         ["K01", "K02", "K03"])
        self.assertIn("Accepted bindings: 3", diagnostics)

    def test_no_service_block_reaches_the_prompt_of_a_downstream_render(self):
        clean, _, _ = SpatialDirectorKeyframeResolver.execute(
            self.storyboard(), self.library_json(), True).args
        from spatial_director.camera import split_camera

        prompt, _ = split_camera(clean)
        for marker in ("KEYFRAME BINDINGS", "card_id", "shot_start", "K01"):
            self.assertNotIn(marker, prompt)

    def test_disabled_mode_removes_the_raw_answer_block(self):
        original = self.storyboard()
        clean, bindings, _ = SpatialDirectorKeyframeResolver.execute(
            original, self.library_json(), False).args
        self.assertNotIn("KEYFRAME BINDINGS", clean)
        self.assertIn("[CAMERA JSON]", clean)
        self.assertEqual(load_bindings(bindings).bindings, [])

    def test_the_resolved_bindings_feed_the_control_node(self):
        _, bindings, _ = SpatialDirectorKeyframeResolver.execute(
            self.storyboard(), self.library_json(), True).args
        result = validate(load_bindings(bindings).bindings, self.manifest, debug_json(),
                          h3_frame_count=243)
        self.assertEqual([plan.frame_index for plan in result.plans], [0, 80, 168])


class ControlNodeTests(TakeTestCase):
    def bindings(self):
        return json.dumps(LAB03_BINDINGS)

    def execute(self, positive, latent, vae, bindings, library=None, enabled=True):
        return SpatialDirectorCinematicKeyframeControl.execute(
            positive=positive, latent=latent, vae=vae,
            shot_library_json=library if library is not None else self.library_json(),
            keyframe_bindings=bindings, debug_data=debug_json(),
            spatial_facts_json="", enabled=enabled)

    def test_the_lab03_guides_land_on_the_real_shot_frames(self):
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]
        latent = self.latency()
        result = self.execute(positive, latent, FakeVideoVAE(), self.bindings())
        conditioning, timeline_json, diagnostics = result.args
        self.assertEqual([keyframe["resolved_frame_index"]
                          for keyframe in conditioning[0][1]["minimax_keyframes"]], [0, 80, 168])
        timeline = json.loads(timeline_json)
        self.assertEqual(timeline["schema"], TIMELINE_SCHEMA)
        self.assertEqual(timeline["applied_guides"], 3)
        self.assertEqual([guide["frame_index"] for guide in timeline["guides"]], [0, 80, 168])
        self.assertEqual(timeline["available_cards"], 5)
        self.assertEqual(timeline["selected_cards"], 3)
        self.assertIn("00.000 s | Frame 000 | shot_01 | K01", diagnostics)
        self.assertIn("Applied guides: 3", diagnostics)

    def test_the_unused_cards_are_never_encoded(self):
        vae = FakeVideoVAE()
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]
        self.execute(positive, self.latency(), vae, self.bindings())
        self.assertEqual(len(vae.shapes), 3)

    def test_disabled_mode_returns_the_same_conditioning_object(self):
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": [], "minimax_keyframes": []}]]
        result = self.execute(positive, self.latency(), FakeVideoVAE(), self.bindings(),
                              enabled=False)
        self.assertIs(result.args[0], positive)
        self.assertIn("DISABLED", result.args[2])
        self.assertFalse(json.loads(result.args[1])["enabled"])

    def test_the_gallery_switch_off_returns_the_same_conditioning_object(self):
        document = json.loads(self.library_json())
        document["enabled"] = False
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": [], "minimax_keyframes": []}]]
        result = self.execute(positive, self.latency(), FakeVideoVAE(), self.bindings(),
                              library=json.dumps(document))
        self.assertIs(result.args[0], positive)
        self.assertIn("DISABLED BY THE SHOT LIBRARY", result.args[2])
        self.assertFalse(json.loads(result.args[1])["enabled"])

    def test_no_bindings_returns_the_conditioning_unchanged(self):
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]
        result = self.execute(positive, self.latency(), FakeVideoVAE(), "")
        self.assertIs(result.args[0], positive)
        self.assertIn("NO BINDINGS", result.args[2])

    def test_a_broken_binding_document_is_reported_and_the_take_continues(self):
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]
        result = self.execute(positive, self.latency(), FakeVideoVAE(), "{not json")
        self.assertIs(result.args[0], positive)
        self.assertIn("ERROR", result.args[2])

    def test_a_deleted_card_skips_only_its_own_guide(self):
        store.delete_cards("LAB03", [store.find_card(self.manifest, "K02")["card_id"]])
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]
        result = self.execute(positive, self.latency(), FakeVideoVAE(), self.bindings())
        conditioning, timeline_json, diagnostics = result.args
        self.assertEqual([keyframe["resolved_frame_index"]
                          for keyframe in conditioning[0][1]["minimax_keyframes"]], [0, 168])
        self.assertIn("Rejected guides: 1", diagnostics)
        self.assertEqual(json.loads(timeline_json)["applied_guides"], 2)

    def test_a_library_change_after_parsing_is_reported(self):
        document = dict(LAB03_BINDINGS)
        document["library_revision"] = 99
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": []}]]
        result = self.execute(positive, self.latency(), FakeVideoVAE(),
                              json.dumps(document))
        self.assertEqual(len(json.loads(result.args[1])["guides"]), 3)
        self.assertIn("library revision changed", result.args[2])

    def test_a_non_h3_latent_is_a_configuration_error(self):
        with self.assertRaises(ValueError):
            self.execute([[torch.zeros(1, 10, 5120), {}]], {"samples": torch.zeros(1, 4, 8, 8)},
                         FakeVideoVAE(), self.bindings())

    def test_the_av_latent_and_references_are_preserved(self):
        references = [{"kind": "image", "latent_h": 14, "latent_w": 24}]
        positive = [[torch.zeros(1, 10, 5120), {"minimax_refs": references}]]
        latent = self.latency()
        result = self.execute(positive, latent, FakeVideoVAE(), self.bindings())
        conditioning = result.args[0]
        self.assertIs(conditioning[0][1]["minimax_refs"], references)
        self.assertIs(conditioning[0][0], positive[0][0])
        self.assertIn("Original references: preserved", result.args[2])
        self.assertIn("Original AV latent: preserved", result.args[2])


class CompatibilityTests(TakeTestCase):
    def test_a_cinematic_guide_packs_next_to_the_aligned_control_video(self):
        from spatial_director.cinematic_keyframes.validator import GuidePlan
        from test_aligned_previs import layout_of

        clip, vae = FakeClip(), FakeVideoVAE()
        result = run(clip, vae, {"ref_video_1": previs(22)}, length=15)
        conditioning, latent = result.args[0], result.args[1]
        self.assertNotIn("minimax_keyframes", conditioning[0][1])

        card = store.find_card(self.manifest, "K01")
        plan = GuidePlan(shot_id="shot_01", card_key="K01", code="K01",
                         card_id=card["card_id"], card=card, frame_index=0, status="APPLIED",
                         image_file=card["image_file"], sha256=card["sha256"])
        conditioning, applied, notes = h3_adapter.attach_guides(
            conditioning, latent, FakeVideoVAE(), [plan], library_name="LAB03")
        self.assertEqual(len(applied), 1)
        self.assertEqual(notes, [])
        keyframes = conditioning[0][1]["minimax_keyframes"]
        self.assertEqual(len(keyframes), 1)

        packed = layout_of(conditioning[0][1]["minimax_refs"], latent,
                           control_index=0, keyframes=keyframes)
        self.assertGreater(packed["condition_video_rows"], packed["target_tokens"])
        self.assertEqual(len(conditioning[0][1]["minimax_refs"]), 1)

    def test_the_structure_control_guide_coexists_with_a_cinematic_guide(self):
        from spatial_director.structure_control import SpatialDirectorStructureControl
        from spatial_director.cinematic_keyframes.validator import GuidePlan

        clip, vae = FakeClip(), FakeVideoVAE()
        built = run(clip, vae, {"ref_video_1": previs(22)}, length=15)
        latent = built.args[1]
        model, positive = SpatialDirectorStructureControl.execute(
            model=object(), positive=built.args[0], latent=latent, structure_control=True,
            control_lora="none", lora_strength=1.0, structure_video=previs(22),
            vae=FakeVideoVAE())
        self.assertEqual([keyframe["resolved_frame_index"]
                          for keyframe in positive[0][1]["minimax_keyframes"]], [0])

        card = store.find_card(self.manifest, "K02")
        plan = GuidePlan(shot_id="shot_02", card_key="K02", code="K02",
                         card_id=card["card_id"], card=card, frame_index=10, status="APPLIED",
                         image_file=card["image_file"], sha256=card["sha256"])
        positive, applied, notes = h3_adapter.attach_guides(
            positive, latent, FakeVideoVAE(), [plan], library_name="LAB03")
        self.assertEqual(len(applied), 1)
        self.assertEqual([keyframe["resolved_frame_index"]
                          for keyframe in positive[0][1]["minimax_keyframes"]], [0, 10])
        self.assertTrue(any("additive" in note for note in notes))

    def test_an_existing_guide_on_the_same_frame_is_never_replaced(self):
        from spatial_director.cinematic_keyframes.validator import GuidePlan

        clip, vae = FakeClip(), FakeVideoVAE()
        built = run(clip, vae, {"ref_video_1": previs(22)}, length=15)
        latent = built.args[1]
        positive = built.args[0]
        positive = h3_adapter.add_guide(positive, latent, 0, FakeVideoVAE(),
                                        torch.zeros(1, 224, 384, 3))
        original = positive[0][1]["minimax_keyframes"][0]["latent"]

        card = store.find_card(self.manifest, "K01")
        plan = GuidePlan(shot_id="shot_01", card_key="K01", code="K01",
                         card_id=card["card_id"], card=card, frame_index=0, status="APPLIED",
                         image_file=card["image_file"], sha256=card["sha256"])
        positive, applied, notes = h3_adapter.attach_guides(
            positive, latent, FakeVideoVAE(), [plan], library_name="LAB03")
        self.assertEqual(applied, [])
        self.assertEqual(len(positive[0][1]["minimax_keyframes"]), 1)
        self.assertIs(positive[0][1]["minimax_keyframes"][0]["latent"], original)
        self.assertTrue(any("already anchored" in note for note in notes))


class OtherTakeTests(TakeTestCase):
    def test_a_take_without_a_matching_card_continues_normally(self):
        result = resolve(self.storyboard(), self.library_json(), True)
        self.assertEqual(len(result.accepted), 3)
        unknown = resolve(
            self.storyboard().replace('"K02"', '"K99"'), self.library_json(), True)
        self.assertEqual([item.card_id for item in unknown.accepted], ["K01", "K03"])
        self.assertEqual(len(unknown.rejected), 1)

    def test_a_single_shot_take_is_routed_from_frame_zero(self):
        from keyframe_fixtures import debug_json as build_debug

        one_shot = [{"shot_id": "shot_01", "start_s": 0.0, "end_s": 5.0, "mode": "metric",
                     "frame_start": 0, "frame_end_exclusive": 120, "subject": None, "ots": None}]
        result = validate(load_bindings(json.dumps({
            "schema": BINDINGS_SCHEMA,
            "bindings": [{"shot_id": "shot_01", "card_id": "K03", "anchor": "shot_start"}]})).bindings,
            self.manifest, build_debug(shots=one_shot, frame_count=120), h3_frame_count=124)
        self.assertEqual(result.plans[0].frame_index, 0)
        self.assertEqual(result.plans[0].status, "APPLIED")

    def test_any_number_of_shots_is_routed_by_its_own_frame_start(self):
        shots = [{"shot_id": f"shot_{index:02d}", "start_s": float(index), "end_s": index + 1.0,
                  "mode": "metric", "frame_start": index * 24, "frame_end_exclusive": (index + 1) * 24,
                  "subject": None, "ots": None} for index in range(6)]
        bindings = [{"shot_id": shot["shot_id"], "card_id": "K01", "anchor": "shot_start"}
                    for shot in shots]
        result = validate(load_bindings(json.dumps({"schema": BINDINGS_SCHEMA,
                                                    "bindings": bindings})).bindings,
                          self.manifest, debug_json(shots=shots, frame_count=144),
                          h3_frame_count=158)
        self.assertEqual([plan.frame_index for plan in result.plans], [0, 24, 48, 72, 96, 120])
        self.assertEqual(len(result.applied), 6)


if __name__ == "__main__":
    unittest.main()
