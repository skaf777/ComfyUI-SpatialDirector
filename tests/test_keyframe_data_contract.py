"""Tests of the unified spatialdirector.keyframe_data/1 transport contract."""

import json
import unittest

from keyframe_fixtures import card, library_document
from spatial_director.cinematic_keyframes.contracts import (BINDINGS_SCHEMA, KEYFRAME_DATA_SCHEMA,
                                                            LIBRARY_SCHEMA, Binding,
                                                            BindingDocument,
                                                            KeyframeContractError,
                                                            build_keyframe_data,
                                                            canonical_json, load_bindings,
                                                            load_keyframe_data,
                                                            validate_keyframe_data)


def manifest(cards=None, **overrides):
    document = library_document(cards or [card("K01", "Chara close.", sha256="a" * 64)])
    document.update({
        "revision": 4,
        "content_revision": 5,
        "analysis_revision": 2,
        "enabled": True,
    })
    document.update(overrides)
    return document


def binding_document(**overrides):
    fields = dict(
        bindings=[Binding(shot_id="shot_01", card_id="K01", anchor="shot_start",
                          reason="fits", card_uuid="k01-id", image_sha256="a" * 64)],
        library_id="LAB03",
        library_revision=4,
        library_content_revision=5,
        storyboard_sha256="b" * 64,
        enabled=True,
    )
    fields.update(overrides)
    return BindingDocument(**fields)


class KeyframeDataBuildTests(unittest.TestCase):
    def test_build_emits_the_exact_transport_envelope(self):
        text = build_keyframe_data(manifest(), binding_document())
        self.assertIsInstance(text, str)
        payload = json.loads(text)
        self.assertEqual(set(payload.keys()), {"schema", "enabled", "manifest", "bindings"})
        self.assertEqual(payload["schema"], KEYFRAME_DATA_SCHEMA)
        self.assertIs(payload["enabled"], True)
        self.assertEqual(payload["manifest"]["schema"], LIBRARY_SCHEMA)
        self.assertEqual(payload["bindings"]["schema"], BINDINGS_SCHEMA)
        self.assertEqual(payload["bindings"]["library_id"], "LAB03")
        self.assertEqual(payload["bindings"]["library_content_revision"], 5)
        self.assertEqual(payload["bindings"]["bindings"],
                         [binding_document().bindings[0].as_dict()])

    def test_build_is_canonical_and_contains_no_secret_or_binary_payload(self):
        text = build_keyframe_data(manifest(), binding_document())
        payload = json.loads(text)
        self.assertEqual(text, canonical_json(payload))
        for forbidden in ("api_key", "authorization", "base_url", "provider", "raw_response",
                          "system_prompt", "keyframe_skill", "image_base64", "tensor",
                          "secret-token", "data:image"):
            self.assertNotIn(forbidden, text.lower())
        self.assertNotIn("C:\\", text)
        self.assertNotIn("/images/", text)

    def test_build_accepts_dictionary_bindings(self):
        text = build_keyframe_data(manifest(), binding_document().as_dict())
        payload = load_keyframe_data(text)
        self.assertEqual(len(payload.bindings.bindings), 1)
        self.assertEqual(payload.bindings.bindings[0].card_id, "K01")

    def test_disabled_manifest_or_document_builds_a_disabled_empty_package(self):
        for manifest_doc, bindings in (
                (manifest(enabled=False), binding_document()),
                (manifest(), binding_document(enabled=False)),
                (manifest(), binding_document())):
            if manifest_doc.get("enabled") is not False and bindings.enabled:
                text = build_keyframe_data(manifest_doc, bindings, enabled=False)
            else:
                text = build_keyframe_data(manifest_doc, bindings)
            payload = json.loads(text)
            self.assertIs(payload["enabled"], False)
            self.assertIs(payload["bindings"]["enabled"], False)
            self.assertEqual(payload["bindings"]["bindings"], [])
            self.assertEqual(payload["manifest"]["library_id"], "LAB03")
            self.assertEqual(payload["bindings"]["library_id"], "LAB03")
            validate_keyframe_data(payload)

    def test_disabled_document_takes_manifest_identity_and_revisions(self):
        disabled = BindingDocument(enabled=False)
        payload = json.loads(build_keyframe_data(manifest(), disabled))
        self.assertEqual(payload["bindings"]["library_id"], "LAB03")
        self.assertEqual(payload["bindings"]["library_revision"], 4)
        self.assertEqual(payload["bindings"]["library_content_revision"], 5)
        self.assertEqual(payload["bindings"]["storyboard_sha256"], "")

    def test_build_rejects_wrong_manifest_schema_and_non_manifest(self):
        with self.assertRaises(KeyframeContractError):
            build_keyframe_data({"schema": "other", "library_id": "LAB03"}, binding_document())
        with self.assertRaises(KeyframeContractError):
            build_keyframe_data(["not", "a", "manifest"], binding_document())


class KeyframeDataLoadTests(unittest.TestCase):
    def test_roundtrip_exposes_manifest_and_bindings(self):
        text = build_keyframe_data(manifest(), binding_document())
        packet = load_keyframe_data(text)
        self.assertTrue(packet.enabled)
        self.assertEqual(packet.schema, KEYFRAME_DATA_SCHEMA)
        self.assertEqual(packet.manifest["library_id"], "LAB03")
        self.assertEqual(packet.manifest["content_revision"], 5)
        self.assertIsInstance(packet.bindings, BindingDocument)
        self.assertTrue(packet.bindings.enabled)
        self.assertEqual(packet.bindings.bindings[0].card_uuid, "k01-id")
        self.assertEqual(packet.bindings.bindings[0].image_sha256, "a" * 64)
        self.assertEqual(packet.bindings.storyboard_sha256, "b" * 64)
        self.assertEqual(packet.dump(), canonical_json(packet.as_dict()))

    def test_validate_accepts_dict_and_string(self):
        document = json.loads(build_keyframe_data(manifest(), binding_document()))
        from_dict = validate_keyframe_data(document)
        from_text = validate_keyframe_data(json.dumps(document))
        self.assertEqual(from_dict, from_text)
        self.assertEqual(from_dict["schema"], KEYFRAME_DATA_SCHEMA)

    def test_empty_and_non_json_are_errors(self):
        with self.assertRaises(KeyframeContractError):
            load_keyframe_data("")
        with self.assertRaises(KeyframeContractError):
            load_keyframe_data("   ")
        with self.assertRaises(KeyframeContractError):
            load_keyframe_data("{not json")
        with self.assertRaises(KeyframeContractError):
            validate_keyframe_data("[1, 2]")

    def test_schema_enabled_manifest_and_bindings_shapes_are_checked(self):
        base = json.loads(build_keyframe_data(manifest(), binding_document()))
        mutations = [
            lambda d: d.update(schema="spatialdirector.keyframe_data/9"),
            lambda d: d.update(enabled="yes"),
            lambda d: d.update(manifest=[]),
            lambda d: d["manifest"].update(schema="other/1"),
            lambda d: d.update(bindings="not an object"),
            lambda d: d["bindings"].update(schema="other/1"),
            lambda d: d["bindings"].update(enabled=1),
            lambda d: d["bindings"].update(bindings="not a list"),
            lambda d: d["bindings"]["bindings"].append({"shot_id": "shot_02"}),
            lambda d: d["bindings"]["bindings"].append("not an object"),
        ]
        for mutate in mutations:
            damage = json.loads(json.dumps(base))
            mutate(damage)
            with self.assertRaises(KeyframeContractError):
                validate_keyframe_data(damage)

    def test_enabled_bindings_require_photo_uuid_and_sha256(self):
        base = json.loads(build_keyframe_data(manifest(), binding_document()))
        no_uuid = json.loads(json.dumps(base))
        del no_uuid["bindings"]["bindings"][0]["card_uuid"]
        with self.assertRaises(KeyframeContractError) as caught:
            validate_keyframe_data(no_uuid)
        self.assertIn("no card_uuid", str(caught.exception))
        no_sha = json.loads(json.dumps(base))
        del no_sha["bindings"]["bindings"][0]["image_sha256"]
        with self.assertRaises(KeyframeContractError) as caught:
            validate_keyframe_data(no_sha)
        self.assertIn("no image_sha256", str(caught.exception))
        # A disabled package is validated without applying its bindings.
        no_uuid["enabled"] = False
        validate_keyframe_data(no_uuid)

    def test_library_id_and_content_revision_must_agree_inside_the_package(self):
        base = json.loads(build_keyframe_data(manifest(), binding_document()))
        mismatch_library = json.loads(json.dumps(base))
        mismatch_library["bindings"]["library_id"] = "OTHER"
        with self.assertRaises(KeyframeContractError) as caught:
            validate_keyframe_data(mismatch_library)
        self.assertIn("library_id mismatch", str(caught.exception))

        mismatch_revision = json.loads(json.dumps(base))
        mismatch_revision["bindings"]["library_content_revision"] = 99
        with self.assertRaises(KeyframeContractError) as caught:
            validate_keyframe_data(mismatch_revision)
        self.assertIn("content revision mismatch", str(caught.exception))

        mismatch_types = json.loads(json.dumps(base))
        mismatch_types["manifest"]["content_revision"] = "5"
        with self.assertRaises(KeyframeContractError):
            validate_keyframe_data(mismatch_types)

    def test_load_uses_the_existing_binding_contract(self):
        payload = json.loads(build_keyframe_data(manifest(), binding_document()))
        via_load = load_keyframe_data(json.dumps(payload)).bindings
        direct = load_bindings(canonical_json(payload["bindings"]))
        self.assertEqual(via_load.as_dict(), direct.as_dict())


if __name__ == "__main__":
    unittest.main()
