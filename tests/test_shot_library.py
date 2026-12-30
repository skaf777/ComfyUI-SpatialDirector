"""Tests of the persistent shot library: manifest, stable codes, images, hashes, safety."""

import base64
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import library as store


class LibraryTestCase(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="sd_shot_library_")
        self.previous = os.environ.get("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT")
        os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.root

    def tearDown(self):
        if self.previous is None:
            os.environ.pop("SPATIALDIRECTOR_SHOT_LIBRARY_ROOT", None)
        else:
            os.environ["SPATIALDIRECTOR_SHOT_LIBRARY_ROOT"] = self.previous
        shutil.rmtree(self.root, ignore_errors=True)

    def add(self, library="LAB03", description="a card", filename="shot.png"):
        return store.add_images(library, [{"filename": filename, "data": PNG,
                                           "description": description}])


class ManifestTests(LibraryTestCase):
    def test_manifest_is_written_atomically_and_stays_after_reload(self):
        manifest = self.add()
        self.assertEqual(manifest["schema"], store.LIBRARY_SCHEMA)
        self.assertEqual(manifest["library_id"], "LAB03")
        self.assertEqual(manifest["revision"], 1)  # create is bump=False, add is one write
        path = store.library_dir("LAB03") / store.MANIFEST_NAME
        self.assertTrue(path.is_file())
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), manifest)
        self.assertEqual([card["card_id"] for card in store.load_manifest("LAB03")["cards"]],
                         [manifest["cards"][0]["card_id"]])

    def test_every_mutation_bumps_the_revision(self):
        first = store.create_library("LAB03")
        self.assertEqual(first["revision"], 0)
        second = self.add()
        self.assertEqual(second["revision"], 1)
        card_id = second["cards"][0]["card_id"]
        third = store.update_card("LAB03", card_id, description="new text")
        self.assertEqual(third["revision"], 2)
        fourth = store.update_card("LAB03", card_id, enabled=False)
        self.assertEqual(fourth["revision"], 3)
        fifth = store.delete_cards("LAB03", [card_id])
        self.assertEqual(fifth["revision"], 4)

    def test_codes_are_stable_and_never_reused(self):
        first = self.add(description="one")
        second = self.add(description="two")
        self.assertEqual([card["code"] for card in second["cards"]], ["K01", "K02"])
        third = store.delete_cards("LAB03", [second["cards"][0]["card_id"]])
        self.assertEqual([card["code"] for card in third["cards"]], ["K02"])
        fourth = self.add(description="three")
        self.assertEqual([card["code"] for card in fourth["cards"]], ["K02", "K03"])
        self.assertEqual(first["cards"][0]["card_id"], second["cards"][0]["card_id"])

    def test_the_next_number_counter_never_decreases(self):
        manifest = self.add()
        manifest = store.add_images("LAB03", [
            {"filename": "b.png", "data": PNG},
            {"filename": "c.png", "data": PNG},
        ])
        self.assertEqual(manifest["next_card_number"], 4)
        store.delete_cards("LAB03", [manifest["cards"][-1]["card_id"]])
        manifest = store.add_images("LAB03", [{"filename": "d.png", "data": PNG}])
        self.assertEqual(manifest["cards"][-1]["code"], "K04")
        self.assertEqual(manifest["next_card_number"], 5)

    def test_batch_numbers_survive_partial_deletion_and_restart_after_clearing(self):
        manifest = self.add()
        # An existing gallery after two batches, written before display numbers.
        del manifest["batch_first_number"]
        manifest["cards"][0]["code"] = "K98"
        manifest["next_card_number"] = 99
        store.save_manifest("LAB03", manifest)
        old = self.add()
        self.assertEqual(old["batch_first_number"], 98)
        second = old["cards"][1]
        store.update_card("LAB03", old["cards"][0]["card_id"], enabled=False)
        remaining = store.delete_cards("LAB03", [old["cards"][0]["card_id"]])
        self.assertEqual((remaining["batch_first_number"], second["code"]), (98, "K99"))
        self.assertEqual(store.load_manifest("LAB03")["cards"][0]["card_id"], second["card_id"])
        self.assertEqual(self.add()["batch_first_number"], 98)
        store.delete_cards("LAB03", ["K99", "K100"])
        current = self.add()
        self.assertEqual((current["batch_first_number"], current["cards"][0]["code"]), (101, "K101"))
        self.assertIsNone(store.find_card(current, "K99"))
        self.assertEqual(self.add()["batch_first_number"], 101)

    def test_an_old_manifest_migrates_the_counter_after_its_highest_code(self):
        manifest = store.create_library("LAB03")
        manifest["cards"] = [
            {"card_id": "id1", "code": "K01", "image_file": "id1.png", "description": "a",
             "enabled": True, "sha256": ""},
            {"card_id": "id2", "code": "K05", "image_file": "id2.png", "description": "b",
             "enabled": True, "sha256": ""},
        ]
        saved = store.save_manifest("LAB03", manifest)
        self.assertEqual(saved["next_card_number"], 6)
        added = store.add_images("LAB03", [{"filename": "c.png", "data": PNG}])
        self.assertEqual(added["cards"][-1]["code"], "K06")

    def test_a_new_photo_has_no_description_and_waits_for_analysis(self):
        manifest = store.add_images("LAB03", [{"filename": "IMG_2041.png", "data": PNG}])
        card = manifest["cards"][0]
        self.assertEqual(card["description"], "")
        self.assertEqual(card["analysis"], {})
        self.assertEqual(card["analysis_status"], "PENDING")
        self.assertEqual(card["analysis_cache_key"], "")

    def test_content_and_analysis_revisions_are_separate(self):
        manifest = self.add()
        self.assertEqual(manifest["content_revision"], 1)
        self.assertEqual(manifest["analysis_revision"], 0)
        card = manifest["cards"][0]
        stored, notes, changed = store.save_analysis("LAB03", [{
            "card_id": card["card_id"], "image_sha256": card["sha256"],
            "analysis": {"description": "a lab bench"}, "description": "a lab bench",
            "cache_key": "key",
        }])
        self.assertEqual(changed, 1)
        self.assertEqual(stored["content_revision"], 1)
        self.assertEqual(stored["analysis_revision"], 1)
        self.assertEqual(stored["cards"][0]["analysis_status"], "COMPLETE")
        self.assertEqual(stored["cards"][0]["description"], "a lab bench")

    def test_analysis_is_not_stored_on_a_changed_image(self):
        manifest = self.add()
        card = manifest["cards"][0]
        stored, notes, changed = store.save_analysis("LAB03", [{
            "card_id": card["card_id"], "image_sha256": "0" * 64,
            "analysis": {"description": "stale"}, "description": "stale", "cache_key": "key",
        }])
        self.assertEqual(changed, 0)
        self.assertTrue(any("changed" in note for note in notes))
        self.assertEqual(stored["cards"][0]["analysis_status"], "PENDING")

    def test_enabling_a_card_bumps_only_the_content_revision(self):
        manifest = self.add()
        card = manifest["cards"][0]
        stored = store.update_card("LAB03", card["card_id"], enabled=False)
        self.assertEqual(stored["content_revision"], 2)
        self.assertEqual(stored["analysis_revision"], 0)
        again = store.update_card("LAB03", card["card_id"], description="manual")
        self.assertEqual(again["content_revision"], 2)

    def test_card_lookup_uses_the_stable_id_and_code_not_the_list_index(self):
        self.add(description="one")
        self.add(description="two")
        manifest = store.load_manifest("LAB03")
        self.assertEqual(store.find_card(manifest, "K02")["description"], "two")
        card_id = manifest["cards"][1]["card_id"]
        self.assertEqual(store.find_card(manifest, card_id)["code"], "K02")
        self.assertIsNone(store.find_card(manifest, "2"))
        self.assertIsNone(store.find_card(manifest, "K99"))

    def test_a_missing_code_is_assigned_and_persisted(self):
        manifest = store.create_library("LAB03")
        manifest["cards"] = [{"card_id": "id1", "image_file": "id1.png", "description": "x",
                             "enabled": True, "sha256": ""}]
        saved = store.save_manifest("LAB03", manifest)
        self.assertEqual(saved["cards"][0]["code"], "K01")

    def test_duplicate_codes_are_repaired_without_merging_cards(self):
        manifest = store.create_library("LAB03")
        manifest["cards"] = [
            {"card_id": "id1", "code": "K01", "image_file": "id1.png", "description": "a",
             "enabled": True, "sha256": ""},
            {"card_id": "id2", "code": "K01", "image_file": "id2.png", "description": "b",
             "enabled": True, "sha256": ""},
        ]
        saved = store.save_manifest("LAB03", manifest)
        self.assertEqual([card["code"] for card in saved["cards"]], ["K01", "K02"])
        self.assertEqual(len(saved["cards"]), 2)

    def test_a_broken_manifest_is_reported_not_guessed(self):
        folder = store.library_dir("LAB03")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / store.MANIFEST_NAME).write_text("{not json", encoding="utf-8")
        with self.assertRaises(store.LibraryError):
            store.load_manifest("LAB03")

    def test_listing_and_absence(self):
        self.assertEqual(store.list_libraries(), [])
        self.assertFalse(store.library_exists("LAB03"))
        self.add()
        self.assertEqual(store.list_libraries(), ["LAB03"])
        self.assertTrue(store.library_exists("LAB03"))
        self.assertIsNone(store.load_manifest("LAB03").get("missing"))


class ImageTests(LibraryTestCase):
    def test_image_and_thumbnail_are_stored_outside_the_node_pack(self):
        manifest = self.add()
        card = manifest["cards"][0]
        image = store.image_path("LAB03", card)
        self.assertTrue(image.is_file())
        self.assertTrue(str(image).startswith(str(Path(self.root).resolve())))
        self.assertEqual(image.read_bytes(), PNG)
        self.assertTrue(store.image_path("LAB03", card, thumbnail=True).is_file())

    def test_sha256_is_recorded_and_verified(self):
        manifest = self.add()
        card = manifest["cards"][0]
        self.assertEqual(card["sha256"], store.sha256_bytes(PNG))
        ok, reason = store.verify_card_file("LAB03", card)
        self.assertTrue(ok, reason)
        store.image_path("LAB03", card).write_bytes(PNG + b"x")
        ok, reason = store.verify_card_file("LAB03", card)
        self.assertFalse(ok)
        self.assertIn("sha256", reason)

    def test_a_missing_image_is_reported(self):
        manifest = self.add()
        card = manifest["cards"][0]
        store.image_path("LAB03", card).unlink()
        ok, reason = store.verify_card_file("LAB03", card)
        self.assertFalse(ok)
        self.assertIn("missing", reason)

    def test_several_images_in_one_call(self):
        manifest = store.add_images("LAB03", [
            {"filename": "a.png", "data": PNG, "description": "first"},
            {"filename": "b.png", "data": PNG, "description": "second"},
        ])
        self.assertEqual([card["code"] for card in manifest["cards"]], ["K01", "K02"])

    def test_a_non_image_payload_is_refused(self):
        with self.assertRaises(store.LibraryError):
            store.add_images("LAB03", [{"filename": "bad.png", "data": b"not an image",
                                        "description": ""}])

    def test_an_unsupported_extension_is_refused(self):
        with self.assertRaises(store.LibraryError):
            store.add_images("LAB03", [{"filename": "shot.exe", "data": PNG, "description": ""}])

    def test_deleting_a_card_removes_the_files(self):
        manifest = self.add()
        card = manifest["cards"][0]
        image = store.image_path("LAB03", card)
        thumbnail = store.image_path("LAB03", card, thumbnail=True)
        store.delete_cards("LAB03", [card["card_id"]])
        self.assertFalse(image.exists())
        self.assertFalse(thumbnail.exists())


class SafetyTests(LibraryTestCase):
    def test_library_names_cannot_escape_the_root(self):
        for name in ("../escape", "..", "a/b", "a\\b", "", "   ", ".hidden", "x" * 80):
            with self.assertRaises(store.LibraryError, msg=name):
                store.library_dir(name)

    def test_a_card_filename_cannot_escape_the_library(self):
        manifest = self.add()
        card = dict(manifest["cards"][0])
        card["image_file"] = "../../etc/passwd"
        with self.assertRaises(store.LibraryError):
            store.image_path("LAB03", card)

    def test_missing_library_is_reported_as_absent(self):
        manifest = store.copy_manifest_for_runtime("NOPE")
        self.assertFalse(manifest["present"])
        self.assertEqual(manifest["cards"], [])
        document, note = store.read_manifest_json(json.dumps(manifest))
        self.assertTrue(note)

    def test_runtime_document_has_the_present_flag(self):
        self.add()
        manifest = store.copy_manifest_for_runtime("LAB03")
        self.assertTrue(manifest["present"])
        self.assertEqual(len(manifest["cards"]), 1)


class StubRequest:
    def __init__(self, query=None, payload=None):
        self.query = dict(query or {})
        self.payload = payload
        self.headers = {}

    async def json(self):
        if self.payload is None:
            raise ValueError("no body")
        return self.payload


def body(response):
    return json.loads(response.body.decode("utf-8"))


class ServerTests(LibraryTestCase):
    def call(self, name, request):
        import asyncio

        from spatial_director.cinematic_keyframes import server

        return asyncio.run(server.dispatch(name)(request))

    def test_the_gallery_can_list_create_add_edit_and_delete(self):
        created = self.call("create", StubRequest(payload={"library": "LAB03"}))
        self.assertEqual(created.status, 200)
        self.assertEqual(body(created)["cards"], [])

        added = self.call("add", StubRequest(payload={
            "library": "LAB03",
            "images": [{"filename": "a.png",
                        "data": base64.b64encode(PNG).decode("ascii"),
                        "description": "over shoulder"}]}))
        manifest = body(added)
        self.assertEqual(len(manifest["cards"]), 1)
        card_id = manifest["cards"][0]["card_id"]

        updated = self.call("update", StubRequest(payload={
            "library": "LAB03", "card_id": card_id, "description": "edited"}))
        self.assertEqual(body(updated)["cards"][0]["description"], "edited")

        disabled = self.call("update", StubRequest(payload={
            "library": "LAB03", "card_id": card_id, "enabled": False}))
        self.assertFalse(body(disabled)["cards"][0]["enabled"])

        listing = self.call("list_libraries", StubRequest())
        self.assertEqual(body(listing)["libraries"][0]["library_id"], "LAB03")

        fetched = self.call("manifest", StubRequest(query={"library": "LAB03"}))
        self.assertEqual(len(body(fetched)["cards"]), 1)

        removed = self.call("delete", StubRequest(payload={"library": "LAB03",
                                                           "card_ids": [card_id]}))
        self.assertEqual(body(removed)["cards"], [])

    def test_the_image_route_serves_only_a_known_card(self):
        manifest = self.add()
        card = manifest["cards"][0]

        from aiohttp import web

        response = self.call("image", StubRequest(query={"library": "LAB03",
                                                         "card": card["code"],
                                                         "size": "thumb"}))
        self.assertIsInstance(response, web.FileResponse)
        missing = self.call("image", StubRequest(query={"library": "LAB03", "card": "K99"}))
        self.assertEqual(missing.status, 404)

    def test_bad_input_is_a_400_not_a_crash(self):
        self.assertEqual(self.call("create", StubRequest(payload={"library": "../x"})).status, 400)
        self.assertEqual(self.call("add", StubRequest(payload={"library": "LAB03"})).status, 400)
        self.assertEqual(self.call("manifest", StubRequest(query={"library": "NOPE"})).status, 404)

    def test_an_upload_cannot_write_outside_the_library(self):
        self.call("create", StubRequest(payload={"library": "LAB03"}))
        response = self.call("add", StubRequest(payload={
            "library": "LAB03",
            "images": [{"filename": "a.png", "data": base64.b64encode(PNG).decode("ascii"),
                        "description": "x", "image_file": "../../escape.png"}]}))
        manifest = body(response)
        self.assertEqual(manifest["cards"][0]["image_file"],
                         manifest["cards"][0]["card_id"] + ".png")

    def test_the_model_route_never_echoes_the_api_key(self):
        from unittest import mock

        from spatial_director.cinematic_keyframes import vision_client

        with mock.patch.object(vision_client, "list_models", return_value=["qwen-vl"]):
            response = self.call("vision_models", StubRequest(payload={
                "provider": "OpenAI Compatible / Local",
                "base_url": "http://host/v1",
                "api_key": "super-secret",
            }))
        document = body(response)
        self.assertEqual(document["models"], ["qwen-vl"])
        self.assertNotIn("super-secret", json.dumps(document))


if __name__ == "__main__":
    unittest.main()
