"""Mock tests of the multimodal transport: URLs, payloads, images, models and errors."""

import base64
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import vision_client


class EndpointTests(unittest.TestCase):
    def test_endpoint_joins_a_base_url_and_a_path(self):
        self.assertEqual(vision_client.endpoint("http://host:1234/v1/", "/models"),
                         "http://host:1234/v1/models")
        self.assertEqual(vision_client.server_root("http://host:1234/v1"),
                         "http://host:1234")

    def test_an_empty_or_non_http_base_url_is_refused(self):
        for value in ("", "   ", "localhost:1234/v1", "ftp://x"):
            with self.assertRaises(vision_client.VisionClientError):
                vision_client.endpoint(value, "/models")


class PayloadTests(unittest.TestCase):
    def test_the_standard_payload_has_the_openai_fields(self):
        payload, extras = vision_client.build_payload(
            "model-x", [{"role": "user", "content": "hi"}], temperature=0.4, top_p=0.8,
            max_tokens=123, provider="OpenAI Compatible / Local")
        self.assertEqual(payload["model"], "model-x")
        self.assertEqual(payload["temperature"], 0.4)
        self.assertEqual(payload["top_p"], 0.8)
        self.assertEqual(payload["max_tokens"], 123)
        self.assertFalse(payload["stream"])
        self.assertEqual(extras, {"seed": 0})

    def test_local_extras_carry_top_k_and_seed(self):
        payload, extras = vision_client.build_payload(
            "m", [], provider="OpenAI Compatible / Local", top_k=20, seed=7)
        self.assertEqual(payload["top_k"], 20)
        self.assertEqual(payload["seed"], 7)
        self.assertNotIn("thinking", payload)

    def test_local_thinking_uses_the_chat_template_switch(self):
        payload, _ = vision_client.build_payload(
            "m", [], provider="OpenAI Compatible / Local", thinking="ON")
        self.assertEqual(payload["chat_template_kwargs"],
                         {"enable_thinking": True, "thinking": True})

    def test_deepseek_gets_thinking_but_not_top_k_or_seed(self):
        payload, _ = vision_client.build_payload(
            "m", [], provider="DeepSeek", thinking="OFF", top_k=20, seed=7)
        self.assertEqual(payload["thinking"], {"type": "disabled"})
        self.assertNotIn("top_k", payload)
        self.assertNotIn("seed", payload)

    def test_auto_thinking_sends_no_flag(self):
        payload, _ = vision_client.build_payload("m", [], provider="DeepSeek", thinking="AUTO")
        self.assertNotIn("thinking", payload)


class TransportTests(unittest.TestCase):
    def test_explicit_deepseek_effort_is_preserved_when_refused(self):
        for level in ('OFF', 'LOW', 'HIGH', 'MAX'):
            with self.subTest(level=level):
                payload, _ = vision_client.build_payload('m', [], provider='DeepSeek', thinking=level)
                self.assertEqual(payload.get('reasoning_effort'), None if level == 'OFF' else level.lower())
                self.assertEqual(payload['thinking']['type'], 'disabled' if level == 'OFF' else 'enabled')
                with mock.patch.object(vision_client, '_request_json', side_effect=vision_client.VisionClientError(
                        'Unsupported setting', status=400)) as request:
                    with self.assertRaises(vision_client.VisionClientError):
                        vision_client.post_chat('http://host/v1', payload)
                    request.assert_called_once()

    def test_a_strict_server_is_retried_without_extension_fields(self):
        calls = []

        def fake(url, **kwargs):
            calls.append(kwargs["payload"])
            if len(calls) == 1:
                raise vision_client.VisionClientError("HTTP 400: unknown field thinking",
                                                      status=400)
            return {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]}

        with mock.patch.object(vision_client, "_request_json", fake):
            response, notes = vision_client.post_chat(
                "http://host/v1", {"model": "m", "messages": [], "thinking": {"type": "enabled"}})
        self.assertIn("choices", response)
        self.assertNotIn("thinking", calls[1])
        self.assertTrue(any("retried without" in note for note in notes))

    def test_a_carried_error_is_not_a_completion(self):
        with mock.patch.object(vision_client, "_request_json",
                               return_value={"error": {"message": "bad model"}}):
            with self.assertRaises(vision_client.VisionClientError) as caught:
                vision_client.post_chat("http://host/v1", {"model": "m", "messages": []})
        self.assertIn("bad model", str(caught.exception))

    def test_the_api_key_is_redacted(self):
        error = vision_client.VisionClientError("HTTP 401: Bearer secret-key", status=401)
        self.assertNotIn("secret-key", vision_client.redact(error, "secret-key"))
        self.assertIn("[redacted api key]", vision_client.redact(error, "secret-key"))

    def test_completion_text_reads_string_and_part_lists(self):
        text, notes = vision_client.completion_text(
            {"choices": [{"message": {"content": "plain"}, "finish_reason": "stop"}]})
        self.assertEqual(text, "plain")
        self.assertEqual(notes, [])
        parts, _ = vision_client.completion_text(
            {"choices": [{"message": {"content": [{"type": "text", "text": "a"},
                                                 {"type": "text", "text": "b"}]},
                          "finish_reason": "length"}]})
        self.assertEqual(parts, "ab")

    def test_an_empty_answer_is_an_error(self):
        with self.assertRaises(vision_client.VisionClientError):
            vision_client.completion_text(
                {"choices": [{"message": {"content": "   "}, "finish_reason": "stop"}]})


class ModelListTests(unittest.TestCase):
    def test_models_are_read_from_the_openai_shape(self):
        with mock.patch.object(vision_client, "_request_json",
                               return_value={"data": [{"id": "a"}, {"id": "b"}]}):
            self.assertEqual(vision_client.list_models("http://host/v1"), ["a", "b"])

    def test_a_local_native_catalogue_is_used_when_the_openai_list_is_empty(self):
        calls = []

        def fake(url, **kwargs):
            calls.append(url)
            if url == "http://host:1234/v1/models":
                return {"data": []}
            return {"models": [{"key": "Qwen3-VL-8B"}, {"key": "other"}]}

        with mock.patch.object(vision_client, "_request_json", fake):
            models = vision_client.list_models("http://host:1234/v1",
                                               provider="OpenAI Compatible / Local")
        self.assertEqual(models, ["Qwen3-VL-8B", "other"])
        self.assertEqual(calls[-1], "http://host:1234/api/v1/models")


class ImageTests(unittest.TestCase):
    def test_a_tensor_is_encoded_as_a_jpeg_data_url_with_proportion_kept(self):
        tensor = torch.zeros(1, 300, 600, 3)
        url = vision_client.tensor_data_url(tensor, "512 px", 90)
        self.assertTrue(url.startswith("data:image/jpeg;base64,"))
        from PIL import Image
        import io

        image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
        self.assertEqual(image.size, (512, 256))

    def test_the_original_file_is_never_modified(self):
        root = tempfile.mkdtemp(prefix="sd_vision_image_")
        try:
            path = Path(root) / "card.png"
            path.write_bytes(PNG)
            before = path.read_bytes()
            url = vision_client.file_data_url(path, "1024 px", 90)
            self.assertTrue(url.startswith("data:image/jpeg;base64,"))
            self.assertEqual(path.read_bytes(), before)
        finally:
            for child in Path(root).glob("*"):
                child.unlink()
            os.rmdir(root)

    def test_size_modes_only_get_smaller(self):
        self.assertEqual(vision_client.smaller_size_modes("1024 px"),
                         ["1024 px", "768 px", "512 px"])
        self.assertEqual(vision_client.smaller_size_modes("512 px"), ["512 px"])
        self.assertEqual(vision_client.smaller_size_modes("Original")[:2],
                         ["Original", "1024 px"])

    def test_the_provider_defaults_are_not_a_universal_limit(self):
        self.assertNotEqual(vision_client.request_limit_bytes("DeepSeek"),
                            vision_client.request_limit_bytes("OpenAI Compatible / Local"))
        self.assertEqual(vision_client.request_limit_bytes("DeepSeek", 1.0), 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
