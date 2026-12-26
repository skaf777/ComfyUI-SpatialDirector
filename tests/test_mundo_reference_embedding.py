import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from spatial_director.mundo.reference_embedding import bind_reference_embedding, make_reference_patch, reference_spans


class ReferenceEmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.layout = SimpleNamespace(segments=[(0, 3, "text"), (3, 11, "ref_img"),
                                               (11, 15, "ref_img"), (15, 19, "ref_img"),
                                               (19, 21, "audio"), (21, 25, "video")])
        self.references = [dict(kind="video", latent_t=2, latent_h=4, latent_w=4, mundo_role="proxy"),
                           dict(kind="image", latent_h=4, latent_w=4, mundo_role="context"),
                           dict(kind="image", latent_h=4, latent_w=4, mundo_role="reference")]

    def test_only_subject_rows_and_no_accumulation(self):
        self.assertEqual(reference_spans(self.layout, self.references), [(15, 19)])
        source = torch.zeros(25, 5376)
        patch = make_reference_patch(torch.ones(5376), self.references)
        args = dict(img=source, layout=self.layout)
        original = {"original_block": lambda values: values["img"]}
        first = patch(args, original)
        self.assertEqual(first[15:19].sum().item(), 4 * 5376)
        self.assertEqual(first[:15].sum().item() + first[19:].sum().item(), 0)
        self.assertEqual(source.sum().item(), 0)
        self.assertTrue(torch.equal(first, patch(args, original)))

    def test_mismatched_segment_fails_closed(self):
        self.references[0]["latent_t"] = 1
        with self.assertRaisesRegex(ValueError, "layout mismatch"):
            reference_spans(self.layout, self.references)

    def test_installed_patch_resumes_recording_before_first_block(self):
        events = []

        @contextmanager
        def pause():
            events.append("pause")
            try:
                yield
            finally:
                events.append("resume")

        model = Mock(model_options={})
        with patch("comfy.model_prefetch.pause_malloc_graph", pause):
            bound = bind_reference_embedding(model, torch.ones(5376), self.references)
        apply, family, stage, block = bound.set_model_patch_replace.call_args.args
        self.assertEqual((family, stage, block), ("dit", "double_block", 0))
        source = torch.zeros(25, 5376)

        def first_block(args):
            events.append("block")
            self.assertTrue(torch.equal(args["img"][15:19], torch.ones_like(source[15:19])))

        apply(dict(img=source, layout=self.layout), {"original_block": first_block})
        self.assertEqual(events, ["pause", "resume", "block"])

    def test_video_cannot_be_a_subject_picture(self):
        self.references[0]["mundo_role"] = "reference"
        with self.assertRaisesRegex(ValueError, "must be images"):
            reference_spans(self.layout, self.references)


if __name__ == "__main__":
    unittest.main()
