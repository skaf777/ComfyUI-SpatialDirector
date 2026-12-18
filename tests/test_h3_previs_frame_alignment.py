"""H3 17n+5 tail alignment of the SpatialDirector previs RGB batch."""

import json
import os
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera, storyboard
import spatial_director.render as renderer
from spatial_director.render import h3_aligned_previs_count, render_frames


class H3PrevisFrameCountTests(unittest.TestCase):
    def test_exact_cases(self):
        for source, expected in {
            1: 5, 4: 5, 5: 5, 6: 22, 21: 22, 22: 22,
            23: 39, 56: 56, 120: 124, 226: 226,
            227: 243, 240: 243, 243: 243, 244: 260, 360: 362,
        }.items():
            with self.subTest(source=source):
                self.assertEqual(h3_aligned_previs_count(source), expected)

    def test_invariants(self):
        for source in range(1, 2001):
            aligned = h3_aligned_previs_count(source)
            self.assertGreaterEqual(aligned, max(5, source))
            self.assertEqual((aligned - 5) % 17, 0)
            self.assertLessEqual(aligned - source, 16)
            if source >= 5 and (source - 5) % 17 == 0:
                self.assertEqual(aligned, source)

    def test_zero_and_invalid_input_are_rejected(self):
        for source in (0, -1):
            with self.assertRaises(ValueError):
                h3_aligned_previs_count(source)
        for source in (240.0, "240", True):
            with self.assertRaises(TypeError):
                h3_aligned_previs_count(source)


class H3NativeContractTests(unittest.TestCase):
    def test_local_comfyui_temporal_grid_matches(self):
        try:
            from comfy_extras.nodes_minimax_h3 import temporal_shape, video_latent_t
        except ModuleNotFoundError as error:
            self.skipTest(f"ComfyUI runtime unavailable: {error}")
        for source in list(range(1, 301)) + [360, 480, 1000]:
            self.assertEqual(h3_aligned_previs_count(source), temporal_shape(source)[0], source)
        self.assertEqual(temporal_shape(243)[1], 72)
        self.assertEqual(temporal_shape(226)[1], 67)
        self.assertEqual(video_latent_t(240), 67)
        self.assertEqual(video_latent_t(243), 72)

    def test_native_reference_video_trim_contract(self):
        try:
            from comfy_extras.nodes_minimax_h3 import temporal_shape
        except ModuleNotFoundError as error:
            self.skipTest(f"ComfyUI runtime unavailable: {error}")

        def native_trim(source_count, target_count):
            count = min(source_count, target_count)
            return count - ((count - 5) % 17)

        target = temporal_shape(243)[0]
        self.assertEqual(target, 243)
        self.assertEqual(native_trim(240, target), 226)
        self.assertEqual(native_trim(h3_aligned_previs_count(240), target), 243)
        self.assertEqual(native_trim(h3_aligned_previs_count(1), target), 5)


class H3PrevisRasterTests(unittest.TestCase):
    def room(self):
        return scene(objects=[
            box('table', 'Table', (0, 0, 4), (3, 1, 1.5)),
            box('wall', 'Wall', (0, 0, 7), (8, 3, 0.2)),
        ])

    def test_two_cut_timeline_and_final_duplicate(self):
        end = 10.0
        cut1, cut2 = 80 / 24, 168 / 24
        cameras = camera_doc([
            shot('s1', 0, cut1, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 50)]),
            shot('s2', cut1, cut2, [keyframe(cut1, (2, 1.5, 2), (0, 1, 4), 50)]),
            shot('s3', cut2, end, [keyframe(cut2, (-2, 1.5, 2), (0, 1, 4), 50)]),
        ], end)
        analysis, _ = analyze(self.room(), cameras, duration=end)

        with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
            raw = render_frames(analysis, width=64, height=36)
            raw_calls = draw.call_count
        with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
            aligned = render_frames(analysis, width=64, height=36, align_h3_grid=True)
            self.assertEqual(draw.call_count, raw_calls)

        self.assertEqual(analysis['frame_count'], 240)
        self.assertEqual(len(analysis['frames']), 240)
        self.assertEqual(raw.shape, (240, 36, 64, 3))
        self.assertEqual(aligned.shape, (243, 36, 64, 3))
        self.assertEqual(aligned.dtype, raw.dtype)
        self.assertEqual(aligned.dtype, torch.float32)
        self.assertTrue(aligned.is_contiguous())
        self.assertEqual(float(aligned.min()) >= 0.0, True)
        self.assertEqual(float(aligned.max()) <= 1.0, True)
        self.assertTrue(torch.equal(raw, aligned[:240]))
        self.assertTrue(torch.equal(aligned[240:], raw[-1:].expand(3, -1, -1, -1)))
        self.assertEqual(analysis['frames'][79]['shot_id'], 's1')
        self.assertEqual(analysis['frames'][80]['shot_id'], 's2')
        self.assertEqual(analysis['frames'][167]['shot_id'], 's2')
        self.assertEqual(analysis['frames'][168]['shot_id'], 's3')
        # The spatial timeline itself was not extended.
        self.assertEqual([len(item['frames']) for item in analysis['shots']], [80, 88, 72])

    def test_moving_camera_tail_copies_the_last_unique_frame(self):
        cameras = camera_doc([shot('s', 0, .25, [
            keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 50),
            keyframe(.25, (.5, 1.5, 0), (.5, 1.5, 4), 50),
        ])], .25)
        analysis, _ = analyze(self.room(), cameras, duration=.25)
        self.assertEqual(len(analysis['frames']), 6)
        with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
            raw = render_frames(analysis, width=64, height=36)
            raw_calls = draw.call_count
        with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
            aligned = render_frames(analysis, width=64, height=36, align_h3_grid=True)
            self.assertEqual(draw.call_count, raw_calls)
        self.assertGreater(raw_calls, 1)
        self.assertEqual(aligned.shape[0], 22)
        self.assertTrue(torch.equal(raw, aligned[:6]))
        self.assertTrue(torch.equal(aligned[6:], raw[-1:].expand(16, -1, -1, -1)))

    def test_already_aligned_lengths_get_no_extra_block(self):
        for count in (22, 243):
            with self.subTest(count=count):
                duration = count / 24
                cameras = camera_doc([shot('s', 0, duration, static_camera((0, 1.5, 0), (0, 1, 4), 50))],
                                     duration)
                analysis, _ = analyze(self.room(), cameras, duration=duration)
                self.assertEqual(len(analysis['frames']), count)
                raw = render_frames(analysis, width=64, height=36)
                aligned = render_frames(analysis, width=64, height=36, align_h3_grid=True)
                self.assertEqual(aligned.shape[0], count)
                self.assertTrue(torch.equal(raw, aligned))

    def test_short_authored_timelines_pad_to_five(self):
        for count in (1, 2, 3, 4):
            with self.subTest(count=count):
                duration = count / 24
                cameras = camera_doc([shot('s', 0, duration, static_camera((0, 1.5, 0), (0, 1, 4), 50))],
                                     duration)
                analysis, _ = analyze(self.room(), cameras, duration=duration)
                self.assertEqual(len(analysis['frames']), count)
                raw = render_frames(analysis, width=64, height=36)
                aligned = render_frames(analysis, width=64, height=36, align_h3_grid=True)
                self.assertEqual(aligned.shape[0], 5)
                self.assertTrue(torch.equal(raw, aligned[:count]))
                self.assertTrue(torch.equal(aligned[count:],
                                            raw[-1:].expand(5 - count, -1, -1, -1)))

    def test_contrast_and_proxy_style_keep_their_effect_in_the_tail(self):
        proxy = box('proxy', 'Rack', (0, 0, 2), (2.5, 2.4, .8), orientation_deg=25)
        proxy['occlusion_geometry'] = {'mode': 'open'}
        doc = scene(objects=[proxy], characters=[character('p', 'Person', (0, 0, 4))])
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.3, -1), (0, 1.3, 4), 50))], .125)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda s, *args: (s.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, cameras, .125)
        self.assertEqual(len(analysis['frames']), 3)
        for options in (
            dict(align_h3_grid=False),
            dict(align_h3_grid=False, contrast_previs=True),
            dict(align_h3_grid=False, proxy_opacity=20, proxy_edge_width=8),
            dict(align_h3_grid=False, contrast_previs=True, proxy_opacity=60, proxy_edge_width=2),
        ):
            raw = render_frames(analysis, width=96, height=54, **options)
            aligned_options = dict(options, align_h3_grid=True)
            aligned = render_frames(analysis, width=96, height=54, **aligned_options)
            self.assertEqual(aligned.shape[0], 5)
            self.assertTrue(torch.equal(raw, aligned[:3]))
            self.assertTrue(torch.equal(aligned[3:], raw[-1:].expand(2, -1, -1, -1)))


class H3NodePrevisTests(unittest.TestCase):
    def setUp(self):
        import spatial_director.nodes as nodes
        from spatial_director.previs_cache import ResultCache
        self.nodes = nodes
        self.previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
            ResultCache() for _ in range(3))
        self.doc = scene(objects=[box('front', 'Front', (0, 0, 2), (3, 3, .5)),
                                  box('back', 'Back', (0, 0, 4), (.5, 1, .5))])
        self.scene_json = json.dumps(self.doc)

    def tearDown(self):
        (self.nodes.PREVIS_RESULT, self.nodes.PREVIS_BASE,
         self.nodes.PREVIS_DESCRIPTION) = self.previous

    def story(self, duration):
        cameras = camera_doc([shot('s', 0, duration, static_camera((0, 1.5, 0), (0, 1.5, 4), 50))],
                             duration)
        return storyboard(cameras)

    def test_node_pads_full_resolution_previs_and_keeps_timeline_outputs(self):
        result = self.nodes.SpatialDirectorRender.execute(self.story(1.0), self.scene_json, 1.0)
        frames = result.args[4]
        self.assertEqual(tuple(frames.shape), (39, 360, 640, 3))
        self.assertTrue(torch.equal(frames[24:], frames[23:24].expand(15, -1, -1, -1)))
        debug = json.loads(result.args[6])
        self.assertEqual(len(debug['frames']), 24)
        self.assertIn('frames: 24 at 24 fps', result.args[3])
        self.assertNotIn('39', result.args[1])

    def test_duration_change_misses_cache_and_uses_its_own_length(self):
        first = self.nodes.SpatialDirectorRender.execute(self.story(.25), self.scene_json, .25)
        second = self.nodes.SpatialDirectorRender.execute(self.story(1.0), self.scene_json, 1.0)
        repeat = self.nodes.SpatialDirectorRender.execute(self.story(1.0), self.scene_json, 1.0)
        self.assertEqual(tuple(first.args[4].shape), (22, 360, 640, 3))
        self.assertEqual(tuple(second.args[4].shape), (39, 360, 640, 3))
        self.assertIs(second, repeat)
        self.assertTrue(torch.equal(second.args[4], repeat.args[4]))
        self.assertTrue(torch.equal(second.args[4][24:],
                                    second.args[4][23:24].expand(15, -1, -1, -1)))

    def test_zero_duration_still_raises_the_existing_error(self):
        with self.assertRaisesRegex(ValueError, "DURATION is 0 or missing"):
            self.nodes.SpatialDirectorRender.execute(self.story(1.0), self.scene_json, 0)


if __name__ == '__main__':
    unittest.main()
