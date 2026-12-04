import unittest
import threading
from unittest.mock import patch

import numpy as np

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.projection import CameraPose
from spatial_director.render import _background, build_mesh, render_frame, render_frames
from spatial_director.render_context import RenderContext, descriptions
from spatial_director.rendered_composition import _meshes, rendered_shot_composition
from spatial_director.shot_description import _buffers, shot_composition_description


class SharedRenderContextTests(unittest.TestCase):
    def setUp(self):
        doc = scene(objects=[box('front', 'Front', (0, 0, 2), (1, 2, .2)),
                             box('back', 'Back', (0, 0, 5), (3, 3, .2))],
                    characters=[character('person', 'Person', (.6, 0, 4))])
        doc['geometry']['placeholders'] = [box('opening', 'Opening', (0, 1, 3), (2, 2, .2),
                                                primitive_type='placeholder')]
        keys = [keyframe(0, (0, 1, 0), (0, 1, 4), 60),
                keyframe(.125, (.25, 1, 0), (0, 1, 4), 60)]
        cam = camera_doc([shot('move', 0, .125, keys),
                          shot('hold', .125, .25, [keys[-1]])], .25)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            self.analysis, _ = analyze(doc, cam, .25)

    def test_buffers_match_independent_mesh_for_every_pose(self):
        context = RenderContext(self.analysis)
        _, old_full, old_pieces = _meshes(self.analysis['entities'])
        for frame in self.analysis['frames']:
            pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
            expected = _buffers(pose, old_full, _background(640, 360))
            actual = context.buffers(frame)
            np.testing.assert_array_equal(actual[0], expected[0])
            np.testing.assert_array_equal(actual[1], expected[1])
            for old, new in zip(old_pieces, context.pieces):
                np.testing.assert_array_equal(_buffers(pose, old, context.background)[0],
                                              _buffers(pose, new, context.background)[0])

    def test_frames_match_independent_renders_and_reuse_holds(self):
        context = RenderContext(self.analysis)
        background = _background(80, 45)
        old_mesh = build_mesh(self.analysis['entities'])
        expected = np.stack([render_frame(frame, old_mesh, 80, 45, background)
                             for frame in self.analysis['frames']])
        with patch('spatial_director.render.render_frame', wraps=render_frame) as draw:
            actual = render_frames(self.analysis, 80, 45, context).numpy()
        np.testing.assert_array_equal(actual, expected)
        keys = {(f['position'], f['target'], f['fov_y_deg']) for f in self.analysis['frames']}
        self.assertEqual(draw.call_count, len(keys))

    def test_descriptions_share_full_scene_buffers_and_preserve_placeholder(self):
        expected = (rendered_shot_composition(self.analysis), shot_composition_description(self.analysis))
        context = RenderContext(self.analysis)
        with patch('spatial_director.render_context._buffers', wraps=_buffers) as draw:
            actual = descriptions(self.analysis, context)
        self.assertEqual(actual, expected)
        self.assertIn('Opening', actual[0])
        self.assertIn('Opening', actual[1])
        # Full-scene passes occur once per unique pose; landmark passes are separate.
        full_calls = [call for call in draw.call_args_list if call.args[1] is context.full]
        keys = {(f['position'], f['target'], f['fov_y_deg']) for f in self.analysis['frames']}
        self.assertEqual(len(full_calls), len(keys))
        self.assertIsNone(context._buffers)

    def test_observer_receives_structured_states_without_changing_reports(self):
        expected = descriptions(self.analysis, RenderContext(self.analysis, workers=1))
        captured = []
        context = RenderContext(self.analysis, workers=2)
        with patch('spatial_director.render_context._buffers', wraps=_buffers) as draw:
            actual = descriptions(self.analysis, context, state_observer=lambda frame, composition, shot_state:
                                  captured.append((frame, composition, shot_state)))
        self.assertEqual(actual, expected)
        self.assertTrue(captured)
        self.assertEqual([x[0]['frame_index'] for x in captured],
                         sorted(x[0]['frame_index'] for x in captured))
        frame, composition, (values, through, relations) = captured[0]
        self.assertIn('person', composition)
        self.assertIn('opening_coverage', composition['opening'])
        self.assertIsInstance(values, dict)
        self.assertIsInstance(through, set)
        self.assertIsInstance(relations, set)
        full = [call for call in draw.call_args_list if call.args[1] is context.full]
        keys = {(f['position'], f['target'], f['fov_y_deg']) for f in self.analysis['frames']}
        self.assertEqual(len(full), len(keys))


    def test_worker_count_preserves_frames_and_descriptions(self):
        serial = RenderContext(self.analysis, workers=1)
        threaded = RenderContext(self.analysis, workers=2)
        expected = render_frames(self.analysis, 80, 45, serial).numpy()
        actual = render_frames(self.analysis, 80, 45, threaded).numpy()
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(descriptions(self.analysis, serial), descriptions(self.analysis, threaded))
        for frame in self.analysis['frames']:
            serial_buffers = serial.buffers(frame)
            threaded_buffers = threaded.buffers(frame)
            np.testing.assert_array_equal(serial_buffers[0], threaded_buffers[0])
            np.testing.assert_array_equal(serial_buffers[1], threaded_buffers[1])

    def test_same_camera_at_shot_boundary_reuses_full_buffer(self):
        f = self.analysis['frames'][0]
        key = keyframe(0, f['position'], f['target'], f['fov_y_deg'])
        cam = camera_doc([shot('a', 0, .125, [key]), shot('b', .125, .25, [key])], .25)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            analysis, _ = analyze(self.analysis['scene'], cam, .25)
        context = RenderContext(analysis, workers=2)
        with patch('spatial_director.render_context._buffers', wraps=_buffers) as draw:
            descriptions(analysis, context)
        full = [call for call in draw.call_args_list if call.args[1] is context.full]
        self.assertEqual(len(full), 1)


    def test_worker_threads_end_after_repeated_renders(self):
        for _ in range(3):
            context = RenderContext(self.analysis, workers=2)
            render_frames(self.analysis, 80, 45, context)
            descriptions(self.analysis, context)
        self.assertFalse(any(t.name.startswith('spatial-render') for t in threading.enumerate()))


if __name__ == '__main__':
    unittest.main()

