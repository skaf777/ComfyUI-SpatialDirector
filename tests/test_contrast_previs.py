import json
import unittest
import numpy as np
from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera, storyboard
from spatial_director.projection import CameraPose
from spatial_director.render import (_background, _contrast_mesh, _render_buffers, build_mesh, render_frame,
                                     transform_character_mesh)
from spatial_director.render_context import RenderContext
from spatial_director.previs_cache import ResultCache
import spatial_director.nodes as nodes


class ContrastPrevisTests(unittest.TestCase):
    def setUp(self):
        self.doc = scene(objects=[box('table', 'Table', (0, .7, 3), (3, .4, 1)),
                                  box('round', 'Round', (1, .6, 5), (1, 1, 1), primitive_type='sphere')],
                         walls=[box('wall', 'Wall', (0, 1.5, 7), (10, 3, .2))],
                         characters=[character('a', 'A', (-1, 0, 2))])
        self.cam = camera_doc([shot('s', 0, .25, static_camera((0, 1.5, -3), (0, 1, 3), 60))], .25)
        self.cam['character_actions'] = [dict(char_id='a', action='turn', angle_deg=90, start_s=0, end_s=.25)]
        self.analysis, _ = analyze(self.doc, self.cam, .25)

    def test_buffers_geometry_and_moving_characters(self):
        ctx = RenderContext(self.analysis, workers=1)
        original = ctx.mesh.colors.copy()
        contrast = _contrast_mesh(ctx.mesh, ctx.ranges)
        for name in ('vertices', 'triangles', 'normals', 'centers', 'parts'):
            np.testing.assert_array_equal(getattr(ctx.mesh, name), getattr(contrast, name))
        np.testing.assert_array_equal(ctx.mesh.colors, original)
        self.assertFalse(np.shares_memory(ctx.mesh.colors, contrast.colors))
        bg = _background(160, 90)
        for frame in (self.analysis['frames'][0], self.analysis['frames'][-1]):
            a = transform_character_mesh(ctx.mesh, ctx.ranges, frame['scene_entities'])
            b = transform_character_mesh(contrast, ctx.ranges, frame['scene_entities'])
            pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'])
            plain = _render_buffers(pose, a, 160, 90, bg)
            colored = _render_buffers(pose, b, 160, 90, bg, contrast_previs=True)
            for i in (1, 2, 3):
                np.testing.assert_array_equal(plain[i], colored[i])
            parts = np.concatenate([a.parts[start:end] for ent, start, end in ctx.ranges if ent.is_character]) + 1
            mask = np.isin(plain[2], parts)
            self.assertGreater(mask.sum(), 0)
            np.testing.assert_array_equal(plain[0][mask], colored[0][mask])
            off = render_frame(frame, a, 160, 90, bg)
            on = render_frame(frame, b, 160, 90, bg, True)
            np.testing.assert_array_equal(off[mask], on[mask])
            self.assertFalse(np.array_equal(off, on))

    def test_node_outputs_and_cache_switches(self):
        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE = ResultCache(), ResultCache()
        try:
            for occlusion in (False, True):
                results = [nodes.SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25,
                           False, occlusion, flag) for flag in (False, True, False)]
                for i in (0, 1, 2, 3, 5, 6):
                    self.assertEqual(results[0].args[i], results[1].args[i])
                    self.assertEqual(results[0].args[i], results[2].args[i])
                np.testing.assert_array_equal(results[0].args[4], results[2].args[4])
                self.assertFalse(np.array_equal(results[0].args[4], results[1].args[4]))
            self.assertNotEqual(ResultCache.key('p', 's', 1, False, False),
                                ResultCache.key('p', 's', 1, False, True))
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old

    def test_grid_is_world_anchored_when_camera_moves_one_cell(self):
        bg = _background(160, 90)
        empty = build_mesh([])
        first = CameraPose((0, 1.5, -3), (0, 1, 3), 60)
        moved = CameraPose((.5, 1.5, -3), (.5, 1, 3), 60)
        a = _render_buffers(first, empty, 160, 90, bg, contrast_previs=True)[0]
        b = _render_buffers(moved, empty, 160, 90, bg, contrast_previs=True)[0]
        np.testing.assert_allclose(a, b, atol=2e-5, rtol=0)
