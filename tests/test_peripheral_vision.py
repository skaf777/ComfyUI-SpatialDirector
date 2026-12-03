import json
import unittest
from unittest.mock import patch
import numpy as np
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera, storyboard
from spatial_director.compiler import compiler_input
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.previs_cache import ResultCache
from spatial_director.peripheral_context import peripheral_context
from spatial_director.render_context import RenderContext

class PeripheralVision(unittest.TestCase):
    def setUp(self):
        obj = box('cabinet', 'Glass cabinet', (-4.5, 0, 3), (1, 2, .5))
        obj['reference_ref_id'] = 'ref-cabinet'
        self.doc = scene(objects=[obj, box('distant', 'Distant', (-12, 0, 3), (1, 2, .5))],
                         walls=[box('wall', 'Back wall', (0, 0, 5), (10, 3, .2))],
                         characters=[character('person', 'Person', (0, 0, 3))])
        self.cam = camera_doc([shot('s', 0, .25, static_camera((0, 1.5, 0), (0, 1.5, 3), 50))], .25)
    def test_virtual_selection_and_independent_switches(self):
        analysis, prompt = analyze(self.doc, self.cam, .25)
        context = peripheral_context(analysis, RenderContext(analysis))
        entities = {e['id']: e for e in context['shots'][0]['intervals'][0]['entities']}
        self.assertEqual(entities['cabinet']['category'], 'PERIPHERAL')
        self.assertEqual(entities['cabinet']['reference_ref_id'], 'ref-cabinet')
        self.assertEqual(entities['distant']['category'], 'OFFSCREEN')
        self.assertEqual(entities['wall']['category'], 'VISIBLE')
        self.assertIn('horizontal_m', entities['wall']['visible_wall_local_bounds'])
        for full in (False, True):
            for occ in (False, True):
                off = compiler_input(prompt, analysis, report_object_occlusion=occ, full_spatial_context=full, peripheral_vision=False)
                on = compiler_input(prompt, analysis, report_object_occlusion=occ, full_spatial_context=full, peripheral_vision=True)
                extra = on.split('[PERIPHERAL SPATIAL CONTEXT]\n\n',1)[1].split('[/PERIPHERAL SPATIAL CONTEXT]\n\n',1)[0]
                self.assertEqual(on.replace('[PERIPHERAL SPATIAL CONTEXT]\n\n'+extra+'[/PERIPHERAL SPATIAL CONTEXT]\n\n',''), off)
                self.assertIn('cabinet', extra)
    def test_moving_camera_intervals(self):
        self.cam['shots'][0]['keyframes'] = [keyframe(0, (0,1.5,0), (0,1.5,3), 50), keyframe(.25, (-2,1.5,0), (-2,1.5,3), 50)]
        analysis, _ = analyze(self.doc, self.cam, .25)
        intervals = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['intervals']
        states = [next(e['category'] for e in x['entities'] if e['id']=='cabinet') for x in intervals]
        self.assertEqual(states[0], 'PERIPHERAL')
        self.assertIn('VISIBLE', states)
        self.assertEqual(sum(i['end_frame_exclusive']-i['start_frame'] for i in intervals), 6)
    def test_reference_bbox_thresholds(self):
        analysis, _ = analyze(self.doc, self.cam, .25)
        frame = analysis['shots'][0]['frames'][0]
        record = frame['entities']['cabinet']
        record.update(state='outside', bbox=[-2.052, -.324, -.287, 2.231], depth=1.745, region='left', band='foreground')
        value = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['intervals'][0]
        self.assertEqual(next(e for e in value['entities'] if e['id']=='cabinet')['category'], 'PERIPHERAL')
        record['bbox'] = [-2.5, -.324, -.908, 2.231]
        value = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['intervals'][0]
        self.assertEqual(next(e for e in value['entities'] if e['id']=='cabinet')['category'], 'OFFSCREEN')
        record['state'] = 'behind'
        record['bbox'] = [-2.052, -.324, -.287, 2.231]
        value = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['intervals'][0]
        self.assertEqual(next(e for e in value['entities'] if e['id']=='cabinet')['category'], 'OFFSCREEN')

    def test_node_reuses_previs_and_camera(self):
        import spatial_director.nodes as nodes
        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE = ResultCache(), ResultCache()
        try:
            with patch('spatial_director.nodes.render_frames', wraps=nodes.render_frames) as render:
                off = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=False)
                on = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=True)
                self.assertEqual(render.call_count, 1)
            self.assertEqual(off.args[1], on.args[1])
            np.testing.assert_array_equal(off.args[4].numpy(), on.args[4].numpy())
            self.assertNotIn('[PERIPHERAL SPATIAL CONTEXT]', off.args[5])
            self.assertIn('[PERIPHERAL SPATIAL CONTEXT]', on.args[5])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old

