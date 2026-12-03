import json
import unittest
from unittest.mock import patch
import numpy as np
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, static_camera, storyboard
from spatial_director.compiler import compiler_input
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.previs_cache import ResultCache
from spatial_director.peripheral_context import peripheral_context, _cardinal, _apply_patch, _difference
import copy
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
        entities = context['shots'][0]['initial']['entities']
        self.assertEqual(entities['cabinet']['category'], 'PERIPHERAL')
        self.assertEqual(context['objects']['cabinet']['reference_ref_id'], 'ref-cabinet')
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
        shot_context = peripheral_context(analysis, RenderContext(analysis))['shots'][0]
        state = copy.deepcopy(shot_context['initial'])
        states = [state['entities']['cabinet']['category']]
        for change in shot_context['changes']:
            _apply_patch(state, {k:v for k,v in change.items() if k not in ('frame_index','time_s')})
            states.append(state['entities']['cabinet']['category'])
        self.assertEqual(states[0], 'PERIPHERAL')
        self.assertIn('VISIBLE', states)
        self.assertLessEqual(len(shot_context['changes']), 5)
    def test_changes_reconstruct_categories_and_thresholded_geometry(self):
        self.cam['shots'][0]['keyframes'] = [keyframe(0, (0,1.5,0), (0,1.5,3), 50), keyframe(.25, (-2,1.5,0), (-2,1.5,3), 50)]
        analysis, _ = analyze(self.doc, self.cam, .25)
        context = RenderContext(analysis)
        shot_context = peripheral_context(analysis, context)['shots'][0]
        state = copy.deepcopy(shot_context['initial'])
        changes = {event['frame_index']:event for event in shot_context['changes']}
        for frame in analysis['shots'][0]['frames']:
            if frame['frame_index'] in changes:
                _apply_patch(state, {k:v for k,v in changes[frame['frame_index']].items() if k not in ('frame_index','time_s')})
            single = dict(analysis)
            view = dict(analysis['shots'][0])
            view['frames'] = [frame]
            single['shots'] = [view]
            exact = peripheral_context(single, context)['shots'][0]['initial']
            for key, actual in exact['entities'].items():
                reported = state['entities'][key]
                self.assertEqual(reported['category'], actual['category'])
                if actual['category'] == 'OFFSCREEN':
                    self.assertEqual(reported, actual)
                    continue
                for field in ('screen', 'frame_edges', 'depth_band'):
                    self.assertEqual(reported[field], actual[field])
                for a, b in zip(reported['bbox'], actual['bbox']):
                    self.assertLess(abs(a-b), .10001)
                self.assertLess(abs(reported['depth_m']-actual['depth_m']), .50001)
                for char_id, rel in actual['relative_to_characters'].items():
                    self.assertEqual(reported['relative_to_characters'][char_id]['camera_depth_relation'], rel['camera_depth_relation'])

    def test_reference_bbox_thresholds(self):
        analysis, _ = analyze(self.doc, self.cam, .25)
        frame = analysis['shots'][0]['frames'][0]
        record = frame['entities']['cabinet']
        record.update(state='outside', bbox=[-2.052, -.324, -.287, 2.231], depth=1.745, region='left', band='foreground')
        value = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['initial']
        self.assertEqual(value['entities']['cabinet']['category'], 'PERIPHERAL')
        record['bbox'] = [-2.5, -.324, -.908, 2.231]
        value = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['initial']
        self.assertEqual(value['entities']['cabinet']['category'], 'OFFSCREEN')
        record['state'] = 'behind'
        record['bbox'] = [-2.052, -.324, -.287, 2.231]
        value = peripheral_context(analysis, RenderContext(analysis))['shots'][0]['initial']
        self.assertEqual(value['entities']['cabinet']['category'], 'OFFSCREEN')

    def test_compass_directions_and_distinct_spatial_meanings(self):
        cardinal = {'positive_x':'east', 'negative_x':'west', 'positive_z':'south', 'negative_z':'north', 'positive_y':'up'}
        cases = {(0,0,-1):'N', (1,0,-1):'NE', (1,0,0):'E', (1,0,1):'SE',
                 (0,0,1):'S', (-1,0,1):'SW', (-1,0,0):'W', (-1,0,-1):'NW'}
        for vector, expected in cases.items():
            self.assertEqual(_cardinal(vector, cardinal), expected)
        self.assertIsNone(_cardinal((1,0,1), {}))
        self.doc['coordinate_system']['cardinal_directions'] = cardinal
        # Place an east wall that faces west; it appears on the left of this south-facing camera.
        self.doc['geometry']['walls'] = [box('east', 'East wall', (3,0,0), (.2,3,6), 270)]
        self.cam['shots'][0]['keyframes'] = static_camera((0,1.5,-4), (0,1.5,0), 70)
        analysis, _ = analyze(self.doc, self.cam, .25)
        result = peripheral_context(analysis, RenderContext(analysis))
        wall = result['objects']['east']
        self.assertEqual(wall['world_position_cardinal'], 'E')
        self.assertEqual(wall['orientation_cardinal'], 'W')
        self.assertEqual(result['shots'][0]['initial']['camera']['look_cardinal'], 'S')
        self.assertEqual(result['shots'][0]['initial']['entities']['east']['screen']['horizontal'], 'left')

    def test_numeric_thresholds_and_immediate_categorical_changes(self):
        old = {'bbox':[0,0,.4,.4], 'depth_m':2.0, 'screen':{'horizontal':'left'},
               'category':'PERIPHERAL', 'relative_to_characters':{'person':{'camera_depth_relation':'behind'}}}
        new = copy.deepcopy(old)
        new['bbox'] = [.03,0,.43,.4]
        new['depth_m'] = 2.2
        self.assertEqual(_difference(old, new), (False, {}))
        new['category'] = 'VISIBLE'
        new['screen']['horizontal'] = 'centre'
        new['relative_to_characters']['person']['camera_depth_relation'] = 'in_front_of'
        changed, patch = _difference(old, new)
        self.assertTrue(changed)
        self.assertNotIn('bbox', patch)
        self.assertNotIn('depth_m', patch)
        self.assertEqual(patch['category'], 'VISIBLE')
        self.assertEqual(patch['screen']['horizontal'], 'centre')
        self.assertEqual(patch['relative_to_characters']['person']['camera_depth_relation'], 'in_front_of')

    def test_two_camera_cardinal_directions(self):
        self.doc['coordinate_system']['cardinal_directions'] = {'positive_x':'east','negative_x':'west','positive_z':'south','negative_z':'north'}
        self.cam = camera_doc([shot('shot_01', 0, .125, static_camera((0,1.5,0), (0,1.5,3), 50)),
                               shot('shot_02', .125, .25, [keyframe(.125, (0,1.5,0), (3,1.5,3), 50)])], .25)
        analysis, _ = analyze(self.doc, self.cam, .25)
        shots = peripheral_context(analysis, RenderContext(analysis))['shots']
        self.assertEqual([shot['initial']['camera']['look_cardinal'] for shot in shots], ['S', 'SE'])

    def test_patch_preserves_null_and_removes_fields(self):
        state = {'camera': {'look_cardinal':'S'}, 'entities': {'x': {'category':'VISIBLE','bbox':[0,0,1,1]}}}
        _apply_patch(state, {'camera': {'look_cardinal':None}, 'entities': {'x': {'category':'OFFSCREEN','$remove':['bbox']}}})
        self.assertIn('look_cardinal', state['camera'])
        self.assertIsNone(state['camera']['look_cardinal'])
        self.assertEqual(state['entities']['x'], {'category':'OFFSCREEN'})

    def test_node_reuses_previs_and_camera(self):
        import spatial_director.nodes as nodes
        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE = ResultCache(), ResultCache()
        try:
            with patch('spatial_director.nodes.render_frames', wraps=nodes.render_frames) as render:
                off = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=False)
                on = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=True)
                cached_on = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=True)
                again_off = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=False)
                again_on = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=True)
                default_on = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25)
                self.assertEqual(render.call_count, 1)
            self.assertIs(on, cached_on)
            self.assertIs(again_on, default_on)
            self.assertNotIn('[PERIPHERAL SPATIAL CONTEXT]', again_off.args[5])
            self.assertIn('[PERIPHERAL SPATIAL CONTEXT]', again_on.args[5])
            self.assertEqual(off.args[1], on.args[1])
            np.testing.assert_array_equal(off.args[4].numpy(), on.args[4].numpy())
            self.assertNotIn('[PERIPHERAL SPATIAL CONTEXT]', off.args[5])
            self.assertIn('[PERIPHERAL SPATIAL CONTEXT]', on.args[5])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old

