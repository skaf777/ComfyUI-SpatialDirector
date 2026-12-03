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
                char_extra = off.split('[CHARACTER VISIBILITY]\n\n', 1)[1].split('[/CHARACTER VISIBILITY]\n\n', 1)[0]
                self.assertEqual(on.replace('[PERIPHERAL SPATIAL CONTEXT]\n\n'+extra+'[/PERIPHERAL SPATIAL CONTEXT]\n\n',''),
                                 off.replace('[CHARACTER VISIBILITY]\n\n'+char_extra+'[/CHARACTER VISIBILITY]\n\n',''))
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

    def test_angles_are_independent_and_preserve_references(self):
        self.doc['geometry']['objects'].append(box('opposite', 'Opposite', (4.5, 0, 3), (1, 2, .5)))
        self.doc['geometry']['objects'].append(box('behind', 'Behind', (0, 0, -3), (1, 2, .5)))
        high = box('high', 'High fixture', (0, 5, 3), (.3, .3, .3))
        high['picture'] = 'fixture.png'
        high['reference_ref_id'] = 'fixture-ref'
        self.doc['geometry']['objects'].append(high)
        analysis, _ = analyze(self.doc, self.cam, .25)
        def result(h, v):
            return peripheral_context(analysis, RenderContext(analysis), h, v)
        zero, horizontal, vertical = result(0, 0), result(40, 0), result(0, 40)
        def category(ctx, key):
            return ctx['shots'][0]['initial']['entities'][key]['category']
        self.assertEqual(category(zero, 'cabinet'), 'OFFSCREEN')
        self.assertEqual(category(horizontal, 'cabinet'), 'PERIPHERAL')
        self.assertEqual(category(vertical, 'cabinet'), 'OFFSCREEN')
        left = peripheral_context(analysis, RenderContext(analysis), 0, 0, 40, 0)
        right = peripheral_context(analysis, RenderContext(analysis), 0, 0, 0, 40)
        self.assertNotEqual(category(left, 'cabinet'), category(right, 'cabinet'))
        self.assertNotEqual(category(left, 'opposite'), category(right, 'opposite'))
        self.assertNotEqual(category(left, 'cabinet'), category(left, 'opposite'))
        self.assertEqual(category(result(90, 90), 'behind'), 'OFFSCREEN')
        self.assertEqual(result(90, 90)['shots'][0]['initial']['entities']['behind']['reason'], 'behind_camera')
        self.assertEqual(category(zero, 'high'), 'OFFSCREEN')
        self.assertEqual(category(horizontal, 'high'), 'OFFSCREEN')
        self.assertEqual(category(vertical, 'high'), 'PERIPHERAL')
        self.assertEqual(vertical['objects']['high']['picture'], 'fixture.png')
        self.assertEqual(vertical['objects']['high']['reference_ref_id'], 'fixture-ref')
        self.assertEqual(vertical['objects']['high']['position'], high['position'])

    def test_angle_inputs_and_cache_keys(self):
        schema = {item.id: item for item in SpatialDirectorRender.define_schema().inputs}
        self.assertEqual(schema['peripheral_horizontal'].default, 0)
        self.assertEqual(schema['peripheral_vertical'].default, 21)
        self.assertEqual(schema['peripheral_left'].default, 20)
        self.assertEqual(schema['peripheral_right'].default, 20)
        self.assertTrue(schema['peripheral_horizontal'].optional)
        self.assertTrue(schema['peripheral_vertical'].optional)
        self.assertNotEqual(ResultCache.key('p', 's', 1, peripheral_horizontal=0),
                            ResultCache.key('p', 's', 1, peripheral_horizontal=30))
        self.assertNotEqual(ResultCache.key('p', 's', 1, peripheral_vertical=0),
                            ResultCache.key('p', 's', 1, peripheral_vertical=30))
        self.assertEqual(ResultCache.key('p', 's', 1, peripheral_vision=False, peripheral_horizontal=0),
                         ResultCache.key('p', 's', 1, peripheral_vision=False, peripheral_horizontal=90))

    def test_occluded_object_is_not_peripheral_or_visible(self):
        doc = scene(objects=[box('front', 'Front', (0, 0, 2), (3, 3, .5)),
                             box('back', 'Back', (0, 0, 4), (.5, 1, .5))])
        analysis, _ = analyze(doc, self.cam, .25)
        context = RenderContext(analysis)
        context.report_object_occlusion = False
        state = peripheral_context(analysis, context, 90, 90)['shots'][0]['initial']['entities']
        self.assertEqual(state['front']['category'], 'VISIBLE')
        self.assertEqual(state['back'], {'category': 'OFFSCREEN', 'reason': 'occluded'})
        self.assertFalse(context.report_object_occlusion)

    def test_virtual_angles_calibration_clamp_and_aspect(self):
        import math
        from spatial_director.projection import CameraPose
        from spatial_director.peripheral_context import _virtual_limits
        pose = CameraPose((0, 0, 0), (0, 0, 1), 50)
        h0, v0 = _virtual_limits(pose, 16/9, 0, 0)
        h, v = _virtual_limits(pose, 16/9, 20, 10)
        self.assertAlmostEqual(math.degrees(math.atan(h)) - math.degrees(math.atan(h0)), 20)
        self.assertAlmostEqual(math.degrees(math.atan(v)) - math.degrees(math.atan(v0)), 10)
        self.assertGreater(h0, _virtual_limits(pose, 1, 0, 0)[0])
        self.assertAlmostEqual(math.degrees(math.atan(_virtual_limits(pose, 16/9, 90, 90)[0])), 89.5)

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
                wide = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_horizontal=60, peripheral_vertical=0)
                off_wide = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=False, peripheral_horizontal=90, peripheral_vertical=90)
                off_zero = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25, peripheral_vision=False, peripheral_horizontal=0, peripheral_vertical=0)
                self.assertIs(off_wide, off_zero)
                self.assertEqual(off.args[1], wide.args[1])
                np.testing.assert_array_equal(off.args[4].numpy(), wide.args[4].numpy())
                self.assertNotEqual(on.args[5], wide.args[5])
                self.assertEqual(json.loads(wide.args[6])['peripheral_vision']['left_deg'], 60)
                self.assertFalse(json.loads(off.args[6])['peripheral_vision']['enabled'])
                default_on = SpatialDirectorRender.execute(storyboard(self.cam), json.dumps(self.doc), .25)
                self.assertEqual(render.call_count, 1)
            self.assertIs(on, cached_on)
            self.assertEqual(again_on.args[5], default_on.args[5])
            self.assertNotIn('[PERIPHERAL SPATIAL CONTEXT]', again_off.args[5])
            self.assertIn('[PERIPHERAL SPATIAL CONTEXT]', again_on.args[5])
            self.assertEqual(off.args[1], on.args[1])
            np.testing.assert_array_equal(off.args[4].numpy(), on.args[4].numpy())
            self.assertNotIn('[PERIPHERAL SPATIAL CONTEXT]', off.args[5])
            self.assertIn('[PERIPHERAL SPATIAL CONTEXT]', on.args[5])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE = old

