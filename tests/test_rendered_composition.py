import unittest
from unittest.mock import patch
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.render import _background
from spatial_director.rendered_composition import _format_state, _meshes, _frame_state, rendered_shot_composition
from spatial_director.compiler import compiler_input
from spatial_director.character_motion import yaw
from spatial_director.projection import scene_entities
from spatial_director.render_context import RenderContext


class RenderedComposition(unittest.TestCase):
    def test_turn_reports_actual_facing_for_each_frame_and_each_shot(self):
        doc = scene(characters=[character('p', 'Person', (0, 0, 3))])
        keys = [keyframe(0, (0, 1.5, -4), (0, 1, 3), 50)]
        cam = camera_doc([shot('a', 0, .5, keys), shot('b', .5, 1, keys)], 1)
        cam['character_actions'] = [dict(char_id='p', action='turn', angle_deg=90, start_s=0, end_s=.5)]
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, cam, 1)
        context = RenderContext(analysis, workers=1)
        for frame in analysis['frames']:
            state = context.composition_state(frame)['p']
            self.assertAlmostEqual(state['world_facing'], yaw(frame['scene_entities'][0]))
        text = rendered_shot_composition(analysis)
        self.assertIn('frame=6:', text)
        self.assertIn('world-facing=45.0deg', text)
        self.assertIn('world-facing=90.0deg', text.split('SHOT b', 1)[1])

    def analyze_fixed(self, doc, keys, duration=.125):
        cam = camera_doc([shot('shot_02', 0, duration, keys)], duration)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            return analyze(doc, cam, duration)[0]

    def state(self, analysis):
        entities = analysis['entities']
        physical, full, pieces = _meshes(entities)
        return _frame_state(analysis['frames'][0], entities, physical, full, pieces,
                            _background(640, 360), 640/360)

    def test_occlusion_duplicate_names_outside_and_tiny_visible(self):
        objects = [box('front','Panel', (0,0,2), (1,2,.1)),
                   box('hidden','Panel', (0,0,4), (.5,1,.1)),
                   box('partial','Partial', (.65,0,4), (1,1,.1)),
                   box('outside','Outside', (30,0,3), (1,1,1)),
                   box('tiny','Tiny', (-1,1,3), (.015,.015,.015))]
        a = self.analyze_fixed(scene(objects=objects), [keyframe(0,(0,1,0),(0,1,4),60)])
        states = self.state(a)
        self.assertEqual(states['front']['status'], 'visible')
        self.assertEqual(states['hidden']['status'], 'fully_occluded')
        self.assertEqual(states['hidden']['occluders'], ['front'])
        self.assertEqual(states['partial']['status'], 'partly_occluded')
        self.assertGreater(states['partial']['visible_pixels'], 0)
        self.assertEqual(states['outside']['status'], 'outside')
        self.assertGreater(states['tiny']['visible_pixels'], 0)
        text = rendered_shot_composition(a)
        self.assertIn('"Panel (1)" [kind=object]', text)
        self.assertIn('"Panel (2)" [kind=object]', text)
        self.assertNotIn('np.float', text)
        self.assertIn('fully_occluded', text)
        self.assertIn('partly_occluded', text)

    def test_open_passage_and_distant_wall(self):
        marker = box('passage','Passage',(0,1,2),(2,2,.2),primitive_type='placeholder')
        marker['description'] = 'Open passage to the far room.'
        doc = scene(walls=[box('far','Far wall',(0,0,6),(4,3,.2))])
        doc['geometry']['placeholders'] = [marker]
        a = self.analyze_fixed(doc,[keyframe(0,(0,1,0),(0,1,5),60)])
        text = rendered_shot_composition(a)
        self.assertIn('description="Open passage to the far room."', text)
        self.assertIn('"Far wall" [kind=wall]', text)
        self.assertIn('no raster-confirmed surface depth: "Passage"', text)
        self.assertNotIn('"Passage" nearer than "Far wall"', text)
        self.assertIn('reference-visibility=', text)
        self.assertEqual(self.state(a)['far']['status'], 'visible')

    def test_camera_movement_reports_entry(self):
        doc = scene(objects=[box('x','Object',(0,0,3),(.4,1,.4))])
        a = self.analyze_fixed(doc,[keyframe(0,(5,1,0),(5,1,3),60),
                                    keyframe(.25,(0,1,0),(0,1,3),60)],.25)
        text = rendered_shot_composition(a)
        self.assertIn('COMPOSITION CHANGES:', text)
        self.assertIn('frame=', text)
        self.assertIn('"Object" [kind=object]; visible', text)
        compiled = compiler_input('prompt', a, 'spatial')
        self.assertIn('[RENDERED SHOT COMPOSITION]', compiled)
        self.assertIn('[/RENDERED SHOT COMPOSITION]', compiled)
        self.assertTrue(compiled.endswith('[/SPATIAL_TEXT]'))

    def test_character_picture_and_camera_correction_are_used(self):
        doc=scene(characters=[character('p','Person',(0,0,3),picture='<Picture 1>')])
        a=self.analyze_fixed(doc,[keyframe(0,(0,1,0),(0,1,3),60)])
        text=rendered_shot_composition(a)
        self.assertIn('picture="<Picture 1>"',text)
        self.assertIn('visible-height=',text)
        self.assertIn('world-facing=',text)

    def test_corrected_camera_is_source_for_id_buffer(self):
        doc = scene(objects=[box('chamber','Chamber',(0,0,0),(1,3,1))],
                    characters=[character('p','Person',(0,0,4))])
        cam = camera_doc([shot('s',0,.125,[keyframe(0,(0,1.3,0),(0,1.3,4),60)])],.125)
        analysis, _ = analyze(doc,cam,.125)
        frame = analysis['frames'][0]
        self.assertEqual(analysis['placement']['s']['status'],'corrected')
        text = rendered_shot_composition(analysis)
        self.assertIn('placement=corrected',text)
        self.assertIn('position='+str(list(frame['position']))+'m',text)
        self.assertIn('"Person" [kind=character]; visible',text)

    def test_nonzero_visible_percentages_are_not_printed_as_zero(self):
        entity = scene_entities(scene(objects=[box('tiny', 'Tiny', (0, 0, 0), (1, 1, 1))]), [])[0]
        state = {'status': 'visible', 'bounds': [.4, .4, .6, .6], 'bounds_type': 'visible',
                 'region': 'centre', 'depth_m': 1.0, 'band': 'foreground',
                 'visible_width_pct': .04, 'visible_height_pct': .04,
                 'visible_frame_area_pct': .004, 'frame_edges': [], 'visible_fraction_pct': .04}
        text = _format_state(entity, state)
        self.assertIn('visible_width_pct=<0.1%', text)
        self.assertIn('visible_height_pct=<0.1%', text)
        self.assertIn('visible_frame_area_pct=<0.01%', text)
        self.assertIn('visible_fraction_pct=<0.1%', text)
        self.assertNotIn('visible_frame_area_pct=0', text)
        self.assertNotIn('visible_fraction_pct=0', text)

    def test_object_spanning_depth_zones_is_listed_once(self):
        doc = scene(objects=[box('bench', 'Long bench', (0, 0, 5.5), (2, 1, 7))],
                    characters=[character('p', 'Person', (0, 0, .5))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 2, 0), (0, 1, 4.5), 60)])], .125)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, cam, .125)
        text = rendered_shot_composition(analysis)
        self.assertEqual(text.count('- "Long bench"'), 1)
        self.assertIn('spans ', text)


if __name__ == '__main__':
    unittest.main()
