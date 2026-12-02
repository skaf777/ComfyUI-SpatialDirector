import unittest
from unittest.mock import patch
from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.compiler import compiler_input
from spatial_director.shot_description import shot_composition_description, _shot_state, _landmark_mesh
from spatial_director.rendered_composition import _meshes
from spatial_director.render import _background


class ShotDescription(unittest.TestCase):
    def analyze(self, doc, keys, duration=.125):
        cam = camera_doc([shot('s', 0, duration, keys)], duration)
        with patch('spatial_director.projection._prepare_metric',
                   side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
            return analyze(doc, cam, duration)[0]

    def test_depth_and_projected_area_distinguish_surfaces(self):
        doc=scene(objects=[box('front','Front',(0,0,1.3),(.4,1,.2)),
                           box('beyond','Far wall',(0,0,5),(3,2,.2)),
                           box('off','Off side',(3,0,5),(1,2,.2))],
                  characters=[character('p','Person',(.7,0,2.6))])
        marker=box('passage','Passage',(0,1,3),(1.6,2,.3),primitive_type='placeholder')
        marker['description']='A doorway to another room.'
        doc['geometry']['placeholders']=[marker]
        a=self.analyze(doc,[keyframe(0,(0,1,0),(0,1,4),60)])
        physical,mesh,_=_meshes(a['entities'])
        marker_entity=next(e for e in a['entities'] if e.key=='passage')
        values,through,relations=_shot_state(a['frames'][0],a['entities'],physical,mesh,
                                            [(marker_entity,_landmark_mesh(marker_entity))],_background(640,360))
        self.assertIn(('beyond','passage'),through)
        off_values, off_through, off_relations = _shot_state(
            a['frames'][0], a['entities'], physical, mesh,
            [(marker_entity, _landmark_mesh(marker_entity))], _background(640, 360),
            report_object_occlusion=False)
        self.assertEqual(through, off_through)
        self.assertEqual(relations, off_relations)
        self.assertNotIn(('front','passage'),through)
        self.assertNotIn(('off','passage'),through)
        self.assertIn(('front','in front of','p'),relations)
        self.assertIn(('beyond','behind','p'),relations)
        text=shot_composition_description(a)
        self.assertIn('A doorway to another room.',text)
        self.assertIn('visible through the projected area of "Passage"',text)
        self.assertNotIn('"Front" ["front"] is visible through',text)
        for forbidden in ('pixel', 'bbox', 'depth=', 'camera-depth=', 'sampled'):
            self.assertNotIn(forbidden,text)
        output=compiler_input('prompt',a,'spatial')
        self.assertIn('[SHOT COMPOSITION DESCRIPTION]',output)
        self.assertTrue(output.endswith('[/SPATIAL_TEXT]'))

    def test_visibility_changes_do_not_remove_landmark_due_to_sampling(self):
        doc=scene(objects=[box('panel','Panel',(0,0,1),(1,2,.2)),box('wall','Wall',(0,0,5),(3,3,.2))])
        marker=box('door','Opening',(0,1,3),(2,2,.2),primitive_type='placeholder')
        marker['description']='An open passage.'
        doc['geometry']['placeholders']=[marker]
        keys=[keyframe(0,(0,1,0),(0,1,4),60),keyframe(.25,(1,1,0),(1,1,4),60)]
        a=self.analyze(doc,keys,.25)
        text=shot_composition_description(a)
        self.assertNotIn('"Opening" ["door"] leaves the frame',text)
        self.assertNotIn('"Opening" ["door"] is no longer visible',text)
        self.assertEqual(text,shot_composition_description(a))

    def test_non_intersection_and_duplicate_names(self):
        doc=scene(objects=[box('a','Lamp',(-1,0,3),(.2,1,.2)),box('b','Lamp',(1,0,3),(.2,1,.2))])
        a=self.analyze(doc,[keyframe(0,(0,1,0),(0,1,3),60)])
        text=shot_composition_description(a)
        self.assertIn('"Lamp" ["a"]',text)
        self.assertIn('"Lamp" ["b"]',text)


if __name__ == '__main__':
    unittest.main()
