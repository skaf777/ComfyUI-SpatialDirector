import unittest
from unittest.mock import patch

from scene_fixtures import analyze, box, camera_doc, character, scene, shot, static_camera
from spatial_director.render import _background, opaque_triangles
from spatial_director.rendered_composition import _meshes, _frame_state
from spatial_director.projection import CameraPose, _ray_opaque


class OcclusionGeometry(unittest.TestCase):
    def evaluate(self, blocker, walls=False):
        doc = scene(objects=[] if walls else [blocker], walls=[blocker] if walls else [],
                    characters=[character('p', 'Person', (0, 0, 4))])
        camera = camera_doc([shot('s', 0, 1/24, static_camera((0, 1, 0), (0, 1, 4), 60))])
        with patch('spatial_director.projection._prepare_metric', side_effect=lambda s, *args: (s.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, camera, 1/24)
        entities = analysis['entities']
        physical, full, pieces = _meshes(entities)
        state = _frame_state(analysis['frames'][0], entities, physical, full, pieces, _background(640, 360), 640/360)
        return analysis, state, entities[0]

    def test_absent_geometry_is_solid_and_bounds_stay_placement(self):
        obj = box('rack', 'Rack', (0, 0, 2), (3, 3, .3))
        del obj['occlusion_geometry']
        analysis, state, entity = self.evaluate(obj)
        self.assertEqual(entity.half, (1.5, 1.5, .15))
        self.assertEqual(entity.occlusion_geometry, {'mode': 'solid'})
        self.assertEqual(state['p']['status'], 'fully_occluded')
        self.assertEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')
        self.assertGreater(len(opaque_triangles(entity)), 0)

    def test_open_mode_removes_false_occlusion_but_keeps_placement(self):
        obj = box('arm', 'Manipulator arm', (0, 0, 2), (3, 3, .3))
        obj['occlusion_geometry'] = {'mode': 'open'}
        analysis, state, entity = self.evaluate(obj)
        self.assertEqual(entity.half, (1.5, 1.5, .15))
        self.assertEqual(entity.occlusion_geometry, {'mode': 'open'})
        self.assertEqual(state['p']['status'], 'visible')
        self.assertNotEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')
        self.assertEqual(len(opaque_triangles(entity)), 0)

    def test_custom_alias_is_components_and_occludes_partially(self):
        obj = box('rack', 'Rack', (0, 0, 2), (3, 3, .3))
        obj['occlusion_geometry'] = {'mode': 'custom', 'components': [
            {'primitive_type': 'box', 'center': {'x': 1.2, 'y': 0, 'z': 0},
             'size': {'x': .6, 'y': 3, 'z': .3}}]}
        analysis, state, entity = self.evaluate(obj)
        self.assertEqual(entity.occlusion_geometry['mode'], 'components')
        self.assertEqual(state['p']['status'], 'visible')
        self.assertNotEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')
        self.assertIsNotNone(_ray_opaque((1.2, 1, 0), (0, 0, 4), entity))
        self.assertIsNone(_ray_opaque((0, 1, 0), (0, 0, 4), entity))

    def test_composite_open_center_and_solid_panel(self):
        obj = box('rack', 'Rack', (0, 0, 2), (3, 3, .3))
        obj['occlusion_geometry'] = {'mode': 'components', 'components': [
            {'primitive_type': 'box', 'center': {'x': x, 'y': 0, 'z': 0},
             'size': {'x': .2, 'y': 3, 'z': .3}} for x in (-1, 1)]}
        analysis, state, entity = self.evaluate(obj)
        self.assertGreater(state['p']['visible_pixels'], 0)
        self.assertNotEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')
        self.assertIsNone(_ray_opaque((0, 1, 0), (0, 0, 4), entity))
        self.assertIsNotNone(_ray_opaque((1, 1, 0), (0, 0, 4), entity))
        obj['occlusion_geometry'] = {'mode': 'solid'}
        analysis, state, _ = self.evaluate(obj)
        self.assertEqual(state['p']['status'], 'fully_occluded')
        self.assertEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')

    def test_wall_still_blocks_without_geometry_specification(self):
        wall = box('wall', 'Wall', (0, 0, 2), (3, 3, .3))
        del wall['occlusion_geometry']
        wall['primitive_type'] = 'wall'
        analysis, state, _ = self.evaluate(wall, walls=True)
        self.assertEqual(state['p']['status'], 'fully_occluded')
        self.assertEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')

    def test_closed_door_and_character_use_opaque_surfaces(self):
        door = box('door', 'Door', (0, 0, 2), (3, 3, .3), primitive_type='door')
        del door['occlusion_geometry']
        door.update(type='door', state='closed')
        analysis, state, _ = self.evaluate(door)
        self.assertEqual(state['p']['status'], 'fully_occluded')
        self.assertEqual(analysis['frames'][0]['entities']['p']['state'], 'occluded')
        door['state'] = 'open'
        analysis, state, _ = self.evaluate(door)
        self.assertEqual(state['p']['status'], 'visible')
        self.assertEqual(len(opaque_triangles(analysis['entities'][0])), 0)
        doc = scene(characters=[character('front', 'Front', (0, 0, 2)),
                                character('back', 'Back', (0, 0, 4))])
        camera = camera_doc([shot('s', 0, 1/24, static_camera((0, 1, 0), (0, 1, 4), 60))])
        with patch('spatial_director.projection._prepare_metric', side_effect=lambda s, *args: (s.keyframes, 'ok', None)):
            analysis, _ = analyze(doc, camera, 1/24)
        entities = analysis['entities']
        physical, full, pieces = _meshes(entities)
        state = _frame_state(analysis['frames'][0], entities, physical, full, pieces, _background(640, 360), 640/360)
        self.assertIn(state['back']['status'], ('fully_occluded', 'partly_occluded'))
        self.assertIn('front', state['back']['occluders'])
        self.assertGreater(analysis['frames'][0]['entities']['back']['blocked'], 0)

    def test_rotated_component_and_curved_solid(self):
        obj = box('rack', 'Rack', (0, 0, 2), (3, 3, .4), orientation_deg=90)
        obj['occlusion_geometry'] = {'mode': 'components', 'components': [
            {'primitive_type': 'box', 'center': {'x': 1, 'y': 0, 'z': 0},
             'size': {'x': .2, 'y': 2, 'z': .2}}]}
        _, _, entity = self.evaluate(obj)
        self.assertIsNotNone(_ray_opaque((0, 1, 0), (0, 0, 4), entity))
        obj = box('tank', 'Tank', (0, 0, 2), (2, 2, 2), primitive_type='cylinder')
        _, _, entity = self.evaluate(obj)
        self.assertGreater(_ray_opaque((.95, 1, .95), (0, 0, .1), entity), 1)
        self.assertIsNotNone(_ray_opaque((0, 1, 0), (0, 0, 4), entity))


if __name__ == '__main__':
    unittest.main()
