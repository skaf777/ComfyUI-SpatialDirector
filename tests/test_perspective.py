import math
import unittest

from scene_fixtures import box, camera_doc, keyframe, scene, shot, storyboard
from spatial_director.camera import Keyframe, read_camera
from spatial_director.compiler import rendered_edit
from spatial_director.nodes import SpatialDirectorRender
from spatial_director.previs_cache import ResultCache
from spatial_director.projection import (PERSPECTIVE_DEFAULT, ProjectionProfile, _apply_correction,
                                         analyze_scene, pose_from_frame, projection_profile, scene_entities)


class PerspectiveSlider(unittest.TestCase):
    def test_profile_endpoints_and_default(self):
        for value, expected in ((0.0, ProjectionProfile(30.0, 1.0, 0.0)),
                                (100.0, ProjectionProfile(110.0, 1.15, 0.03))):
            profile = projection_profile(value)
            for actual, wanted in zip(profile, expected):
                self.assertAlmostEqual(actual, wanted)
        self.assertAlmostEqual(projection_profile(PERSPECTIVE_DEFAULT).fov_limit_deg, 55.0)

    def test_node_input_and_cache_key(self):
        schema = {item.id: item for item in SpatialDirectorRender.define_schema().inputs}
        self.assertEqual(schema['perspective'].default, PERSPECTIVE_DEFAULT)
        self.assertEqual((schema['perspective'].min, schema['perspective'].max), (0.0, 100.0))
        self.assertNotIn('°', schema['perspective'].display_name)
        self.assertNotEqual(ResultCache.key('p', 's', 1, perspective=0),
                            ResultCache.key('p', 's', 1, perspective=100))

    def test_frames_and_compiler_share_the_selected_projection(self):
        doc = scene(objects=[box('one', 'One', (0, .8, 5), (.4, .6, .3))])
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1.3, 0), (0, 1.3, 5), 34)])], .1)
        parsed, _ = read_camera(storyboard(camera))
        for value, (fov_limit, tangent, distortion) in (
                (0.0, (30.0, 1.0, 0.0)),
                (100.0, (110.0, 1.15, 0.03))):
            analysis = analyze_scene(doc, parsed, .1, value)
            frame = analysis['frames'][0]
            self.assertEqual(frame['projection'], analysis['projection'])
            self.assertAlmostEqual(frame['projection']['fov_limit_deg'], fov_limit)
            pose = pose_from_frame(frame)
            self.assertAlmostEqual(pose.tan_half,
                                   math.tan(math.radians(frame['fov_y_deg']) / 2) * tangent)
            self.assertAlmostEqual(pose.distortion, distortion)
            edit = rendered_edit(analysis)['projection']
            for key in ('fov_limit_deg', 'fov_tangent_scale', 'barrel_distortion'):
                self.assertEqual(edit[key], frame['projection'][key])

    def test_fov_cap_limits_smart_correction(self):
        entity = scene_entities(scene(characters=[{
            'char_id': 'p', 'object_id': 'obj_p', 'name': 'Person', 'picture': '',
            'height_m': 1.68, 'eye_height_m': 1.58, 'posture': 'standing',
            'position': {'x': 0, 'y': 0, 'z': 0}, 'base_y': 0,
            'size': {'x': .5, 'y': 1.68, 'z': .4}, 'orientation_deg': 0,
            'present_in_take': True, 'moves_during_take': False}]), [])[0]
        key = Keyframe(0, (0, 1.58, 1.3), (0, 1.58, 0), 80)
        corrected, clamped = _apply_correction(entity, [key], 1.0, 0.0, 0.0, fov_limit=30)
        self.assertTrue(clamped)
        self.assertEqual(corrected[0].fov_y_deg, 30.0)


if __name__ == '__main__':
    unittest.main()
