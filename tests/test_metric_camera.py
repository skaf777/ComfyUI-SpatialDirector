import math
import unittest
from unittest.mock import patch

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.compiler import rendered_edit
from spatial_director.composition import spatial_text
from spatial_director.projection import _camera_clear, _metric_positions_clear
from spatial_director.render import render_frames
from spatial_director.scene_projection import scene_projection


class MetricCamera(unittest.TestCase):
    def test_static_collision_corrects_all_outputs_and_keeps_view(self):
        doc = scene(objects=[box('chamber', 'Chamber', (0, 0, 0), (1, 3, 1))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        authored = (0, 1.3, 0)
        camera = camera_doc([shot('s', 0, .25, [keyframe(0, authored, (0, 1.3, 4), 60)])], .25)
        analysis, _ = analyze(doc, camera, .25)
        frame = analysis['frames'][0]
        self.assertEqual(analysis['placement']['s']['status'], 'corrected')
        self.assertTrue(_camera_clear(frame['position'], analysis['entities']))
        self.assertNotEqual(frame['entities']['p']['state'], 'occluded')
        delta = tuple(frame['position'][i] - authored[i] for i in range(3))
        for i in range(3):
            self.assertAlmostEqual(frame['target'][i], (0, 1.3, 4)[i] + delta[i])
        self.assertEqual(frame['fov_y_deg'], 60)
        edit = rendered_edit(analysis)['shots'][0]
        self.assertEqual(edit['camera_placement']['status'], 'corrected')
        self.assertEqual(edit['keyframes'][0]['position_m'], list(frame['position']))
        output_key = analysis['camera_document']['shots'][0]['keyframes'][0]
        self.assertEqual(output_key['position_m'], list(frame['position']))
        self.assertEqual(output_key['look_at_m'], list(frame['target']))
        self.assertEqual(output_key['fov_y_deg'], frame['fov_y_deg'])
        projection = scene_projection(analysis)['shots'][0]
        self.assertEqual(projection['camera_placement']['status'], 'corrected')
        self.assertIn('metric camera placement: corrected', spatial_text(analysis))
        with patch('spatial_director.render.CameraPose', wraps=__import__('spatial_director.projection', fromlist=['CameraPose']).CameraPose) as pose:
            render_frames(analysis, 32, 18)
            self.assertEqual(pose.call_args_list[0].args[0], frame['position'])

    def test_moving_trajectory_sweeps_between_frames_without_jumps(self):
        # Beam is crossed between render frames, and missed by endpoint-only frame checks.
        doc = scene(objects=[box('beam', 'Beam', (.017, 0, 0), (.005, 3, .4))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        camera = camera_doc([shot('s', 0, 1, [keyframe(0, (-1, 1.2, 0), (-1, 1.2, 4), 60),
                                                keyframe(1, (1, 1.2, 0), (1, 1.2, 4), 60)])], 1)
        analysis, _ = analyze(doc, camera, 1)
        self.assertEqual(analysis['placement']['s']['status'], 'corrected')
        keys = analysis['shots'][0]['shot'].keyframes
        output_keys = analysis['camera_document']['shots'][0]['keyframes']
        for output, actual in zip(output_keys, keys):
            self.assertEqual(output['position_m'], list(actual.position_m))
            self.assertEqual(output['look_at_m'], list(actual.look_at_m))
            self.assertEqual(output['fov_y_deg'], actual.fov_y_deg)
        self.assertTrue(_metric_positions_clear(keys, [0, 1], analysis['entities']))
        self.assertAlmostEqual(keys[1].position_m[0] - keys[0].position_m[0], 2)
        self.assertAlmostEqual(keys[1].position_m[1] - keys[0].position_m[1], 0)
        steps = [math.dist(a['position'], b['position']) for a, b in zip(analysis['frames'], analysis['frames'][1:])]
        self.assertLess(max(steps) - min(steps), 1e-8)

    def test_blocked_view_is_corrected_and_all_projected_people_checked(self):
        doc = scene(objects=[box('screen', 'Screen', (0, 0, 2), (1, 3, .2))],
                    characters=[character('p', 'Person', (0, 0, 4))])
        camera = camera_doc([shot('s', 0, .25, [keyframe(0, (0, 1.4, 0), (0, 1.4, 4), 60)])], .25)
        analysis, _ = analyze(doc, camera, .25)
        self.assertEqual(analysis['placement']['s']['status'], 'corrected')
        self.assertTrue(all(f['entities']['p']['state'] == 'visible' for f in analysis['frames']))

    def test_no_solution_reports_authored_camera(self):
        doc = scene(objects=[box('cage', 'Cage', (0, -10, 0), (20, 20, 20))])
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1, 0), (0, 1, 4), 60)])], .1)
        analysis, _ = analyze(doc, camera, .1)
        self.assertEqual(analysis['placement']['s']['status'], 'no_placement')
        self.assertEqual(analysis['frames'][0]['position'], (0, 1, 0))
        self.assertIn('no metric camera placement found', spatial_text(analysis))
        self.assertEqual(rendered_edit(analysis)['shots'][0]['camera_placement']['status'], 'no_placement')
        self.assertEqual(scene_projection(analysis)['shots'][0]['camera_placement']['status'], 'no_placement')

    def test_nonphysical_marker_does_not_move_camera(self):
        doc = scene()
        marker = box('marker', 'Marker', (0, 0, 0), (2, 2, 2))
        marker.update(primitive_type='placeholder', position={'x': 0, 'y': 1, 'z': 0})
        doc['geometry']['placeholders'] = [marker]
        camera = camera_doc([shot('s', 0, .1, [keyframe(0, (0, 1, 0), (0, 1, 4), 60)])], .1)
        analysis, _ = analyze(doc, camera, .1)
        self.assertEqual(analysis['placement']['s']['status'], 'ok')
        self.assertEqual(analysis['frames'][0]['position'], (0, 1, 0))


if __name__ == '__main__':
    unittest.main()
