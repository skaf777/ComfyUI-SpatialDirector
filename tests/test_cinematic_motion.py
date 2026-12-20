"""Checks of Automatic Cinematic Camera Motion on SpatialDirector Render."""

import copy
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from scene_fixtures import (analyze, box, camera_doc, character, keyframe, scene, shot,
                            storyboard)
from spatial_director.camera import Keyframe, read_camera
from spatial_director.cinematic_motion import (apply_cinematic_motion, build_motion_keys,
                                               clear_motion_cache, shot_rng,
                                               validate_candidate, _build_state, _eligible_shot)
from spatial_director.compiler import rendered_edit
from spatial_director.debug_map import debug_payload
from spatial_director.ots_camera import _valid
from spatial_director.previs_cache import ResultCache
from spatial_director.projection import (_camera_clear, _face_visible, _metric_positions_clear,
                                         analyze_scene, face_landmarks, project_point,
                                         projection_profile, CameraPose)
from spatial_director.render import render_frames


def parse(camera):
    parsed, _ = read_camera(storyboard(camera))
    return parsed


def run(scene_doc, camera, duration=2.0, **options):
    return analyze_scene(scene_doc, parse(camera), duration, **options)


def basic_scene():
    return scene(characters=[character('niza', 'Niza', (0, 0, 3), orientation_deg=180,
                                       picture='Picture 1')])


def basic_camera(duration=2.0, fov=40.0):
    return camera_doc([shot('s1', 0, duration,
                           [keyframe(0, (0, 1.4, 0), (0, 1.4, 3), fov)])], duration)


def frame_poses(analysis):
    return [(frame['position'], frame['target'], frame['fov_y_deg'])
            for frame in analysis['frames']]


def max_displacement(analysis):
    first = analysis['frames'][0]['position']
    return max(math.dist(first, frame['position']) for frame in analysis['frames'])


class OffAndDeterminism(unittest.TestCase):
    def test_off_keeps_previous_analysis_and_frames_bitwise(self):
        sc = basic_scene()
        camera = basic_camera(1.0)
        baseline = run(sc, camera, 1.0)
        explicit_off = run(sc, camera, 1.0, cinematic_motion=False, motion_strength=40)
        zero_strength = run(sc, camera, 1.0, cinematic_motion=True, motion_strength=0)
        baseline_frames = render_frames(baseline, width=160, height=90)
        explicit_frames = render_frames(explicit_off, width=160, height=90)
        zero_frames = render_frames(zero_strength, width=160, height=90)
        self.assertTrue(torch.equal(baseline_frames, explicit_frames))
        self.assertTrue(torch.equal(baseline_frames, zero_frames))
        for other in (explicit_off, zero_strength):
            self.assertEqual(frame_poses(baseline), frame_poses(other))
            self.assertEqual(baseline['camera_document'], other['camera_document'])
            self.assertNotIn('cinematic_motion', other['placement']['s1'])
        self.assertEqual(max_displacement(zero_strength), 0.0)

    def test_same_inputs_give_same_trajectory_and_seed_ignores_strength(self):
        clear_motion_cache()
        first = run(basic_scene(), basic_camera(), 2.0, cinematic_motion=True, motion_strength=40)
        clear_motion_cache()
        second = run(basic_scene(), basic_camera(), 2.0, cinematic_motion=True, motion_strength=40)
        self.assertEqual(first['placement']['s1']['cinematic_motion'],
                         second['placement']['s1']['cinematic_motion'])
        self.assertEqual(frame_poses(first), frame_poses(second))
        self.assertEqual(first['camera_document'], second['camera_document'])
        rng_a = shot_rng('same-take', 's1')
        rng_b = shot_rng('same-take', 's1')
        self.assertEqual([rng_a.random() for _ in range(5)],
                         [rng_b.random() for _ in range(5)])

    def test_strength_scales_amplitude_without_changing_motion_type(self):
        results = {}
        for strength in (20, 40, 80, 100):
            analysis = run(basic_scene(), basic_camera(), 2.0,
                           cinematic_motion=True, motion_strength=strength)
            meta = analysis['placement']['s1']['cinematic_motion']
            results[strength] = (meta['kind'], meta['direction'], max_displacement(analysis))
        self.assertEqual({kind for kind, _, _ in results.values()}, {results[40][0]})
        self.assertEqual({direction for _, direction, _ in results.values()},
                         {results[40][1]})
        values = [results[s][2] for s in (20, 40, 80, 100)]
        self.assertTrue(all(earlier < later for earlier, later in zip(values, values[1:])),
                        values)

    def test_build_motion_keys_limits_first_frame_and_constant_aim_fov(self):
        parsed = parse(basic_camera(2.0))
        shot_obj = parsed.shots[0]
        position, target, fov = shot_obj.keyframes[0].position_m, shot_obj.keyframes[0].look_at_m, shot_obj.keyframes[0].fov_y_deg
        for kind, direction, absolute_limit in (("orbit", 1, 12.0), ("push", 1, 0.07 * 3.0),
                                                ("slide", -1, 0.24), ("crane", 1, 0.12)):
            with self.subTest(kind=kind):
                keys = build_motion_keys(shot_obj, 0.0, 2.0, kind, direction, 1.0)
                self.assertEqual(len(keys), 17)
                self.assertEqual(keys[0].position_m, position)
                self.assertEqual(keys[0].time_s, 0.0)
                self.assertEqual(keys[-1].time_s, 2.0)
                for key in keys:
                    self.assertEqual(key.look_at_m, target)
                    self.assertEqual(key.fov_y_deg, fov)
                change = math.dist(keys[-1].position_m, position)
                if kind == "orbit":
                    self.assertGreater(change, 0.0)
                    a = (position[0] - target[0], position[2] - target[2])
                    b = (keys[-1].position_m[0] - target[0],
                         keys[-1].position_m[2] - target[2])
                    dot = a[0] * b[0] + a[1] * b[1]
                    cross = a[0] * b[1] - a[1] * b[0]
                    angle = abs(math.degrees(math.atan2(cross, dot)))
                    self.assertAlmostEqual(angle, 12.0, delta=0.1)
                else:
                    self.assertLessEqual(change, absolute_limit + 1e-6)
                    self.assertGreater(change, absolute_limit * 0.5)


    def test_duration_and_strength_scale_orbit_and_slide(self):
        shot_obj = parse(basic_camera(10.0)).shots[0]
        for strength in (0, 0.25, 0.5, 0.75, 1.0):
            orbit = build_motion_keys(shot_obj, 0, 10, 'orbit', 1, strength)
            slide = build_motion_keys(shot_obj, 0, 10, 'slide', 1, strength)
            position, target = orbit[0].position_m, orbit[0].look_at_m
            a = (position[0] - target[0], position[2] - target[2])
            b = (orbit[-1].position_m[0] - target[0], orbit[-1].position_m[2] - target[2])
            angle = abs(math.degrees(math.atan2(a[0]*b[1]-a[1]*b[0], a[0]*b[0]+a[1]*b[1])))
            self.assertAlmostEqual(angle, 60 * strength)
            self.assertAlmostEqual(math.dist(slide[0].position_m, slide[-1].position_m), 1.2 * strength)
        short = parse(basic_camera(1.0)).shots[0]
        keys = build_motion_keys(short, 0, 1, 'slide', 1, 1)
        self.assertAlmostEqual(math.dist(keys[0].position_m, keys[-1].position_m), 0.12)

    def test_free_space_ten_second_orbit_and_one_percent(self):
        from unittest.mock import patch
        import spatial_director.cinematic_motion as cm
        with patch.object(cm, '_shot_category', return_value='medium'):
            for strength in (1, 25, 50, 75, 100):
                analysis = run(scene(), basic_camera(10.0), 10.0,
                               cinematic_motion=True, motion_strength=strength)
                meta = analysis['placement']['s1']['cinematic_motion']
                self.assertEqual(meta['kind'], 'orbit')
                self.assertEqual(meta['reduction'], 1.0)
                self.assertAlmostEqual(meta['actual_angle'], 60 * strength / 100)
                self.assertAlmostEqual(meta['effective_strength'], strength / 100)

    def test_rejected_trajectory_is_reported_without_moving_camera(self):
        from unittest.mock import patch
        import spatial_director.cinematic_motion as cm
        from spatial_director.composition import diagnostics
        baseline = run(basic_scene(), basic_camera(), 2.0)
        with patch.object(cm, 'validate_candidate', return_value=False):
            clear_motion_cache()
            analysis = run(basic_scene(), basic_camera(), 2.0,
                           cinematic_motion=True, motion_strength=100)
        self.assertEqual(frame_poses(analysis), frame_poses(baseline))
        self.assertIn('CINEMATIC MOTION: NOT APPLIED', diagnostics(analysis, 0, 0, 0))

    def test_alternate_direction_precedes_reduction(self):
        from unittest.mock import patch
        import spatial_director.cinematic_motion as cm
        attempts = []
        def validate(keys, shot, entities, aspect, motion, projection, state, times, path_times=None, failure_reason=None):
            displacement = math.dist(keys[0].position_m, keys[-1].position_m)
            direction = keys[-1].position_m[0] > keys[0].position_m[0]
            attempts.append((displacement, direction))
            if len(attempts) == 1:
                if failure_reason is not None:
                    failure_reason.append('camera collision')
                return False
            return True
        with patch.object(cm, 'validate_candidate', side_effect=validate):
            clear_motion_cache()
            analysis = run(basic_scene(), basic_camera(), 2.0, cinematic_motion=True, motion_strength=100)
        self.assertGreaterEqual(len(attempts), 3)
        self.assertAlmostEqual(attempts[0][0], attempts[1][0])
        self.assertNotEqual(attempts[0][1], attempts[1][1])
        self.assertEqual(analysis['placement']['s1']['cinematic_motion']['reduction'], 1.0)

    def test_diagnostics_reports_actual_motion(self):
        from spatial_director.composition import diagnostics
        analysis = run(basic_scene(), basic_camera(), 2.0, cinematic_motion=True, motion_strength=100)
        text = diagnostics(analysis, 0, 0, 0)
        meta = analysis['placement']['s1']['cinematic_motion']
        self.assertIn('CINEMATIC MOTION: ' + meta['label'], text)
        self.assertIn('REQUESTED STRENGTH: 100%', text)
        self.assertIn('ACTUAL STRENGTH:', text)
        self.assertIn('REDUCTION REASON:', text)

    def test_reduced_orbit_reports_collision_and_actual_angle(self):
        from unittest.mock import patch
        import spatial_director.cinematic_motion as cm
        from spatial_director.composition import diagnostics

        def validate(keys, shot, entities, aspect, motion, projection, state, times,
                     path_times=None, failure_reason=None):
            start, end = keys[0].position_m, keys[-1].position_m
            target = keys[0].look_at_m
            a = (start[0] - target[0], start[2] - target[2])
            b = (end[0] - target[0], end[2] - target[2])
            angle = abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0],
                                                a[0] * b[0] + a[1] * b[1])))
            if angle > 45.01:
                failure_reason.append('camera collision')
                return False
            return True

        with patch.object(cm, '_shot_category', return_value='medium'), \
             patch.object(cm, '_candidate_movements', return_value=[('orbit', 1), ('orbit', -1)]), \
             patch.object(cm, 'validate_candidate', side_effect=validate):
            clear_motion_cache()
            analysis = run(scene(), basic_camera(10), 10, cinematic_motion=True, motion_strength=100)
        text = diagnostics(analysis, 0, 0, 0)
        self.assertIn('REQUESTED ANGLE: 60°', text)
        self.assertIn('ACTUAL ANGLE: 45°', text)
        self.assertIn('ACTUAL STRENGTH: 75%', text)
        self.assertIn('REDUCTION REASON: camera collision', text)

class ProtectionOfExistingDirection(unittest.TestCase):
    def test_existing_moving_metric_camera_is_unchanged(self):
        sc = basic_scene()
        camera = camera_doc([shot('s1', 0, 2, [
            keyframe(0, (0, 1.4, 0), (0, 1.4, 3), 40),
            keyframe(2, (0.5, 1.4, 0), (0, 1.4, 3), 40)])], 2)
        off = run(sc, camera, 2.0)
        on = run(sc, camera, 2.0, cinematic_motion=True, motion_strength=100)
        self.assertEqual(frame_poses(off), frame_poses(on))
        self.assertNotIn('cinematic_motion', on['placement']['s1'])

    def test_short_shot_and_ots_with_authored_motion_are_unchanged(self):
        short = run(basic_scene(), basic_camera(0.5), 0.5,
                    cinematic_motion=True, motion_strength=100)
        self.assertNotIn('cinematic_motion', short['placement']['s1'])
        self.assertEqual(max_displacement(short), 0.0)

        sc = scene(characters=[character('a', 'A', (0, 0, 0)),
                               character('b', 'B', (0, 0, 2.5), orientation_deg=180)])
        request = {"shot_id": "dialogue", "start_s": 0, "end_s": 2, "mode": "ots",
                   "foreground_id": "a", "target_id": "b", "movement": "slow_push_in"}
        camera = camera_doc([request], 2)
        off = run(sc, camera, 2.0)
        on = run(sc, camera, 2.0, cinematic_motion=True, motion_strength=100)
        self.assertEqual(frame_poses(off), frame_poses(on))
        self.assertNotIn('cinematic_motion', on['placement']['dialogue'])

    def test_following_subject_camera_is_unchanged(self):
        sc = scene(characters=[character('niza', 'Niza', (0, 0, 2), orientation_deg=180)])
        sc['movement_in_take'] = []
        camera = camera_doc([{
            'shot_id': 's1', 'start_s': 0, 'end_s': 2, 'mode': 'subject_relative',
            'subject': {'char_id': 'niza', 'view': 'frontal'},
            'keyframes': [{'time_s': 0, 'distance_m': 2.5, 'vertical_angle_deg': 0,
                           'fov_y_deg': 40}],
        }], 2)
        camera['character_actions'] = [{
            'char_id': 'niza', 'action': 'move_to',
            'position_m': [1.0, 2.0], 'start_s': 0.0, 'end_s': 2.0,
        }]
        off = run(sc, camera, 2.0)
        self.assertTrue(off['placement']['s1'].get('follow'))
        on = run(sc, camera, 2.0, cinematic_motion=True, motion_strength=100)
        self.assertNotIn('cinematic_motion', on['placement']['s1'])
        self.assertEqual(frame_poses(off), frame_poses(on))


class SafetyAndComposition(unittest.TestCase):
    def test_crossing_dialogue_axis_is_rejected(self):
        sc = scene(characters=[character('a', 'A', (0, 0, 0)),
                               character('b', 'B', (0, 0, 2.5), orientation_deg=180)])
        camera = parse(camera_doc([shot('s1', 0, 2,
                                       [keyframe(0, (-2, 1.4, -2), (0, 1.4, 1), 40)])], 2))
        from spatial_director.projection import scene_entities
        entities = scene_entities(sc, [])
        shot_obj = camera.shots[0]
        state = _build_state(shot_obj, entities, camera.aspect, None, None, 0)
        state['visible_chars'] = []
        state['faces'] = {}
        state['axis_pair'] = ('a', 'b', 1)
        keys = [Keyframe(0, (-2, 1.4, -2), (0, 1.4, 1), 40),
                Keyframe(2, (2, 1.4, -2), (0, 1.4, 1), 40)]
        reason = []
        self.assertFalse(validate_candidate(keys, shot_obj, entities, camera.aspect, None,
                                            None, state, [0, 2], failure_reason=reason))
        self.assertEqual(reason, ['180-degree rule'])

    def test_collision_is_prevented_on_all_frames(self):
        # A solid slab sits on the left/orbit side of the camera path.
        sc = scene(characters=[character('niza', 'Niza', (0, 0, 3), orientation_deg=180)],
                   objects=[box('left_slab', 'Left slab', (1.1, 0, 0.4), (1.5, 3.2, 1.2))])
        analysis = run(sc, camera_doc([shot('s1', 0, 2,
                                            [keyframe(0, (0, 1.4, 0), (0, 1.4, 3), 40)])], 2),
                       2.0, cinematic_motion=True, motion_strength=100)
        for frame in analysis['frames']:
            self.assertTrue(_camera_clear(frame['position'], analysis['entities']))
        times = sorted({frame['time_s'] for frame in analysis['frames']})
        positions = [(frame['time_s'], frame['position']) for frame in analysis['frames']]
        keys = analysis['shots'][0]['shot'].keyframes
        self.assertTrue(_metric_positions_clear(keys, times, analysis['entities']))
        # Direct validator rejects a path through the slab.
        parsed = parse(camera_doc([shot('s1', 0, 2,
                                        [keyframe(0, (0, 1.4, 0), (0, 1.4, 3), 40)])], 2))
        parsed_shot = parsed.shots[0]
        entities = __import__('spatial_director.projection', fromlist=['scene_entities']).scene_entities(sc, [])
        profile = projection_profile(50.0)
        state = _build_state(parsed_shot, entities, parsed.aspect, None, profile, 0.0)
        bad = [Keyframe(no / 16 * 2.0, (1.1 if no else 0.0, 1.4, 0.4 if no else 0.0),
                        (0, 1.4, 3), 40) for no in range(17)]
        bad[0] = Keyframe(0.0, (0, 1.4, 0), (0, 1.4, 3), 40)
        self.assertFalse(validate_candidate(bad, parsed_shot, entities, parsed.aspect, None,
                                            profile, state, [0.0, 0.5, 1.0, 1.5, 2.0]))

    def test_ots_composition_and_shoulder_side_are_preserved(self):
        sc = scene(characters=[character('a', 'A', (0, 0, 0)),
                               character('b', 'B', (0, 0, 2.5), orientation_deg=180)])
        camera = camera_doc([{"shot_id": "dialogue", "start_s": 0, "end_s": 2, "mode": "ots",
                              "foreground_id": "a", "target_id": "b"}], 2)
        off = run(sc, camera, 2.0)
        on = run(sc, camera, 2.0, cinematic_motion=True, motion_strength=100)
        meta = on['placement']['dialogue']['cinematic_motion']
        self.assertTrue(meta['ots'])
        self.assertEqual(on['placement']['dialogue']['side'],
                         off['placement']['dialogue']['side'])
        self.assertEqual(on['frames'][0]['position'], off['frames'][0]['position'])
        # OTS amplitude is limited by the 0.3 coefficient of the normal movement.
        distance = math.dist(off['frames'][0]['position'], off['frames'][0]['target'])
        normal_limit = max(0.07 * distance, 0.24)
        self.assertLessEqual(max_displacement(on), normal_limit * 0.3 + 1e-6)
        entities = {e.key: e for e in on['entities']}
        for frame in on['frames']:
            self.assertEqual(frame['fov_y_deg'], off['frames'][0]['fov_y_deg'])
            self.assertIsNotNone(_valid(frame['position'], frame['target'], frame['fov_y_deg'],
                                        entities['a'], entities['b'], on['entities'], 16 / 9))

    def test_face_eye_and_mouth_stay_visible_in_every_frame(self):
        sc = basic_scene()
        profile = projection_profile(50.0)
        analysis = run(sc, camera_doc([shot('s1', 0, 2, [
            keyframe(0, (0, 1.4, 0), (0, 1.4, 3), 30)])], 2),
            2.0, cinematic_motion=True, motion_strength=100)
        # Re-run with the explicit perspective profile used by the node.
        parsed = parse(camera_doc([shot('s1', 0, 2,
                                        [keyframe(0, (0, 1.4, 0), (0, 1.4, 3), 30)])], 2))
        analysis = analyze_scene(sc, parsed, 2.0, 50.0,
                                 cinematic_motion=True, motion_strength=100)
        entity = next(e for e in analysis['entities'] if e.is_character)
        landmarks = face_landmarks(entity)
        for frame in analysis['frames']:
            pose = CameraPose(frame['position'], frame['target'], frame['fov_y_deg'],
                              tangent_scale=analysis['projection']['fov_tangent_scale'],
                              distortion=analysis['projection']['barrel_distortion'])
            for name in ('left_eye', 'right_eye', 'mouth'):
                projected = project_point(pose, landmarks[name], 16 / 9)
                self.assertIsNotNone(projected)
                self.assertTrue(0.0 <= projected[0] <= 1.0 and 0.0 <= projected[1] <= 1.0)
            self.assertTrue(_face_visible(frame['position'], landmarks, analysis['entities'],
                                          entity.key))

    def test_debug_data_and_previs_share_the_final_camera(self):
        analysis = run(basic_scene(), basic_camera(), 2.0,
                       cinematic_motion=True, motion_strength=60)
        scene_json = json.dumps(analysis['scene'])
        payload = debug_payload(analysis, scene_json)
        edit = rendered_edit(analysis)
        keys = analysis['shots'][0]['shot'].keyframes
        self.assertEqual(len(keys), 17)
        self.assertEqual([entry['position_m'] for entry in payload['shots'][0]['actual_keyframes']],
                         [[round(v, 4) for v in key.position_m] for key in keys])
        for slot, frame in zip(payload['frames'], analysis['frames']):
            self.assertEqual(slot[1:4], [round(v, 4) for v in frame['position']])
            self.assertEqual(slot[4:7], [round(v, 4) for v in frame['target']])
            self.assertEqual(slot[7], round(frame['fov_y_deg'], 2))
        self.assertEqual(edit['shots'][0]['keyframes'][0]['position_m'],
                         list(keys[0].position_m))
        self.assertEqual(edit['shots'][0]['keyframes'][-1]['position_m'],
                         list(keys[-1].position_m))
        frames = render_frames(analysis, width=160, height=90).numpy()
        self.assertFalse((frames[0] == frames[-1]).all())
        # The motion description is one aggregate line with real displacement.
        from spatial_director.compiler import prepare_compiler_input, compact_peripheral_data
        from spatial_director.spatial_facts import serialize
        prepared = prepare_compiler_input('prompt', analysis, report_object_occlusion=False)
        peripheral = compact_peripheral_data(prepared, analysis, True, 30, 20, None, None)
        text = serialize('prompt', analysis, prepared['compact'], peripheral, True, True,
                         report_object_occlusion=False)
        movement = text[text.index('MOVEMENT AND CHANGES'):]
        self.assertIn('automatic camera movement', movement)
        self.assertEqual(movement.count('automatic camera movement'), 1)

    def test_camera_json_exports_world_metric_trajectory(self):
        analysis = run(basic_scene(), basic_camera(), 2.0,
                       cinematic_motion=True, motion_strength=60)
        exported = analysis['camera_document']['shots'][0]
        self.assertEqual(exported['mode'], 'metric')
        self.assertNotIn('subject', exported)
        keys = analysis['shots'][0]['shot'].keyframes
        self.assertEqual(len(exported['keyframes']), len(keys))
        for raw, key in zip(exported['keyframes'], keys):
            self.assertEqual(raw['position_m'], list(key.position_m))
            self.assertEqual(raw['look_at_m'], list(key.look_at_m))
            self.assertEqual(raw['fov_y_deg'], key.fov_y_deg)
        reparsed, _ = read_camera(storyboard({'schema': analysis['camera_schema'],
                                              'duration_s': analysis['camera_duration_s'],
                                              'aspect_ratio': '16:9',
                                              'shots': analysis['camera_document']['shots']}))
        replay = analyze_scene(analysis['scene'], reparsed, 2.0)
        for first, second in zip(analysis['frames'], replay['frames']):
            self.assertAlmostEqual(first['position'][0], second['position'][0], places=6)
            self.assertAlmostEqual(first['position'][1], second['position'][1], places=6)
            self.assertAlmostEqual(first['position'][2], second['position'][2], places=6)

    def test_frame_count_and_edit_timings_are_unchanged(self):
        sc = basic_scene()
        camera = basic_camera(2.0)
        off = run(sc, camera, 2.0)
        on = run(sc, camera, 2.0, cinematic_motion=True, motion_strength=80)
        self.assertEqual(off['frame_count'], on['frame_count'])
        self.assertEqual(len(off['frames']), len(on['frames']))
        self.assertEqual([(s['shot'].start_s, s['shot'].end_s) for s in off['shots']],
                         [(s['shot'].start_s, s['shot'].end_s) for s in on['shots']])
        self.assertEqual([f['shot_id'] for f in off['frames']],
                         [f['shot_id'] for f in on['frames']])
        off_edit, on_edit = rendered_edit(off), rendered_edit(on)
        self.assertEqual([(s['frame_start'], s['frame_end_exclusive']) for s in off_edit['shots']],
                         [(s['frame_start'], s['frame_end_exclusive']) for s in on_edit['shots']])
        self.assertEqual(off_edit['frame_count'], on_edit['frame_count'])
        self.assertEqual(off['character_motion'], on['character_motion'])


class CacheKeys(unittest.TestCase):
    def test_cache_key_invalidation_and_off_compatibility(self):
        base = ResultCache.key('p', 's', 10.0)
        self.assertEqual(base, ResultCache.key('p', 's', 10.0,
                                               cinematic_motion=False, motion_strength=40))
        self.assertEqual(base, ResultCache.key('p', 's', 10.0,
                                               cinematic_motion=True, motion_strength=0))
        on40 = ResultCache.key('p', 's', 10.0, cinematic_motion=True, motion_strength=40)
        on80 = ResultCache.key('p', 's', 10.0, cinematic_motion=True, motion_strength=80)
        self.assertNotEqual(base, on40)
        self.assertNotEqual(on40, on80)
        self.assertEqual(on40, ResultCache.key('p', 's', 10.0,
                                               cinematic_motion=True, motion_strength=40))

    def test_node_stage_caches_invalidate_on_motion_only(self):
        try:
            import spatial_director.nodes as nodes
        except ModuleNotFoundError:
            self.skipTest('ComfyUI runtime unavailable')
        from unittest.mock import patch
        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        try:
            sc = basic_scene()
            camera = basic_camera(1.0)
            story = storyboard(camera)
            scene_json = json.dumps(sc)
            with patch.object(nodes.disk_cache, 'load', return_value=None), \
                 patch.object(nodes.disk_cache, 'save'), \
                 patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render, \
                 patch.object(nodes, 'prepare_compiler_input', wraps=nodes.prepare_compiler_input) as prepare:
                off = nodes.SpatialDirectorRender.execute(story, scene_json, 1.0,
                                                           cinematic_motion=False, motion_strength=40)
                on = nodes.SpatialDirectorRender.execute(story, scene_json, 1.0,
                                                          cinematic_motion=True, motion_strength=40)
                on_replay = nodes.SpatialDirectorRender.execute(story, scene_json, 1.0,
                                                                 cinematic_motion=True, motion_strength=40)
                changed = nodes.SpatialDirectorRender.execute(story, scene_json, 1.0,
                                                              cinematic_motion=True, motion_strength=80)
                self.assertEqual(render.call_count, 3)
                self.assertEqual(prepare.call_count, 3)
                self.assertTrue(torch.equal(on.args[4], on_replay.args[4]))
                self.assertFalse(torch.equal(off.args[4], on.args[4]))
                self.assertNotEqual(on.args[1], changed.args[1])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = old


if __name__ == '__main__':
    unittest.main()
