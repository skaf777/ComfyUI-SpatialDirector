import json
from itertools import product
import unittest
from unittest.mock import patch

from scene_fixtures import box, camera_doc, character, scene, storyboard
from spatial_director.camera import read_camera
from spatial_director.debug_map import debug_payload
from spatial_director.previs_cache import ResultCache
from spatial_director.projection import analyze_scene, scene_entities, _apply_correction


def relative(start=0, end=1, view='back', keys=None):
    return {'shot_id': 's', 'start_s': start, 'end_s': end, 'mode': 'subject_relative',
            'subject': {'char_id': 'a', 'view': view}, 'keyframes': keys or [
                {'time_s': start, 'distance_m': 3, 'vertical_angle_deg': 0, 'fov_y_deg': 50}]}


def run(doc, shots, actions, duration=1, cinematic=False):
    c = camera_doc(shots, duration)
    c['character_actions'] = actions
    camera, _ = read_camera(storyboard(c))
    return analyze_scene(doc, camera, duration, cinematic_motion=cinematic, motion_strength=40)


def turn(angle, start=0, end=1, who='a'):
    return {'char_id': who, 'action': 'turn', 'angle_deg': angle, 'start_s': start, 'end_s': end}


class CameraTurnStability(unittest.TestCase):
    def test_in_place_turn_and_debug_frames(self):
        doc = scene(characters=[character('a', 'A', (0, 0, 0))])
        for angle, view in product((90, 180), ('back', 'frontal')):
            with self.subTest(angle=angle, view=view):
                a = run(doc, [relative(view=view)], [turn(angle)])
                frames = a['frames']
                self.assertEqual(len({f['position'] for f in frames}), 1)
                self.assertEqual(len({f['target'] for f in frames}), 1)
                self.assertFalse(a['placement']['s']['follow'])
                debug = debug_payload(a, json.dumps(doc))
                for frame, exported in zip(frames, debug['frames']):
                    self.assertEqual(exported[1:4], [round(float(x), 4) for x in frame['position']])
                    self.assertEqual(exported[4:7], [round(float(x), 4) for x in frame['target']])
                print('turn', angle, view, 'start/end', frames[0]['position'], frames[-1]['position'])

    def test_face_target_and_shot_start_basis(self):
        doc = scene(characters=[character('a', 'A', (0,0,0)), character('b','B',(2,0,0))])
        actions = [{'char_id':'a', 'action':'face_target', 'target_id':'b', 'start_s':0, 'end_s':1}]
        second = relative(1,2)
        second['shot_id'] = 's2'
        a = run(doc, [relative(), second], actions, 2)
        self.assertEqual(a['frames'][0]['position'], a['frames'][23]['position'])
        self.assertNotEqual(a['frames'][23]['position'], a['frames'][24]['position'])
        self.assertAlmostEqual(a['frames'][24]['position'][0], -3, places=2)

    def test_walk_with_heading_change_preserves_world_offset(self):
        doc = scene(characters=[character('a','A',(-2,0,0))])
        actions = [{'char_id':'a','action':'move_to','position_m':[0,0], 'start_s':0,'end_s':2}]
        a = run(doc, [relative(end=2)], actions, 2)
        self.assertTrue(a['placement']['s']['follow'])
        offsets = []
        for f in a['frames']:
            person = next(e for e in f['scene_entities'] if e.key == 'a')
            offsets.append(tuple(round(f['position'][i] - person.center[i], 3) for i in (0,2)))
        self.assertEqual(set(offsets), {(0.0,-3.0)})

    def test_correction_keeps_each_target(self):
        from spatial_director.camera import Keyframe
        entity = scene_entities(scene(characters=[character('a','A',(0,0,0))]), [])[0]
        keys = [Keyframe(0,(0,1,-3),(0,1,0),50), Keyframe(1,(2,1,-3),(2,1,0),50)]
        result, _ = _apply_correction(entity, keys, .9, 0, 0)
        self.assertEqual([k.look_at_m for k in result], [k.look_at_m for k in keys])
        self.assertAlmostEqual(result[1].position_m[0]-result[0].position_m[0], 2)

    def test_face_obstruction_is_corrected_at_shot_start(self):
        doc = scene(characters=[character('a','A',(0,0,0))],
                    objects=[box('panel','Panel',(0,0,1.5),(2,2.5,.3))])
        a = run(doc, [relative(view='frontal')], [turn(180)])
        self.assertEqual(a['placement']['s']['status'], 'corrected')
        self.assertEqual(len({f['position'] for f in a['frames']}), 1)
        self.assertEqual(len({f['target'] for f in a['frames']}), 1)

    def test_authored_orbit_is_preserved(self):
        doc = scene(characters=[character('a','A',(0,0,0))])
        orbit = {'shot_id':'orbit','start_s':0,'end_s':1,'mode':'metric','keyframes':[
            {'time_s':0,'position_m':[0,1.58,-3],'look_at_m':[0,1.58,0],'fov_y_deg':50},
            {'time_s':1,'position_m':[3,1.58,0],'look_at_m':[0,1.58,0],'fov_y_deg':50}]}
        a = run(doc, [orbit], [turn(90)])
        keys = a['shots'][0]['shot'].keyframes
        self.assertEqual(keys[0].position_m, (0,1.58,-3))
        self.assertEqual(keys[-1].position_m, (3,1.58,0))

    def test_ots_turn_and_authored_push(self):
        doc = scene(characters=[character('a','A',(0,0,0)), character('b','B',(0,0,2.5),orientation_deg=180)])
        shot = {'shot_id':'ots','start_s':0,'end_s':1,'mode':'ots','foreground_id':'a','target_id':'b',
                'side':'auto','framing':'medium_closeup','movement':'static'}
        for actor, angle in (('a', 90), ('b', 90)):
            with self.subTest(actor=actor):
                a = run(doc, [shot], [turn(angle, who=actor)])
                self.assertEqual(len({f['position'] for f in a['frames']}), 1)
                self.assertEqual(len({f['target'] for f in a['frames']}), 1)
                self.assertEqual(a['placement']['ots']['movement'], 'static')
        shot['movement'] = 'slow_push_in'
        b = run(doc, [shot], [turn(90)])
        self.assertNotEqual(b['frames'][0]['position'], b['frames'][-1]['position'])

    def test_ots_walk_retains_authored_push(self):
        doc = scene(characters=[character('a','A',(0,0,0)), character('b','B',(0,0,2.5),orientation_deg=180)])
        shot = {'shot_id':'ots','start_s':0,'end_s':2,'mode':'ots','foreground_id':'a','target_id':'b',
                'side':'auto','framing':'medium_closeup','movement':'slow_push_in'}
        action = {'char_id':'a','action':'move_to','position_m':[.5,0], 'start_s':0,'end_s':2}
        a = run(doc, [shot], [action], 2)
        self.assertEqual(a['placement']['ots']['movement'], 'follow')
        self.assertGreater(a['frames'][-1]['position'][0] - a['frames'][0]['position'][0], .3)
        self.assertNotEqual(a['frames'][0]['position'][2], a['frames'][-1]['position'][2])

    def test_cinematic_motion_independent(self):
        doc = scene(characters=[character('a','A',(0,0,0))])
        off = run(doc, [relative()], [turn(90)])
        on = run(doc, [relative()], [turn(90)], cinematic=True)
        self.assertEqual(len({f['position'] for f in off['frames']}), 1)
        self.assertTrue(on['placement']['s']['cinematic_motion']['applied'])
        self.assertNotEqual(on['frames'][0]['position'], on['frames'][-1]['position'])
        print('cinematic', on['placement']['s']['cinematic_motion']['kind'])

    def test_cache_version_changes_key(self):
        with patch('spatial_director.previs_cache.VERSION', 19):
            old = ResultCache.key('story','scene',1)
        with patch('spatial_director.previs_cache.VERSION', 20):
            new = ResultCache.key('story','scene',1)
        self.assertNotEqual(old, new)


if __name__ == '__main__':
    unittest.main()
