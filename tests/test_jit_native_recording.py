import copy
import unittest

from spatial_director.jit_world_data import freeze_packet
from spatial_director.jit_native_recording import _inclusive_axis, prepare_recording


def packet():
    tracks = [dict(track_id=k, kind='character', label=k, description='person '+k,
                   source_id=k, visibility='unresolved', present=True, picture_index=i)
              for k, i in [('a', 1), ('b', 2)]]
    frame = dict(frame_index=0, time_s=0, shot_id='one', shot_index=0,
                 position=[0, 1, 0], target=[0, 1, 1], fov_y_deg=50,
                 calibration=dict(fov_tangent_scale=1, barrel_distortion=0),
                 character_poses=[], not_visible=['a', 'b'], visible=[])
    second = copy.deepcopy(frame)
    second.update(frame_index=1, time_s=1/24, not_visible=[],
                  visible=[dict(track_id='b', box_px=[100, 50, 200, 150], pixels=100,
                                source='proxy'),
                           dict(track_id='a', box_px=[0, 0, 1, 1], pixels=1, source='proxy')])
    return freeze_packet(dict(schema='spatialdirector.jit_world_data/1', status='ready',
                              source_key='test', width=640, height=360, authored_count=2,
                              h3_aligned_count=5, fps=24, warnings=[], diagnostics=[],
                              coordinate_system='test', tracks=tracks, frames=[frame, second]))


class TestRecording(unittest.TestCase):
    def test_geometry_and_empty_first_frame(self):
        source = packet()
        before = source.payload
        rec = prepare_recording(source, 0, 'A scene.', {'b': 'second person'})
        self.assertEqual(source.payload, before)
        self.assertEqual((rec['authored'], rec['video'], len(rec['frames']), rec['trim']), (2, 17, 22, 15))
        self.assertEqual(rec['frames'][0]['objects'], [])
        self.assertEqual([o['track_id'] for o in rec['objects']], ['a', 'b'])
        self.assertEqual(rec['objects'][1]['description'], 'second person')
        self.assertEqual(rec['transform']['offset_y'], 6)
        self.assertEqual(rec['frames'][1]['objects'], rec['frames'][-1]['objects'])
        self.assertEqual(sum(f.get('padding', False) for f in rec['frames']), 5)
        self.assertEqual(_inclusive_axis(4, 5, 10), (0.4, 0.5))
        self.assertEqual(_inclusive_axis(4, 7, 10), (4/9, 6/9))

    def test_invalid_binding_and_shot(self):
        source = packet()
        with self.assertRaises(ValueError):
            prepare_recording(source, 0, 'scene', {'a': {'picture_index': 2}})
        with self.assertRaises(ValueError):
            prepare_recording(source, 1, 'scene')
        with self.assertRaises(ValueError):
            prepare_recording(source, 0, 'scene', {'missing': 'person'})


if __name__ == '__main__':
    unittest.main()
