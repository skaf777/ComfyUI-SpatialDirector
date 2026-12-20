import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scene_fixtures import box, camera_doc, keyframe, scene, shot, storyboard
from spatial_director import nodes
from spatial_director.jit_world_data import JitWorldPacket, freeze_packet, collect_areas
from spatial_director.jit_world_export import export_shot, jit_camera
from spatial_director.previs_cache import ResultCache


class JitWorldTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.cache = patch.object(nodes.disk_cache, 'CACHE_DIR', Path(self.temp.name))
        self.cache.start()
        self.old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
        self.scene = json.dumps(scene(objects=[box('front', 'Front', (0, 0, 2), (3, 3, .5))]))
        self.story = storyboard(camera_doc([shot('s', 0, .125, [
            keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 50)])], .125))

    def tearDown(self):
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = self.old
        self.cache.stop()
        self.temp.cleanup()

    def run_node(self):
        return nodes.SpatialDirectorRender.execute(self.story, self.scene, .125)

    def test_node_packet_and_cache(self):
        out = self.run_node()
        self.assertEqual(len(out.args), 11)
        packet = out.args[10]
        self.assertIsInstance(packet, JitWorldPacket)
        doc = packet.unpack()
        self.assertEqual(doc['status'], 'ready')
        self.assertEqual(doc['source_key'], out.args[9].source_key)
        self.assertEqual((doc['authored_count'], doc['h3_aligned_count']), (3, 5))
        self.assertEqual(doc['frames'][0]['visible'][0]['track_id'], 'front')
        doc['frames'].clear()
        self.assertEqual(len(packet.unpack()['frames']), 3)
        with patch.object(nodes, 'render_frames', side_effect=AssertionError('unexpected render')):
            self.assertEqual(self.run_node().args[10].digest, packet.digest)
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
            self.assertEqual(self.run_node().args[10].digest, packet.digest)

    def test_export_and_padding(self):
        packet = self.run_node().args[10]
        req, ann, mapping = export_shot(packet, 0, 'A room.', {'front':'A wall.'}, 'test')
        self.assertEqual((req['video_frames'], len(ann['frames']), mapping['trim_after_decode']), (17,22,14))
        self.assertEqual(ann['frames'][2]['objects'], ann['frames'][-1]['objects'])
        self.assertEqual(sum(f.get('padding', False) for f in ann['frames']), 5)
        self.assertEqual(mapping['transform']['offset_y'], 6)
        self.assertEqual(jit_camera((0,0,0),(1,0,0))['yaw'], 90)
        json.dumps((req,ann,mapping), allow_nan=False)
        with self.assertRaises(ValueError):
            export_shot(packet, 0, '', {'front':'Wall'}, 'test')

    def test_lengths_and_independent_shots(self):
        import copy
        base = self.run_node().args[10].unpack()
        original = base['frames'][0]
        for count in (1, 17, 18, 51, 238, 239, 240, 243):
            doc = copy.deepcopy(base)
            doc['authored_count'] = count
            doc['h3_aligned_count'] = count + 5
            doc['frames'] = []
            for i in range(count):
                f = copy.deepcopy(original)
                f.update(frame_index=i, time_s=i/24, position=[i/1000, 1.5, 0])
                doc['frames'].append(f)
            req, ann, mapping = export_shot(freeze_packet(doc), 0, 'test', {'front':'Wall'}, 'test')
            self.assertEqual(req['video_frames'], 17*((count+16)//17))
            self.assertEqual(len(ann['frames']), req['video_frames']+5)
            self.assertEqual(ann['frames'][count-1]['camera']['position'][0], (count-1)/1000)
            self.assertEqual(ann['frames'][-1]['camera'], ann['frames'][count-1]['camera'])
        doc = copy.deepcopy(base)
        doc['authored_count'], doc['h3_aligned_count'] = 51, 56
        doc['frames'] = []
        for i in range(51):
            f = copy.deepcopy(original)
            f.update(frame_index=i, time_s=i/24, shot_index=0 if i < 12 else 1,
                     shot_id='first' if i < 12 else 'second')
            doc['frames'].append(f)
        packet = freeze_packet(doc)
        for segment, expected in ((0, (17,22,5)), (1,(51,56,12))):
            req, ann, mapping = export_shot(packet, segment, 'test', {'front':'Wall'}, 'test')
            self.assertEqual((req['video_frames'], len(ann['frames']), mapping['trim_after_decode']), expected)

    def test_worker_determinism_and_render_calls(self):
        from spatial_director.camera import read_camera
        from spatial_director.projection import analyze_scene, read_scene
        from spatial_director.render_context import RenderContext
        from spatial_director import render
        camera, _ = read_camera(self.story)
        analysis = analyze_scene(read_scene(self.scene), camera, .125)
        context = RenderContext(analysis)
        with patch.object(render, '_render_buffers', wraps=render._render_buffers) as buffers, \
             patch.object(render, '_visual_proxy_layer', wraps=render._visual_proxy_layer) as proxies:
            render.render_frames(analysis, width=96, height=54, context=context, return_spatial_masks=True)
            before = buffers.call_count, proxies.call_count
        context.workers = 1
        with patch.object(render, '_render_buffers', wraps=render._render_buffers) as buffers, \
             patch.object(render, '_visual_proxy_layer', wraps=render._visual_proxy_layer) as proxies:
            _, _, first = render.render_frames(analysis, width=96, height=54, context=context,
                                                return_spatial_masks=True, return_jit_data=True)
            self.assertEqual((buffers.call_count, proxies.call_count), before)
        context.workers = 2
        _, _, second = render.render_frames(analysis, width=96, height=54, context=context,
                                           return_spatial_masks=True, return_jit_data=True)
        self.assertEqual(first.digest, second.digest)

    def test_disk_legacy_and_corrupt_jit(self):
        import zipfile
        from spatial_director import disk_cache
        out = self.run_node()
        disk_cache.save('legacy', 'test', out.args[4], out.args[9])
        self.assertEqual(len(disk_cache.load('legacy', 'test')), 3)
        self.assertIsNone(disk_cache.load('legacy', 'test', with_jit=True))
        disk_cache.save('new', 'test', out.args[4], out.args[9], jit=out.args[10])
        path = disk_cache.CACHE_DIR / 'new-test.zip'
        with zipfile.ZipFile(path, 'r') as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        files['jit.json'] = b'{}'
        with zipfile.ZipFile(path, 'w') as archive:
            for name, value in files.items():
                archive.writestr(name, value)
        self.assertIsNone(disk_cache.load('new', 'test', with_jit=True))

    def test_duplicate_entity_id_rejected(self):
        from types import SimpleNamespace
        from spatial_director.jit_world_data import invalid_packet, surface_lookup
        mesh = SimpleNamespace(parts=np.array([0, 1], dtype=np.int32))
        entity = SimpleNamespace(key='same')
        with self.assertRaisesRegex(ValueError, 'duplicate_entity_id'):
            surface_lookup(mesh, [(entity, 0, 1), (entity, 1, 2)])
        packet = invalid_packet('key', 'duplicate_entity_id')
        with self.assertRaises(ValueError):
            export_shot(packet, 0, 'test', {'same': 'Object'}, 'test')

    def test_collection_union(self):
        surface = np.array([[0,1,1],[0,2,2]], dtype=np.int32)
        lut = np.array([0,1,2], dtype=np.int32)
        proxy = np.array([[False,True,False],[True,False,False]])
        result = collect_areas(surface, lut, ('a','b'), [('a',proxy)])
        self.assertEqual(result[0], dict(track_id='a', box_px=[0,0,3,2], pixels=3, source='union'))
        self.assertEqual(result[1]['box_px'], [1,1,3,2])

    def test_invalid_packet_rejected(self):
        packet = self.run_node().args[10]
        doc = packet.unpack()
        doc['frames'][0]['visible'][0]['box_px'] = [-1,0,1,1]
        with self.assertRaises(ValueError):
            freeze_packet(doc)
        doc = packet.unpack()
        doc['frames'][0]['calibration'] = {}
        with self.assertRaises(ValueError):
            freeze_packet(doc)
        doc = packet.unpack()
        doc['tracks'][0]['size'] = [1, -1, 1]
        with self.assertRaises(ValueError):
            freeze_packet(doc)
        with self.assertRaises((ValueError,TypeError)):
            JitWorldPacket(b'{broken')


if __name__ == '__main__':
    unittest.main()
