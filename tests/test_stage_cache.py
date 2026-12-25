import json
import unittest
import tempfile
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scene_fixtures import box, camera_doc, keyframe, scene, shot, storyboard
import spatial_director.compiler as compiler
import spatial_director.nodes as nodes
from spatial_director.previs_cache import ResultCache
from spatial_director.render_context import BoundedBufferCache, RenderContext


class StageCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp_cache = tempfile.TemporaryDirectory()
        self.cache_patch = patch.object(nodes.disk_cache, 'CACHE_DIR', Path(self.temp_cache.name))
        self.cache_patch.start()
        self.old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
        self.scene = scene(objects=[box('front', 'Front', (0, 0, 2), (3, 3, .5)),
                                    box('back', 'Back', (0, 0, 4), (.5, 1, .5))])
        keys = [keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 50),
                keyframe(.25, (.2, 1.5, 0), (.2, 1.5, 4), 50)]
        self.story = storyboard(camera_doc([shot('s', 0, .25, keys)], .25))
        self.scene_json = json.dumps(self.scene)

    def tearDown(self):
        self.cache_patch.stop()
        self.temp_cache.cleanup()
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = self.old

    def execute(self, **kw):
        return nodes.SpatialDirectorRender.execute(self.story, self.scene_json, .25, **kw)

    def test_change_angles_only_recalculates_peripheral_and_debug(self):
        with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render, \
             patch.object(compiler, 'spatial_text', wraps=compiler.spatial_text) as spatial, \
             patch.object(nodes, 'prepare_compiler_input', wraps=nodes.prepare_compiler_input) as prepare, \
             patch.object(compiler, 'peripheral_context', wraps=compiler.peripheral_context) as peripheral, \
             patch.object(RenderContext, 'composition_state', side_effect=AssertionError('composition recomputed')):
            first = self.execute(peripheral_horizontal=10)
            second = self.execute(peripheral_horizontal=45)
            self.assertEqual(render.call_count, 1)
            self.assertEqual(spatial.call_count, 1)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(peripheral.call_count, 2)
        self.assertEqual(first.args[1], second.args[1])
        np.testing.assert_array_equal(first.args[4].numpy(), second.args[4].numpy())
        for i in (2, 3):
            self.assertEqual(first.args[i], second.args[i])
        self.assertNotEqual(first.args[0], second.args[0])
        def without_peripheral(value):
            return value.split('[PERIPHERAL SPATIAL CONTEXT]\n\n', 1)[0] + value.split('[/PERIPHERAL SPATIAL CONTEXT]\n\n', 1)[1]
        self.assertEqual(without_peripheral(first.args[5]), without_peripheral(second.args[5]))
        self.assertNotEqual(first.args[6], second.args[6])

    def test_spatial_text_is_built_inside_the_prepared_fact_scope(self):
        from spatial_director.camera import read_camera
        from spatial_director.projection import analyze_scene, read_scene
        from spatial_director.spatial_facts import serialize
        from spatial_director.unified_spatial_facts import SpatialFactStore, _ACTIVE_STORE
        camera, prompt = read_camera(self.story)
        analysis = analyze_scene(read_scene(self.scene_json), camera, .25)
        captured = {}
        original = compiler.spatial_text

        def wrapped(analysis_arg, *args, **kwargs):
            captured['store'] = _ACTIVE_STORE.get()
            return original(analysis_arg, *args, **kwargs)

        with patch.object(compiler, 'spatial_text', side_effect=wrapped):
            prepared = compiler.prepare_compiler_input(prompt, analysis, spatial=None,
                                                       report_object_occlusion=False)
        store = prepared['compact']['facts']
        self.assertIsInstance(store, SpatialFactStore)
        self.assertIs(captured['store'], store)
        self.assertTrue(prepared['spatial'].startswith('SPATIAL COMPOSITION'))

        # COMPILER_INPUT carries the same string, not a second formation of SPATIAL_TEXT.
        full = compiler.finish_compiler_input(prepared, analysis, True, 30, 20)
        block = full.split('[SPATIAL_TEXT]\n\n', 1)[1].split('[/SPATIAL_TEXT]', 1)[0].strip()
        self.assertEqual(block, prepared['spatial'])

        # PROMPT is serialized through the same store and reuses entries already resolved in it.
        data = compiler.compact_peripheral_data(prepared, analysis, True, 30, 20, None, None)
        calls = []
        original_resolve = SpatialFactStore.resolve

        def counting(instance, key, factory):
            hit = key in instance.memo
            result = original_resolve(instance, key, factory)
            calls.append((instance, hit))
            return result

        with patch.object(SpatialFactStore, 'resolve', counting):
            serialize(prompt, analysis, prepared['compact'], data, True, True)
        self.assertTrue(calls)
        self.assertTrue(all(instance is store for instance, _ in calls))
        self.assertTrue(any(hit for _, hit in calls))

    def test_stage_invalidation_on_context_options(self):
        with patch.object(nodes, 'prepare_compiler_input', wraps=nodes.prepare_compiler_input) as prepare, \
             patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            self.execute(peripheral_vision=False)
            self.execute(peripheral_vision=True)
            self.assertEqual(prepare.call_count, 1)
            self.execute(report_object_occlusion=True)
            self.assertEqual(prepare.call_count, 2)
            self.execute(full_spatial_context=False)
            self.assertEqual(prepare.call_count, 3)
            self.assertEqual(render.call_count, 1)

    def test_reused_occlusion_matches_original_recalculation(self):
        from spatial_director.camera import read_camera
        from spatial_director.projection import analyze_scene, read_scene
        camera, prompt = read_camera(self.story)
        analysis = analyze_scene(read_scene(self.scene_json), camera, .25)
        for report in (False, True):
            prepared = compiler.prepare_compiler_input(prompt, analysis, report_object_occlusion=report)
            reused = compiler.finish_compiler_input(prepared, analysis, True, 30, 20)
            prepared['context'].peripheral_status = None
            with patch.object(prepared['context'], 'composition_state', wraps=prepared['context'].composition_state) as original:
                recalculated = compiler.finish_compiler_input(prepared, analysis, True, 30, 20)
                self.assertGreater(original.call_count, 0)
            self.assertEqual(reused, recalculated)

    def test_previs_style_does_not_invalidate_descriptions(self):
        with patch.object(nodes, 'prepare_compiler_input', wraps=nodes.prepare_compiler_input) as prepare, \
             patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            plain = self.execute(contrast_previs=False)
            contrast = self.execute(contrast_previs=True)
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(render.call_count, 2)
            self.assertEqual(plain.args[1], contrast.args[1])
            self.assertEqual(plain.args[5], contrast.args[5])

    def test_buffer_eviction_preserves_compiler_output(self):
        from spatial_director.camera import read_camera
        from spatial_director.projection import analyze_scene, read_scene
        camera, prompt = read_camera(self.story)
        analysis = analyze_scene(read_scene(self.scene_json), camera, .25)
        prepared = compiler.prepare_compiler_input(prompt, analysis, report_object_occlusion=False)
        expected = compiler.finish_compiler_input(prepared, analysis, True, 30, 20)
        prepared['context'].saved_buffers = BoundedBufferCache(max_bytes=0)
        prepared['context']._key = None
        actual = compiler.finish_compiler_input(prepared, analysis, True, 30, 20)
        self.assertEqual(expected, actual)

    def test_h3_padded_previs_cached_and_peripheral_does_not_rerender(self):
        import torch

        with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            first = self.execute(peripheral_horizontal=10)
            replay = self.execute(peripheral_horizontal=10)
            different_peripheral = self.execute(peripheral_horizontal=45)
            self.assertEqual(render.call_count, 1)

        for result in (first, replay, different_peripheral):
            self.assertEqual(len(result.args), 11)
            frames = result.args[4]
            self.assertEqual(frames.shape[0], 22)
            self.assertTrue(torch.equal(
                frames[6:], frames[5:6].expand(16, -1, -1, -1)))
            packet = result.args[9]
            self.assertEqual(packet.aligned_count, 22)
            self.assertEqual(packet.authored_count, 6)
            self.assertTrue(packet.codes.flags.writeable is False)

        self.assertTrue(torch.equal(first.args[4], replay.args[4]))
        self.assertTrue(torch.equal(first.args[4], different_peripheral.args[4]))
        self.assertIs(first.args[9], replay.args[9])
        self.assertIs(first.args[9], different_peripheral.args[9])
        self.assertEqual(first.args[1], replay.args[1])
        self.assertEqual(first.args[1], different_peripheral.args[1])

    def test_cached_result_requires_ten_args_and_mask_packet(self):
        import spatial_director.nodes as node_module
        from spatial_director.spatial_masks import SpatialMaskPacket

        first = self.execute()
        self.assertEqual(len(first.args), 11)
        self.assertIsInstance(first.args[9], SpatialMaskPacket)
        # A stale nine-output result stored under the same key must not be served.
        from types import SimpleNamespace
        stale = SimpleNamespace(args=first.args[:9])
        node_module.PREVIS_RESULT.put(node_module.PREVIS_RESULT._key, stale)
        recovered = self.execute()
        self.assertIsNot(recovered, stale)
        self.assertEqual(len(recovered.args), 11)
        self.assertIsInstance(recovered.args[9], SpatialMaskPacket)
        # A ten-arg result without the mask packet is also rejected.
        missing = SimpleNamespace(args=tuple(first.args[:9]) + (None,))
        node_module.PREVIS_RESULT.put(node_module.PREVIS_RESULT._key, missing)
        recovered2 = self.execute()
        self.assertIsNot(recovered2, missing)
        self.assertIsInstance(recovered2.args[9], SpatialMaskPacket)

    def test_scene_camera_and_duration_invalidate_masks_and_previs(self):
        with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            first = self.execute()
            self.assertEqual(render.call_count, 1)
            longer = nodes.SpatialDirectorRender.execute(
                storyboard(camera_doc([shot('s', 0, .5, [
                    keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 50)])], .5)),
                self.scene_json, .5)
            self.assertEqual(render.call_count, 2)
            self.assertEqual(longer.args[9].authored_count, 12)
            self.assertEqual(longer.args[9].aligned_count, 22)
            different_scene = scene(objects=[box('front', 'Front', (0, 0, 2), (2, 2, .5))])
            changed = nodes.SpatialDirectorRender.execute(
                self.story, json.dumps(different_scene), .25)
            self.assertEqual(render.call_count, 3)
            self.assertNotEqual(first.args[9].source_key, changed.args[9].source_key)
            moved_camera = storyboard(camera_doc([shot('s', 0, .25, [
                keyframe(0, (.4, 1.5, 0), (.4, 1.5, 4), 50),
                keyframe(.25, (.4, 1.5, 0), (.4, 1.5, 4), 50)])], .25))
            changed_camera = nodes.SpatialDirectorRender.execute(
                moved_camera, self.scene_json, .25)
            self.assertEqual(render.call_count, 4)
            self.assertNotEqual(first.args[9].source_key, changed_camera.args[9].source_key)

    def test_failed_render_leaves_no_partial_base_or_result(self):
        with patch.object(nodes, 'render_frames', side_effect=RuntimeError('boom')):
            with self.assertRaises(RuntimeError):
                self.execute()
        self.assertIsNone(nodes.PREVIS_BASE._result)
        self.assertIsNone(nodes.PREVIS_RESULT._result)

    def test_persistent_scenes_and_output_integrity(self):
        import torch
        with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            first = self.execute()
            changed_scene = json.dumps(scene(objects=[box('other', 'Other', (0, 0, 2), (2, 2, .5))]))
            nodes.SpatialDirectorRender.execute(self.story, changed_scene, .25)
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
            restored = self.execute()
            self.assertEqual(render.call_count, 2)
        for index in (0, 1, 2, 3, 5, 6, 7, 8):
            self.assertEqual(first.args[index], restored.args[index])
        self.assertTrue(torch.equal(first.args[4], restored.args[4]))
        self.assertEqual(first.args[4].numpy().tobytes(), restored.args[4].numpy().tobytes())
        self.assertEqual(first.args[9].digest, restored.args[9].digest)
        self.assertEqual(first.args[10].digest, restored.args[10].digest)
        self.assertEqual(first.args[9].codes.tobytes(), restored.args[9].codes.tobytes())

    def test_new_python_process_restores_without_render(self):
        first = self.execute()
        inputs = Path(self.temp_cache.name) / 'inputs.json'
        inputs.write_text(json.dumps([self.story, self.scene_json]), encoding='utf-8')
        script = """
import json, sys
from pathlib import Path
from unittest.mock import patch
sys.path[:0] = [sys.argv[3], sys.argv[4]]
import spatial_director.nodes as nodes
nodes.disk_cache.CACHE_DIR = Path(sys.argv[1])
story, scene = json.loads(Path(sys.argv[2]).read_text(encoding='utf-8'))
with patch.object(nodes, 'render_frames', side_effect=AssertionError('rendered again')):
    out = nodes.SpatialDirectorRender.execute(story, scene, .25)
print('MASK_DIGEST=' + out.args[9].digest)
print('JIT_DIGEST=' + out.args[10].digest)
"""
        result = subprocess.run([sys.executable, '-c', script, self.temp_cache.name, str(inputs), str(Path(__file__).resolve().parents[1]),
                                 str(Path(__file__).resolve().parents[3])],
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('DISK CACHE HIT: complete result', result.stdout)
        self.assertIn('MASK_DIGEST=' + first.args[9].digest, result.stdout)
        self.assertIn('JIT_DIGEST=' + first.args[10].digest, result.stdout)

    def test_incomplete_rcs_retries_without_render_after_restart(self):
        import spatial_director.resolved_cinematic_scene as rcs
        real = rcs.serialize

        def fail_full_state(registry, **kwargs):
            if kwargs.get('analysis') is not None:
                raise RuntimeError('export failed')
            return real(registry, **kwargs)

        with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            with patch.object(rcs, 'serialize', side_effect=fail_full_state):
                self.execute()
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
            result = self.execute()
            self.assertTrue(result.args[8])
            self.assertEqual(render.call_count, 1)

    def test_disk_corruption_is_miss_and_size_limit_evicts(self):
        from spatial_director import disk_cache
        first = self.execute()
        for path in Path(self.temp_cache.name).glob('*.zip'):
            path.write_bytes(b'corrupted')
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
        with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render:
            second = self.execute()
            self.assertEqual(render.call_count, 1)
        self.assertEqual(first.args[9].digest, second.args[9].digest)
        with patch.object(disk_cache, 'MAX_BYTES', 0):
            disk_cache.save('frames', 'a', first.args[4], first.args[9])
        self.assertEqual(list(Path(self.temp_cache.name).glob('*.zip')), [])

    def test_bounded_buffers_evict_least_recently_used(self):
        cache = BoundedBufferCache(max_bytes=6)
        cache['a'] = (b'12', b'3')
        cache['b'] = (b'45', b'6')
        cache.get('a')
        cache['c'] = (b'78', b'9')
        self.assertIsNone(cache.get('b'))
        self.assertEqual(cache.get('a'), (b'12', b'3'))
        self.assertEqual(cache.get('c'), (b'78', b'9'))
        self.assertEqual(cache.size, 6)
        cache['too_large'] = (b'1234567', b'')
        self.assertIsNone(cache.get('too_large'))
        self.assertEqual(cache.size, 6)


if __name__ == '__main__':
    unittest.main()
