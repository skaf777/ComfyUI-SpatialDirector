import json
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

try:
    import torch
    import spatial_director.nodes as nodes
    from spatial_director.previs_cache import ResultCache
    from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
    HAVE_COMFY = True
except ModuleNotFoundError:
    HAVE_COMFY = False


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI runtime unavailable')
class RCSNodeTests(unittest.TestCase):
    def setUp(self):
        self.temp_cache = tempfile.TemporaryDirectory()
        self.cache_patch = patch.object(nodes.disk_cache, 'CACHE_DIR', Path(self.temp_cache.name))
        self.cache_patch.start()

    def tearDown(self):
        self.cache_patch.stop()
        self.temp_cache.cleanup()

    def test_new_output_and_cached_inputs_preserve_existing_results(self):
        previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        try:
            sc = scene(characters=[character('solo', 'Solo', (0, 0, 3), picture='Picture 7')])
            cam = camera_doc([shot('one', 0, .125, [keyframe(0, (0, 1.6, 0), (0, 1, 3), 40)])], .125)
            story = storyboard(cam, '[SCENE LOCK]\nA simple interior.\n\n<Picture 7>: Solo. A red jacket.\n\n'
                               '[TAKE PROMPT]\nShot 1 | 00:00.000–00:00.125 | static | Solo smiles.')
            original = '[SCENE LOCK]\nA simple interior.\n\n<Picture 7>: Solo. A red jacket.\n\n[TAKE PROMPT]\n'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                first = nodes.SpatialDirectorRender.execute(story, json.dumps(sc), .125, original_take=original)
                second = nodes.SpatialDirectorRender.execute(story, json.dumps(sc), .125, original_take=original,
                    reference_metadata=json.dumps({'video': {'number': 4}}))
            self.assertEqual(len(first.args), 11)
            self.assertIn('[IDENTITY]', first.args[8])
            self.assertIn('Solo | <Picture 7> | <Subject 1>', first.args[8])
            self.assertIn('Solo smiles', first.args[8])
            self.assertNotIn('<Video 4>', first.args[8])
            self.assertIn('<Video 4>', second.args[8])
            for i in (0, 1, 2, 3, 5, 6):
                self.assertEqual(first.args[i], second.args[i])
            first_facts, second_facts = json.loads(first.args[7]), json.loads(second.args[7])
            self.assertEqual(first_facts['registry'], second_facts['registry'])
            self.assertEqual(first_facts['sha256'], second_facts['sha256'])
            self.assertEqual(second_facts['structured_context']['video']['number'], 4)
            self.assertTrue(torch.equal(first.args[4], second.args[4]))
            self.assertIn('SHOTS', second.args[8])
            without_original = nodes.SpatialDirectorRender.execute(story, json.dumps(sc), .125)
            self.assertIn('Solo smiles', without_original.args[8])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = previous

    def test_speech_contract_passes_from_storyboard_to_audio(self):
        previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        try:
            sc = scene(characters=[character('niza', 'Niza', (0, 0, 3), picture='Picture 1'),
                                   character('chara', 'Chara', (1, 0, 3), picture='Picture 2')])
            cam = camera_doc([shot('one', 0, 1, [keyframe(0, (0, 1.6, 0), (0, 1, 3), 40)])], 1)
            quote = ('It all started with the archaeological discoveries on Mars. '
                     'Some of the samples exhibited rather unusual physical properties.')
            body = ('[TAKE PROMPT]\nShot 1 | 00:00.000–00:01.000 | static | '
                    '<Picture 1> — Niza says in English, 1.500–9.000 s: "' + quote + '"')
            story = storyboard(cam, body)
            event = {'event_id': 'speech_01', 'actor_id': 'niza', 'picture': 1,
                     'language': 'English', 'start_s': '0.12345', 'end_s': '0.98765',
                     'text': quote, 'addressee': 'Chara'}
            contract = {'schema': 'spatialdirector.speech/1', 'events': [event]}
            # The contract is deliberately after CAMERA JSON, as allowed by Render.
            story += '\n[SPEECH EVENTS]\n' + json.dumps(contract) + '\n[/SPEECH EVENTS]'
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                result = nodes.SpatialDirectorRender.execute(story, json.dumps(sc), 1)
            audio = result.args[8].split('[AUDIO]', 1)[1].split('[/AUDIO]', 1)[0]
            self.assertIn('Speaker: Niza', audio)
            self.assertIn('Addressee: Chara', audio)
            self.assertIn('Start: 0.12345 s | End: 0.98765 s | Language: English', audio)
            self.assertIn('Exact dialogue: ' + quote, audio)
            self.assertEqual(1, audio.count('Exact dialogue:'))

            for block, reason in (
                    ('\n[SPEECH EVENTS]\n{bad json}\n[/SPEECH EVENTS]', 'invalid.*SPEECH EVENTS.*JSON'),
                    ('\n[SPEECH EVENTS]\n' + json.dumps({'schema': 'spatialdirector.speech/1',
                                                        'events': [{}]}) + '\n[/SPEECH EVENTS]',
                     'speech event fields: missing')):
                with self.assertRaisesRegex(ValueError, reason):
                    nodes.SpatialDirectorRender.execute(storyboard(cam, body) + block, json.dumps(sc), 1)
            prose = storyboard(cam, '[TAKE PROMPT]\nShot 1 | 00:00.000–00:01.000 | static | '
                               '<Picture 1> — Niza says in English from 00:00.100 to 00:00.800: "Hello."')
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                result = nodes.SpatialDirectorRender.execute(prose, json.dumps(sc), 1)
            audio = result.args[8].split('[AUDIO]', 1)[1].split('[/AUDIO]', 1)[0]
            self.assertIn('Structured speech unavailable or incomplete: unrecognized speech line', audio)
            self.assertNotIn('Exact dialogue:', audio)
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = previous

    def test_registry_only_fallback_keeps_text_when_state_export_fails(self):
        from spatial_director import resolved_cinematic_scene as rcs_module
        previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        try:
            sc = scene(characters=[character('solo', 'Solo', (0, 0, 3), picture='Picture 7')])
            cam = camera_doc([shot('one', 0, .125, [keyframe(0, (0, 1.6, 0), (0, 1, 3), 40)])], .125)
            story = storyboard(cam, '[SCENE LOCK]\nA simple interior.\n\n<Picture 7>: Solo. A red jacket.\n\n'
                               '[TAKE PROMPT]\nShot 1 | 00:00.000–00:00.125 | static | Solo smiles.')
            real = rcs_module.serialize

            def flaky(registry, **kwargs):
                if kwargs.get('analysis') is not None:
                    raise RuntimeError('forced state-shape failure')
                return real(registry, **kwargs)

            with patch('spatial_director.resolved_cinematic_scene.serialize', side_effect=flaky):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    result = nodes.SpatialDirectorRender.execute(story, json.dumps(sc), .125)
            self.assertTrue(result.args[8])
            self.assertIn('[IDENTITY]', result.args[8])
            self.assertIn('Solo | <Picture 7> | <Subject 1>', result.args[8])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = previous

    def test_failed_rcs_export_is_retried_instead_of_cached(self):
        previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        try:
            sc = scene(characters=[character('solo', 'Solo', (0, 0, 3), picture='Picture 7')])
            cam = camera_doc([shot('one', 0, .125, [keyframe(0, (0, 1.6, 0), (0, 1, 3), 40)])], .125)
            story = storyboard(cam, '[SCENE LOCK]\nA simple interior.\n\n<Picture 7>: Solo. A red jacket.\n\n'
                               '[TAKE PROMPT]\nShot 1 | 00:00.000–00:00.125 | static | Solo smiles.')
            original = '[SCENE LOCK]\nA simple interior.\n\n<Picture 7>: Solo. A red jacket.\n\n[TAKE PROMPT]\n'
            with patch('spatial_director.resolved_cinematic_scene.serialize',
                       side_effect=RuntimeError('forced export failure')):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    with self.assertLogs(level='ERROR') as logs, self.assertRaisesRegex(
                            RuntimeError, 'registry-only fallback also failed'):
                        nodes.SpatialDirectorRender.execute(story, json.dumps(sc), .125,
                                                            original_take=original)
            self.assertTrue(any('full-state export failed' in line for line in logs.output))
            self.assertTrue(any('registry-only export failed' in line for line in logs.output))
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', RuntimeWarning)
                recovered = nodes.SpatialDirectorRender.execute(story, json.dumps(sc), .125,
                                                               original_take=original)
            self.assertTrue(recovered.args[8])
            self.assertIn('[IDENTITY]', recovered.args[8])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = previous

    def test_registry_rebuild_fallback_logs_and_exports(self):
        from spatial_director.semantic_v2 import extract
        previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        sc = scene(characters=[character('solo', 'Solo', (0, 0, 3), picture='Picture 1')])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1.5, 3), 50)])], .125)
        real = extract.build_registry
        calls = []

        def fail_first(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                raise ValueError('forced primary registry failure')
            return real(*args, **kwargs)

        try:
            with tempfile.TemporaryDirectory() as folder, patch.object(nodes.disk_cache, 'CACHE_DIR', Path(folder)):
                with patch.object(extract, 'build_registry', side_effect=fail_first), self.assertLogs(level='ERROR') as logs:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', RuntimeWarning)
                        out = nodes.SpatialDirectorRender.execute(storyboard(cam), json.dumps(sc), .125)
            self.assertEqual(len(calls), 2)
            self.assertIn('CONTEXT STATUS: COMPLETE', out.args[8])
            self.assertIn('error', json.loads(out.args[7]))
            self.assertTrue(any('SPATIAL_FACTS_JSON construction failed' in line for line in logs.output))
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = previous

    def test_visible_surface_with_centre_behind_camera_reaches_director(self):
        from spatial_director.director_compiler.nodes import SpatialDirectorDirectorInput
        from spatial_director.semantic_v2.contract import parse_contract
        previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache(), ResultCache(), ResultCache())
        try:
            sc = scene(objects=[box('near', 'Near box', (.6, 0, 3.2), (1, 3, 1))],
                       characters=[character('solo', 'Solo', (0, 0, 0), picture='Picture 1')])
            cam = camera_doc([{'shot_id': 's', 'start_s': 0, 'end_s': .125,
                               'mode': 'subject_relative',
                               'subject': {'char_id': 'solo', 'view': 'frontal'},
                               'keyframes': [{'time_s': 0, 'distance_m': 3,
                                              'vertical_angle_deg': 0, 'fov_y_deg': 50}]}], .125)
            cam['character_actions'] = [{'char_id': 'solo', 'action': 'turn', 'angle_deg': 90,
                                         'start_s': 0, 'end_s': .125}]
            with tempfile.TemporaryDirectory() as folder, patch.object(nodes.disk_cache, 'CACHE_DIR', Path(folder)):
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    out = nodes.SpatialDirectorRender.execute(storyboard(cam), json.dumps(sc), .125)
            parsed = parse_contract(out.args[7])
            depth = next(f.typed_value() for f in parsed.registry.facts
                         if f.subject_id == 'near' and f.predicate.value == 'depth')
            self.assertLess(depth.centre_m, 0)
            self.assertGreater(depth.near_m, 0)
            frames = json.loads(out.args[6])['frames']
            self.assertEqual(frames[0][1:7], frames[-1][1:7])
            self.assertIn('CONTEXT STATUS: COMPLETE', out.args[8])
            self.assertIn('negative is behind the camera plane', out.args[8])
            result = SpatialDirectorDirectorInput.execute(out.args[8], out.args[7], mode='SEMANTIC CONTRACT')
            self.assertTrue(result.args[0])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = previous


if __name__ == '__main__':
    unittest.main()
