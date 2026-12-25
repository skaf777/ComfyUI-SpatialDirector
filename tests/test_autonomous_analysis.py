import io
import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock
from types import SimpleNamespace

from PIL import Image
from spatial_director.cinematic_keyframes import autonomous_analysis as a, autonomous_analysis_cache as cache, autonomous_catalog, library


def picture(color):
    out = io.BytesIO()
    Image.new('RGB', (8, 8), color).save(out, format='PNG')
    return out.getvalue()


class GalleryAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {'SPATIALDIRECTOR_SHOT_LIBRARY_ROOT': self.tmp.name, 'SPATIALDIRECTOR_VISION_DIRECTOR_CACHE_ROOT': self.tmp.name + '/director/cache'})
        self.env.start()
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture(c)} for c in ('red', 'green', 'blue')])
        self.calls = []
        self.doc = {'schema': a.SCHEMA, 'description': 'frame', 'subjects': [],
                    'camera': dict.fromkeys(a.CAMERA_FIELDS),
                    'environment': {key: ([] if key in ('reference_pictures', 'visible_landmarks', 'foreground', 'background', 'visible_objects') else None) for key in a.ENVIRONMENT_FIELDS},
                    'relationships': [], 'continuity': {key: [] for key in a.CONTINUITY_FIELDS},
                    'uncertainties': [], 'quality_warnings': []}

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def chat(self, url, payload, key, timeout):
        self.calls.append(payload)
        return {'choices': [{'message': {'content': json.dumps(self.doc)}, 'finish_reason': 'stop'}]}, []

    def run_analysis(self, **kw):
        args = dict(manifest=library.copy_manifest_for_runtime('TEST'), take={'characters': [{'char_id': 'a', 'name': 'A'}], 'reference_bindings': []}, images=[None]*9, system_prompt='system', keyframe_skill='[AUTONOMOUS_ANALYSIS]analyze[/AUTONOMOUS_ANALYSIS]', provider='OpenAI Compatible / Local', base_url='http://localhost/v1', model='mock', api_key='', temperature=.7, top_p=.95, top_k=0, max_tokens=1024, seed=0, thinking='AUTO', timeout=10, image_analysis_size='512 px', image_quality=90, max_request_mb=0, chat=self.chat)
        args.update(kw)
        return a.analyze(**args)

    def test_cache_add_and_context(self):
        self.assertIn('CATALOG READY', self.run_analysis())
        self.assertEqual(len(self.calls), 3)
        self.run_analysis(take={'characters': [{'char_id': 'a', 'name': 'A'}], 'reference_bindings': [], 'take_prompt': 'changed'})
        self.assertEqual(len(self.calls), 3)
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture('yellow')}])
        self.run_analysis()
        self.assertEqual(len(self.calls), 4)
        self.run_analysis(keyframe_skill='other instructions [AUTONOMOUS_ANALYSIS]analyze[/AUTONOMOUS_ANALYSIS]')
        self.assertEqual(len(self.calls), 4)
        self.run_analysis(keyframe_skill='[AUTONOMOUS_ANALYSIS]changed[/AUTONOMOUS_ANALYSIS]')
        self.assertEqual(len(self.calls), 8)

    def test_reference_slots_and_identities(self):
        subject = dict.fromkeys(a.SUBJECT_FIELDS)
        subject.update(identity_evidence=[], occlusions=[])
        self.doc['subjects'] = [{**subject, 'char_id': 'a', 'identity_status': 'CONFIRMED'}, {**subject, 'char_id': None, 'identity_status': 'AMBIGUOUS'}]
        with mock.patch.object(a.vision_client, 'tensor_data_url', side_effect=lambda image, *args: 'data:' + image), mock.patch.object(a.director_cache, 'strict_tensor_signature', side_effect=lambda image: {'sha256': image}):
            self.run_analysis(images=[None, 'ref2', None, 'ref4'])
            self.run_analysis(images=[None, 'changed', None, 'ref4'])
            self.assertEqual(len(self.calls), 6)
        parts = self.calls[0]['messages'][1]['content']
        self.assertIn('<Picture 4>', [x.get('text') for x in parts])
        self.assertNotIn('<Picture 3>', [x.get('text') for x in parts])
        self.assertIn('Ambiguous identities: 3', self.run_analysis(images=[None]*9))

    def test_corruption_and_bad_json(self):
        self.run_analysis()
        entries = list((cache.root() / 'cards').glob('*.json'))
        entries[0].write_text('{broken', encoding='utf-8')
        self.run_analysis()
        self.assertEqual(len(self.calls), 3)
        def bad(*args):
            return {'choices': [{'message': {'content': '{'}, 'finish_reason': 'stop'}]}, []
        self.assertIn('CATALOG INCOMPLETE', self.run_analysis(model='bad', chat=bad))

    def test_replace_and_delete(self):
        self.run_analysis()
        manifest = library.load_manifest('TEST')
        card = manifest['cards'][0]
        data = picture('purple')
        library.image_path('TEST', card).write_bytes(data)
        card['sha256'] = library.sha256_bytes(data)
        library.save_manifest('TEST', manifest)
        self.run_analysis()
        self.assertEqual(len(self.calls), 4)
        library.delete_cards('TEST', [card['card_id']])
        self.run_analysis()
        self.assertEqual(len(self.calls), 4)

    def test_catalog_integrity_and_contract(self):
        report = self.run_analysis()
        context = next(line.split(': ', 1)[1] for line in report.splitlines() if line.startswith('Analysis context:'))
        catalog = autonomous_catalog.load('TEST', context)
        self.assertEqual(len(catalog['cards']), 3)
        self.assertEqual(catalog['cards'][0]['schema'], a.SCHEMA)
        path = autonomous_catalog.path_for('TEST', context)
        document = json.loads(path.read_text(encoding='utf-8'))
        document['cards'][0]['description'] = 'tampered'
        path.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            autonomous_catalog.load('TEST', context)

    def test_node_blocks_downstream_and_omits_take_text(self):
        from comfy_execution.graph_utils import ExecutionBlocker
        from spatial_director.cinematic_keyframes.unified_nodes import SpatialDirectorVisionDirectorV2
        packet = '[SCENE LOCK]\nSecret lock\n[TAKE PROMPT]\nSecret take\n[TAKE PACKET JSON]\n' + json.dumps({
            'take_id': 'secret-take', 'duration_s': 2, 'characters': [{'char_id': 'a', 'name': 'A'}]}) + '\n[/TAKE PACKET JSON]'
        def fake(url, payload, key, timeout, *, on_request):
            on_request()
            return self.chat(url, payload, key, timeout)
        with mock.patch.object(a.vision_client, 'post_chat', side_effect=fake):
            output = SpatialDirectorVisionDirectorV2.execute('system', '[AUTONOMOUS_ANALYSIS]analyze[/AUTONOMOUS_ANALYSIS]', packet,
                library='TEST', autonomous=True, provider='OpenAI Compatible / Local', model='mock')
        self.assertIsInstance(output.args[0], ExecutionBlocker)
        self.assertIsInstance(output.args[1], ExecutionBlocker)
        self.assertIn('CATALOG READY', output.args[2])
        self.assertNotIn('Secret take', json.dumps(self.calls))
        self.assertNotIn('secret-take', json.dumps(self.calls))

    def test_removed_during_request(self):
        def removed(*args):
            manifest = library.load_manifest('TEST')
            library.delete_cards('TEST', [manifest['cards'][0]['card_id']])
            return self.chat(*args)
        self.assertIn('CATALOG INCOMPLETE', self.run_analysis(chat=removed))

    def test_resume_after_interrupt(self):
        calls = []
        def stop():
            calls.append(1)
            if len(calls) == 4:
                raise RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_analysis(interrupted=stop)
        self.assertEqual(len(self.calls), 2)
        self.run_analysis()
        self.assertEqual(len(self.calls), 4)

    def test_existing_twenty_and_eight_new(self):
        library.delete_cards('TEST', [c['card_id'] for c in library.load_manifest('TEST')['cards']])
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture((i, i * 3, i * 5))} for i in range(20)])
        self.run_analysis()
        saved = {p.name: p.read_bytes() for p in (cache.root() / 'cards').glob('*.json')}
        self.assertEqual(len(saved), 20)
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture((i, i * 3, i * 5))} for i in range(20, 28)])
        self.run_analysis()
        self.assertEqual(len(self.calls), 28)
        self.assertTrue(all((cache.root() / 'cards' / name).read_bytes() == data for name, data in saved.items()))
        self.assertEqual(sum(v['status'] == 'ANALYZED' for v in cache.read_state('TEST')['cards'].values()), 28)

    def test_local_repair_and_text_only_repair(self):
        subject = dict.fromkeys(a.SUBJECT_FIELDS)
        subject.update(identity_evidence=[], occlusions=[])
        self.doc['subjects'] = [{**subject, 'char_id': 'a', 'identity_status': 'CONFIRMED'},
                                {**subject, 'char_id': None, 'identity_status': 'UNKNOWN'}]
        self.doc['continuity']['props'] = [{'owner': 'A', 'description': 'tool'}]
        self.assertIn('Local repairs: 3', self.run_analysis())
        self.assertEqual(len(self.calls), 3)
        broken = json.loads(json.dumps(self.doc))
        broken['continuity']['props'] = [{'description': 'tool'}]
        def repair(url, payload, key, timeout):
            self.calls.append(payload)
            content = payload['messages'][1]['content']
            result = broken if any(x['type'] == 'image_url' for x in content) else self.doc
            return {'choices': [{'message': {'content': json.dumps(result)}, 'finish_reason': 'stop'}]}, []
        self.calls.clear()
        self.assertIn('Text-only repairs: 3', self.run_analysis(model='repair', chat=repair))
        self.assertEqual(len(self.calls), 6)
        self.assertFalse(any(x['type'] == 'image_url' for x in self.calls[1]['messages'][1]['content']))

    def test_raw_failure_retry_limit_and_resume(self):
        def bad(url, payload, key, timeout):
            self.calls.append(payload)
            return {'choices': [{'message': {'content': '{bad'}, 'finish_reason': 'stop'}]}, []
        self.assertIn('CATALOG INCOMPLETE', self.run_analysis(chat=bad))
        self.assertEqual(len(self.calls), 9)
        raw = list((cache.root() / 'raw_failed').glob('*.json'))
        self.assertEqual(len(raw), 3)
        self.assertTrue(all(json.loads(p.read_text(encoding='utf-8'))['original_response'] == '{bad' for p in raw))
        self.run_analysis(chat=bad)
        self.assertEqual(len(self.calls), 9)
        self.assertTrue(all(v['status'] == 'FAILED' and v['attempts'] == 2 for v in cache.read_state('TEST')['cards'].values()))

    def test_interrupted_invalid_response_resumes_without_image(self):
        interrupted = []
        def stop():
            interrupted.append(True)
            if len(interrupted) == 2:
                raise RuntimeError('interrupted')
        def chat(url, payload, key, timeout):
            self.calls.append(payload)
            content = '{bad' if len(self.calls) == 1 else json.dumps(self.doc)
            return {'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]}, []
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_analysis(chat=chat, interrupted=stop)
        self.assertEqual(len(self.calls), 1)
        self.assertIn('CATALOG READY', self.run_analysis(chat=chat))
        self.assertEqual(len(self.calls), 4)
        self.assertTrue(all(part['type'] == 'text' for part in self.calls[1]['messages'][1]['content']))

    def test_picture_and_participant_validation(self):
        subject = dict.fromkeys(a.SUBJECT_FIELDS)
        subject.update(char_id='a', picture=2, identity_status='CONFIRMED', identity_evidence=[], occlusions=[])
        self.doc['subjects'] = [subject]
        chars = [{'char_id': 'a', 'name': 'A'}]
        bindings = [{'char_id': 'a', 'picture': '<Picture 1>'}]
        with self.assertRaisesRegex(ValueError, 'Picture'):
            a.validate(self.doc, chars, bindings)
        subject.update(picture=1, identity_status='AMBIGUOUS')
        with self.assertRaisesRegex(ValueError, 'AMBIGUOUS'):
            a.validate(self.doc, chars, bindings)
        subject.update(identity_status='CONFIRMED')
        self.doc['continuity']['props'] = [{'participant_ids': ['invented']}]
        with self.assertRaisesRegex(ValueError, 'participant_ids'):
            a.validate(self.doc, chars, bindings)

    def test_partial_status_restored_without_catalog(self):
        from spatial_director.cinematic_keyframes import server
        def partial(url, payload, key, timeout):
            self.calls.append(payload)
            text = json.dumps(self.doc) if len(self.calls) == 1 else '{bad'
            return {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}, []
        self.assertIn('CATALOG INCOMPLETE', self.run_analysis(chat=partial))
        state = cache.read_state('TEST')
        self.assertEqual(sum(v['status'] == 'ANALYZED' for v in state['cards'].values()), 1)
        self.assertEqual(sum(v['status'] == 'FAILED' for v in state['cards'].values()), 2)
        response = asyncio.run(server.autonomous_state(SimpleNamespace(query={'library': 'TEST'})))
        status = json.loads(response.body.decode('utf-8'))
        self.assertEqual(sum(v['status'] == 'ANALYZED' for v in status['cards'].values()), 1)
        self.assertEqual(sum(v['status'] == 'FAILED' for v in status['cards'].values()), 2)


if __name__ == '__main__':
    unittest.main()
