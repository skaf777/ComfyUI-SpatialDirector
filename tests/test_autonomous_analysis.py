import io
import asyncio
import json
import os
import tempfile
import threading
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

    def test_seed_only_changes_reuse_photos_and_catalog(self):
        from spatial_director.cinematic_keyframes import photo_rows
        # Simulate the old format before associating this gallery with its saved seed.
        with mock.patch.object(cache, 'photo_context', side_effect=lambda name, ctx: ctx):
            _, old_catalog, old_hash = self.run_analysis(seed=953, return_catalog=True)
        _, adopted, adopted_hash = self.run_analysis(seed=953, return_catalog=True)
        self.assertEqual(adopted_hash, old_hash)
        report, current, current_hash = self.run_analysis(seed=777, return_catalog=True)
        self.assertEqual(current_hash, old_hash)
        self.assertEqual(current['cards'], old_catalog['cards'])
        self.assertEqual(adopted['catalog_hash'], current['catalog_hash'])
        self.assertIn('API requests: 0', report)
        opts = dict(provider='OpenAI Compatible / Local', base_url='http://localhost/v1', model='mock',
                    temperature=.7, top_p=.95, top_k=0, max_tokens=1024, seed=888, thinking='AUTO', timeout=10,
                    image_analysis_size='512 px', image_quality=90, max_request_mb=0)
        ready = photo_rows.ready_catalog(library.copy_manifest_for_runtime('TEST'),
            {'characters': [{'char_id': 'a', 'name': 'A'}]}, [], 'system',
            '[AUTONOMOUS_ANALYSIS]analyze[/AUTONOMOUS_ANALYSIS]', opts)
        self.assertEqual(ready['catalog_hash'], old_catalog['catalog_hash'])
        library.add_images('TEST', [{'filename':'yellow.png', 'data':picture('yellow')}])
        report = self.run_analysis(seed=888)
        self.assertIn('Visual requests: 1', report)
        self.assertEqual(self.calls[-1]['seed'], 0)
        self.assertEqual(len(self.calls), 4)

    def test_turning_photo_thinking_off_keeps_only_matching_descriptions(self):
        self.run_analysis(thinking='ON')
        saved = cache.read_state('TEST')['cards']
        library.add_images('TEST', [{'filename': 'new.png', 'data': picture('purple')}])
        report = self.run_analysis(thinking='OFF')
        self.assertIn('Cache HIT: 3', report)
        self.assertEqual(len(self.calls), 4)
        self.assertFalse(self.calls[-1]['chat_template_kwargs']['enable_thinking'])
        current = cache.read_state('TEST')['cards']
        for uuid, entry in saved.items():
            self.assertEqual(current[uuid]['key'], entry['key'])
        self.assertIn('Cache HIT: 0', self.run_analysis(thinking='OFF', system_prompt='different system'))
        self.assertEqual(len(self.calls), 8)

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

    def test_photo_rows_builds_resumes_and_reuses_current_gallery_catalog(self):
        from spatial_director.cinematic_keyframes import photo_rows
        from spatial_director.cinematic_keyframes.unified_nodes import SpatialDirectorVisionDirectorV2

        library.add_images('TEST', [{'filename': 'frame.png', 'data': picture((i, 7, 31))}
                                    for i in range(63)])
        packet = '[SCENE LOCK]\nlock\n[TAKE PROMPT]\ntake\n[TAKE PACKET JSON]\n' + json.dumps(
            {'take_id': 'scene', 'duration_s': 2, 'characters': []}) + '\n[/TAKE PACKET JSON]'
        skill = ('[PHOTO_ROWS_V1][AUTONOMOUS_ANALYSIS]analyze[/AUTONOMOUS_ANALYSIS]'
                 '[AUTONOMOUS_DIRECTOR]direct[/AUTONOMOUS_DIRECTOR]'
                 '[AUTONOMOUS_H3_PROMPTER]write[/AUTONOMOUS_H3_PROMPTER]')
        def execute(**options):
            return SpatialDirectorVisionDirectorV2.execute('system', skill, packet, library='TEST',
                autonomous=True, provider='DeepSeek', base_url='https://api.deepseek.com',
                model='mock', **options)

        test_card = library.load_manifest('TEST')['cards'][1]
        fail_once = {a.vision_client.file_data_url(library.image_path('TEST', test_card))}
        def visual_request(url, payload, key, timeout, *, on_request):
            on_request()
            target = payload['messages'][1]['content'][-1]['image_url']['url']
            if target in fail_once:
                fail_once.remove(target)
                self.calls.append(payload)
                raise a.vision_client.VisionClientError('temporary failure')
            return self.chat(url, payload, key, timeout)

        with mock.patch.object(a.vision_client, 'post_chat', side_effect=visual_request), \
             mock.patch.object(photo_rows, 'run', return_value=('prompt', '{"guides":[]}', 'ready')) as direct:
            self.assertIn('temporary failure', execute().args[2])
            self.assertEqual(len(self.calls), 66)
            direct.assert_not_called()
            self.assertTrue(all(payload['thinking'] == {'type': 'disabled'} and 'reasoning_effort' not in payload
                                for payload in self.calls))
            self.assertEqual(execute(image_analysis_thinking='LOW').args[2], 'ready')
            self.assertEqual(len(self.calls), 67)
            retry = self.calls[-1]
            self.assertEqual(retry['thinking'], {'type': 'enabled'})
            self.assertEqual(retry['reasoning_effort'], 'low')
            self.assertEqual(retry['messages'][1]['content'][-1]['image_url']['url'],
                             a.vision_client.file_data_url(library.image_path('TEST', test_card)))
            self.assertEqual(len(direct.call_args.args[2]['cards']), 66)
            with mock.patch.object(a, 'analyze', side_effect=AssertionError('catalog already ready')):
                self.assertEqual(execute(thinking='ON', image_analysis_thinking='LOW').args[2], 'ready')
                self.assertEqual(direct.call_args.args[4]['thinking'], 'ON')
            library.add_images('TEST', [{'filename': 'new.png', 'data': picture('purple')}])
            self.assertEqual(execute().args[2], 'ready')
            self.assertEqual(len(self.calls), 68)
            self.assertEqual(len(direct.call_args.args[2]['cards']), 67)
            self.assertEqual(execute(image_quality=85).args[2], 'ready')
            self.assertEqual(len(self.calls), 68 + 67)
            self.assertEqual(execute(image_analysis_thinking='HIGH', thinking='OFF').args[2], 'ready')
            self.assertEqual(len(self.calls), 68 + 67)
            self.assertEqual(direct.call_args.args[4]['thinking'], 'OFF')

    def test_stronger_effort_retries_exhausted_card_only(self):
        card = library.load_manifest('TEST')['cards'][0]
        target = a.vision_client.file_data_url(library.image_path('TEST', card), '512 px', 90)
        def partial(url, payload, key, timeout):
            last = payload['messages'][1]['content'][-1]
            if last.get('image_url', {}).get('url') == target or last['type'] == 'text':
                self.calls.append(payload)
                return {'choices': [{'message': {'content': '{}'}, 'finish_reason': 'stop'}]}, []
            return self.chat(url, payload, key, timeout)
        self.assertIn('CATALOG INCOMPLETE', self.run_analysis(provider='DeepSeek', thinking='OFF', chat=partial))
        entry = cache.read_state('TEST')['cards'][card['card_id']]
        self.assertEqual((entry['status'], entry['attempts']), ('FAILED', 2))
        self.calls.clear()
        report = self.run_analysis(provider='DeepSeek', thinking='LOW')
        self.assertIn('CATALOG READY', report)
        self.assertIn('Cache HIT: 2', report)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0]['reasoning_effort'], 'low')
        self.assertEqual(self.calls[0]['messages'][1]['content'][-1]['image_url']['url'], target)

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

    def test_deepseek_overlaps_four_requests_and_preserves_gallery_order(self):
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture(c)} for c in ('purple', 'yellow')])
        cards = library.load_manifest('TEST')['cards']
        codes = {a.vision_client.file_data_url(library.image_path('TEST', card), '512 px', 90): card['code']
                 for card in cards}
        first_wave = threading.Barrier(4, timeout=5)
        def chat(url, payload, key, timeout):
            image = payload['messages'][1]['content'][-1]['image_url']['url']
            code = codes[image]
            if code != cards[-1]['code']:
                first_wave.wait()
            return {'choices': [{'message': {'content': json.dumps({**self.doc, 'description': code})},
                                 'finish_reason': 'stop'}]}, []
        report, catalog, _ = self.run_analysis(provider='DeepSeek', chat=chat, return_catalog=True)
        self.assertIn('Visual requests: 5', report)
        self.assertEqual([(c['code'], c['description']) for c in catalog['cards']],
                         [(c['code'], c['code']) for c in cards])

    def test_parallel_stop_drains_inflight_and_reuses_their_answers(self):
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture(c)} for c in ('purple', 'yellow')])
        started = threading.Event()
        release = threading.Event()
        barrier = threading.Barrier(4, action=started.set, timeout=5)
        def chat(*args):
            barrier.wait()
            self.assertTrue(release.wait(5))
            return self.chat(*args)
        def interrupt():
            if started.is_set():
                release.set()
                raise RuntimeError('interrupted')
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            self.run_analysis(provider='DeepSeek', chat=chat, interrupted=interrupt)
        self.assertEqual(len(self.calls), 4)
        report = self.run_analysis(provider='DeepSeek')
        self.assertIn('Cache HIT: 4', report)
        self.assertEqual(len(self.calls), 5)

    def test_rate_limit_stops_scheduling_and_allows_resume(self):
        library.add_images('TEST', [{'filename': 'x.png', 'data': picture(c)} for c in ('purple', 'yellow')])
        def rate_limited(*args):
            self.calls.append(1)
            raise a.vision_client.VisionClientError('HTTP 429', status=429)
        report = self.run_analysis(provider='DeepSeek', chat=rate_limited)
        self.assertLessEqual(len(self.calls), 4)
        self.assertIn('HTTP 429', report)
        self.assertIn('CATALOG INCOMPLETE', report)
        self.assertIn('CATALOG READY', self.run_analysis(provider='DeepSeek'))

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

    def test_group_observations_can_describe_an_unnamed_person(self):
        subject = dict.fromkeys(a.SUBJECT_FIELDS)
        subject.update(identity_evidence=[], occlusions=[], identity_status='UNKNOWN')
        self.doc['subjects'] = [subject, {**subject, 'char_id': 'a', 'identity_status': 'CONFIRMED'}]
        chars = [{'char_id': 'a'}]
        self.doc['relationships'] = [{'participant_ids': [], 'description': 'The two seated figures face each other.'}]
        self.doc['continuity']['props'] = [{'char_id': None, 'description': 'Console by the figure at left.'}]
        self.assertEqual(a.validate(self.doc, chars), self.doc)
        self.doc['relationships'][0]['participant_ids'] = ['the man on the left']
        with self.assertRaisesRegex(ValueError, 'known character IDs'):
            a.validate(self.doc, chars)
        self.doc['relationships'][0]['participant_ids'] = []
        self.doc['subjects'][0] = self.doc['subjects'][1]
        with self.assertRaisesRegex(ValueError, 'participant_ids'):
            a.validate(self.doc, chars)

    def test_recover_original_after_text_repairs_are_exhausted(self):
        def replies(url, payload, key, timeout):
            self.calls.append(payload)
            visual = any(p['type'] == 'image_url' for p in payload['messages'][1]['content'])
            text = json.dumps(self.doc) if visual else '{}'
            return {'choices': [{'message': {'content': text}, 'finish_reason': 'stop'}]}, []
        with mock.patch.object(a, 'parse_response', side_effect=ValueError('previous validator')):
            self.assertIn('CATALOG INCOMPLETE', self.run_analysis(chat=replies))
        report = self.run_analysis(chat=lambda *args: self.fail('unexpected model request'))
        self.assertIn('CATALOG READY', report)
        self.assertIn('API requests: 0', report)

    def test_state_replace_retries_transient_windows_denial(self):
        state = {'library_id': 'TEST', 'phase': 'START', 'cards': {}}
        cache.write_state(state)
        denied = PermissionError('destination in use')
        denied.winerror = 5
        replace = os.replace
        attempts = []
        def busy_once(src, dest):
            attempts.append(src)
            if len(attempts) == 1:
                raise denied
            replace(src, dest)
        with mock.patch.object(os, 'replace', side_effect=busy_once):
            cache.write_state({**state, 'phase': 'UPDATE'})
        self.assertEqual(cache.read_state('TEST')['phase'], 'UPDATE')
        self.assertEqual(attempts[0], attempts[1])

    def test_review_assign_and_retry_only_one_card(self):
        from spatial_director.cinematic_keyframes import card_review, photo_rows, server
        # A duplicate image must keep its own identity assignments.
        library.add_images('TEST', [{'filename': 'duplicate.png', 'data': picture('red')}])
        subject = dict.fromkeys(a.SUBJECT_FIELDS)
        subject.update(identity_evidence=[], occlusions=[], identity_status='UNKNOWN')
        self.doc['subjects'] = [subject, dict(subject)]
        take = {'characters': [{'char_id': 'a', 'name': 'Alice', 'picture': 2}], 'reference_bindings': []}
        opts = dict(provider='DeepSeek', base_url='http://localhost/v1', model='mock',
                    temperature=.7, top_p=.95, top_k=0, max_tokens=1024, seed=0, thinking='OFF', timeout=10,
                    image_analysis_size='512 px', image_quality=90, max_request_mb=0)
        skill = '[AUTONOMOUS_ANALYSIS]analyze[/AUTONOMOUS_ANALYSIS]'
        def ready():
            return photo_rows.ready_catalog(library.copy_manifest_for_runtime('TEST'), take, [], 'system', skill, opts)
        def ui_entry(card):
            res = asyncio.run(server.autonomous_state(SimpleNamespace(query={'library':'TEST'})))
            return json.loads(res.body)['cards'][card['card_id']]
        _, initial, ctx = self.run_analysis(take=take, return_catalog=True, **opts)
        card = initial['cards'][0]
        self.assertEqual(len(self.calls), 3)
        first = ui_entry(card)
        payload = dict(action='assign', library='TEST', context_hash=ctx, card_id=card['card_id'],
                       key=first['key'], source_hash=first['source_hash'], assignments=[{'subject':1,'char_id':'a'}])
        card_review.apply(payload)
        with self.assertRaisesRegex(ValueError, 'changed'):
            card_review.apply(payload)
        self.assertIsNone(ready())
        opts['thinking'] = 'LOW'
        opts['seed'] = 52
        self.run_analysis(take=take, **opts)
        reviewed = ready()
        self.assertNotEqual(reviewed['catalog_hash'], initial['catalog_hash'])
        self.assertEqual(len(self.calls), 3)
        s = reviewed['cards'][0]['subjects'][1]
        self.assertEqual((s['char_id'],s['picture'],s['identity_source']), ('a',2,'user'))
        self.assertIsNone(reviewed['cards'][0]['subjects'][0]['char_id'])
        self.assertIsNone(reviewed['cards'][-1]['subjects'][1]['char_id'])
        card_review.apply({**payload, 'action':'retry', 'key':ui_entry(card)['key'],
                           'context_hash':cache.read_state('TEST')['context_hash']})
        self.assertIsNone(ready())
        self.assertEqual(ui_entry(card)['status'], 'PENDING')
        opts['thinking'] = 'MAX'
        self.run_analysis(take=take, **opts)
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.calls[-1]['reasoning_effort'], 'max')
        self.assertIsNone(ready()['cards'][0]['subjects'][1]['char_id'])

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
