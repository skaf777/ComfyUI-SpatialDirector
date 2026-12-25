import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from spatial_director.cinematic_keyframes import autonomous_analysis, autonomous_director, autonomous_director_contract as contract
from spatial_director.cinematic_keyframes import autonomous_catalog_normalizer as normalizer


def key(name, card, time):
    return {'key_id': name, 'card_id': card, 'time_s': time, 'role': 'START',
            'priority': 'MANDATORY', 'state': '', 'selection_reason': '', 'alternative_cards': []}


def shot(name, start, end, keys, transition):
    return {'shot_id': name, 'start_s': start, 'end_s': end, 'transition_in': transition,
            'shot_size': 'WIDE', 'composition': '', 'primary_subject': None, 'visible_subjects': [],
            'camera': {'angle': '', 'movement': '', 'description': '', 'target_id': None}, 'action': '', 'speech_event_ids': [], 'continuity_start': [],
            'continuity_end': [], 'keyframes': keys,
            'motion_segments': [{'from_key': a['key_id'], 'to_key': b['key_id'],
                                 'subject_motion': '', 'camera_motion': '', 'continuity_risks': []}
                                for a, b in zip(keys, keys[1:])], 'tail_action': ''}


class DirectorContractTest(unittest.TestCase):
    def setUp(self):
        self.take = {'take_id': 't', 'duration_s': 2, 'characters': []}
        self.catalog = {'cards': [{'code': 'K01', 'card_id': '00000000-0000-0000-0000-000000000001', 'image_sha256': 'a' * 64},
                                  {'code': 'K02', 'card_id': '00000000-0000-0000-0000-000000000002', 'image_sha256': 'b' * 64}]}
        self.plan = {'schema': contract.SCHEMA, 'take_id': 't', 'duration_s': 2, 'fps': 24,
                     'status': 'READY_FOR_REVIEW', 'directorial_intent': '', 'speech_events': [],
                     'shots': [shot('S1', 0, 1, [key('F1', 'K02', 0), key('F2', 'K01', .5)], 'START'),
                               shot('S2', 1, 2, [key('F3', 'K02', 1)], 'CUT')],
                     'missing_keyframes': [], 'coverage_warnings': [], 'continuity_warnings': []}

    def test_two_shots_and_multiple_keys(self):
        plan, bindings = contract.validate(self.plan, self.take, self.catalog)
        self.assertEqual([x['card_id'] for x in bindings], ['K02', 'K01', 'K02'])
        self.assertEqual(plan['shots'][0]['motion_segments'][0]['to_key'], 'F2')

    def test_unknown_card_rejected(self):
        self.plan['shots'][0]['keyframes'][0]['card_id'] = 'K99'
        with self.assertRaisesRegex(ValueError, 'unknown card'):
            contract.validate(self.plan, self.take, self.catalog)

    def test_independent_skill_and_normalization(self):
        text = '[AUTONOMOUS_ANALYSIS]analysis[/AUTONOMOUS_ANALYSIS]'
        self.assertEqual(autonomous_analysis.skill_section(text), autonomous_analysis.skill_section(text + '[AUTONOMOUS_DIRECTOR]director[/AUTONOMOUS_DIRECTOR]'))
        self.assertEqual(autonomous_director.skill_section(text + '[AUTONOMOUS_DIRECTOR]director[/AUTONOMOUS_DIRECTOR]'), 'director')
        source = {'cards': [{'code': 'K01', 'subjects': [{'picture': '<Picture 3>'}], 'camera': {'shot_size': 'medium close-up'}}]}
        before = copy.deepcopy(source)
        result = normalizer.normalize_catalog(source)
        self.assertEqual(result[0]['subjects'][0]['picture'], 3)
        self.assertEqual(result[0]['camera']['shot_size'], 'MEDIUM_CLOSE_UP')
        self.assertEqual(source, before)

    def test_analysis_catalog_return_keeps_analysis_context(self):
        analysis = {'schema': autonomous_analysis.SCHEMA, 'description': '', 'subjects': [],
                    'camera': dict.fromkeys(autonomous_analysis.CAMERA_FIELDS),
                    'environment': {k: ([] if k in ('reference_pictures', 'visible_landmarks', 'foreground', 'background', 'visible_objects') else None) for k in autonomous_analysis.ENVIRONMENT_FIELDS},
                    'continuity': {k: [] for k in autonomous_analysis.CONTINUITY_FIELDS},
                    'relationships': [], 'uncertainties': [], 'quality_warnings': []}
        c = self.catalog['cards'][0]
        card = {'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True}
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': [card]}
        args = dict(manifest=manifest, take={'characters': [], 'reference_bindings': []}, images=[],
                    system_prompt='system', provider='DeepSeek', base_url='', model='mock', api_key='',
                    temperature=.7, top_p=.9, top_k=0, max_tokens=1024, seed=0, thinking='AUTO', timeout=10,
                    image_analysis_size='512 px', image_quality=90, max_request_mb=0, return_catalog=True,
                    chat=lambda *args: self.fail('unexpected image request'))
        contexts = []
        def save(name, context, references, cards, statistics):
            contexts.append(context)
            return {'cards': cards}, Path('mock-catalog.json')
        with patch.object(autonomous_analysis.cache, 'read', return_value=(analysis, '')), \
             patch.object(autonomous_analysis.cache, 'read_state', return_value=None), \
             patch.object(autonomous_analysis.cache, 'write_state'), \
             patch.object(autonomous_analysis.library, 'copy_manifest_for_runtime', return_value=manifest), \
             patch.object(autonomous_analysis.library, 'verify_card_file', return_value=(True, '')), \
             patch.object(autonomous_analysis.autonomous_catalog, 'save', side_effect=save):
            for director in ('one', 'two'):
                report, catalog, context = autonomous_analysis.analyze(**args, keyframe_skill=f'[AUTONOMOUS_ANALYSIS]a[/AUTONOMOUS_ANALYSIS][AUTONOMOUS_DIRECTOR]{director}[/AUTONOMOUS_DIRECTOR]')
                self.assertIn('CATALOG READY', report)
                self.assertEqual(len(catalog['cards']), 1)
            self.assertEqual(contexts[0], contexts[1])

    def test_text_request_and_director_cache(self):
        cards = [{'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True} for c in self.catalog['cards']]
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': cards}
        catalog = {**self.catalog, 'catalog_hash': 'hash'}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(self.take) + '\n[/TAKE PACKET JSON]'
        calls = []
        def chat(url, payload, api_key, timeout):
            calls.append(payload)
            return {'choices': [{'message': {'content': json.dumps(self.plan)}}]}, []
        kwargs = dict(storyboard_input=packet, manifest=manifest, catalog=catalog, context_hash='ctx',
                      skill='director', provider='DeepSeek', base_url='https://example.test/v1', model='mock',
                      api_key='', temperature=.7, top_p=.9, top_k=0, max_tokens=1024, seed=0,
                      thinking='AUTO', timeout=10, max_request_mb=0, chat=chat)
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(autonomous_director.cache, 'root', return_value=Path(tmp)), \
             patch.object(autonomous_director.library, 'copy_manifest_for_runtime', return_value=manifest), \
             patch.object(autonomous_director.library, 'verify_card_file', return_value=(True, '')):
            one = autonomous_director.run(**kwargs)
            two = autonomous_director.run(**kwargs)
            self.assertEqual(one[0], two[0])
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]['messages'][0]['content'], 'director')
            self.assertNotIn('image_url', json.dumps(calls[0]))
            self.assertNotIn('card_uuid', calls[0]['messages'][1]['content'])

    def test_speech_audio_and_cut_coverage(self):
        self.take['characters'] = [{'char_id': 'a'}, {'char_id': 'b'}]
        self.take['audio_references'] = [1]
        self.take['speech_events'] = [{'event_id': 'D1', 'text': 'Original', 'speaker_id': 'a',
                                       'addressee_id': 'b', 'start_s': .5, 'end_s': 1.5,
                                       'audio_reference': 1}]
        event = {**self.take['speech_events'][0], 'lip_sync': False, 'gaze_events': []}
        self.plan['speech_events'] = [event]
        for s in self.plan['shots']:
            s['speech_event_ids'] = ['D1']
        contract.validate(self.plan, self.take, self.catalog)
        self.plan['speech_events'][0]['audio_reference'] = 2
        with self.assertRaisesRegex(ValueError, 'audio_reference'):
            contract.validate(self.plan, self.take, self.catalog)
        self.plan['speech_events'][0]['audio_reference'] = 1
        self.plan['speech_events'][0]['text'] = 'Changed'
        with self.assertRaisesRegex(ValueError, 'authored speech'):
            contract.validate(self.plan, self.take, self.catalog)

    def test_node_stage2b_with_mocked_catalog_and_api(self):
        from spatial_director.cinematic_keyframes import unified_nodes as nodes
        from comfy_execution.graph_utils import ExecutionBlocker
        cards = [{'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True} for c in self.catalog['cards']]
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': cards}
        catalog = {**self.catalog, 'catalog_hash': 'hash'}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(self.take) + '\n[/TAKE PACKET JSON]'
        skill = '[AUTONOMOUS_ANALYSIS]analysis[/AUTONOMOUS_ANALYSIS]\n[AUTONOMOUS_DIRECTOR]director[/AUTONOMOUS_DIRECTOR]'
        def chat(url, payload, api_key, timeout):
            return {'choices': [{'message': {'content': json.dumps(self.plan)}}]}, []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(autonomous_director.cache, 'root', return_value=Path(tmp)), \
             patch.object(nodes, '_runtime_manifest', return_value=manifest), \
             patch.object(nodes.autonomous_analysis, 'analyze', return_value=('CATALOG READY', catalog, 'ctx')), \
             patch.object(autonomous_director.library, 'copy_manifest_for_runtime', return_value=manifest), \
             patch.object(autonomous_director.library, 'verify_card_file', return_value=(True, '')), \
             patch.object(autonomous_director.vision_client, 'post_chat', side_effect=chat):
            out = nodes.SpatialDirectorVisionDirectorV2.execute('analysis-system', skill, packet,
                  library='test', autonomous=True, model='mock')
            self.assertEqual(json.loads(out.args[0])['schema'], contract.SCHEMA)
            self.assertIsInstance(out.args[1], ExecutionBlocker)
            self.assertIn('STAGE 2B', out.args[2])

    def test_bad_reply_repaired_once(self):
        cards = [{'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True} for c in self.catalog['cards']]
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': cards}
        catalog = {**self.catalog, 'catalog_hash': 'hash'}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(self.take) + '\n[/TAKE PACKET JSON]'
        calls = []
        def chat(url, payload, api_key, timeout):
            calls.append(payload)
            return {'choices': [{'message': {'content': '{bad json'}}]}, []
        kwargs = dict(storyboard_input=packet, manifest=manifest, catalog=catalog, context_hash='ctx',
                      skill='director', provider='DeepSeek', base_url='https://example.test/v1', model='mock',
                      api_key='', temperature=.7, top_p=.9, top_k=0, max_tokens=1024, seed=0,
                      thinking='AUTO', timeout=10, max_request_mb=0, chat=chat)
        with tempfile.TemporaryDirectory() as tmp, patch.object(autonomous_director.cache, 'root', return_value=Path(tmp)):
            with self.assertRaises(autonomous_director.InvalidPlan) as error:
                autonomous_director.run(**kwargs)
            self.assertEqual(error.exception.raw, '{bad json')
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(list((Path(tmp) / 'errors').glob('*.json'))), 1)

    def test_missing_schema_diagnostics_and_both_raw_responses(self):
        from spatial_director.cinematic_keyframes import unified_nodes as nodes
        from comfy_execution.graph_utils import ExecutionBlocker
        cards = [{'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True} for c in self.catalog['cards']]
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': cards}
        catalog = {**self.catalog, 'catalog_hash': 'hash'}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(self.take) + '\n[/TAKE PACKET JSON]'
        first = copy.deepcopy(self.plan)
        del first['schema']
        second = copy.deepcopy(first)
        second['directorial_intent'] = 'repair response'
        responses = [json.dumps(first), json.dumps(second)]
        calls = []
        def chat(url, payload, api_key, timeout):
            calls.append(payload)
            return {'choices': [{'message': {'content': responses[len(calls) - 1]}}]}, []
        skill = '[AUTONOMOUS_ANALYSIS]analysis[/AUTONOMOUS_ANALYSIS]\n[AUTONOMOUS_DIRECTOR]director system[/AUTONOMOUS_DIRECTOR]'
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(autonomous_director.cache, 'root', return_value=Path(tmp)), \
             patch.object(nodes, '_runtime_manifest', return_value=manifest), \
             patch.object(nodes.autonomous_analysis, 'analyze', return_value=('CATALOG READY', catalog, 'ctx')), \
             patch.object(autonomous_director.vision_client, 'post_chat', side_effect=chat):
            out = nodes.SpatialDirectorVisionDirectorV2.execute('analysis-system', skill, packet,
                  library='test', autonomous=True, model='mock')
            self.assertIsInstance(out.args[0], ExecutionBlocker)
            self.assertEqual(out.args[3], responses[0])
            self.assertIn('Original response:', out.args[2])
            self.assertIn('Repair response:', out.args[2])
            self.assertIn('root field "schema" is missing', out.args[2])
            self.assertIn('Saved responses:', out.args[2])
            error_file = next((Path(tmp) / 'errors').glob('*.json'))
            saved = json.loads(error_file.read_text(encoding='utf-8'))['result']
            self.assertEqual((saved['raw'], saved['repair']), tuple(responses))
            raw_file = next((Path(tmp) / 'raw').glob('*.json'))
            saved_raw = json.loads(raw_file.read_text(encoding='utf-8'))['result']
            self.assertEqual((saved_raw['response'], saved_raw['repair_response']), tuple(responses))
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]['messages'][0]['content'], 'director system')
            self.assertEqual(calls[1]['messages'][0]['content'], 'director system')
            request = json.loads(calls[0]['messages'][1]['content'])['OUTPUT_CONTRACT']
            self.assertIn('schema', request['required'])
            self.assertEqual(request['response_root_schema'], {'schema': contract.SCHEMA})
            self.assertIn('root MUST contain', request['response_format'])
            self.assertIn('root field "schema" is missing', calls[1]['messages'][1]['content'])
            self.assertIn(contract.SCHEMA, calls[1]['messages'][1]['content'])

    def test_schema_is_required_and_does_not_replace_content_validation(self):
        for value in (None, 'wrong/version'):
            plan = copy.deepcopy(self.plan)
            if value is None:
                del plan['schema']
            else:
                plan['schema'] = value
            with self.assertRaisesRegex(ValueError, 'root field "schema"'):
                contract.validate(plan, self.take, self.catalog)
        plan = copy.deepcopy(self.plan)
        plan['shots'][0]['keyframes'][0]['card_id'] = 'K99'
        with self.assertRaisesRegex(ValueError, 'unknown card'):
            contract.validate(plan, self.take, self.catalog)

    def test_missing_schema_valid_repair_is_saved_and_validated(self):
        cards = [{'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True} for c in self.catalog['cards']]
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': cards}
        catalog = {**self.catalog, 'catalog_hash': 'hash'}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(self.take) + '\n[/TAKE PACKET JSON]'
        first = copy.deepcopy(self.plan)
        del first['schema']
        responses = [json.dumps(first), json.dumps(self.plan)]
        calls = []
        def chat(url, payload, api_key, timeout):
            calls.append(payload)
            return {'choices': [{'message': {'content': responses[len(calls)-1]}}]}, []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(autonomous_director.cache, 'root', return_value=Path(tmp)), \
             patch.object(autonomous_director.library, 'copy_manifest_for_runtime', return_value=manifest), \
             patch.object(autonomous_director.library, 'verify_card_file', return_value=(True, '')):
            plan, raw, report, _ = autonomous_director.run(storyboard_input=packet, manifest=manifest,
                catalog=catalog, context_hash='ctx', skill='director', provider='DeepSeek',
                base_url='https://example.test/v1', model='mock', api_key='', temperature=.7,
                top_p=.9, top_k=0, max_tokens=1024, seed=0, thinking='AUTO', timeout=10,
                max_request_mb=0, chat=chat)
            self.assertEqual(plan, self.plan)
            self.assertEqual(raw, responses[0])
            self.assertEqual(len(calls), 2)
            saved = json.loads(next((Path(tmp) / 'raw').glob('*.json')).read_text(encoding='utf-8'))['result']
            self.assertEqual(saved['repair_response'], responses[1])

    def test_changed_gallery_rejects_result(self):
        cards = [{'code': c['code'], 'card_id': c['card_id'], 'sha256': c['image_sha256'], 'enabled': True} for c in self.catalog['cards']]
        manifest = {'library_id': 'test', 'enabled': True, 'present': True, 'cards': cards}
        changed = {**manifest, 'cards': cards[:1]}
        catalog = {**self.catalog, 'catalog_hash': 'hash'}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(self.take) + '\n[/TAKE PACKET JSON]'
        def chat(url, payload, api_key, timeout):
            return {'choices': [{'message': {'content': json.dumps(self.plan)}}]}, []
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(autonomous_director.cache, 'root', return_value=Path(tmp)), \
             patch.object(autonomous_director.library, 'copy_manifest_for_runtime', return_value=changed):
            with self.assertRaisesRegex(autonomous_director.InvalidPlan, 'gallery changed'):
                autonomous_director.run(storyboard_input=packet, manifest=manifest, catalog=catalog,
                    context_hash='ctx', skill='director', provider='DeepSeek', base_url='https://example.test/v1',
                    model='mock', api_key='', temperature=.7, top_p=.9, top_k=0, max_tokens=1024,
                    seed=0, thinking='AUTO', timeout=10, max_request_mb=0, chat=chat)
            self.assertFalse((Path(tmp) / 'plans').exists())

    def test_identity_contradiction_and_uncertainty(self):
        self.take['characters'] = [{'char_id': 'a'}, {'char_id': 'b'}]
        subject = {'char_id': 'b', 'identity_status': 'CONFIRMED', 'face_visible': True}
        self.catalog['cards'][1]['subjects'] = [subject]
        self.plan['shots'][1]['visible_subjects'] = ['a']
        self.plan['shots'][1]['keyframes'][0]['required_subjects'] = ['a']
        with self.assertRaisesRegex(ValueError, 'absent'):
            contract.validate(self.plan, self.take, self.catalog)
        subject['identity_status'] = 'AMBIGUOUS'
        plan, _ = contract.validate(self.plan, self.take, self.catalog)
        self.assertIn('requires visual review', ' '.join(plan['coverage_warnings']))

    def test_explicit_visual_evidence_and_context_filter(self):
        self.take['characters'] = [{'char_id': 'a'}]
        self.catalog['cards'][1]['subjects'] = [{'char_id': 'a', 'identity_status': 'CONFIRMED', 'face_visible': False}]
        self.plan['shots'][1]['keyframes'][0]['subject_requirements'] = [{'subject_id': 'a', 'face_visible': True}]
        with self.assertRaisesRegex(ValueError, 'confirmed face_visible'):
            contract.validate(self.plan, self.take, self.catalog)
        payload = {'take_id': 't', 'duration_s': 2, 'resolved_spatial_scene': {'characters': [{'char_id': 'a', 'name': 'A', 'position': {'x': 7}, 'sync': {'x': 7}}], 'geometry': {'objects': [{'id': 'hidden'}]}}, 'camera_json': {'x': 9}}
        packet = '[TAKE PACKET JSON]\n' + json.dumps(payload) + '\n[/TAKE PACKET JSON]'
        context = autonomous_director.take_context(packet)
        self.assertEqual(context['characters'], [{'char_id': 'a', 'name': 'A'}])
        self.assertEqual(context['objects'], [])
        self.assertNotIn('camera_json', context)
