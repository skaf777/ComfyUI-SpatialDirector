import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from keyframe_fixtures import PNG
from spatial_director.cinematic_keyframes import photo_rows


class PhotoRowsTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(mock.patch.dict(os.environ, {'SPATIALDIRECTOR_SHOT_LIBRARY_ROOT': root}))
        photo_rows.library.add_images('TEST', [dict(filename=f'{i}.png', data=PNG) for i in range(5)])
        self.manifest = photo_rows.library.copy_manifest_for_runtime('TEST', enabled=True)
        self.cards = [dict(code=c['code'], card_id=c['card_id'], subjects=[], description='View '+c['code'])
                      for c in self.manifest['cards']]

    def test_interrupted_writer_resumes_with_selected_token_budget(self):
        skill = ('[AUTONOMOUS_DIRECTOR]d[/AUTONOMOUS_DIRECTOR]'
                 '[AUTONOMOUS_H3_PROMPTER]w[/AUTONOMOUS_H3_PROMPTER]')
        settings = dict(provider='DeepSeek', base_url='https://api.deepseek.com', model='x',
                        temperature=0, top_p=1, max_tokens=8192, seed=0, timeout=1, thinking='ON')
        catalog = dict(cards=self.cards, catalog_hash='a')
        take = dict(duration_s=2)
        calls = []
        def endpoint(url, *, payload, **kwargs):
            calls.append(('director' if 'tools' in payload else 'writer', payload['max_tokens']))
            if 'tools' in payload:
                args = json.dumps(dict(rows=[dict(shot=1, frame=0, image='K01')]))
                message = dict(tool_calls=[dict(function=dict(name='timeline', arguments=args))])
                return dict(choices=[dict(finish_reason='tool_calls', message=message)])
            return dict(choices=[dict(finish_reason='length', message=dict(content='partial'))],
                        usage=dict(completion_tokens=payload['max_tokens']))
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(photo_rows.cache, 'root', return_value=Path(tmp)/'cache'), \
                mock.patch.object(photo_rows.stage, '_check_gallery'), \
                mock.patch.object(photo_rows.client, '_request_json', side_effect=endpoint):
            for budget in (8192, 65536):
                settings['max_tokens'] = budget
                raw = {}
                with self.assertRaisesRegex(ValueError, rf'WRITER: .*finish_reason=length, MAX TOKENS={budget}, completion_tokens={budget}'):
                    photo_rows.run(take, self.manifest, catalog, skill, settings, '', raw)
                self.assertEqual(raw['director']['cache'], 'MISS' if budget == 8192 else 'HIT')
                self.assertNotIn('writer', raw)
            self.assertEqual(calls, [('director', 8192), ('writer', 8192), ('writer', 65536)])
            catalog['catalog_hash'] = 'another-scene'
            with self.assertRaisesRegex(ValueError, 'WRITER:'):
                photo_rows.run(take, self.manifest, catalog, skill, settings, '', {})
            self.assertEqual(calls[-2:], [('director', 65536), ('writer', 65536)])

    def test_reports_provider_finish_reason_without_partial_message(self):
        for reason in ('content_filter', 'aborted', 'insufficient_system_resource', None):
            with self.subTest(reason=reason), mock.patch.object(photo_rows.client, '_request_json',
                    return_value={'choices':[{'finish_reason':reason, 'message':{'content':'unfinished'}}]}):
                with self.assertRaisesRegex(ValueError, 'finish_reason=' + (reason or 'missing')):
                    photo_rows.request('https://api.deepseek.com', {'max_tokens':512}, '', 1)

    def test_writer_and_h3_follow_the_same_four_positions(self):
        skill = '[AUTONOMOUS_DIRECTOR]d[/AUTONOMOUS_DIRECTOR][AUTONOMOUS_H3_PROMPTER]w[/AUTONOMOUS_H3_PROMPTER]'
        take = dict(take_id='take-5', duration_s=4, take_prompt='A says "Two words" at 2s.')
        settings = dict(provider='DeepSeek', base_url='https://api.deepseek.com', model='x',
                        temperature=0, top_p=1, max_tokens=1024, seed=5, timeout=1)
        rows = [dict(shot=s, frame=f, image=c) for s, f, c in
                [(1, 0, 'K01'), (1, 12, 'K02'), (2, 48, 'K01'), (2, 72, 'K03')]]
        calls = [dict(function=dict(name='timeline', arguments=json.dumps(dict(rows=rows))))]
        sent = []
        def send(url, body, key, timeout):
            if 'tools' in body:
                return dict(tool_calls=calls)
            data = json.loads(body['messages'][1]['content'])
            sent.append(data)
            codes = ' '.join(row['image'] for row in data['timeline'])
            return dict(content='subject_definitions:\n<Subject 1> <Picture 1>\nsummary:\n'+codes+
                        '\nretention_analysis:\na\ndetailed_description:\n[Shot 1] a\n[Shot 2] b'+
                        '\noverall_soundscape:\na\nnon_diegetic_music:\nN/A')
        cache_root = Path(self.enterContext(tempfile.TemporaryDirectory()))/'cache'
        self.enterContext(mock.patch.object(photo_rows.cache, 'root', return_value=cache_root))
        plans = []
        def run(choices=None):
            raw = {}
            _, packet, _ = photo_rows.run(take, self.manifest, dict(cards=self.cards, catalog_hash='a'),
                skill, settings, '', raw, send=send, photo_choices=json.dumps(choices or {}), on_plan=plans.append)
            self.assertEqual(raw['director']['response'], calls)
            return photo_rows.stage.load_autonomous_keyframe_data(packet), (raw['director']['cache'], raw['writer']['cache'])

        base, hits = run()
        self.assertEqual(hits, ('MISS', 'MISS'))
        scope = base['photo_plan']['scope']
        replacement = self.manifest['cards'][2]
        pick = {'2': dict(id=replacement['card_id'], sha256=replacement['sha256'])}
        edited, hits = run({scope:pick})
        self.assertEqual(hits, ('HIT', 'MISS'))
        self.assertEqual(sent[-1]['take'], take)
        self.assertEqual([r['image'] for r in sent[-1]['timeline']], ['K01','K02','K03','K03'])
        self.assertEqual([r['frame'] for r in sent[-1]['timeline']], [0,12,48,72])
        self.assertEqual([r.get('selected_by_user', False) for r in sent[-1]['timeline']], [False,False,True,False])
        self.assertEqual(sent[-1]['photos']['K03']['description'], 'View K03')
        self.assertEqual(set(sent[-1]['photos']), {'K01','K02','K03'})
        packet, editor = photo_rows.photo_overrides.autonomous_packet(edited, '')
        guides = photo_rows.stage.build_autonomous_guide_plans(packet)
        self.assertEqual([(g.shot_id, g.frame_index, g.code) for g in guides],
                         [('S01',0,'K01'), ('S01',12,'K02'), ('S02',48,'K03'), ('S02',72,'K03')])
        self.assertEqual((guides[2].card_id, guides[2].sha256), (replacement['card_id'], replacement['sha256']))
        self.assertEqual(editor['originals'], [g['card_uuid'] for g in base['guides']])
        self.assertEqual([g['role'] for g in base['guides']], [g['role'] for g in edited['guides']])
        self.assertEqual(run({})[0]['prompt'], base['prompt'])
        self.assertEqual(run({'another take':pick})[1], ('HIT','HIT'))
        self.assertEqual(len(sent), 2)

        old_packet = {k:v for k,v in base.items() if k != 'photo_plan'}
        _, old_editor = photo_rows.photo_overrides.autonomous_packet(old_packet, '')
        old_pick = dict(scope=old_editor['scope'], choices=pick)
        # A longer plan can have both a removed slot and a surviving index.
        # Neither replacement belongs on this take, even across two controls.
        longer = [dict(scope='longer', choices={'4':pick['2']}),
                  dict(scope='longer', choices={'0':pick['2']})]
        unchanged, hits = run({'_legacy':longer})
        self.assertEqual(hits, ('HIT','HIT'))
        self.assertEqual(unchanged, base)
        self.assertNotIn('unconfirmed', plans[-1])
        migrated, hits = run({'_legacy':longer + [old_pick]})
        self.assertEqual(hits, ('HIT','HIT'))
        self.assertEqual(plans[-1]['adopted'], pick)
        self.assertEqual(plans[-1]['legacy_scopes'], [old_editor['scope']])
        self.assertEqual(migrated['guides'], edited['guides'])
        with self.assertRaisesRegex(ValueError, 'Previous PHOTO'):
            photo_rows.photo_overrides.autonomous_packet(base, json.dumps(old_pick))
        with self.assertRaisesRegex(ValueError, 'changed or is disabled'):
            run({scope:{'2':dict(id=replacement['card_id'], sha256='stale')}})
        with self.assertRaisesRegex(ValueError, 'no longer belongs'):
            run({scope:{'4':pick['2']}})
        with self.assertRaisesRegex(ValueError, 'Подтвердите фото'):
            run({'_legacy':longer + [dict(scope='unrelated', choices=pick)]})
        self.assertEqual(plans[-1]['unconfirmed'], ['unrelated'])
        self.assertEqual(len(sent), 2)
        settings['seed'] += 1
        seeded, hits = run({'_legacy':[old_pick]})
        self.assertEqual(hits, ('HIT','MISS'))
        self.assertEqual(seeded['guides'], edited['guides'])
        self.assertEqual(run({scope:pick})[1], ('HIT','HIT'))
        take['take_id'] = 'another-take'
        other, _ = run({scope:pick})
        self.assertNotEqual(other['photo_plan']['scope'], scope)
        self.assertEqual(other['guides'], base['guides'])
        edited['photo_plan']['slots'].reverse()
        with self.assertRaisesRegex(ValueError, 'position'):
            photo_rows.photo_overrides.autonomous_packet(edited, '')

    def test_compaction_and_validation(self):
        rows = [dict(shot=s, frame=f, image=c) for s, f, c in [
            (1, 0, 'K15'), (1, 36, 'K15'), (2, 48, 'K16'), (2, 120, 'K16'),
            (3, 132, 'K12'), (3, 180, 'K12'), (4, 192, 'K13'), (4, 239, 'K13')]]
        codes = {'K15', 'K16', 'K12', 'K13'}
        photo_rows.timeline(rows, codes, 10)
        compact, removed = photo_rows.compact_photo_rows(rows)
        self.assertEqual([x['frame'] for x in compact], [0, 48, 132, 192])
        self.assertEqual(len(removed), 4)
        self.assertEqual(len(photo_rows.timeline(compact, codes, 10)['shots']), 4)
        self.assertEqual(len(rows), 8)
        sequence = [dict(shot=s, frame=f, image=c) for s, f, c in
                    [(1, 0, 'K01'), (1, 5, 'K02'), (1, 10, 'K01'), (2, 15, 'K01')]]
        self.assertEqual(photo_rows.compact_photo_rows(sequence), (sequence, []))
        invalid = rows + [dict(shot=4, frame=240, image='K13')]
        with self.assertRaises(ValueError):
            photo_rows.timeline(invalid, codes, 10)

    def test_run_uses_same_compacted_rows_and_preserves_raw(self):
        rows = [dict(shot=s, frame=f, image=c) for s, f, c in
                [(1, 0, 'K01'), (1, 12, 'K01'), (2, 24, 'K02'), (2, 36, 'K02')]]
        calls = [dict(function=dict(name='timeline', arguments=json.dumps(dict(rows=rows))))]
        cards = self.cards
        settings = dict(provider='DeepSeek', base_url='https://api.deepseek.com', model='x',
                        temperature=0, top_p=1, max_tokens=1024, seed=0, timeout=1, thinking='ON')
        prompt = 'subject_definitions:\n<Subject 1> <Picture 1>\nsummary:\na\nretention_analysis:\na\ndetailed_description:\n[Shot 1] a\n[Shot 2] b\noverall_soundscape:\na\nnon_diegetic_music:\na'
        sent = []
        def send(url, body, key, timeout):
            sent.append(body)
            return dict(tool_calls=calls) if len(sent) == 1 else dict(content=prompt)
        raw = {}
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(photo_rows.cache, 'root', return_value=Path(tmp)/'cache'), \
             mock.patch.object(photo_rows.stage, '_check_gallery'), \
             mock.patch.object(photo_rows.stage, 'build_autonomous_keyframe_data', side_effect=lambda doc, *args: json.dumps(doc)):
            _, data, report = photo_rows.run(dict(duration_s=2), self.manifest, dict(cards=cards, catalog_hash='a'),
                '[AUTONOMOUS_DIRECTOR]d[/AUTONOMOUS_DIRECTOR][AUTONOMOUS_H3_PROMPTER]w[/AUTONOMOUS_H3_PROMPTER]', settings, '', raw, send=send)
            settings['seed'] += 1
            changed = {}
            photo_rows.run(dict(duration_s=2), self.manifest, dict(cards=cards, catalog_hash='a'),
                '[AUTONOMOUS_DIRECTOR]d[/AUTONOMOUS_DIRECTOR][AUTONOMOUS_H3_PROMPTER]w[/AUTONOMOUS_H3_PROMPTER]', settings, '', changed, send=send)
            self.assertEqual((changed['director']['cache'], changed['writer']['cache']), ('HIT', 'MISS'))
            self.assertEqual(len(sent), 3)
        writer = json.loads(sent[1]['messages'][1]['content'])
        self.assertEqual(sent[0]['thinking'], {'type': 'disabled'})
        self.assertEqual(sent[1]['thinking'], {'type': 'enabled'})
        self.assertEqual([r['frame'] for r in writer['timeline']], [0, 24])
        self.assertEqual([len(s['keyframes']) for s in json.loads(data)['shots']], [1, 1])
        self.assertEqual(raw['director']['response'], calls)
        self.assertIn('DIRECTOR KEYS: 4\nDUPLICATE KEYS REMOVED: 2\nFINAL KEYS: 2', report)


if __name__ == '__main__':
    unittest.main()
