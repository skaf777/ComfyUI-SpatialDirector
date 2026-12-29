import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from spatial_director.cinematic_keyframes import photo_rows


class PhotoRowsTests(unittest.TestCase):
    def test_interrupted_writer_resumes_with_selected_token_budget(self):
        skill = ('[AUTONOMOUS_DIRECTOR]d[/AUTONOMOUS_DIRECTOR]'
                 '[AUTONOMOUS_H3_PROMPTER]w[/AUTONOMOUS_H3_PROMPTER]')
        settings = dict(provider='DeepSeek', base_url='https://api.deepseek.com', model='x',
                        temperature=0, top_p=1, max_tokens=8192, seed=0, timeout=1, thinking='ON')
        catalog = dict(cards=[dict(code='K01', subjects=[])], catalog_hash='a')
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
                    photo_rows.run(take, {}, catalog, skill, settings, '', raw)
                self.assertEqual(raw['director']['cache'], 'MISS' if budget == 8192 else 'HIT')
                self.assertNotIn('writer', raw)
            self.assertEqual(calls, [('director', 8192), ('writer', 8192), ('writer', 65536)])
            catalog['catalog_hash'] = 'another-scene'
            with self.assertRaisesRegex(ValueError, 'WRITER:'):
                photo_rows.run(take, {}, catalog, skill, settings, '', {})
            self.assertEqual(calls[-2:], [('director', 65536), ('writer', 65536)])

    def test_reports_provider_finish_reason_without_partial_message(self):
        for reason in ('content_filter', 'aborted', 'insufficient_system_resource', None):
            with self.subTest(reason=reason), mock.patch.object(photo_rows.client, '_request_json',
                    return_value={'choices':[{'finish_reason':reason, 'message':{'content':'unfinished'}}]}):
                with self.assertRaisesRegex(ValueError, 'finish_reason=' + (reason or 'missing')):
                    photo_rows.request('https://api.deepseek.com', {'max_tokens':512}, '', 1)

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
        cards = [dict(code=c, subjects=[]) for c in ('K01', 'K02')]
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
            _, data, report = photo_rows.run(dict(duration_s=2), {}, dict(cards=cards, catalog_hash='a'),
                '[AUTONOMOUS_DIRECTOR]d[/AUTONOMOUS_DIRECTOR][AUTONOMOUS_H3_PROMPTER]w[/AUTONOMOUS_H3_PROMPTER]', settings, '', raw, send=send)
            settings['seed'] += 1
            changed = {}
            photo_rows.run(dict(duration_s=2), {}, dict(cards=cards, catalog_hash='a'),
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
