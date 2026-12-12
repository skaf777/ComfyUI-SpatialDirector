"""Autonomous regression tests for the supplied LAB-03 speech contract."""
import json
from decimal import Decimal
from pathlib import Path
import unittest

from scene_fixtures import camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.camera import read_camera
from spatial_director.projection import analyze_scene
from spatial_director.render_context import RenderContext
from spatial_director.speech_events import build_speech_block
from spatial_director.h3_compiler.ir import CompileError, Entity, ShotFacts
from spatial_director.h3_compiler.parse_v4 import _parse_speech_block
from spatial_director.resolved_cinematic_scene import _rcs_speech, _speech_addressees, serialize
from spatial_director.semantic_v2.contract import contract_from_registry, dump_contract, parse_contract
from spatial_director.semantic_v2.extract import build_registry
from spatial_director.semantic_v2.prompt_contract import build_contract_from_sources

REAL = (Path(__file__).parent / 'fixtures' / 'lab03_storyboard_speech_20261212.txt').read_text(encoding='utf-8-sig')
EVENT = json.loads(REAL.split('[SPEECH EVENTS]', 1)[1].split('[/SPEECH EVENTS]', 1)[0])['events'][0]
NAMES = {'irma': 'Irma', 'chara': 'Chara'}
PICTURES = {'irma': 3, 'chara': 2}
ENTITIES = (Entity('irma', 'Irma', 'character', 3, 'P1', 1),
            Entity('chara', 'Chara', 'character', 2, 'P2', 2))
SHOTS = (ShotFacts('s1', Decimal('0'), Decimal('10'), 1, ()),)


def prompt(events, **extra):
    return '[SPEECH EVENTS]\n' + json.dumps({'schema': 'spatialdirector.speech/1', 'events': events, **extra}) + '\n[/SPEECH EVENTS]'


def build(text):
    return build_speech_block(text, NAMES, PICTURES, set(NAMES), take_start_s=Decimal('0'), take_end_s=Decimal('10'))


class SpeechNormalizationTests(unittest.TestCase):
    def test_real_storyboard_both_readers(self):
        data = build(REAL)
        item = data['events'][0]
        self.assertEqual((item['event_id'], item['actor_id'], item['picture'], item['language'], item['text']),
                         ('line_01', 'irma', 3, 'English', 'why are its systems compatible with human biology?'))
        self.assertEqual((Decimal(item['start_s']), Decimal(item['end_s'])), (Decimal('5'), Decimal('8.3')))
        parsed, complete, unresolved = _parse_speech_block(REAL, ENTITIES, SHOTS)
        self.assertEqual((parsed[0].event_id, parsed[0].actor_id, parsed[0].picture, parsed[0].text),
                         ('line_01', 'irma', 3, item['text']))
        self.assertEqual((parsed[0].start_s, parsed[0].end_s), (Decimal('5'), Decimal('8.3')))
        self.assertTrue(complete)
        self.assertEqual(unresolved, ())

    def test_picture_and_time_variants(self):
        for picture in (3, '3', 'Picture 3', '<Picture 3>'):
            for start, end in ((5, 8.3), ('5.0', '8.3')):
                with self.subTest(picture=picture, start=start):
                    event = dict(EVENT, picture=picture, start_s=start, end_s=end)
                    text = prompt([event])
                    self.assertEqual(build(text)['events'][0]['picture'], 3)
                    self.assertEqual(_parse_speech_block(text, ENTITIES, SHOTS)[0][0].end_s, Decimal('8.3'))

    def test_missing_ids_and_multiple_speakers(self):
        a = dict(EVENT); a.pop('event_id')
        b = dict(EVENT, event_id='keep', actor_id='chara', picture='Picture 2', start_s=0, end_s=2, text='Exact second line')
        events = build(prompt([a, b]))['events']
        self.assertEqual([x['event_id'] for x in events], ['speech_01', 'keep'])
        self.assertEqual([(x['actor_id'], x['text']) for x in events], [('irma', EVENT['text']), ('chara', 'Exact second line')])

    def test_invalid_contracts_fail_in_both_paths(self):
        cases = []
        for field in ('actor_id', 'picture', 'language', 'text', 'start_s', 'end_s'):
            item = dict(EVENT); item.pop(field); cases.append(prompt([item]))
        for changes in ({'picture': True}, {'picture': '<Picture 0>'}, {'picture': 'Picture 2'},
                        {'actor_id': 'unknown'}, {'language': ' '}, {'text': ''}, {'start_s': True},
                        {'start_s': 'NaN'}, {'start_s': 9}, {'end_s': 11}):
            cases.append(prompt([dict(EVENT, **changes)]))
        cases += [prompt([EVENT, EVENT]), prompt([dict(EVENT, event_id=None), dict(EVENT, event_id='speech_01')]),
                  prompt([None]), prompt([EVENT], complete='true'), prompt([EVENT], unresolved='x'),
                  prompt([EVENT], complete=True, unresolved=['bad']),
                  '[SPEECH EVENTS]\n{invalid}\n[/SPEECH EVENTS]',
                  prompt([EVENT]) + '\n' + prompt([EVENT])]
        for text in cases:
            with self.subTest(text=text):
                with self.assertRaises(ValueError): build(text)
                with self.assertRaises(CompileError): _parse_speech_block(text, ENTITIES, SHOTS)

    def test_empty_and_incomplete(self):
        self.assertEqual(build(prompt([]))['events'], [])
        self.assertEqual(_parse_speech_block(prompt([]), ENTITIES, SHOTS), ((), True, ()))
        data = build(prompt([], complete=False, unresolved=['not resolved']))
        self.assertFalse(data['complete'])
        self.assertEqual(data['unresolved'], ['not resolved'])

    def test_rcs_uses_normalized_addressee(self):
        from types import SimpleNamespace
        from spatial_director.semantic_v2.facts import EntityRecord, d
        def rec(key, label, pic):
            return EntityRecord(key, label, label, 'character', pic, True, d(0), d(0), d(0), d(1), d(1), d(1), d(0), 'box')
        chars = (rec('irma', 'Irma', 3), rec('chara', 'Chara', 2))
        reg = SimpleNamespace(entities=chars, shots=SHOTS, characters=lambda: chars)
        record = dict(EVENT, addressee='Chara'); record.pop('event_id')
        events, complete, unresolved, data = _rcs_speech(reg, prompt([record]))
        self.assertTrue(complete, unresolved)
        self.assertEqual(events[0].event_id, 'speech_01')
        self.assertEqual(_speech_addressees(data, chars), {'speech_01': 'Chara'})

    def test_analysis_to_semantic_contract_without_nodes(self):
        document = scene(characters=[character('irma', 'Irma', (0, 0, 3), picture='Picture 3'),
                                     character('chara', 'Chara', (1, 0, 3), picture='Picture 2')])
        camera = camera_doc([shot('s1', 0, 10, [keyframe(0, (0, 1.6, 0), (0, 1.2, 3)),
                                                   keyframe(10, (0, 1.6, 0), (0, 1.2, 3))])], 10)
        parsed_camera, extracted_prompt = read_camera(storyboard(camera, REAL))
        analysis = analyze_scene(document, parsed_camera, 10)
        registry = build_registry(analysis, None, None, prompt=extracted_prompt, context=RenderContext(analysis))
        facts = dump_contract(contract_from_registry(registry))
        restored = parse_contract(facts).registry
        self.assertEqual((restored.speech[0].event_id, restored.speech[0].picture, restored.speech[0].text),
                         ('line_01', 3, EVENT['text']))
        self.assertEqual((restored.speech[0].start_s, restored.speech[0].end_s), (Decimal('5'), Decimal('8.3')))
        rcs = serialize(registry, storyboard_text=extracted_prompt, version='2.0').text
        contract, contract_registry, card = build_contract_from_sources(rcs, facts)
        self.assertEqual(contract_registry.speech[0].text, EVENT['text'])
        speech = [item for item in contract.obligations if item.measurement == 'speech_interval']
        self.assertEqual(len(speech), 1)
        self.assertIn(EVENT['text'], speech[0].requirement)
        self.assertIn('5.000', speech[0].requirement)
        self.assertIn('8.300', speech[0].requirement)


if __name__ == '__main__':
    unittest.main()
