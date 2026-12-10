import json
from decimal import Decimal
from pathlib import Path
import unittest

from spatial_director.speech_events import build_speech_block, render_speech_block
from spatial_director.packet import speech_contract, speech_events, storyboard_input
from spatial_director.h3_compiler import parse_v4
from spatial_director.h3_compiler.candidate import candidate
from spatial_director.h3_compiler.dialogue import extract_authored_speech
from spatial_director.h3_compiler.ir import CompileError

ROOT = Path(__file__).parent / 'fixtures' / 'h3'
HEADINGS = ('subject_definitions:', 'summary:', 'retention_analysis:',
            'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')

NAMES = {'irma': 'Irma', 'chara': 'Chara', 'niza': 'Niza', 'tair': 'Tair'}
PICTURES = {'irma': 3, 'chara': 2, 'niza': 1, 'tair': 4}
CHARACTERS = set(NAMES)


def read(name):
    return (ROOT / name).read_text(encoding='utf-8-sig')


def block(events, complete=True, unresolved=()):
    return {
        'schema': 'spatialdirector.speech/1',
        'source': 'test',
        'complete': complete,
        'events': list(events),
        'unresolved': list(unresolved),
    }


def event(event_id, actor_id, picture, language, start, end, text, actor_name=None,
          source_quote=None):
    return {
        'event_id': event_id,
        'actor_id': actor_id,
        'actor_name': actor_name or NAMES.get(actor_id, actor_id),
        'picture': picture,
        'language': language,
        'start_s': start,
        'end_s': end,
        'text': text,
        'source_quote': source_quote or text,
    }


def insert(source, data):
    text = '\n'.join(render_speech_block(data))
    return source.replace('[APPEARANCE AND PERFORMANCE]',
                          text + '\n[APPEARANCE AND PERFORMANCE]', 1)


def d04_irma_event():
    text = ("There's still one question. If this technology belongs to a civilisation "
            "that existed millions of years ago,")
    quote = ('00:01.500–00:08.600: <Picture 3> (Irma) says in English: '
             '"There\'s still one question. If this technology belongs to a civilisation '
             'that existed millions of years ago,"')
    return event('speech_01', 'irma', 3, 'English', '1.500', '8.600', text,
                 source_quote=quote)


CURRENT_SHOT2 = (
    'Shot 2 | 00:00.600–00:03.550 | medium close-up, slightly low height, very slow push | '
    'Framing goal: <Picture 3> — Irma\'s face in a moderate three-quarter angle, mouth fully '
    'visible. Her gloved hands stay folded in front of her, she does not step or turn her body, '
    'and she is the only one speaking. <Picture 3> — Irma says in English: "why are its systems '
    'compatible with human biology?" Speech interval 00:00.600–00:03.300. Her eyes stay fixed '
    'across the table toward <Picture 2> — Chara, who is out of this frame and remains silent.')


CURRENT_SHOT2_3 = (
    'Shot 2 | 00:02.400–00:06.900 | wide diagonal establishing shot from the south-west of '
    'the central workstation, slight low angle, extremely slow lateral drift | Framing goal: '
    'all four figures readable — <Picture 3> — Irma and <Picture 1> — Niza on the south long '
    'side with Irma\'s black gloves folded and Niza\'s hands at her sides, <Picture 2> — Chara '
    'and <Picture 4> — Tair on the north long side, Chara\'s hand on the table edge, Tair\'s '
    'hand on the table edge, all gazes converging on the green-glowing three-sided artefact '
    'inside the transparent containment chamber at the table\'s centre. Irma speaks the exact '
    'line: 00:02.400–00:05.700, <Picture 3> — Irma says in English: "why are its systems '
    'compatible with human biology?" — Irma alone articulates; Chara, Niza and Tair remain '
    'silent with closed mouths. At 00:05.700–00:06.900 the last word settles and the room goes '
    'still.')


class SpeechBlockExtractionTests(unittest.TestCase):
    def test_current_speaks_the_exact_line_before_speaker(self):
        data = build_speech_block(CURRENT_SHOT2_3, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual(len(data['events']), 1)
        item = data['events'][0]
        self.assertEqual((item['actor_id'], item['picture'], item['language']),
                         ('irma', 3, 'English'))
        self.assertEqual((item['start_s'], item['end_s']), ('2.400', '5.700'))
        self.assertEqual(item['text'], 'why are its systems compatible with human biology?')

    def test_current_shot2_3_does_not_use_the_plan_end(self):
        data = build_speech_block(
            CURRENT_SHOT2_3.replace(' Irma speaks the exact line: 00:02.400–00:05.700,', ''),
            NAMES, PICTURES, CHARACTERS)
        self.assertFalse(data['complete'])
        self.assertEqual(data['events'], [])
        self.assertNotIn('6.900', repr(data['events']))

    def test_current_shot2_speech_interval_after_quote(self):
        data = build_speech_block(CURRENT_SHOT2, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual(len(data['events']), 1)
        item = data['events'][0]
        self.assertEqual((item['actor_id'], item['picture'], item['language']),
                         ('irma', 3, 'English'))
        self.assertEqual((item['start_s'], item['end_s']), ('0.600', '3.300'))
        self.assertEqual(item['text'], 'why are its systems compatible with human biology?')

    def test_shot_header_timing_is_not_used_when_speech_interval_is_missing(self):
        line = CURRENT_SHOT2.replace(' Speech interval 00:00.600–00:03.300.', '')
        data = build_speech_block(line, NAMES, PICTURES, CHARACTERS)
        self.assertFalse(data['complete'])
        self.assertEqual(data['events'], [])
        self.assertTrue(any('missing or ambiguous timing' in item for item in data['unresolved']))
        self.assertNotIn('3.550', repr(data['events']))

    def test_speaking_without_says_in_is_not_a_speech_event(self):
        data = build_speech_block(
            'Shot 1 | 00:00.000–00:03.000 | close | She is the only one speaking.',
            NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual(data['events'], [])

    def test_speech_interval_variants(self):
        forms = (
            'Irma says in English: "Line." Speech interval 00:01.000–00:02.000.',
            'Irma says in English: "Line." Speech 00:01.000–00:02.000.',
            'Irma says in English: "Line." Speech interval: 00:01.000–00:02.000.',
            'Irma says in English: "Line." Speech interval 00:01.000 to 00:02.000.',
        )
        for text in forms:
            with self.subTest(text=text):
                data = build_speech_block(text, NAMES, PICTURES, CHARACTERS)
                self.assertTrue(data['complete'])
                self.assertEqual((data['events'][0]['start_s'], data['events'][0]['end_s']),
                                 ('1.000', '2.000'))

    def test_current_adapted_format(self):
        prompt = (
            '[TAKE PROMPT]\n'
            'Shot 2 | 00:00.500–00:04.550 | close | '
            'Irma says in English, from 00:01.000 to 00:04.300: '
            '"why are its systems compatible with human biology?"\n')
        data = build_speech_block(prompt, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual(len(data['events']), 1)
        item = data['events'][0]
        self.assertEqual((item['actor_id'], item['picture'], item['language']),
                         ('irma', 3, 'English'))
        self.assertEqual((item['start_s'], item['end_s']), ('1.000', '4.300'))
        self.assertEqual(item['text'], 'why are its systems compatible with human biology?')

    def test_multiple_speakers_and_languages(self):
        prompt = (
            '[TAKE PROMPT]\n'
            'Shot 1 | 00:00.000–00:03.000 | medium | '
            'Irma says in English, from 00:00.500 to 00:02.000: "First line."\n'
            'Shot 2 | 00:03.000–00:06.000 | close | '
            'Chara says in French, from 00:03.500 to 00:05.000: "Deuxième ligne."\n')
        data = build_speech_block(prompt, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual([(item['actor_id'], item['language'], item['start_s'], item['end_s'])
                          for item in data['events']],
                         [('irma', 'English', '0.500', '2.000'),
                          ('chara', 'French', '3.500', '5.000')])
        self.assertEqual(data['events'][1]['text'], 'Deuxième ligne.')

    def test_silent_scene(self):
        prompt = ('[TAKE PROMPT]\n'
                  'Shot 1 | 00:00.000–00:03.000 | wide | Everyone is silent.\n')
        data = build_speech_block(prompt, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual(data['events'], [])
        self.assertEqual(data['unresolved'], [])

    def test_speech_across_a_cut_keeps_the_full_interval(self):
        prompt = (
            '[TAKE PROMPT]\n'
            'Shot 1 | 00:00.000–00:03.000 | medium | '
            'Irma says in English, from 00:01.000 to 00:05.000: "Across the cut."\n'
            'Shot 2 | 00:03.000–00:06.000 | close | Chara listens.\n')
        data = build_speech_block(prompt, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(data['complete'])
        self.assertEqual((data['events'][0]['start_s'], data['events'][0]['end_s']),
                         ('1.000', '5.000'))

    def test_classic_prefix_suffix_and_between_forms(self):
        d04 = read('D04_semantic_input.txt')
        d04_data = build_speech_block(d04, NAMES, PICTURES, CHARACTERS)
        self.assertTrue(d04_data['complete'])
        self.assertEqual((d04_data['events'][0]['start_s'], d04_data['events'][0]['end_s']),
                         ('1.500', '8.600'))

        c01_data = build_speech_block(read('C01_semantic_input.txt'), NAMES, PICTURES, CHARACTERS)
        self.assertTrue(c01_data['complete'])
        self.assertEqual((c01_data['events'][0]['start_s'], c01_data['events'][0]['end_s']),
                         ('1.500', '6.500'))

        e01_data = build_speech_block(read('E01_semantic_input.txt'), NAMES, PICTURES, CHARACTERS)
        self.assertTrue(e01_data['complete'])
        self.assertEqual((e01_data['events'][0]['start_s'], e01_data['events'][0]['end_s']),
                         ('1.500', '6.100'))

    def test_existing_structured_block_is_preserved(self):
        data = block([event('speech_01', 'irma', 3, 'English', '1.000', '2.000', 'Exact.')])
        data['source'] = 'upstream'
        prompt = '\n'.join(render_speech_block(data)) + (
            '\n[TAKE PROMPT]\nShot 1 | 00:00.000–00:03.000 | close | '
            'Irma says in English, from 00:01.000 to 00:02.000: "Exact."\n')
        result = build_speech_block(prompt, NAMES, PICTURES, CHARACTERS)
        self.assertEqual(result['source'], 'upstream')
        self.assertEqual(result['events'], data['events'])
        self.assertTrue(result['complete'])

    def test_upstream_block_source_quote_is_repaired_from_the_storyboard(self):
        data = block([event('speech_01', 'irma', 3, 'English', '1.000', '2.000', 'Exact.',
                            source_quote='[SPEECH EVENTS]')])
        prompt = '\n'.join(render_speech_block(data)) + (
            '\n[TAKE PROMPT]\nShot 1 | 00:00.000–00:03.000 | close | '
            'Irma says in English, from 00:01.000 to 00:02.000: "Exact."\n')
        result = build_speech_block(prompt, NAMES, PICTURES, CHARACTERS)
        self.assertNotEqual(result['events'][0]['source_quote'], '[SPEECH EVENTS]')
        self.assertIn('Irma says in English', result['events'][0]['source_quote'])

    def test_unrecognized_and_ambiguous_lines_are_marked_incomplete(self):
        for prompt in (
            'Shot 1 | 00:00.000–00:03.000 | Alice says in English without a quote.',
            ('Shot 1 | 00:00.000–00:03.000 | Speech 00:00.500–00:02.000: '
             'Alice says in English, from 00:01.000 to 00:02.500: "Text."'),
        ):
            with self.subTest(prompt=prompt):
                data = build_speech_block(prompt, {'alice': 'Alice'}, {'alice': 1}, {'alice'})
                self.assertFalse(data['complete'])
                self.assertTrue(data['unresolved'])


class StructuredSpeechCompilerTests(unittest.TestCase):
    def test_block_is_authoritative_over_prose(self):
        data = block([event('speech_01', 'irma', 3, 'English', '1.000', '2.000', 'Exact.')])
        facts = parse_v4(insert(read('D04_semantic_input.txt'), data))
        speech = extract_authored_speech(facts)
        self.assertEqual(len(speech), 1)
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.000'), Decimal('2.000')))
        self.assertEqual(speech[0].text, 'Exact.')

    def test_old_package_without_block_uses_prose(self):
        facts = parse_v4(read('D04_semantic_input.txt'))
        self.assertIsNone(facts.speech_events)
        speech = extract_authored_speech(facts)
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.500'), Decimal('8.600')))

    def test_incomplete_block_fails_closed(self):
        data = block([], complete=False, unresolved=['line 9: Alice says in English'])
        facts = parse_v4(insert(read('D04_semantic_input.txt'), data))
        with self.assertRaisesRegex(CompileError, 'structured speech block is incomplete'):
            extract_authored_speech(facts)

    def test_block_validation(self):
        cases = [
            {'schema': 'wrong', 'events': [], 'complete': True, 'unresolved': []},
            block([event('speech_01', 'unknown', 9, 'English', '1.000', '2.000', 'Text.')]),
            block([event('speech_01', 'irma', 2, 'English', '1.000', '2.000', 'Text.')]),
            block([event('speech_01', 'irma', 3, 'English', '9.000', '11.000', 'Text.')]),
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(CompileError):
                parse_v4(insert(read('D04_semantic_input.txt'), data))

    def test_candidate_uses_block_and_keeps_six_sections(self):
        data = block([d04_irma_event()])
        text = insert(read('D04_semantic_input.txt'), data)
        prompt, _ = candidate(text, read('D04_performance.json'))
        self.assertNotIn('[SPEECH EVENTS]', prompt)
        self.assertIn("<d>[English] There's still one question", prompt)
        self.assertIn('At 00:01.500', prompt)
        self.assertEqual([prompt.index(heading) for heading in HEADINGS],
                         sorted(prompt.index(heading) for heading in HEADINGS))

    def test_silent_block_produces_no_dialogue(self):
        performance = json.loads(read('D04_performance.json'))
        performance['dialogue'] = []
        text = insert(read('D04_semantic_input.txt'), block([]))
        prompt, _ = candidate(text, json.dumps(performance, ensure_ascii=False))
        self.assertNotIn('<d>', prompt)
        self.assertNotIn('(S1)', prompt)
        self.assertNotIn("There's still one question", prompt)

    def test_current_speech_interval_event_compiles(self):
        data = block([event('speech_01', 'irma', 3, 'English', '0.600', '3.300',
                            'why are its systems compatible with human biology?',
                            source_quote=d04_irma_event()['source_quote'])])
        text = insert(read('D04_semantic_input.txt'), data)
        performance = json.loads(read('D04_performance.json'))
        performance['dialogue'] = [{
            'actor_id': 'irma', 'start_s': '0.600', 'end_s': '3.300',
            'language': 'English',
            'text': 'why are its systems compatible with human biology?',
            'delivery': '',
            'source_quote': d04_irma_event()['source_quote'],
        }]
        prompt, _ = candidate(text, json.dumps(performance, ensure_ascii=False))
        self.assertNotIn('[SPEECH EVENTS]', prompt)
        self.assertIn('At 00:00.600', prompt)
        self.assertIn('why are its systems compatible with human biology?', prompt)

    def test_multiple_speakers_languages_and_cross_cut(self):
        source = read('D04_semantic_input.txt')
        chara_line = 'Chara says in French, from 00:09.300 to 00:09.800: "Bonjour, Irma."'
        source = source.replace('CAMERA STABILITY:', chara_line + '\n\nCAMERA STABILITY:', 1)
        irma = d04_irma_event()
        irma['start_s'], irma['end_s'] = '1.000', '9.500'
        chara = event('speech_02', 'chara', 2, 'French', '9.300', '9.800',
                      'Bonjour, Irma.', source_quote=chara_line)
        text = insert(source, block([irma, chara]))
        performance = json.loads(read('D04_performance.json'))
        performance['dialogue'] = [
            {'actor_id': 'irma', 'start_s': '1.000', 'end_s': '9.500',
             'language': 'English', 'text': irma['text'], 'delivery': '',
             'source_quote': irma['source_quote']},
            {'actor_id': 'chara', 'start_s': '9.300', 'end_s': '9.800',
             'language': 'French', 'text': 'Bonjour, Irma.', 'delivery': '',
             'source_quote': chara_line},
        ]
        prompt, _ = candidate(text, json.dumps(performance, ensure_ascii=False))
        self.assertNotIn('[SPEECH EVENTS]', prompt)
        self.assertIn('<d>[English]', prompt)
        self.assertIn('<d>[French] Bonjour, Irma.</d>', prompt)
        self.assertIn('(S1)', prompt)
        self.assertIn('(S2)', prompt)
        self.assertIn('continues into this shot', prompt)


class PacketSpeechContractTests(unittest.TestCase):
    def test_take_packet_speech_is_handed_to_the_storyboarder(self):
        take = ('At 0.0 s, Irma waits.\n\n'
                'SPEAKER: <Picture 3> — Irma.\n'
                'DIALOGUE | 0–3.3 s:\n'
                '"why are its systems compatible with human biology?"\n'
                'ADDRESSEE: <Picture 2> — Chara.\n')
        events = speech_events(take)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0]['actor_name'], events[0]['picture'],
                          events[0]['original_start_s'], events[0]['original_end_s']),
                         ('Irma', 3, '0.000', '3.300'))
        contract = speech_contract(take)
        self.assertIn('[SPEECH EVENTS CONTRACT]', contract)
        self.assertIn('must not be copied as the adapted timing', contract)
        self.assertIn('why are its systems compatible with human biology?', contract)
        self.assertIn('[SPEECH EVENTS CONTRACT]', storyboard_input('P', 'B', take))
        self.assertNotIn('[SPEECH EVENTS CONTRACT]', storyboard_input('P', 'B'))

    def test_silent_take_contract_says_empty_events(self):
        contract = speech_contract('No dialogue in this take.')
        self.assertIn('"events": []', contract)


if __name__ == '__main__':
    unittest.main()
