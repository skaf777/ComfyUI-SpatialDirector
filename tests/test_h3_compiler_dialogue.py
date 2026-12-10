import json
from decimal import Decimal
from pathlib import Path
import unittest
from spatial_director.h3_compiler import CompileError, parse_v4
from spatial_director.h3_compiler.dialogue import extract_authored_speech
from spatial_director.h3_compiler.performance import validate_dialogue

ROOT = Path(__file__).parent / 'fixtures' / 'h3'


class AuthoredDialogueTests(unittest.TestCase):
    def test_real_fixtures_match_exactly(self):
        for name in ('D04', 'C01', 'E01'):
            with self.subTest(name=name):
                facts = parse_v4((ROOT / (name + '_semantic_input.txt')).read_text(encoding='utf-8-sig'))
                raw = json.loads((ROOT / (name + '_performance.json')).read_text(encoding='utf-8-sig'))
                self.assertEqual(len(extract_authored_speech(facts)), 1)
                self.assertEqual(len(validate_dialogue(raw['dialogue'], facts)), 1)

    def test_changed_text_speaker_time_and_omission_are_rejected(self):
        facts = parse_v4((ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig'))
        original = json.loads((ROOT / 'D04_performance.json').read_text(encoding='utf-8-sig'))['dialogue'][0]
        for change in ({'text': 'wrong'}, {'actor_id': 'chara'}, {'end_s': '8.601'}):
            with self.subTest(change=change), self.assertRaises(CompileError):
                validate_dialogue([dict(original, **change)], facts)
        with self.assertRaises(CompileError):
            validate_dialogue([], facts)

    def test_long_action_between_time_and_speech_keeps_the_authored_timing(self):
        source = (ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig')
        original = '00:01.500–00:08.600: <Picture 3> (Irma) says in English:'
        expanded = ('00:01.500–00:08.600: Irma settles both black-gloved hands on the edge, lifts '
                    'her eyes from the artefact, draws a slow breath and holds the group in a long '
                    'silent pause before she finally <Picture 3> (Irma) says in English:')
        self.assertIn(original, source)
        speech = extract_authored_speech(parse_v4(source.replace(original, expanded)))
        self.assertEqual(len(speech), 1)
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.500'), Decimal('8.600')))

    def test_from_to_phrase_after_a_silent_interval_binds_the_spoken_line(self):
        source = (ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig')
        original = '00:01.500–00:08.600: <Picture 3> (Irma) says in English:'
        replacement = ('From 00:00.500 to 00:01.500 she is silent, breathing steadily, her jaw '
                       'set. At 00:01.500 she begins to speak; from 00:01.500 to 00:08.600 '
                       '<Picture 3> — Irma says in English:')
        self.assertIn(original, source)
        speech = extract_authored_speech(parse_v4(source.replace(original, replacement)))
        self.assertEqual(len(speech), 1)
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.500'), Decimal('8.600')))

    def test_each_speech_uses_its_own_nearest_from_to_clause(self):
        source = (ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig')
        original = '00:01.500–00:08.600: <Picture 3> (Irma) says in English:'
        first = 'from 00:01.500 to 00:08.600 <Picture 3> — Irma says in English:'
        changed = source.replace(original, first)
        marker = '\n\nShot 3 |'
        self.assertIn(marker, changed)
        second = (' <Picture 2> Chara says in English: "Second line." '
                  '(speech 00:08.700–00:09.200).')
        changed = changed.replace(marker, second + marker, 1)
        speech = extract_authored_speech(parse_v4(changed))
        self.assertEqual([(item.actor_id, item.start_s, item.end_s) for item in speech],
                         [('irma', Decimal('1.500'), Decimal('8.600')),
                          ('chara', Decimal('8.700'), Decimal('9.200'))])

    def test_current_adapted_from_to_format_is_supported_by_the_legacy_path(self):
        source = (ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig')
        original = '00:01.500–00:08.600: <Picture 3> (Irma) says in English:'
        replacement = 'Irma says in English, from 00:01.000 to 00:04.300:'
        self.assertIn(original, source)
        speech = extract_authored_speech(parse_v4(source.replace(original, replacement)))
        self.assertEqual(len(speech), 1)
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.000'), Decimal('4.300')))

    def test_missing_speech_timing_still_fails_closed(self):
        source = (ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig')
        original = '00:01.500–00:08.600: <Picture 3> (Irma) says in English:'
        without_timing = '<Picture 3> (Irma) says in English:'
        self.assertIn(original, source)
        with self.assertRaisesRegex(CompileError, 'speech timing for Picture 3 is missing or ambiguous'):
            extract_authored_speech(parse_v4(source.replace(original, without_timing)))
