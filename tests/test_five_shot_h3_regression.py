"""Regression on the full latest five-shot LAB-03-style H3 prompt.

The captured prompt and its reconstructed canonical context are a frozen
regression sample: canonical character subjects, real retention_owner lines,
a duplicated quoted spoken line, the misplaced continuation in Shot 4 and the
environment Subject 5 / Pictures 5-9 references.
"""
from __future__ import annotations

from decimal import Decimal as D
import hashlib
import json
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from spatial_director.director_compiler import final_validation as fv
from spatial_director.director_compiler.identity_normalizer import (
    normalize_identities,
    validate_identity_bindings,
)
from spatial_director.director_compiler.speech_assembly import (
    build_speech_plan,
    expand_speech_slots,
    verify_compiled_speech,
)

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / 'fixtures' / 'h3_five_shot_production.json'
DATA = json.loads(FIXTURE.read_text(encoding='utf-8'))


def context():
    v = DATA['context'].copy()
    v['subjects'] = tuple(fv.CanonicalSubject(**item) for item in v['subjects'])
    v['speech'] = tuple(
        fv.CanonicalSpeech(**{**item, 'start_s': D(item['start_s']),
                              'end_s': D(item['end_s'])})
        for item in v['speech'])
    v['shots'] = tuple(
        fv.CanonicalShot(**{**item, 'start_s': D(item['start_s']),
                            'end_s': D(item['end_s'])})
        for item in v['shots'])
    v['duration_s'] = D(v['duration_s'])
    v['pictures'] = tuple(v['pictures'])
    v['environment_pictures'] = tuple(v['environment_pictures'])
    v['labels'] = tuple(tuple(item) for item in v['labels'])
    return fv.PromptContext(**v)


class FiveShotProductionRegression(unittest.TestCase):
    def test_fixture_is_the_captured_prompt(self):
        self.assertEqual(hashlib.sha256(DATA['prompt'].encode()).hexdigest(),
                         DATA['prompt_sha256'])
        self.assertEqual(len(re.findall(r'(?m)^\[Shot [1-5]\]', DATA['prompt'])), 5)

    def test_retention_ownership_is_canonical(self):
        ctx = context()
        normalized, report = normalize_identities(DATA['prompt'], ctx)
        self.assertEqual(report['status'], 'REPAIRED')
        self.assertEqual(report['unresolved'], [])
        expected = {
            'Chara': ('2', '2'),
            'Niza': ('1', '1'),
            'Tair': ('4', '4'),
            'Irma': ('3', '3'),
        }
        for label, (subject, picture) in expected.items():
            self.assertRegex(
                normalized,
                rf'(?m)^<Subject {subject}> \({re.escape(label)}, appears in [^\n]*'
                rf'<Picture {picture}>')
        self.assertNotRegex(normalized, r'<Subject 1> \(Chara,')
        self.assertNotRegex(normalized, r'<Subject 2> \(Niza,')
        self.assertNotRegex(normalized, r'<Subject 3> \(Tair,')
        self.assertNotRegex(normalized, r'<Subject 4> \(Irma,')
        self.assertEqual(validate_identity_bindings(normalized, ctx), ())
        self.assertEqual(normalize_identities(normalized, ctx)[0], normalized)

    def test_full_correction_removes_quote_duplicate_and_fixes_shot4(self):
        ctx = context()
        prompt, gate = fv.finalize_h3_prompt(DATA['prompt'], ctx, correction_mode=True)
        self.assertFalse(gate.has_critical,
                         [f'{item.code}: {item.detail}' for item in gate.findings])
        self.assertNotEqual(gate.status, 'PASS')
        # Canonical retention dictionary: Niza=1, Chara=2, Irma=3, Tair=4.
        for label, subject in (('Niza', 1), ('Chara', 2), ('Irma', 3), ('Tair', 4)):
            self.assertRegex(
                prompt,
                rf'(?m)^<Subject {subject}> \({label}, appears in [^\n]*<Picture {subject}>')
        # One protected line only, inside the dialogue tag; no quoted duplicate.
        phrase = 'why are its systems compatible with human biology?'
        self.assertEqual(prompt.count(phrase), 1)
        self.assertNotIn(f'"{phrase}"', prompt)
        self.assertIn('her lips articulating clearly:', prompt)
        self.assertIn('Her eyes never leave Chara', prompt)
        # Continuation is after the finished opening montage sentence, never
        # between the cut timecode and the first clause.
        self.assertNotIn('[Shot 4] At 00:06.208, The English line continues', prompt)
        shot4 = next(line for line in prompt.splitlines()
                     if line.startswith('[Shot 4]'))
        self.assertTrue(shot4.startswith(
            '[Shot 4] At 00:06.208, hard cut to a tighter frontal portrait of Irma'))
        self.assertRegex(
            shot4,
            r'field of view\. The English line continues in the voice of '
            r'<Subject 3> Irma \(<Picture 3>\) \(S1\) until 00:08\.300\.')
        # All montage cuts, speech timing and environment references survive.
        for marker in ('[Shot 1]', '[Shot 2] At 00:02.417,', '[Shot 3] At 00:04.000,',
                       '[Shot 4] At 00:06.208,', '[Shot 5] At 00:08.583,'):
            self.assertIn(marker, prompt)
        self.assertIn('At 00:05.000, <Subject 3> Irma (<Picture 3>), (S1), begins speaking '
                      'to <Subject 2> Chara (<Picture 2>), ending at 00:08.300:', prompt)
        self.assertEqual(prompt.count('<scenetrans>'), 2)
        self.assertIn('<Subject 5>', prompt)
        self.assertIn('<Picture 5>', prompt)
        self.assertNotIn('REFERENCE_UNKNOWN_SUBJECT',
                         {item.code for item in gate.findings})
        self.assertNotIn('REFERENCE_UNKNOWN_PICTURE',
                         {item.code for item in gate.findings})
        # Repeated correction is byte-identical.
        again, gate2 = fv.finalize_h3_prompt(prompt, ctx, correction_mode=True)
        self.assertEqual(again, prompt)
        self.assertEqual(gate2.repairs, ())

    def test_environment_obligation_parser_keeps_subject5_picture5(self):
        ctx = context()
        self.assertEqual(ctx.environment_subject_number, 5)
        self.assertEqual(ctx.environment_pictures, (5, 6, 7, 8, 9))
        obligations = (
            SimpleNamespace(
                obligation_id='O014', category='REFERENCE_BINDING',
                requirement='Environment: "LAB-03 bioresearch laboratory" is <Subject 5>, '
                            'reference <Picture 5>, <Picture 6>, <Picture 7>, '
                            '<Picture 8> and <Picture 9> and structural video <Video 1>; '
                            'it is not a character and has no proxy body.',
                entity_ids=(), subject_number=None, picture_number=None, shot_id=None),
        )
        contract = SimpleNamespace(obligations=obligations, duration_s='10',
                                   delivery_spec_json='')
        parsed = fv.context_from_contract(contract)
        self.assertEqual(parsed.environment_subject_number, 5)
        self.assertEqual(parsed.environment_pictures, (5, 6, 7, 8, 9))
        self.assertIn(5, parsed.pictures)
        # An unquoted environment label and punctuation variant still recovers
        # only the explicitly named Subject/Pictures.
        unquoted = SimpleNamespace(obligations=(SimpleNamespace(
            obligation_id='O014', category='REFERENCE_BINDING',
            requirement='Environment: LAB-03 bioresearch laboratory is <Subject 5>, '
                        'reference <Picture 5>, <Picture 6>, <Picture 7>, '
                        '<Picture 8> and <Picture 9> and structural video <Video 1>; '
                        'it is not a character.',
            entity_ids=(), subject_number=None, picture_number=None, shot_id=None),),
            duration_s='10', delivery_spec_json='')
        alt = fv.context_from_contract(unquoted)
        self.assertEqual(alt.environment_subject_number, 5)
        self.assertEqual(alt.environment_pictures, (5, 6, 7, 8, 9))
        # An environment record that really omits its binding is not invented.
        missing = SimpleNamespace(obligations=(SimpleNamespace(
            obligation_id='O014', category='REFERENCE_BINDING',
            requirement='Environment: structural video <Video 1>; it is not a character '
                        'and has no proxy body.',
            entity_ids=(), subject_number=None, picture_number=None, shot_id=None),),
            duration_s='10', delivery_spec_json='')
        empty = fv.context_from_contract(missing)
        self.assertIsNone(empty.environment_subject_number)
        self.assertEqual(empty.environment_pictures, ())

    def test_quoted_duplicate_with_missing_slot_is_replaced_in_place(self):
        ctx = context()
        plan = build_speech_plan(ctx)
        event = plan.events[0]
        shot3_start = ctx.shots[2].start_s
        # Draft with no canonical block and no slot, but the exact line quoted in
        # the speech description of its own shot.
        source = ('subject_definitions:\n'
                  '<Subject 1> Niza, <Picture 1>: one.\n'
                  '<Subject 2> Chara, <Picture 2>: two.\n'
                  '<Subject 3> Irma, <Picture 3>: three.\n'
                  '<Subject 4> Tair, <Picture 4>: four.\n'
                  'summary:\n[reference generation] Take.\n'
                  'retention_analysis:\n'
                  '<Subject 1>: fully_preserved.\n'
                  '<Subject 2>: fully_preserved.\n'
                  '<Subject 3>: fully_preserved.\n'
                  '<Subject 4>: fully_preserved.\n'
                  'detailed_description:\n'
                  '[Shot 3] At 00:04.000, Irma articulates clearly: '
                  '"why are its systems compatible with human biology?" '
                  'Her eyes stay on Chara. A separate quoted phrase "keep this" remains.\n'
                  '[Shot 4] At 00:06.208, hard cut to a tighter frontal portrait.\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        assembled, report = expand_speech_slots(source, ctx, plan)
        self.assertEqual(report['failures'], [])
        self.assertEqual(assembled.count(event.text), 1)
        self.assertIn('Irma articulates clearly: ' + event.text, assembled)
        self.assertNotIn('"why are its systems compatible with human biology?"', assembled)
        self.assertIn('A separate quoted phrase "keep this" remains.', assembled)
        self.assertLess(assembled.index(event.text), assembled.index('Her eyes stay on Chara'))

    def test_final_check_flags_protected_line_outside_dialogue_tag(self):
        ctx = context()
        plan = build_speech_plan(ctx)
        event = plan.events[0]
        document = (
            'subject_definitions:\n'
            '<Subject 3> Irma, <Picture 3>: three.\n'
            'summary:\n[reference generation] Take.\n'
            'retention_analysis:\n<Subject 3>: fully_preserved.\n'
            'detailed_description:\n'
            '[Shot 3] At 00:04.000, ' + event.event.text +
            ' At 00:05.000, <Subject 3> Irma (<Picture 3>), (S1), begins speaking to '
            '<Subject 2> Chara (<Picture 2>), ending at 00:08.300: '
            '<d>[English] why are its systems compatible with human biology?</d>\n'
            'overall_soundscape:\nN/A\n'
            'non_diegetic_music:\nN/A')
        verification = verify_compiled_speech(document, ctx, plan)
        self.assertIn('repeated outside a dialogue tag', '\n'.join(verification['failures']))


if __name__ == '__main__':
    unittest.main()
