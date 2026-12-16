"""The final validation gate and its mechanical repair.

The take is built once from the deterministic director fixtures.  Every test
mutates exactly one protected value, so a repair can only be justified by the
canonical packet, never by proximity or approximate text length.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import unittest

from director_fixtures import (Character, ShotSpec, base_spec, build_take,
                               contract_text)
from spatial_director.director_compiler import build_packet, build_semantic_packet
from spatial_director.director_compiler import final_validation as fv


def _characters():
    return [
        Character('niza', 'Niza', 1, 'Niza in a grey jacket.', 'blue',
                  {'parent': 'table', 'side': 'south', 'end': 'west',
                   'end_distance': 0.4, 'edge_distance': 0.3, 'direction': 'north',
                   'facing': 'irma', 'relation': 'along'}),
        Character('irma', 'Irma', 2, 'Irma in a white coat.', 'orange',
                  {'parent': 'table', 'side': 'south', 'end': 'east',
                   'end_distance': 0.6, 'edge_distance': 0.3, 'direction': 'north',
                   'facing': 'niza', 'relation': 'along'}),
    ]


def _speech():
    return [
        {'event_id': 'speech_01', 'actor': 'irma', 'subject': 2, 'picture': 2,
         'label': 'Irma', 'text': 'why are its systems compatible?',
         'start': Decimal('1.0'), 'end': Decimal('3.2'), 'addressee': 'Niza',
         'language': 'English'},
        {'event_id': 'speech_02', 'actor': 'niza', 'subject': 1, 'picture': 1,
         'label': 'Niza', 'text': 'Because the interface is calibrated.',
         'start': Decimal('3.4'), 'end': Decimal('3.9'), 'addressee': 'Irma',
         'language': 'English'},
    ]


def take_packet():
    spec = base_spec(
        characters=_characters(),
        shots=[
            ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'},
                     performance_text='Niza folds her hands.'),
            ShotSpec('shot_02', 1, 48, 95, {'niza': 'visible', 'irma': 'visible'},
                     performance_text='Irma looks up.'),
        ],
        speech=_speech(),
        environment='A plain test room with a <Picture 3> backdrop.',
        environment_pictures=(3,),
        duration_s=Decimal(4),
    )
    registry, rcs = build_take(spec)
    packet, _ = build_packet(rcs, contract_text(registry))
    return packet


GOOD = '''subject_definitions:
<Subject 1> is Niza from <Picture 1>. The blue mannequin in <Video 1> represents this character.
<Subject 2> is Irma from <Picture 2>. The orange mannequin in <Video 1> represents this character.
<Subject 99> Environment, <Picture 3>: A plain test room.
<Video 1> is the frame-aligned structural and camera reference.

summary:
[reference generation] A 4.000-second, two-shot take at 24 fps with Niza and Irma. Hard cuts fall at 00:02.000 s.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - identity and assigned appearance.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - identity and assigned appearance.
<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.

detailed_description:
A static view of a plain test room.
[Shot 1] <Subject 1> Niza stands beside the work table. The camera holds a static shot. At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza: <d>[English] why are its systems compatible?</d>
<scenetrans>
<scenetrans>
[Shot 2] At 00:02.000, the shot cuts to a closer view. The voice of <Subject 2> (S1) Irma continues to 00:03.200. At 00:03.400, <Subject 1> (S2) Niza says to <Subject 2> Irma: <d>[English] Because the interface is calibrated.</d> The line ends at 00:03.900; no further speech follows.

overall_soundscape:
Quiet room tone.

non_diegetic_music:
N/A
'''


class SubjectDefinitionLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures = Path(__file__).parent / 'fixtures'
        cls.raw = (fixtures / 'h3_inline_subjects_capture.txt').read_text(encoding='utf-8')
        cls.spec = json.loads((fixtures / 'h3_inline_subjects_delivery.json').read_text(encoding='utf-8'))
        subjects = tuple(fv.CanonicalSubject(item['entity_id'], item['label'], item['subject'],
                                             item['picture']) for item in cls.spec['proxies'])
        speech = (fv.CanonicalSpeech('shot-58-t2-line-01', 'irma', 'Irma', 3, 3, 'English',
                                     'why are its systems compatible with human biology?',
                                     Decimal('5.000'), Decimal('8.300')),)
        shots = (fv.CanonicalShot('shot_01', 1, Decimal('0'), Decimal('4.500')),
                 fv.CanonicalShot('shot_02', 2, Decimal('4.500'), Decimal('8.333')),
                 fv.CanonicalShot('shot_03', 3, Decimal('8.333'), Decimal('10')))
        cls.context = fv.PromptContext(
            source='semantic_contract', subjects=subjects, speech=speech, shots=shots,
            duration_s=Decimal('10'), video_number=1, environment_subject_number=5,
            environment_pictures=(5, 6, 7, 8, 9), pictures=tuple(range(1, 10)),
            complete=True, delivery_spec_json=json.dumps(cls.spec, ensure_ascii=False))

    def test_real_capture_strict_gate_and_only_whitespace_changes(self):
        self.assertEqual(hashlib.sha256(self.raw.encode()).hexdigest(),
                         'bdb32aed961e597311fe94030439077770011f0c106e6b220a6a4bcc20ed2bd9')
        result, report = fv.finalize_h3_prompt(self.raw, self.context, allow_draft=False)
        self.assertEqual(report.status, fv.UNVERIFIED)
        self.assertFalse(report.has_critical)
        self.assertEqual([x.code for x in report.repairs], ['REFERENCE_DEFINITION_LAYOUT'])
        self.assertEqual(re.sub(r'\s+', '', self.raw), re.sub(r'\s+', '', result))
        original, fixed = fv._document(self.raw), fv._document(result)
        for heading in fv.HEADINGS[1:]:
            self.assertEqual(fv._section_text(original, heading), fv._section_text(fixed, heading))
        for number in range(1, 5):
            self.assertRegex(fv._section_text(fixed, 'subject_definitions'),
                             rf'(?m)^<Subject {number}> ')
        again, second = fv.finalize_h3_prompt(result, self.context, allow_draft=False)
        self.assertEqual(again, result)
        self.assertEqual(second.repairs, ())

    def test_definition_layout_preserves_line_endings_and_inline_mentions(self):
        for separator in ('\n', '\r\n'):
            with self.subTest(separator=repr(separator)):
                body = ('A scene. <Subject 1> Niza, <Picture 1>: One. '
                        '<Subject 2> is Chara from <Picture 2>: Two. '
                        'See <Subject 1> to <Subject 4>.')
                fixed, repairs = fv._repair_subject_definition_layout(self.context, body, separator)
                self.assertIn(separator + '<Subject 1> Niza', fixed)
                self.assertIn(separator + '<Subject 2> is Chara', fixed)
                self.assertIn('See <Subject 1> to <Subject 4>.', fixed)
                self.assertEqual(len(repairs), 1)
                self.assertEqual(fv._repair_subject_definition_layout(self.context, fixed, separator),
                                 (fixed, ()))
                self.assertEqual(re.sub(r'\s+', '', body), re.sub(r'\s+', '', fixed))

    def test_arbitrary_number_of_subjects(self):
        subjects = tuple(fv.CanonicalSubject(str(i), f'Person {i}', i, i) for i in range(1, 13))
        context = fv.PromptContext(source='test', subjects=subjects)
        body = 'Scene. ' + ' '.join(f'<Subject {i}> Person {i}, <Picture {i}>: Text.'
                                   for i in range(1, 13))
        fixed, _ = fv._repair_subject_definition_layout(context, body, '\n')
        for number in range(1, 13):
            self.assertIn(f'\n<Subject {number}> Person {number}, <Picture {number}>:', fixed)

    def test_strict_gate_preserves_crlf(self):
        raw = self.raw.replace('\n', '\r\n')
        result, report = fv.finalize_h3_prompt(raw, self.context, allow_draft=False)
        self.assertEqual(report.status, fv.UNVERIFIED)
        self.assertNotIn('\n', result.replace('\r\n', ''))
        self.assertEqual(re.sub(r'\s+', '', raw), re.sub(r'\s+', '', result))
        for heading in fv.HEADINGS[1:]:
            self.assertEqual(fv._section_text(fv._document(raw), heading),
                             fv._section_text(fv._document(result), heading))

    def test_wrong_picture_name_duplicate_and_missing_are_rejected(self):
        definition = '<Subject 1> Niza, <Picture 1>:'
        # A wrong Picture with a matching name and canonical Subject is a proved
        # identity repair, not a contradiction; the canonical identity normalizer fixes it.
        wrong_picture = self.raw.replace(definition, '<Subject 1> Niza, <Picture 2>:', 1)
        fixed, report = fv.finalize_h3_prompt(wrong_picture, self.context, allow_draft=False)
        self.assertIn('<Subject 1> Niza, <Picture 1>:', fixed)
        self.assertTrue(any(item.code == 'IDENTITY_PICTURE_MISMATCH'
                            for item in report.repairs))
        variants = (
            self.raw.replace(definition, '<Subject 1> Chara, <Picture 1>:', 1),
            self.raw.replace(definition, definition + ' duplicate. ' + definition, 1),
            self.raw.replace(definition, 'Niza:', 1),
        )
        for value in variants:
            with self.subTest(definition=value[value.find('Four people'):value.find('Four people')+250]):
                with self.assertRaises(fv.FinalPromptError):
                    fv.finalize_h3_prompt(value, self.context, allow_draft=False)


class CorrectPromptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = take_packet()

    def test_correct_prompt_passes_unchanged(self):
        report = fv.validate_final_prompt(GOOD, self.packet)
        self.assertEqual(report.status, fv.PASS)
        self.assertEqual(report.findings, ())
        repaired, repairs = fv.repair_final_prompt(GOOD, self.packet)
        self.assertEqual(repaired, GOOD)
        self.assertEqual(repairs, ())
        prompt, gate = fv.finalize_h3_prompt(GOOD, self.packet)
        self.assertEqual(prompt, GOOD)
        self.assertEqual(gate.status, fv.PASS)
        self.assertTrue(all(value == fv.PASS for _, value in gate.checks))

    def test_diagnostics_do_not_touch_the_prompt(self):
        _, gate = fv.finalize_h3_prompt(GOOD, self.packet)
        payload = gate.to_json()
        self.assertEqual(payload['status'], fv.PASS)
        self.assertIn('not a proof', payload['scope'])
        for key in ('schema', 'checks', 'findings', 'repairs', 'unverified'):
            self.assertIn(key, payload)
        self.assertNotIn('f_0001', str(payload))


class SpeechLockTests(unittest.TestCase):
    """The voice identifier belongs to the speaker, never to the listener."""

    @classmethod
    def setUpClass(cls):
        cls.packet = take_packet()

    def test_voice_id_on_the_listener_is_moved_to_the_speaker(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
                           'Irma speaks to <Subject 1> Niza (S1):')
        report = fv.validate_final_prompt(bad, self.packet)
        self.assertEqual(report.status, fv.UNVERIFIED)
        codes = {item.code for item in report.findings}
        self.assertIn('SPEECH_VOICE_ON_LISTENER', codes)
        self.assertIn('SPEECH_MISSING_VOICE_ID', codes)
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:', prompt)
        self.assertNotIn('Niza (S1)', prompt)
        self.assertNotIn('Niza :', prompt)

    def test_speaker_identity_is_protected_after_repair(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
                           'Irma speaks to <Subject 1> Niza (S1):')
        prompt, _ = fv.finalize_h3_prompt(bad, self.packet)
        sentence = prompt.split('<d>')[0]
        self.assertIn('<Subject 2> (S1) Irma', sentence)
        self.assertNotIn('<Subject 1> (S1)', sentence)
        self.assertIn('speaks to <Subject 1> Niza:', sentence)

    def test_repaired_prompt_is_idempotent(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
                           'Irma speaks to <Subject 1> Niza (S1):')
        first, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        second, again = fv.finalize_h3_prompt(first, self.packet)
        self.assertEqual(second, first)
        self.assertEqual(again.repairs, ())
        self.assertEqual(again.status, fv.PASS)

    def test_artistic_text_outside_the_repaired_clause_is_preserved(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
                           'Irma speaks to <Subject 1> Niza (S1):')
        prompt, _ = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(prompt.split('At 00:01.000,')[0],
                         GOOD.split('At 00:01.000,')[0])
        self.assertEqual(prompt.split('</d>')[1].split('<scenetrans>')[0],
                         GOOD.split('</d>')[1].split('<scenetrans>')[0])
        for line in GOOD.splitlines():
            if '<d>' in line or 'Irma speaks' in line:
                continue
            self.assertIn(line, prompt)

    def test_spoken_words_are_restored(self):
        bad = GOOD.replace('why are its systems compatible?',
                           'why are the systems compatible?')
        report = fv.validate_final_prompt(bad, self.packet)
        self.assertIn('SPEECH_RESTORE_TEXT', {item.code for item in report.findings})
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('<d>[English] why are its systems compatible?</d>', prompt)

    def test_language_marker_is_restored(self):
        bad = GOOD.replace('<d>[English] Because the interface is calibrated.</d>',
                           '<d>[German] Because the interface is calibrated.</d>')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('<d>[English] Because the interface is calibrated.</d>', prompt)
        self.assertNotIn('[German]', prompt)

    def test_multiple_speakers_keep_their_own_voice_ids(self):
        prompt, gate = fv.finalize_h3_prompt(GOOD, self.packet)
        self.assertEqual(gate.status, fv.PASS)
        self.assertIn('<Subject 2> (S1) Irma', prompt)
        self.assertIn('<Subject 1> (S2) Niza', prompt)

    def test_repeated_identical_line_is_removed(self):
        bad = GOOD.replace('why are its systems compatible?</d>',
                           'why are its systems compatible?</d> '
                           '<d>[English] why are its systems compatible?</d>')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertEqual(prompt.count('why are its systems compatible?'), 1)

    def test_unauthorized_dialogue_is_blocked(self):
        bad = GOOD.replace('why are its systems compatible?</d>',
                           'why are its systems compatible?</d> '
                           '<d>[English] an invented line</d>')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('no canonical speech event', str(caught.exception))

    def test_line_across_a_cut_requires_scenetrans(self):
        bad = GOOD.replace('<scenetrans>\n<scenetrans>\n', '')
        report = fv.validate_final_prompt(bad, self.packet)
        self.assertIn('SPEECH_SCENETRANS_MISSING',
                      {item.code for item in report.findings})
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_last_line_end_is_stated(self):
        bad = GOOD.replace(' The line ends at 00:03.900; no further speech follows.', '')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('The line ends at 00:03.900; no further speech follows.', prompt)
        again, _ = fv.finalize_h3_prompt(prompt, self.packet)
        self.assertEqual(again, prompt)

    def test_soundscape_must_not_repeat_the_dialogue(self):
        bad = GOOD.replace('Quiet room tone.',
                           'Quiet room tone. Someone says why are its systems compatible?')
        report = fv.validate_final_prompt(bad, self.packet)
        self.assertIn('SPEECH_DUPLICATED_IN_SOUNDSCAPE',
                      {item.code for item in report.findings})
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_speech_start_time_is_restored(self):
        bad = GOOD.replace('At 00:01.000, <Subject 2>', 'At 00:01.500, <Subject 2>')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('At 00:01.000, <Subject 2>', prompt)

    def test_stated_end_time_is_not_read_as_the_start(self):
        prompt = GOOD.replace(
            'At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
            'At 00:01.000, <Subject 2> (S1) Irma begins a continuous English line that ends at '
            '00:03.200:')
        report = fv.validate_final_prompt(prompt, self.packet)
        self.assertEqual(report.status, fv.PASS,
                         [item.detail for item in report.findings])
        output, gate = fv.finalize_h3_prompt(prompt, self.packet)
        self.assertEqual(output, prompt)
        self.assertEqual(gate.status, fv.PASS)
        self.assertEqual(gate.repairs, ())

    def test_from_to_interval_uses_the_start(self):
        prompt = GOOD.replace(
            'At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
            '<Subject 2> (S1) Irma speaks to <Subject 1> Niza in English from 00:01.000 to '
            '00:03.200:')
        report = fv.validate_final_prompt(prompt, self.packet)
        self.assertEqual(report.status, fv.PASS,
                         [item.detail for item in report.findings])
        output, gate = fv.finalize_h3_prompt(prompt, self.packet)
        self.assertEqual(output, prompt)
        self.assertEqual(gate.status, fv.PASS)

    def test_wrong_end_time_is_restored(self):
        prompt = GOOD.replace(
            'At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza: <d>[English] why '
            'are its systems compatible?</d>',
            '<Subject 2> (S1) Irma speaks to <Subject 1> Niza in English from 00:01.500 to '
            '00:03.900: <d>[English] why are its systems compatible?</d>')
        output, gate = fv.finalize_h3_prompt(prompt, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('from 00:01.000 to 00:03.200:', output)
        again, _ = fv.finalize_h3_prompt(output, self.packet)
        self.assertEqual(again, output)

    def test_multiple_start_markers_stay_unverified(self):
        prompt = GOOD.replace(
            'At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
            'At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza in English from '
            '00:01.000 to 00:03.200:')
        report = fv.validate_final_prompt(prompt, self.packet)
        self.assertEqual(report.status, fv.UNVERIFIED)
        output, gate = fv.finalize_h3_prompt(prompt, self.packet)
        self.assertEqual(output, prompt)
        self.assertEqual(gate.repairs, ())

    def test_wrong_start_and_end_outside_tolerance_block(self):
        prompt = GOOD.replace(
            'At 00:01.000, <Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
            '<Subject 2> (S1) Irma speaks to <Subject 1> Niza in English from 00:02.500 to '
            '00:05.000:')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(prompt, self.packet)
        self.assertIn('SPEECH_START_TIME', str(caught.exception))
        self.assertIn('SPEECH_END_TIME', str(caught.exception))

    def test_speech_start_time_beyond_tolerance_is_blocked(self):
        bad = GOOD.replace('At 00:01.000, <Subject 2>', 'At 00:02.500, <Subject 2>')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_unclosed_dialogue_tag_is_blocked(self):
        bad = GOOD.replace('why are its systems compatible?</d>',
                           'why are its systems compatible?')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('dialogue tags', str(caught.exception))

    def test_speaker_picture_contradiction_is_blocked(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks',
                           '<Subject 2> (S1) Irma from <Picture 1> speaks')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('not the resolved <Picture 2>', str(caught.exception))


class AmbiguityTests(unittest.TestCase):
    """Identical lines by different characters are never guessed."""

    @classmethod
    def setUpClass(cls):
        speech = [
            {'event_id': 'speech_01', 'actor': 'irma', 'subject': 2, 'picture': 2,
             'label': 'Irma', 'text': 'Yes.', 'start': Decimal('0.4'),
             'end': Decimal('0.6'), 'addressee': 'Niza', 'language': 'English'},
            {'event_id': 'speech_02', 'actor': 'niza', 'subject': 1, 'picture': 1,
             'label': 'Niza', 'text': 'Yes.', 'start': Decimal('0.8'),
             'end': Decimal('1.0'), 'addressee': 'Irma', 'language': 'English'},
        ]
        spec = base_spec(
            characters=_characters(),
            shots=[ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'},
                            performance_text='A short answer.')],
            speech=speech,
            environment='A plain test room with a <Picture 3> backdrop.',
            environment_pictures=(3,),
            duration_s=Decimal(2),
        )
        registry, rcs = build_take(spec)
        cls.packet, _ = build_packet(rcs, contract_text(registry))
        cls.base = GOOD.split('detailed_description:')[0].replace(
            '4.000-second, two-shot', '2.000-second, one-shot')
        cls.base = cls.base.replace(
            '<Subject 1> (appears in [Shot 1], [Shot 2]):',
            '<Subject 1> (appears in [Shot 1]):').replace(
            '<Subject 2> (appears in [Shot 1], [Shot 2]):',
            '<Subject 2> (appears in [Shot 1]):')
        cls.base = cls.base.replace(
            '[reference generation] A 2.000-second, one-shot take at 24 fps with Niza and Irma. '
            'Hard cuts fall at 00:02.000 s.',
            '[reference generation] A 2.000-second, one-shot take at 24 fps with Niza and Irma.')
        cls.base += (
            'detailed_description:\n'
            'A static view of a plain test room.\n'
            '[Shot 1] <Subject 1> Niza stands beside the work table. {speech}\n\n'
            'overall_soundscape:\nQuiet room tone.\n\n'
            'non_diegetic_music:\nN/A\n')

    def test_identical_lines_are_disambiguated_by_the_named_speaker(self):
        prompt = self.base.format(speech=(
            'At 00:00.400, <Subject 2> (S1) Irma says to <Subject 1> Niza: '
            '<d>[English] Yes.</d> At 00:00.800, <Subject 1> (S2) Niza says to '
            '<Subject 2> Irma: <d>[English] Yes.</d> '
            'The line ends at 00:01.000; no further speech follows.'))
        report = fv.validate_final_prompt(prompt, self.packet)
        self.assertEqual(report.status, fv.PASS, [item.detail for item in report.findings])

    def test_identical_lines_without_a_proved_speaker_are_blocked(self):
        prompt = self.base.format(speech=(
            'Somewhere in the room, <Subject 1> Niza and <Subject 2> Irma exchange: '
            '<d>[English] Yes.</d>'))
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(prompt, self.packet)
        self.assertIn('matches more than one canonical event', str(caught.exception))


class DocumentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = take_packet()

    def test_missing_field_is_blocked(self):
        bad = GOOD.replace('overall_soundscape:\nQuiet room tone.\n\n', '')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('overall_soundscape', str(caught.exception))

    def test_duplicate_field_is_blocked(self):
        bad = GOOD.replace('summary:\n', 'summary:\nA duplicate.\n\nsummary:\n')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_order_is_blocked(self):
        head, rest = GOOD.split('summary:', 1)
        summary, rest = rest.split('retention_analysis:', 1)
        retention, rest = rest.split('detailed_description:', 1)
        detailed, rest = rest.split('overall_soundscape:', 1)
        bad = (head + 'retention_analysis:' + retention + 'summary:' + summary +
               'detailed_description:' + detailed + 'overall_soundscape:' + rest)
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_markdown_wrapper_is_removed(self):
        bad = 'Here is the prompt you asked for.\n```text\n' + GOOD + '```\n'
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertTrue(prompt.startswith('subject_definitions:'))
        self.assertNotIn('```', prompt)
        self.assertNotIn('Here is the prompt', prompt)
        self.assertEqual(fv.finalize_h3_prompt(prompt, self.packet)[0], prompt)

    def test_heading_spelling_is_normalized(self):
        bad = GOOD.replace('subject_definitions:', 'Subject_Definitions:', 1)
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertTrue(prompt.startswith('subject_definitions:'))
        self.assertEqual(fv.validate_final_prompt(prompt, self.packet).status, fv.PASS)

    def test_internal_identifier_is_blocked(self):
        bad = GOOD + 'See f_0001 and R001.\n'
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('internal fact id', str(caught.exception))
        self.assertIn('internal record id', str(caught.exception))

    def test_protected_placeholder_is_blocked(self):
        bad = GOOD.replace('Quiet room tone.', '{{SD:WORLD:LAYOUT}}')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)


class ReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = take_packet()

    def test_unknown_subject_is_blocked(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma', '<Subject 7> (S1) Irma')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('<Subject 7>', str(caught.exception))

    def test_unknown_picture_is_blocked(self):
        bad = GOOD.replace('<Picture 3>', '<Picture 8>')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('<Picture 8>', str(caught.exception))

    def test_picture_limit_is_enforced(self):
        bad = GOOD.replace('<Picture 3>', '<Picture 10>')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_wrong_video_is_blocked(self):
        bad = GOOD.replace('<Video 1>', '<Video 2>')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_subject_picture_contradiction_is_normalized(self):
        bad = GOOD.replace('<Subject 1> is Niza from <Picture 1>',
                           '<Subject 1> is Niza from <Picture 2>')
        prompt, report = fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('<Subject 1> is Niza from <Picture 1>', prompt)
        self.assertTrue(any(item.code == 'IDENTITY_PICTURE_MISMATCH'
                            for item in report.repairs))
        self.assertEqual(fv.finalize_h3_prompt(prompt, self.packet)[0], prompt)

    def test_subject_name_contradiction_is_blocked(self):
        bad = GOOD.replace('<Subject 1> is Niza', '<Subject 1> is Irma')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)


class FormalityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packet = take_packet()

    def test_task_type_prefix_is_restored(self):
        bad = GOOD.replace('[reference generation] ', '')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertTrue(prompt.split('summary:\n')[1].startswith('[reference generation] '))

    def test_unknown_task_type_is_blocked(self):
        bad = GOOD.replace('[reference generation]', '[image to video]')
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('unknown H3 task type', str(caught.exception))

    def test_audio_task_needs_an_audio_reference(self):
        bad = GOOD.replace('[reference generation]', '[reference generation + audio reuse]')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_retention_vocabulary_is_enforced(self):
        bad = GOOD.replace('fully_preserved - identity and assigned appearance',
                           'keep_everything - identity and assigned appearance', 1)
        with self.assertRaises(fv.FinalPromptError) as caught:
            fv.finalize_h3_prompt(bad, self.packet)
        self.assertIn('retention value', str(caught.exception))

    def test_retention_voice_id_is_removed(self):
        bad = GOOD.replace('<Subject 1> (appears in', '<Subject 1> (S2) (appears in')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('<Subject 1> (appears in', prompt)
        self.assertNotIn('(S2) (appears', prompt)

    def test_cut_time_is_restored(self):
        bad = GOOD.replace('[Shot 2] At 00:02.000', '[Shot 2] At 00:02.400')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('[Shot 2] At 00:02.000', prompt)

    def test_cut_time_beyond_tolerance_is_blocked(self):
        bad = GOOD.replace('[Shot 2] At 00:02.000', '[Shot 2] At 00:03.500')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_missing_shot_label_is_blocked(self):
        bad = GOOD.replace('[Shot 2] At 00:02.000, the shot cuts to a closer view.',
                           'The shot cuts to a closer view.')
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt(bad, self.packet)

    def test_first_shot_timecode_is_removed(self):
        bad = GOOD.replace('[Shot 1] <Subject 1> Niza',
                           '[Shot 1] At 00:00.500, <Subject 1> Niza')
        prompt, gate = fv.finalize_h3_prompt(bad, self.packet)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('[Shot 1] <Subject 1> Niza', prompt)
        self.assertNotIn('[Shot 1] At 00:00.500', prompt)


class ContractContextTests(unittest.TestCase):
    """The semantic contract carries the same canonical speech data."""

    @classmethod
    def setUpClass(cls):
        spec = base_spec(
            characters=_characters(),
            shots=[
                ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'},
                         performance_text='Niza folds her hands.'),
                ShotSpec('shot_02', 1, 48, 95, {'niza': 'visible', 'irma': 'visible'},
                         performance_text='Irma looks up.'),
            ],
            speech=_speech(),
            environment='A plain test room with a <Picture 3> backdrop.',
            environment_pictures=(3,),
            duration_s=Decimal(4),
        )
        registry, rcs = build_take(spec)
        cls.contract, _ = build_semantic_packet(rcs, contract_text(registry))
        cls.context = fv.context_from_contract(cls.contract)

    def test_contract_context_is_complete(self):
        self.assertTrue(self.context.complete)
        self.assertEqual([item.subject_number for item in self.context.subjects], [1, 2])
        self.assertEqual(self.context.voice_numbers(), {'irma': 1, 'niza': 2})
        self.assertEqual([item.number for item in self.context.shots], [1, 2])
        self.assertEqual(self.context.video_number, 1)

    def test_contract_validation_matches_the_packet(self):
        report = fv.validate_final_prompt(GOOD, self.context)
        self.assertEqual(report.status, fv.PASS, [item.detail for item in report.findings])
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
                           'Irma speaks to <Subject 1> Niza (S1):')
        prompt, gate = fv.finalize_h3_prompt(bad, self.contract)
        self.assertEqual(gate.status, fv.REPAIRED)
        self.assertIn('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:', prompt)

    def test_determinism_across_runs(self):
        bad = GOOD.replace('<Subject 2> (S1) Irma speaks to <Subject 1> Niza:',
                           'Irma speaks to <Subject 1> Niza (S1):')
        first = fv.finalize_h3_prompt(bad, self.contract)
        second = fv.finalize_h3_prompt(bad, self.contract)
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1].status, second[1].status)


if __name__ == '__main__':
    unittest.main()
