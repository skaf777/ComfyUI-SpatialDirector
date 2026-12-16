"""Canonical identity normalization regression tests.

The protected contract is the only identity authority.  These tests reproduce
the LAB-03 Subject 3/4 swap, mixed numbering, proxy colour corruption, speech
restoration and the atomic/idempotent correction pipeline.
"""
from __future__ import annotations

from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re
import unittest

from director_fixtures import (Character, ShotSpec, base_spec, build_take, contract_text)
from spatial_director.director_compiler import build_semantic_packet
from spatial_director.director_compiler import final_validation as fv
from spatial_director.director_compiler.identity_normalizer import (
    IdentityNormalizerError,
    build_identity_registry,
    collect_identity_mentions,
    normalize_identities,
    parse_subject_declarations,
    validate_identity_bindings,
)
from spatial_director.director_compiler.speech_assembly import (
    build_speech_plan,
    expand_speech_slots,
    verify_compiled_speech,
)
from spatial_director.director_compiler.speech_ir import deserialize_typed_speech

HERE = Path(__file__).resolve().parent
LAB_DELIVERY = HERE / 'fixtures' / 'h3_inline_subjects_delivery.json'
TRANSPORT = '{"previs":1,"pictures":[1,2,3,4,5],"audio":[]}'


def _proxies():
    return [
        {'entity_id': 'niza', 'label': 'Niza', 'subject': 1, 'picture': 1, 'color': 'green'},
        {'entity_id': 'chara', 'label': 'Chara', 'subject': 2, 'picture': 2, 'color': 'blue'},
        {'entity_id': 'irma', 'label': 'Irma', 'subject': 3, 'picture': 3, 'color': 'orange'},
        {'entity_id': 'tair', 'label': 'Tair', 'subject': 4, 'picture': 4, 'color': 'pink'},
    ]


def _subjects():
    return (
        fv.CanonicalSubject('niza', 'Niza', 1, 1),
        fv.CanonicalSubject('chara', 'Chara', 2, 2),
        fv.CanonicalSubject('irma', 'Irma', 3, 3),
        fv.CanonicalSubject('tair', 'Tair', 4, 4),
    )


def _speech_events():
    return (
        fv.CanonicalSpeech(
            'speech_01', 'irma', 'Irma', 3, 3, 'English',
            'why are its systems compatible with human biology?',
            Decimal('5.000'), Decimal('8.300'),
            addressee_id='chara', addressee_label='Chara', addressee_number=2),
    )


def _context(*, proxies=True, delivery_spec=None, subjects=None, speech=None,
             shots=None, speech_source=fv.SPEECH_SOURCE_IR):
    if delivery_spec is None:
        spec = {'schema': 'spatialdirector.h3_delivery/1'}
        if proxies:
            spec['proxies'] = _proxies()
        delivery_spec = json.dumps(spec)
    return fv.PromptContext(
        source='identity_test',
        subjects=tuple(subjects if subjects is not None else _subjects()),
        speech=tuple(speech if speech is not None else _speech_events()),
        shots=tuple(shots if shots is not None else (
            fv.CanonicalShot('shot_01', 1, Decimal('0'), Decimal('4.500')),
            fv.CanonicalShot('shot_02', 2, Decimal('4.500'), Decimal('10.000')),
        )),
        duration_s=Decimal('10'),
        video_number=1,
        environment_subject_number=5,
        environment_pictures=(5,),
        pictures=(1, 2, 3, 4, 5),
        complete=True,
        delivery_spec_json=delivery_spec,
        speech_source=speech_source,
    )


SWAPPED_FRAGMENT = '''<Subject 3> is Tair from <Picture 4>:
He is the orange proxy in <Video 1>.

<Subject 4> is Irma from <Picture 3>:
She is the pink proxy in <Video 1>.

Tair (<Subject 3>, <Picture 4>, pink proxy)
Irma (<Subject 4>, <Picture 3>, orange proxy)

At 00:05.000, <Subject 3> Irma (<Picture 3>),
(S1), begins speaking to <Subject 2> Chara
(<Picture 2>), ending at 00:08.300:
<d>[English] why are its systems compatible with human biology?</d>'''


def _full_document(definitions=None, retention=None, detailed_extra='', summary=None):
    definitions = definitions if definitions is not None else '''<Subject 1> is Niza from <Picture 1>:
She is the green proxy in <Video 1>.

<Subject 2> is Chara from <Picture 2>:
She is the blue proxy in <Video 1>.

<Subject 3> is Irma from <Picture 3>:
She is the orange proxy in <Video 1>.

<Subject 4> is Tair from <Picture 4>:
He is the pink proxy in <Video 1>.'''
    retention = retention if retention is not None else '''<Subject 1> Niza (<Picture 1>, green proxy in <Video 1>): fully_preserved - assigned identity.
<Subject 2> Chara (<Picture 2>, blue proxy in <Video 1>): fully_preserved - assigned identity.
<Subject 3> Irma (<Picture 3>, orange proxy in <Video 1>): fully_preserved - assigned identity.
<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved - assigned identity.
<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.'''
    summary = summary if summary is not None else (
        '[reference generation] A 10.000-second take with Niza, Chara, Irma and Tair.')
    extra_clause = (' ' + detailed_extra) if detailed_extra.strip() else ''
    return f'''subject_definitions:
{definitions}

summary:
{summary}

retention_analysis:
{retention}

detailed_description:
A static view of the laboratory.
[Shot 1] <Subject 1> Niza stands beside the worktop while <Subject 2> Chara watches.
[Shot 2] At 00:04.500, the camera cuts to a closer view.{extra_clause}
At 00:05.000, <Subject 3> Irma (<Picture 3>), (S1), begins speaking to <Subject 2> Chara (<Picture 2>), ending at 00:08.300: <d>[English] why are its systems compatible with human biology?</d>

overall_soundscape:
Quiet room tone.

non_diegetic_music:
N/A'''


class Lab03RegressionTests(unittest.TestCase):
    def test_lab03_swap_control_full_document(self):
        context = _context()
        source = _full_document(
            definitions='''<Subject 1> is Niza from <Picture 1>:
She is the green proxy in <Video 1>.

<Subject 2> is Chara from <Picture 2>:
She is the blue proxy in <Video 1>.

<Subject 3> is Tair from <Picture 4>:
He is the orange proxy in <Video 1>.

<Subject 4> is Irma from <Picture 3>:
She is the pink proxy in <Video 1>.''',
            retention='''<Subject 1> Niza (<Picture 1>, green proxy in <Video 1>): fully_preserved - assigned identity.
<Subject 2> Chara (<Picture 2>, blue proxy in <Video 1>): fully_preserved - assigned identity.
<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved - assigned identity.
<Subject 3> Irma (<Picture 3>, orange proxy in <Video 1>): fully_preserved - assigned identity.
<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.''',
            detailed_extra='Tair (<Subject 3>, <Picture 4>, pink proxy) '
                           'Irma (<Subject 4>, <Picture 3>, orange proxy).')
        output, report = normalize_identities(source, context)
        self.assertEqual(report['status'], 'REPAIRED')
        self.assertEqual(report['unresolved'], [])
        for line in (
            '<Subject 4> is Tair from <Picture 4>:',
            'He is the pink proxy in <Video 1>.',
            '<Subject 3> is Irma from <Picture 3>:',
            'She is the orange proxy in <Video 1>.',
            'Tair (<Subject 4>, <Picture 4>, pink proxy)',
            'Irma (<Subject 3>, <Picture 3>, orange proxy)',
            '<Subject 3> Irma (<Picture 3>),',
            'begins speaking to <Subject 2> Chara',
            '<d>[English] why are its systems compatible with human biology?</d>',
        ):
            self.assertIn(line, output)
        # Irma is Subject 3 / Picture 3 / orange; Tair is Subject 4 / Picture 4 / pink.
        self.assertNotRegex(output, r'<Subject 3>\s+Tair')
        self.assertNotRegex(output, r'<Subject 4>\s+Irma')
        self.assertNotIn('He is the orange proxy', output)
        self.assertNotIn('She is the pink proxy', output)
        self.assertEqual(output.count('why are its systems compatible with human biology?'), 1)
        # Repairs carry old/new values, section, source and entity.
        repairs = report['repairs']
        self.assertTrue(any(item['entity_id'] == 'tair' and item['field'] == 'subject_number'
                            and item['old'] == 3 and item['new'] == 4 for item in repairs))
        self.assertTrue(any(item['entity_id'] == 'irma' and item['field'] == 'subject_number'
                            and item['old'] == 4 and item['new'] == 3 for item in repairs))
        self.assertTrue(any(item['entity_id'] == 'tair' and item['field'] == 'proxy_color'
                            and item['old'] == 'orange' and item['new'] == 'pink'
                            for item in repairs))
        self.assertTrue(all(item['source'] == 'canonical identity registry' for item in repairs))
        self.assertEqual(validate_identity_bindings(output, context), ())
        # Idempotent second pass.
        again, second = normalize_identities(output, context)
        self.assertEqual(again, output)
        self.assertEqual(second['repairs'], [])
        self.assertEqual(second['unresolved'], [])
        self.assertEqual(second['status'], 'PASS')
        # Montage/geometry prose is untouched.
        self.assertIn('[Shot 2] At 00:04.500, the camera cuts to a closer view.', output)

    def test_required_input_snippet_exact_result(self):
        context = _context()
        output, report = normalize_identities(SWAPPED_FRAGMENT, context)
        for line in (
            '<Subject 4> is Tair from <Picture 4>:',
            'He is the pink proxy in <Video 1>.',
            '<Subject 3> is Irma from <Picture 3>:',
            'She is the orange proxy in <Video 1>.',
            'Tair (<Subject 4>, <Picture 4>, pink proxy)',
            'Irma (<Subject 3>, <Picture 3>, orange proxy)',
        ):
            self.assertIn(line, output)
        self.assertIn(
            'At 00:05.000, <Subject 3> Irma (<Picture 3>),\n'
            '(S1), begins speaking to <Subject 2> Chara\n'
            '(<Picture 2>), ending at 00:08.300:\n'
            '<d>[English] why are its systems compatible with human biology?</d>',
            output)
        self.assertEqual(report['status'], 'REPAIRED')

    def test_actual_lab03_fixture_identity_rows(self):
        data = json.loads(LAB_DELIVERY.read_text(encoding='utf-8'))
        rows = {item['entity_id']: item for item in data['proxies']}
        self.assertEqual((rows['irma']['subject'], rows['irma']['picture'],
                          rows['irma']['color']), (3, 3, 'orange'))
        self.assertEqual((rows['tair']['subject'], rows['tair']['picture'],
                          rows['tair']['color']), (4, 4, 'pink'))
        subjects = tuple(
            fv.CanonicalSubject(item['entity_id'], item['label'],
                                item['subject'], item['picture'])
            for item in data['proxies'])
        context = _context(subjects=subjects, delivery_spec=json.dumps(data))
        output, report = normalize_identities(SWAPPED_FRAGMENT, context)
        self.assertIn('<Subject 4> is Tair from <Picture 4>:', output)
        self.assertIn('<Subject 3> is Irma from <Picture 3>:', output)
        self.assertIn('He is the pink proxy in <Video 1>.', output)
        self.assertIn('She is the orange proxy in <Video 1>.', output)
        self.assertEqual(report['unresolved'], [])
        self.assertEqual(validate_identity_bindings(output, context), ())

    def test_retention_named_owner_form(self):
        context = _context()
        # Real retention form: the Picture is after the colon and scope block.
        source = ('subject_definitions:\n'
                  '<Subject 1> is Niza from <Picture 1>.\n'
                  '<Subject 2> is Chara from <Picture 2>.\n'
                  'summary:\n[reference generation] Niza and Chara.\n'
                  'retention_analysis:\n'
                  '<Subject 1> (Chara, appears in [Shot 5]): fully_preserved - '
                  'assigned identity and appearance from <Picture 2>, replacing the '
                  'blue proxy of <Video 1>.\n'
                  '<Subject 2> (Niza, appears in [Shot 2]): fully_preserved - '
                  'assigned identity and appearance from <Picture 1>, replacing the '
                  'green proxy of <Video 1>.\n'
                  'detailed_description:\n'
                  '[Shot 2] Niza and Chara stand still.\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        output, report = normalize_identities(source, context)
        self.assertIn(
            '<Subject 2> (Chara, appears in [Shot 5]): fully_preserved - assigned '
            'identity and appearance from <Picture 2>, replacing the blue proxy of '
            '<Video 1>.', output)
        self.assertIn(
            '<Subject 1> (Niza, appears in [Shot 2]): fully_preserved - assigned '
            'identity and appearance from <Picture 1>, replacing the green proxy of '
            '<Video 1>.', output)
        self.assertEqual(report['status'], 'REPAIRED')
        self.assertEqual(report['unresolved'], [])
        self.assertEqual(validate_identity_bindings(output, context), ())
        self.assertEqual(normalize_identities(output, context)[0], output)

    def test_real_defect_before_fix_is_detected(self):
        context = _context()
        findings = validate_identity_bindings(SWAPPED_FRAGMENT, context)
        codes = {item.code for item in findings}
        self.assertIn('IDENTITY_SUBJECT_MISMATCH', codes)
        self.assertIn('IDENTITY_PROXY_MISMATCH', codes)
        # Before normalization, speaker binding is inconsistent with the document dictionary.
        plan = build_speech_plan(context)
        assembled, report = expand_speech_slots(
            _full_document(
                definitions='''<Subject 3> is Tair from <Picture 4>:
He is the orange proxy in <Video 1>.

<Subject 4> is Irma from <Picture 3>:
She is the pink proxy in <Video 1>.

<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Chara from <Picture 2>.'''), context, plan)
        self.assertEqual(report['speaker_binding'], 'FAIL')


class RequiredRegressionTests(unittest.TestCase):
    def test_two_subject_swap(self):
        context = _context()
        doc = _full_document(definitions='''<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Chara from <Picture 2>.
<Subject 3> is Tair from <Picture 4>.
<Subject 4> is Irma from <Picture 3>.''')
        out, report = normalize_identities(doc, context)
        self.assertIn('<Subject 4> is Tair from <Picture 4>.', out)
        self.assertIn('<Subject 3> is Irma from <Picture 3>.', out)
        self.assertEqual(report['status'], 'REPAIRED')
        self.assertEqual(validate_identity_bindings(out, context), ())

    def test_three_character_cycle(self):
        context = _context()
        # Niza -> Subject 2, Chara -> Subject 3, Irma -> Subject 1 (cycle)
        doc = _full_document(
            definitions='''<Subject 2> is Niza from <Picture 1>:
She is the green proxy in <Video 1>.
<Subject 3> is Chara from <Picture 2>:
She is the blue proxy in <Video 1>.
<Subject 1> is Irma from <Picture 3>:
She is the orange proxy in <Video 1>.
<Subject 4> is Tair from <Picture 4>:
He is the pink proxy in <Video 1>.''',
            retention='''<Subject 2> Niza (<Picture 1>, green proxy in <Video 1>): fully_preserved.
<Subject 3> Chara (<Picture 2>, blue proxy in <Video 1>): fully_preserved.
<Subject 1> Irma (<Picture 3>, orange proxy in <Video 1>): fully_preserved.
<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved.
<Video 1> (camera and editing structure): fully_preserved.''',
            detailed_extra='Niza (<Subject 2>, <Picture 1>) and Chara (<Subject 3>, <Picture 2>) '
                           'face Irma (<Subject 1>, <Picture 3>).')
        out, report = normalize_identities(doc, context)
        self.assertIn('<Subject 1> is Niza from <Picture 1>:', out)
        self.assertIn('<Subject 2> is Chara from <Picture 2>:', out)
        self.assertIn('<Subject 3> is Irma from <Picture 3>:', out)
        self.assertIn('Niza (<Subject 1>, <Picture 1>)', out)
        self.assertIn('Chara (<Subject 2>, <Picture 2>)', out)
        self.assertIn('Irma (<Subject 3>, <Picture 3>)', out)
        self.assertEqual(report['unresolved'], [])
        self.assertEqual(validate_identity_bindings(out, context), ())
        self.assertEqual(normalize_identities(out, context)[0], out)

    def test_correct_name_picture_wrong_subject(self):
        context = _context()
        source = ('subject_definitions:\n'
                  'Tair (<Subject 3>, <Picture 4>): tall, pink proxy.\n'
                  'summary:\n[reference generation] Tair.\n'
                  'retention_analysis:\n'
                  '<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved.\n'
                  'detailed_description:\nTair (<Subject 3>, <Picture 4>) waits.\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        out, report = normalize_identities(source, context)
        self.assertIn('Tair (<Subject 4>, <Picture 4>)', out)
        self.assertEqual(out.count('Tair (<Subject 4>, <Picture 4>)'), 2)
        self.assertEqual(report['status'], 'REPAIRED')

    def test_correct_subject_wrong_proxy_color(self):
        context = _context()
        source = ('subject_definitions:\n'
                  '<Subject 3> Irma (<Picture 3>, pink proxy in <Video 1>): fully_preserved.\n'
                  'summary:\n[reference generation] Irma.\n'
                  'retention_analysis:\n'
                  '<Subject 3> Irma (<Picture 3>, pink proxy in <Video 1>): fully_preserved.\n'
                  'detailed_description:\n'
                  'Irma (<Subject 3>, <Picture 3>, pink proxy) is the blue proxy in <Video 1>.\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        out, report = normalize_identities(source, context)
        self.assertIn('Irma (<Picture 3>, orange proxy in <Video 1>)', out)
        self.assertIn('Irma (<Subject 3>, <Picture 3>, orange proxy)', out)
        self.assertIn('is the orange proxy in <Video 1>', out)
        self.assertNotIn('pink proxy', out)
        self.assertNotIn('blue proxy', out)
        self.assertTrue(all(item['entity_id'] == 'irma' and item['field'] == 'proxy_color'
                            for item in report['repairs']))
        self.assertEqual(validate_identity_bindings(out, context), ())

    def test_subject_definitions_detailed_description_contradiction(self):
        context = _context()
        doc = _full_document(
            definitions='''<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Chara from <Picture 2>.
<Subject 3> is Irma from <Picture 3>.
<Subject 4> is Tair from <Picture 4>.''',
            detailed_extra='Tair (<Subject 3>, <Picture 4>): wait. '
                           'Irma (<Subject 4>, <Picture 3>): wait.')
        findings = validate_identity_bindings(doc, context)
        self.assertEqual({item.code for item in findings}, {'IDENTITY_SUBJECT_MISMATCH'})
        out, report = normalize_identities(doc, context)
        self.assertIn('Tair (<Subject 4>, <Picture 4>)', out)
        self.assertIn('Irma (<Subject 3>, <Picture 3>)', out)
        self.assertEqual(validate_identity_bindings(out, context), ())
        self.assertEqual(report['unresolved'], [])

    def test_already_restored_speech_in_mixed_numbering_is_not_renumbered(self):
        context = _context()
        source = _full_document(
            definitions='''<Subject 3> is Tair from <Picture 4>:
He is the orange proxy in <Video 1>.
<Subject 4> is Irma from <Picture 3>:
She is the pink proxy in <Video 1>.
<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Chara from <Picture 2>.''',
            retention='''<Subject 1>: fully_preserved.
<Subject 2>: fully_preserved.
<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved.
<Subject 3> Irma (<Picture 3>, orange proxy in <Video 1>): fully_preserved.
<Video 1> (camera and editing structure): fully_preserved.''')
        out, report = normalize_identities(source, context)
        self.assertIn('<Subject 3> is Irma from <Picture 3>:', out)
        self.assertIn('<Subject 4> is Tair from <Picture 4>:', out)
        self.assertIn('At 00:05.000, <Subject 3> Irma (<Picture 3>),', out)
        self.assertIn('begins speaking to <Subject 2> Chara', out)
        self.assertIn('why are its systems compatible with human biology?', out)
        # The bare retention subject lines are ambiguous after the swap and stay unchanged.
        self.assertIn('<Subject 1>: fully_preserved', out)
        self.assertIn('<Subject 2>: fully_preserved', out)
        self.assertEqual(report['unresolved'], [])
        plan = build_speech_plan(context)
        expanded, speech_report = expand_speech_slots(out, context, plan)
        self.assertEqual(speech_report['speaker_binding'], 'PASS')
        self.assertEqual(expanded, out)

    def test_multiple_speakers_and_addressees(self):
        speech = (
            fv.CanonicalSpeech(
                'speech_01', 'irma', 'Irma', 3, 3, 'English', 'First question.',
                Decimal('1.0'), Decimal('2.0'),
                addressee_id='chara', addressee_label='Chara', addressee_number=2),
            fv.CanonicalSpeech(
                'speech_02', 'chara', 'Chara', 2, 2, 'English', 'Second answer.',
                Decimal('2.5'), Decimal('3.5'),
                addressee_id='tair', addressee_label='Tair', addressee_number=4),
        )
        context = _context(speech=speech)
        doc = _full_document(
            definitions='''<Subject 4> is Tair from <Picture 4>.
<Subject 2> is Chara from <Picture 2>.
<Subject 3> is Irma from <Picture 3>.
<Subject 1> is Niza from <Picture 1>.''')
        out, report = normalize_identities(doc, context)
        self.assertIn('<Subject 4> is Tair from <Picture 4>.', out)
        self.assertIn('<Subject 2> is Chara from <Picture 2>.', out)
        self.assertIn('<Subject 3> is Irma from <Picture 3>.', out)
        self.assertIn('<Subject 1> is Niza from <Picture 1>.', out)
        self.assertEqual(report['unresolved'], [])
        plan = build_speech_plan(context)
        expanded, speech_report = expand_speech_slots(out, context, plan)
        self.assertEqual(speech_report['speaker_binding'], 'PASS')
        self.assertIn('At 00:01.000, <Subject 3> Irma (<Picture 3>), (S1), begins speaking '
                      'to <Subject 2> Chara (<Picture 2>), ending at 00:02.000: '
                      '<d>[English] First question.</d>', expanded)
        self.assertIn('At 00:02.500, <Subject 2> Chara (<Picture 2>), (S2), begins speaking '
                      'to <Subject 4> Tair (<Picture 4>), ending at 00:03.500: '
                      '<d>[English] Second answer.</d>', expanded)
        self.assertEqual(validate_identity_bindings(expanded, context), ())

    def test_ambiguous_bare_reference_is_reported_not_guessed(self):
        context = _context()
        doc = _full_document(
            definitions='''<Subject 3> is Tair from <Picture 4>.
<Subject 4> is Irma from <Picture 3>.
<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Chara from <Picture 2>.''',
            retention='''<Subject 4>: fully_preserved - ambiguous owner reference.
<Subject 3> Irma (<Picture 3>): fully_preserved.
<Subject 1>: fully_preserved.
<Subject 2>: fully_preserved.
<Video 1> (camera and editing structure): fully_preserved.''')
        out, report = normalize_identities(doc, context)
        # The transaction is withheld so the ambiguous bare reference keeps its
        # original evidence; no partial permutation and no false PASS on rerun.
        self.assertEqual(out, doc)
        self.assertEqual(report['repairs'], [])
        codes = {item['code'] for item in report['unresolved']}
        self.assertEqual(codes, {'IDENTITY_AMBIGUOUS_BINDING'})
        self.assertEqual(report['status'], 'UNRESOLVED')
        self.assertTrue(any(item.code == 'IDENTITY_AMBIGUOUS_BINDING'
                            for item in validate_identity_bindings(doc, context)))
        again, second = normalize_identities(out, context)
        self.assertEqual(again, out)
        self.assertEqual(second['repairs'], [])
        self.assertEqual(second['status'], 'UNRESOLVED')
        self.assertTrue(second['unresolved'])

    def test_conflicting_name_subject_picture_is_not_guessed(self):
        context = _context()
        source = 'Irma (<Subject 1>, <Picture 1>) stands still.'
        out, report = normalize_identities(source, context)
        self.assertEqual(out, source)
        self.assertEqual(report['repairs'], [])
        self.assertEqual([item['code'] for item in report['unresolved']],
                         ['IDENTITY_AMBIGUOUS_BINDING'])

    def test_shared_picture_and_duplicate_name_need_corroboration(self):
        subjects = (
            fv.CanonicalSubject('a', 'Alex', 1, 1),
            fv.CanonicalSubject('b', 'Alex', 2, 1),
            fv.CanonicalSubject('c', 'Cora', 3, 2),
        )
        spec = {'proxies': [
            {'entity_id': 'a', 'color': 'green'},
            {'entity_id': 'b', 'color': 'blue'},
            {'entity_id': 'c', 'color': 'orange'},
        ]}
        context = _context(subjects=subjects, delivery_spec=json.dumps(spec), speech=(), shots=())
        # Duplicate name is not enough to reassign a Subject.
        src = 'Alex (<Subject 2>, <Picture 1>) stands.'
        out, report = normalize_identities(src, context)
        self.assertEqual(out, src)
        self.assertEqual(report['repairs'], [])
        # Unique name with a shared Picture is still a valid identity.
        src = 'Cora (<Subject 1>, <Picture 2>) stands.'
        out, report = normalize_identities(src, context)
        self.assertIn('Cora (<Subject 3>, <Picture 2>)', out)
        # Correct name and Picture are not damaged by the shared Picture.
        src = 'Cora (<Subject 3>, <Picture 2>) stands.'
        self.assertEqual(normalize_identities(src, context)[0], src)

    def test_proxy_colour_clothing_and_dialogue_are_not_changed(self):
        context = _context()
        source = ('subject_definitions:\n'
                  '<Subject 4> is Tair from <Picture 4>:\n'
                  'He is the orange proxy in <Video 1>.\n'
                  'He wears an orange coat, a pink scarf and blue boots.\n'
                  'summary:\n[reference generation] Tair.\n'
                  'retention_analysis:\n<Subject 4>: fully_preserved.\n'
                  'detailed_description:\n'
                  'Tair (<Subject 4>, <Picture 4>) is the orange proxy in <Video 1>. '
                  'The orange proxy for Tair is replaced.\n'
                  'At 00:05.000, Tair says: <d>[English] <Subject 3> Irma '
                  'orange proxy pink proxy Tair.</d>\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        out, report = normalize_identities(source, context)
        self.assertIn('He is the pink proxy in <Video 1>.', out)
        self.assertIn('He wears an orange coat, a pink scarf and blue boots.', out)
        self.assertIn('Tair (<Subject 4>, <Picture 4>) is the pink proxy in <Video 1>.', out)
        self.assertIn('The pink proxy for Tair is replaced.', out)
        self.assertIn('<d>[English] <Subject 3> Irma orange proxy pink proxy Tair.</d>', out)
        self.assertTrue(all(item['field'] == 'proxy_color' for item in report['repairs']))

    def test_dialogue_tag_content_is_never_touched(self):
        context = _context()
        dialogue = ('<d>[English] <Subject 3> is Tair from <Picture 4>; '
                    'Irma (<Subject 4>, <Picture 3>, orange proxy).</d>')
        source = ('subject_definitions:\n<Subject 3> is Tair from <Picture 4>.\n'
                  'summary:\n[reference generation] Tair.\n'
                  'retention_analysis:\n<Subject 4> Tair (<Picture 4>): fully_preserved.\n'
                  'detailed_description:\n' + dialogue + '\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        out, _ = normalize_identities(source, context)
        self.assertIn(dialogue, out)
        self.assertIn('<Subject 4> is Tair from <Picture 4>.', out)

    def test_legacy_contract_without_proxy_colour(self):
        context = _context(proxies=False)
        source = ('subject_definitions:\n'
                  '<Subject 3> is Tair from <Picture 4>:\n'
                  'He is the orange proxy in <Video 1>.\n'
                  'summary:\n[reference generation] Tair.\n'
                  'retention_analysis:\n'
                  '<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved.\n'
                  'detailed_description:\nTair (<Subject 3>, <Picture 4>).\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        out, report = normalize_identities(source, context)
        self.assertIn('<Subject 4> is Tair from <Picture 4>:', out)
        self.assertIn('Tair (<Subject 4>, <Picture 4>)', out)
        self.assertIn('He is the orange proxy in <Video 1>.', out)
        self.assertTrue(all(item['field'] != 'proxy_color' for item in report['repairs']))
        self.assertNotIn('IDENTITY_PROXY_MISMATCH',
                         {item.code for item in validate_identity_bindings(out, context)})
        registry = build_identity_registry(context)
        self.assertIsNone(registry['tair'].proxy_color)

    def test_unrelated_character_name_in_spatial_description(self):
        context = _context()
        source = ('subject_definitions:\n'
                  '<Subject 3> is Tair from <Picture 4>:\n'
                  'He faces Chara across the bench.\n'
                  'summary:\n[reference generation] Tair faces Chara.\n'
                  'retention_analysis:\n'
                  '<Subject 4> Tair (<Picture 4>): fully_preserved.\n'
                  '<Subject 3> Irma (<Picture 3>): fully_preserved.\n'
                  'detailed_description:\n'
                  '[Shot 1] Tair (<Subject 4>, <Picture 4>): He faces Chara.\n'
                  'overall_soundscape:\nN/A\n'
                  'non_diegetic_music:\nN/A')
        out, report = normalize_identities(source, context)
        self.assertIn('<Subject 4> is Tair from <Picture 4>:', out)
        self.assertIn('He faces Chara across the bench.', out)
        self.assertIn('Tair (<Subject 4>, <Picture 4>): He faces Chara.', out)
        self.assertNotIn('IDENTITY_AMBIGUOUS_BINDING',
                         {item['code'] for item in report['unresolved']})

    def test_parse_and_collect_registry_helpers(self):
        context = _context()
        registry = build_identity_registry(context)
        self.assertEqual(registry['irma'].subject_number, 3)
        self.assertEqual(registry['irma'].picture_number, 3)
        self.assertEqual(registry['irma'].proxy_color, 'orange')
        doc = _full_document(definitions='''<Subject 3> is Tair from <Picture 4>.
<Subject 4> is Irma from <Picture 3>.
<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Chara from <Picture 2>.''')
        declarations = parse_subject_declarations(doc, registry)
        self.assertEqual({item.label: item.subject_number for item in declarations},
                         {'Tair': 3, 'Irma': 4, 'Niza': 1, 'Chara': 2})
        mentions = collect_identity_mentions(SWAPPED_FRAGMENT, registry)
        self.assertGreaterEqual(len(mentions), 4)
        self.assertTrue(all(item.raw for item in mentions))
        # Invalid duplicate entity/subject registry is rejected.
        bad = _context(subjects=(
            fv.CanonicalSubject('a', 'A', 1, 1),
            fv.CanonicalSubject('a', 'B', 2, 2),
        ))
        with self.assertRaises(IdentityNormalizerError):
            build_identity_registry(bad)

    def test_ir_deserialisation_checks_actor_label(self):
        context = _context()
        spec = json.loads(context.delivery_spec_json)
        # Build a typed event document from a real contract to inspect raw fields.
        raw = {
            'event_id': 'e1', 'actor_id': 'irma', 'actor_label': 'Tair',
            'subject_number': 3, 'picture_number': 3, 'language': 'English',
            'text': 'Hello.', 'start_s': '1.000', 'end_s': '2.000',
        }
        with self.assertRaises(Exception):
            deserialize_typed_speech([raw], context.subjects, duration_s=Decimal('10'))

    def test_compiler_to_corrector_and_corrector_idempotence(self):
        characters = [
            _character('niza', 'Niza', 1, 'green'),
            _character('chara', 'Chara', 2, 'blue'),
            _character('irma', 'Irma', 3, 'orange'),
            _character('tair', 'Tair', 4, 'pink'),
        ]
        speech = [
            {'event_id': 'speech_01', 'actor': 'irma', 'subject': 3, 'picture': 3,
             'label': 'Irma',
             'text': 'why are its systems compatible with human biology?',
             'start': Decimal('5.000'), 'end': Decimal('8.300'),
             'addressee': 'Chara', 'language': 'English'},
        ]
        spec = base_spec(
            characters=characters,
            shots=[
                ShotSpec('shot_01', 0, 0, 107, {'niza': 'visible', 'chara': 'visible',
                                                'irma': 'visible', 'tair': 'visible'}),
                ShotSpec('shot_02', 1, 108, 239, {'niza': 'visible', 'chara': 'visible',
                                                  'irma': 'visible', 'tair': 'visible'}),
            ],
            speech=speech,
            duration_s=Decimal('10'),
            environment_pictures=(5,),
            environment='A plain test room with a <Picture 5> backdrop.',
        )
        registry, rcs = build_take(spec)
        contract, _ = build_semantic_packet(
            rcs, contract_text(registry), reference_transport=TRANSPORT)
        context = fv.context_from_contract(contract)
        draft = _full_document(
            definitions='''<Subject 1> is Niza from <Picture 1>:
She is the green proxy in <Video 1>.
<Subject 2> is Chara from <Picture 2>:
She is the blue proxy in <Video 1>.
<Subject 3> is Tair from <Picture 4>:
He is the orange proxy in <Video 1>.
<Subject 4> is Irma from <Picture 3>:
She is the pink proxy in <Video 1>.''',
            retention='''<Subject 1> Niza (<Picture 1>, green proxy in <Video 1>): fully_preserved.
<Subject 2> Chara (<Picture 2>, blue proxy in <Video 1>): fully_preserved.
<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved.
<Subject 3> Irma (<Picture 3>, orange proxy in <Video 1>): fully_preserved.
<Subject 5> Environment (<Picture 5>): fully_preserved - environment.
<Video 1> (camera and editing structure): fully_preserved.''',
            detailed_extra='Tair (<Subject 3>, <Picture 4>, pink proxy) '
                           'Irma (<Subject 4>, <Picture 3>, orange proxy).')
        # Replace canonical speech block with a speech slot for COMPILER.
        draft = draft.split('At 00:05.000,')[0] + '{{SD:SPEECH:000001}}\n' + \
            draft.split('</d>', 1)[1]
        normalized, identity_report = normalize_identities(draft, context)
        self.assertEqual(identity_report['status'], 'REPAIRED')
        plan = build_speech_plan(context)
        assembled, speech_report = expand_speech_slots(normalized, context, plan)
        self.assertEqual(speech_report['speaker_binding'], 'PASS')
        compiled, gate = fv.finalize_h3_prompt(
            assembled, contract, allow_draft=True)
        self.assertIn('<Subject 3> is Irma from <Picture 3>:', compiled)
        self.assertIn('<Subject 4> is Tair from <Picture 4>:', compiled)
        self.assertIn('She is the orange proxy in <Video 1>.', compiled)
        self.assertIn('He is the pink proxy in <Video 1>.', compiled)
        self.assertIn('At 00:05.000, <Subject 3> Irma (<Picture 3>), (S1), begins speaking '
                      'to <Subject 2> Chara (<Picture 2>), ending at 00:08.300: '
                      '<d>[English] why are its systems compatible with human biology?</d>',
                      compiled)
        self.assertEqual(compiled.count('why are its systems compatible with human biology?'), 1)
        corrected, correction = fv.finalize_h3_prompt(
            compiled, contract, correction_mode=True)
        self.assertEqual(corrected, compiled)
        self.assertEqual(correction.repairs, ())
        corrected2, correction2 = fv.finalize_h3_prompt(
            corrected, contract, correction_mode=True)
        self.assertEqual(corrected2, corrected)
        self.assertEqual(correction2.repairs, ())
        # The corrected prompt validates with no identity findings.
        self.assertEqual(validate_identity_bindings(corrected, context), ())
        # An ambiguous bare reference keeps CORRECTOR non-blocking but not PASS.
        ambiguous = draft.replace(
            '<Subject 4> Tair (<Picture 4>, pink proxy in <Video 1>): fully_preserved.',
            '<Subject 4>: fully_preserved - ambiguous owner reference.')
        self.assertNotEqual(ambiguous, draft)
        partial, partial_report = fv.finalize_h3_prompt(
            ambiguous, contract, correction_mode=True)
        self.assertTrue(partial)
        self.assertEqual(partial_report.status, 'PARTIALLY_REPAIRED')
        self.assertIn('IDENTITY_AMBIGUOUS_BINDING',
                      {item.code for item in partial_report.findings})


def _character(key, label, picture, proxy):
    return Character(
        key, label, picture, f'{label} in a plain costume.', proxy,
        {'parent': 'table', 'side': 'south', 'end': 'west',
         'end_distance': 0.4, 'edge_distance': 0.3,
         'direction': 'north', 'facing': 'irma' if key == 'niza' else 'niza',
         'relation': 'along'})


if __name__ == '__main__':
    unittest.main()
