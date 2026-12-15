"""The production Audio 1 voice reference.

The production workflow always binds one structural previs and one voice
reference.  Audio 1 is wired directly to MiniMax H3, so it is never visible on a
SpatialDirector media input and its absence there proves nothing.  These tests
pin the declaration, the derived RCS view, the deterministic H3 records and the
gate behaviour, and prove that the protected speech IR is untouched.
"""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
import unittest

from director_fixtures import Character, ShotSpec, base_spec, build_take, contract_text
from spatial_director.director_compiler import build_semantic_packet
from spatial_director.director_compiler import delivery_guard as g
from spatial_director.director_compiler import final_validation as fv
from spatial_director.director_compiler.speech_assembly import (build_speech_plan,
                                                                expand_speech_slots)

TRANSPORT_BLANK = ''
AUDIO_LINE = g.AUDIO_DECLARATION
CONFLICT = 'No audio reference is assigned for this take.'

HEAD = '''subject_definitions:
<Subject 1> is Niza from <Picture 1>.
<Subject 2> is Irma from <Picture 2>.
<Subject 99> is the test room from <Picture 3>.
<Video 1> is the structural reference for camera and blocking.

summary:
[reference generation] A short deterministic take.

retention_analysis:
<Subject 1> (appears in [Shot 1], [Shot 2]): fully_preserved - assigned appearance.
<Subject 2> (appears in [Shot 1], [Shot 2]): fully_preserved - assigned appearance.
<Subject 99> (environment): fully_preserved - assigned environment.
<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.
'''

TAIL = '''
detailed_description:
The room is quiet and evenly lit.
[Shot 1] At 00:00.000 the camera holds a static view. {{SD:SPEECH:000001}}
[Shot 2] At 00:02.000, the camera cuts to a closer view. {{SD:SPEECH:000002}}

overall_soundscape:
Quiet room tone.

non_diegetic_music:
N/A'''


def _characters():
    return [
        Character('niza', 'Niza', 1, 'Niza in a grey jacket.', 'blue',
                  {'parent': 'table', 'side': 'south', 'end': 'west', 'end_distance': 0.4,
                   'edge_distance': 0.3, 'direction': 'north', 'facing': 'irma',
                   'relation': 'along'}),
        Character('irma', 'Irma', 2, 'Irma in a white coat.', 'orange',
                  {'parent': 'table', 'side': 'south', 'end': 'east', 'end_distance': 0.6,
                   'edge_distance': 0.3, 'direction': 'north', 'facing': 'niza',
                   'relation': 'along'}),
    ]


def _speech():
    return [
        {'event_id': 'speech_01', 'actor': 'irma', 'subject': 2, 'picture': 2, 'label': 'Irma',
         'text': 'why are its systems compatible?', 'start': Decimal('1.0'), 'end': Decimal('3.2'),
         'addressee': 'Niza', 'language': 'English'},
        {'event_id': 'speech_02', 'actor': 'niza', 'subject': 1, 'picture': 1, 'label': 'Niza',
         'text': 'Because the interface is calibrated.', 'start': Decimal('3.4'),
         'end': Decimal('3.9'), 'addressee': 'Irma', 'language': 'English'},
    ]


def _packet(transport=TRANSPORT_BLANK):
    spec = base_spec(
        characters=_characters(),
        shots=[ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'}),
               ShotSpec('shot_02', 1, 48, 95, {'niza': 'visible', 'irma': 'visible'})],
        speech=_speech(), environment='A plain test room with a <Picture 3> backdrop.',
        environment_pictures=(3,), duration_s=Decimal(4))
    registry, rcs = build_take(spec)
    contract, _ = build_semantic_packet(rcs, contract_text(registry),
                                        reference_transport=transport)
    return contract, rcs


def _document(extra=''):
    return HEAD + (extra + '\n' if extra else '') + TAIL


def _carrier(context, rcs=''):
    """A minimal card/registry pair for resolve_transport."""
    from types import SimpleNamespace
    card = SimpleNamespace(video_number=None, environment_text='', identities=[],
                           shots=[], records=[])
    return card


class TransportTests(unittest.TestCase):
    def test_blank_declaration_is_the_production_profile(self):
        transport = g.resolve_transport(_carrier(None), '')
        self.assertEqual(transport['state'], 'declared')
        self.assertEqual(transport['number'], 1)
        self.assertEqual(transport['source'], 'production_profile')
        self.assertEqual(transport['audio'], [1])
        self.assertTrue(transport['production_profile'])
        self.assertEqual(transport['audio_declaration'], AUDIO_LINE)

    def test_absent_audio_key_keeps_the_production_audio(self):
        transport = g.resolve_transport(_carrier(None), '{"previs":1}')
        self.assertEqual(transport['audio'], [1])

    def test_a_second_audio_number_is_a_configuration_error(self):
        for value in ('{"audio":[2]}', '{"audio":[1,2]}'):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    g.resolve_transport(_carrier(None), value)
                self.assertIn('CONFIGURATION_CONFLICT', str(caught.exception))

    def test_an_explicit_empty_audio_profile_is_still_supported(self):
        transport = g.resolve_transport(_carrier(None), '{"audio":[]}')
        self.assertEqual(transport['audio'], [])
        self.assertFalse(transport['production_profile'])

    def test_a_contradicting_authored_video_is_a_configuration_error(self):
        source = ('SOURCE AUTHORITY: <Video 2> is the corresponding previs.')
        with self.assertRaises(ValueError) as caught:
            g.resolve_transport(_carrier(None), '', author_text=source)
        self.assertIn('CONFIGURATION_CONFLICT', str(caught.exception))

    def test_the_derived_view_declares_audio_and_keeps_the_source(self):
        transport = g.resolve_transport(_carrier(None), '')
        source = ('CONTEXT_SHA256=abc\n[IDENTITY]\n[/IDENTITY]\n'
                  'VIDEO | unassigned | no reference video number is supplied\n'
                  'AUDIO | unassigned | no reference audio number is supplied\n'
                  'Task: Ref2VA reference generation. Pictures define appearance.')
        view = g.request_view(source, transport)
        self.assertIn(AUDIO_LINE, view)
        self.assertNotIn('AUDIO | unassigned', view)
        self.assertIn('Task: Ref2VA reference generation + audio reference.', view)
        self.assertIn('<Video 1>', view)
        self.assertIn('SOURCE_CONTEXT_SHA256=abc', view)
        self.assertIn('AUDIO | unassigned', source)          # source bytes untouched
        self.assertIn('Task: Ref2VA reference generation. Pictures', source)

    def test_the_spec_carries_the_audio_reference(self):
        _, _, spec, _ = _guard_fixture()
        self.assertEqual(spec['audio_reference']['number'], 1)
        self.assertEqual(spec['transport']['audio'], [1])


def _guard_fixture(transport=''):
    """The pure-Python guard fixture with the production transport."""
    from types import SimpleNamespace as NS
    from decimal import Decimal as D

    def fact(fid, predicate, actor, certainty='resolved', shot=None, object_id=None, **value):
        return NS(fact_id=fid, predicate=predicate, subject_id=actor, certainty=certainty,
                  shot_id=shot, object_id=object_id, typed_value=lambda: NS(**value))

    chars = [NS(source_id='a', label='Ava'), NS(source_id='b', label='Ben')]
    table = NS(source_id='t', label='work table')
    fs = [fact('f1', 'visibility', 'a', 'raster_confirmed', 's', category='V'),
          fact('f2', 'visibility', 'b', 'resolved', 's', category='O'),
          fact('f3', 'screen_bounds', 'a', 'raster_confirmed', 's', bounds_type='visible'),
          fact('f4', 'relative_position', 'a', relation='station', parent_id='t',
               side_world='south', end='east', distance_to_end_m=D('.42')),
          fact('f5', 'distance', 'a', object_id='t', measurement='base_point_to_footprint',
               distance_m=D('.27'))]
    reg = NS(facts=fs, characters=lambda: chars,
             entity_map=lambda: {x.source_id: x for x in chars + [table]},
             in_shot=lambda sid: [f for f in fs if f.shot_id == sid], speech_complete=True)
    card = NS(video_number=None, environment_text='',
              identities=[NS(label='Ava', subject_number=1, picture_number=1),
                          NS(label='Ben', subject_number=2, picture_number=2)],
              shots=[NS(number=1, shot_id='s', first_frame=0, last_frame=47)],
              records=[NS(shot_id='s', section='SHOTS', record_id='R001',
                          text='VISIBILITY_SCOPE | frames=48 | confirmed=P1 in every sampled frame')])
    spec = g.build_spec(reg, card, g.resolve_transport(card, transport), {'P1': 'a', 'P2': 'b'})
    ctx = NS(delivery_spec_json=g.canonical(spec),
             subjects=[NS(subject_number=1, picture_number=1), NS(subject_number=2, picture_number=2)],
             shots=[NS(number=1, start_s=D(0), end_s=D(2))], speech=[], complete=True,
             duration_s=D(2))
    return reg, card, spec, ctx


GOOD = '''subject_definitions:
<Subject 1> is Ava from <Picture 1>.
<Subject 2> is Ben from <Picture 2>.
<Video 1> is the structural reference for the camera and blocking.

summary:
[reference generation] Ava is seen in a quiet room.

retention_analysis:
<Subject 1>: fully_preserved - identity.
<Subject 2>: fully_preserved - identity.
<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.

detailed_description:
A quiet scene.
[Shot 1] Ava looks up.

overall_soundscape:
N/A

non_diegetic_music:
N/A'''


class GuardTests(unittest.TestCase):
    def test_the_records_are_created_once(self):
        _, _, _, ctx = _guard_fixture()
        text, repairs = g.repair_delivery(GOOD, ctx)
        self.assertIn(g.AUDIO_DEFINITION, text)
        self.assertIn(g.AUDIO_RETENTION, text)
        self.assertIn('[reference generation + audio reference]', text)
        self.assertEqual(text.count(g.AUDIO_DEFINITION), 1)
        self.assertEqual(text.count(g.AUDIO_RETENTION), 1)
        self.assertEqual(text.count('<Audio 1>'), 2)
        self.assertEqual(g.repair_delivery(text, ctx), (text, []))

    def test_the_contradicting_sentence_is_removed(self):
        _, _, _, ctx = _guard_fixture()
        text, repairs = g.repair_delivery(GOOD.replace(
            '<Subject 2>: fully_preserved - identity.',
            '<Subject 2>: fully_preserved - identity.\n' + CONFLICT), ctx)
        self.assertNotIn(CONFLICT, text)
        self.assertTrue(any(code == 'AUDIO_CONFLICT_REMOVED' for code, *_ in repairs))
        self.assertEqual(g.repair_delivery(text, ctx), (text, []))

    def test_a_wrong_marker_is_corrected(self):
        _, _, _, ctx = _guard_fixture()
        draft = GOOD.replace(
            '<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.',
            '<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.\n'
            '<Audio 1>: fully_copy - the whole soundtrack is reused.')
        text, _ = g.repair_delivery(draft, ctx)
        self.assertIn(g.AUDIO_RETENTION, text)
        self.assertNotIn('fully_copy', text)

    def test_the_voice_reference_is_not_spread_over_the_cast(self):
        _, _, _, ctx = _guard_fixture()
        text, _ = g.repair_delivery(GOOD, ctx)
        for line in text.splitlines():
            if '<Subject ' in line and '<Audio' in line:
                self.fail(f'the voice reference was attached to a character line: {line!r}')
        self.assertNotIn('(S1)', text.split('retention_analysis:')[1].split('detailed_description:')[0])

    def test_the_gate_rejects_the_contradiction_before_repair(self):
        _, _, _, ctx = _guard_fixture()
        draft = GOOD.replace('<Subject 2>: fully_preserved - identity.',
                             '<Subject 2>: fully_preserved - identity.\n' + CONFLICT)
        findings = _findings()
        g.check_delivery(draft, ctx, findings)
        self.assertIn('AUDIO_CONFLICT', [code for _, code, _ in findings.items])

    def test_an_explicit_no_audio_profile_is_untouched(self):
        _, _, _, ctx = _guard_fixture('{"audio":[]}')
        text, _ = g.repair_delivery(GOOD, ctx)
        self.assertNotIn('<Audio 1>', text)
        self.assertNotIn('+ audio reference', text)


def _findings():
    class Findings:
        def __init__(self):
            self.items = []
            self.unverified = []
            self.notes = []

        def critical(self, code, detail, section=None, shot=None):
            self.items.append(('critical', code, detail))

        def repairable(self, code, detail, section=None, shot=None):
            self.items.append(('repair', code, detail))

        def unknown(self, text):
            self.unverified.append(text)

        def note(self, text):
            self.notes.append(text)
    return Findings()


class PipelineTests(unittest.TestCase):
    """The real semantic-contract path, with the speech IR left untouched."""

    def test_the_production_contract_declares_audio_one(self):
        contract, rcs = _packet()
        spec = json.loads(contract.delivery_spec_json)
        self.assertEqual(spec['transport']['audio'], [1])
        self.assertEqual(spec['audio_reference']['number'], 1)
        self.assertIn(AUDIO_LINE, contract.delivery_spec_json)
        from spatial_director.director_compiler.delivery_guard import request_view
        from spatial_director.director_compiler.director_request import build_semantic_request
        from spatial_director.semantic_v2.prompt_contract import semantic_packet_id
        request = json.loads(build_semantic_request(contract, rcs, semantic_packet_id(contract)))
        view = request['context']['resolved_cinematic_scene']
        self.assertEqual(request['context']['reference_transport']['audio'], [1])
        self.assertIn('<Audio 1>', request['context']['reference_transport']['audio_declaration'])
        self.assertEqual(request['context']['h3_delivery_contract']['audio_reference']['number'], 1)
        self.assertEqual(request['context']['h3_delivery_contract']['transport']['audio'], [1])

    def test_the_emergency_prompt_passes_and_keeps_the_speech(self):
        contract, _ = _packet()
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        draft = _document(CONFLICT)
        assembled, _ = expand_speech_slots(draft, context, plan)
        self.assertIn(CONFLICT, assembled)
        speech_before = [line for line in assembled.splitlines() if '<d>' in line]
        before_tags = [tag for line in speech_before for tag in
                       __import__('re').findall(r'<d>.*?</d>', line)]
        prompt, gate = fv.finalize_h3_prompt(assembled, contract, allow_draft=False)
        self.assertNotEqual(gate.status, fv.FAIL)
        self.assertNotIn(CONFLICT, prompt)
        self.assertIn(g.AUDIO_DEFINITION, prompt)
        self.assertIn(g.AUDIO_RETENTION, prompt)
        self.assertIn('[reference generation + audio reference]', prompt)
        self.assertEqual(prompt.count('<Audio 1>'), 2)
        after_tags = [tag for line in prompt.splitlines() if '<d>' in line for tag in
                      __import__('re').findall(r'<d>.*?</d>', line)]
        self.assertEqual(after_tags, before_tags)
        self.assertEqual(dict(gate.checks)['speech'], fv.PASS)
        self.assertFalse(any(item.code == 'RETENTION_INVALID_ENTRY' for item in gate.findings))
        # Idempotent: the repaired prompt is already at its fixed point.
        again, second = fv.finalize_h3_prompt(prompt, contract, allow_draft=False)
        self.assertEqual(again, prompt)
        self.assertEqual(second.repairs, ())

    def test_the_typed_speech_ir_is_unchanged_by_the_audio_repair(self):
        contract, _ = _packet()
        before = json.loads(contract.delivery_spec_json)['speech_events']
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        assembled, _ = expand_speech_slots(_document(CONFLICT), context, plan)
        prompt, gate = fv.finalize_h3_prompt(assembled, contract, allow_draft=False)
        self.assertNotEqual(gate.status, fv.FAIL)
        after = json.loads(contract.delivery_spec_json)['speech_events']
        self.assertEqual(before, after)
        for item in plan.events:
            self.assertEqual(prompt.count(item.text), 1)

    def test_the_task_type_is_data_driven(self):
        contract, _ = _packet()
        context = fv.context_from_contract(contract)
        # A summary without a bracket gains the complete assigned task type.
        summary, repairs = fv._repair_task_type(context, 'A short take.')
        self.assertTrue(summary.startswith('[reference generation + audio reference] '))
        # An existing bracket is corrected by the delivery repair.
        self.assertEqual(g._with_audio_task('[reference generation] A short take.'),
                         '[reference generation + audio reference] A short take.')
        self.assertEqual(g._with_audio_task('[reference generation + audio reference] A.'),
                         '[reference generation + audio reference] A.')

    def test_an_unassigned_audio_task_still_fails_without_a_declaration(self):
        contract, _ = _packet(transport='{"audio":[]}')
        context = fv.context_from_contract(contract)
        findings = fv._Findings()
        summary = '[reference generation + audio reference] A short take.'
        fv._check_task_type(context, summary, findings)
        self.assertIn('TASK_TYPE_UNASSIGNED_REFERENCE',
                      [item.code for item in findings.items])


class SkillTests(unittest.TestCase):
    def test_both_skills_state_the_audio_rule(self):
        from pathlib import Path
        root = Path(__file__).resolve().parent.parent / 'spatial_director' / 'skills'
        for name in ('compiler_skill_v5_7.md', 'corrector_skill_v5_7.md'):
            text = (root / name).read_text(encoding='utf-8')
            self.assertIn('Audio 1', text)
            self.assertIn('production', text.lower())
            self.assertIn('5.7', text)


if __name__ == '__main__':
    unittest.main()
