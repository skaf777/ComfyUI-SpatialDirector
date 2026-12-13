"""Deterministic speech compilation: the protected typed IR and its assembly.

The active workflow takes speech from the authored structured events only.  The
tests below prove four things:

* the artistic wording cannot change speaker, words, language, interval, voice or
  shot membership;
* arbitrary characters and languages work, including non-Latin names;
* montage boundaries are handled by the declared convention, never by a guess;
* a model omission, duplicate, misplacement or invented line is repaired from the
  contract without invoking any natural-language speaker heuristic.

The generative section is fixed-seed ``random.Random``; no third-party
dependency is used.
"""
from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
import random
import unittest
from unittest.mock import patch

from director_fixtures import (Character, ShotSpec, base_spec, build_take, contract_text)
from spatial_director.director_compiler import build_semantic_packet
from spatial_director.director_compiler import final_validation as fv
from spatial_director.director_compiler.speech_assembly import (CORRECTOR_SECTION, SKILL_SECTION,
                                                                build_speech_plan,
                                                                expand_speech_slots,
                                                                format_h3_time,
                                                                render_speech_continuation,
                                                                render_speech_event,
                                                                speech_slot,
                                                                verify_compiled_speech)
from spatial_director.director_compiler.speech_ir import (SPEECH_IR_VERSION,
                                                          deserialize_typed_speech)
from spatial_director.semantic_v2.prompt_contract import (_canonical, contract_digest,
                                                          semantic_packet_id)
from spatial_director.speech_events import (INCOMPLETE, REQUIRED, SCHEMA,
                                            build_speech_block, require_structured_speech,
                                            silent_speech_block)

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / 'spatial_director' / 'skills'
TRANSPORT = '{"previs":1,"pictures":[1,2,3,4],"audio":[]}'

HEAD = '''subject_definitions:
<Subject 1> is {first} from <Picture 1>.
<Subject 2> is {second} from <Picture 2>.
<Subject 99> is the test room from <Picture 3>.
<Video 1> is the structural reference for camera and blocking.

summary:
[reference generation] A short deterministic take.

retention_analysis:
<Subject 1>: fully_preserved - assigned appearance.
<Subject 2>: fully_preserved - assigned appearance.
<Subject 99>: fully_preserved - environment.
<Video 1> (camera and editing structure): fully_preserved - the assigned structural role is retained.

detailed_description:
The room is quiet and evenly lit.
'''

TAIL = '''
overall_soundscape:
Quiet room tone.

non_diegetic_music:
N/A'''


def _character(key, label, picture, x=0.0):
    return Character(key, label, picture, f'{label} in a plain costume.', 'blue',
                     {'parent': 'table', 'side': 'south', 'end': 'west',
                      'end_distance': 0.4, 'edge_distance': 0.3, 'direction': 'north',
                      'facing': 'irma' if key == 'niza' else 'niza', 'relation': 'along'})


def _speech(event_id, actor, subject, picture, label, text, start, end,
            addressee='not specified', language='English'):
    return {'event_id': event_id, 'actor': actor, 'subject': subject, 'picture': picture,
            'label': label, 'text': text, 'start': Decimal(str(start)), 'end': Decimal(str(end)),
            'addressee': addressee, 'language': language}


def _packet(characters, shots, speech, duration='4.000', pictures=(3,)):
    spec = base_spec(characters=characters, shots=shots, speech=speech,
                     duration_s=Decimal(duration), environment_pictures=pictures,
                     environment='A plain test room with a <Picture 3> backdrop.')
    registry, rcs = build_take(spec)
    contract, _ = build_semantic_packet(rcs, contract_text(registry),
                                        reference_transport=TRANSPORT)
    return contract


def _two_shot_packet(speech=None, first='Niza', second='Irma'):
    characters = [_character('niza', first, 1), _character('irma', second, 2)]
    shots = [ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'}),
             ShotSpec('shot_02', 1, 48, 95, {'niza': 'visible', 'irma': 'visible'})]
    if speech is None:
        speech = [
            _speech('speech_01', 'irma', 2, 2, second,
                    'why are its systems compatible?', '1.0', '3.2', addressee=first),
            _speech('speech_02', 'niza', 1, 1, first,
                    'Because the interface is calibrated.', '3.4', '3.9', addressee=second),
        ]
    return _packet(characters, shots, speech)


def _document(context, bodies, *, first='Niza', second='Irma'):
    blocks = []
    for shot in context.shots:
        head = f'[Shot {shot.number}]'
        if shot.number > 1:
            head += f' At {format_h3_time(shot.start_s)}, the camera cuts to a new view.'
        blocks.append(head + ' ' + bodies.get(shot.number, 'The characters hold still.'))
    return (HEAD.format(first=first, second=second) + '\n'.join(blocks) + TAIL)


def _stage(packet, document, stage='COMPILER'):
    """The active pipeline without a ComfyUI node: assemble, gate, return."""
    context = fv.context_from_contract(packet)
    plan = build_speech_plan(context)
    assembled, report = expand_speech_slots(document, context, plan)
    prompt, gate = fv.finalize_h3_prompt(assembled, packet, allow_draft=(stage == 'COMPILER'))
    return prompt, gate, report, context, plan


def _slot(index):
    return speech_slot(index)


class TypedIRTests(unittest.TestCase):
    def test_the_delivery_contract_carries_the_protected_events(self):
        contract = _two_shot_packet()
        spec = json.loads(contract.delivery_spec_json)
        self.assertEqual(spec['speech_ir_version'], SPEECH_IR_VERSION)
        self.assertTrue(spec['speech_complete'])
        events = spec['speech_events']
        self.assertEqual([item['event_id'] for item in events], ['speech_01', 'speech_02'])
        self.assertEqual(events[0]['actor_id'], 'irma')
        self.assertEqual(events[0]['subject_number'], 2)
        self.assertEqual(events[0]['picture_number'], 2)
        self.assertEqual(events[0]['start_s'], '1.000')
        self.assertEqual(events[0]['addressee_id'], 'niza')

    def test_one_changed_protected_value_changes_the_contract_hash(self):
        contract = _two_shot_packet()
        spec = json.loads(contract.delivery_spec_json)
        changed = json.loads(contract.delivery_spec_json)
        changed['speech_events'][0]['text'] = 'a different authored line'
        other = replace(contract, delivery_spec_json=_canonical(changed))
        self.assertNotEqual(contract_digest(other), contract_digest(contract))
        self.assertNotEqual(semantic_packet_id(other), semantic_packet_id(contract))
        # The rest of the contract is untouched by that change.
        self.assertEqual(other.obligations, contract.obligations)

    def test_typed_speech_is_read_without_obligation_prose(self):
        contract = _two_shot_packet()
        without = replace(contract, obligations=tuple(
            item for item in contract.obligations if item.category != 'SPEECH'))
        context = fv.context_from_contract(without)
        self.assertEqual(context.speech_source, fv.SPEECH_SOURCE_IR)
        self.assertEqual(len(context.speech), 2)
        self.assertEqual(context.speech[0].text, 'why are its systems compatible?')

    def test_deserialisation_rejects_damaged_protected_events(self):
        contract = _two_shot_packet()
        spec = json.loads(contract.delivery_spec_json)
        context = fv.context_from_contract(contract)
        subjects = context.subjects
        broken = json.loads(json.dumps(spec))
        broken['speech_events'][0]['event_id'] = broken['speech_events'][1]['event_id']
        with self.assertRaises(ValueError):
            deserialize_typed_speech(broken['speech_events'], subjects)
        broken = json.loads(json.dumps(spec))
        broken['speech_events'][0]['actor_id'] = 'nobody'
        with self.assertRaises(ValueError):
            deserialize_typed_speech(broken['speech_events'], subjects)
        broken = json.loads(json.dumps(spec))
        broken['speech_events'][0]['picture_number'] = 1
        with self.assertRaises(ValueError):
            deserialize_typed_speech(broken['speech_events'], subjects)
        broken = json.loads(json.dumps(spec))
        broken['speech_events'][0]['addressee_id'] = 'nobody'
        with self.assertRaises(ValueError):
            deserialize_typed_speech(broken['speech_events'], subjects)
        broken = json.loads(json.dumps(spec))
        broken['speech_events'][0]['text'] = '   '
        with self.assertRaises(ValueError):
            deserialize_typed_speech(broken['speech_events'], subjects)
        broken = json.loads(json.dumps(spec))
        broken['speech_events'][0]['start_s'] = '3.500'
        broken['speech_events'][0]['end_s'] = '3.400'
        with self.assertRaises(ValueError):
            deserialize_typed_speech(broken['speech_events'], subjects)

    def test_missing_or_incomplete_structured_speech_is_an_error(self):
        with self.assertRaises(ValueError) as caught:
            require_structured_speech('No contract here.', {}, set())
        self.assertIn(REQUIRED, str(caught.exception))
        body = ('[SPEECH EVENTS]\n' + json.dumps({
            'schema': SCHEMA, 'complete': False, 'events': [],
            'unresolved': ['line 3: unclear speaker']}) + '\n[/SPEECH EVENTS]')
        with self.assertRaises(ValueError) as caught:
            require_structured_speech(body, {}, set())
        self.assertIn(INCOMPLETE, str(caught.exception))

    def test_a_silent_take_has_an_explicit_contract(self):
        body = ('[SPEECH EVENTS]\n' + json.dumps(silent_speech_block()) + '\n[/SPEECH EVENTS]')
        result = require_structured_speech(body, {}, set())
        self.assertTrue(result['complete'])
        self.assertEqual(result['events'], [])
        # The legacy importer still normalises an authored prose scene; it never
        # invents an event when the structured block is absent and silent.
        fallback = build_speech_block('A silent room.\n[TAKE PROMPT]\nNobody speaks.', {}, {}, set())
        self.assertTrue(fallback['complete'])
        self.assertEqual(fallback['events'], [])

    def test_the_request_carries_the_derived_plan(self):
        contract = _two_shot_packet()
        from spatial_director.director_compiler import build_semantic_request
        request = json.loads(build_semantic_request(contract, 'RCS', semantic_packet_id(contract)))
        assembly = request['context']['speech_assembly']
        self.assertEqual(assembly['mode'], 'deterministic')
        self.assertEqual(assembly['events'][0]['slot'], _slot(1))
        self.assertEqual(assembly['events'][0]['shot_number'], 1)
        self.assertEqual(assembly['events'][0]['voice_number'], 1)
        self.assertEqual(assembly['events'][1]['voice_number'], 2)


class AuthorityTests(unittest.TestCase):
    """A. The artwork never decides speech."""

    def test_arbitrary_artistic_prose_does_not_change_the_block(self):
        contract = _two_shot_packet()
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        prose = 'The chamber hums while Irma hesitates for a long time.'
        first = _document(context, {1: _slot(1), 2: _slot(2)})
        second = _document(context, {1: prose + ' ' + _slot(1), 2: 'Chara listens. ' + _slot(2)})
        one, _ = expand_speech_slots(first, context, plan)
        two, _ = expand_speech_slots(second, context, plan)
        for item in plan.events:
            self.assertEqual(one.count(item.text), 1)
            self.assertEqual(two.count(item.text), 1)
        self.assertIn(prose, two)

    def test_the_spoken_value_comes_from_the_contract_not_the_draft(self):
        contract = _two_shot_packet()
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        draft = _document(context, {1: '<d>[French] Something else entirely.</d>', 2: _slot(2)})
        assembled, report = expand_speech_slots(draft, context, plan)
        self.assertNotIn('Something else entirely.', assembled)
        self.assertIn('<d>[English] why are its systems compatible?</d>', assembled)
        self.assertEqual(len(report['removed_model_dialogue']), 1)

    def test_dialogue_resembling_the_contract_is_still_rewritten(self):
        contract = _two_shot_packet()
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        # The model wrote the right words with the wrong speaker and voice.
        draft = _document(context, {
            1: 'At 00:00.100, <Subject 1> Niza (S9) begins speaking: '
               '<d>[English] why are its systems compatible?</d>',
            2: _slot(2)})
        assembled, report = expand_speech_slots(draft, context, plan)
        self.assertNotIn('(S9)', assembled)
        self.assertEqual(assembled.count('<d>[English] why are its systems compatible?</d>'), 1)
        self.assertIn(plan.events[0].text, assembled)
        self.assertIn('(S1)', plan.events[0].text)
        self.assertEqual(len(report['removed_model_voice_ids']), 1)


class LanguageTests(unittest.TestCase):
    """B. Arbitrary identifiers, scripts and punctuation."""

    def test_non_latin_names_and_quotes(self):
        names = [('alex', 'Алексей', 1), ('yamada', '山田', 2)]
        characters = [_character(key, label, picture) for key, label, picture in names]
        shots = [ShotSpec('shot_01', 0, 0, 95, {'alex': 'visible', 'yamada': 'visible'})]
        speech = [
            _speech('speech_01', 'alex', 1, 1, 'Алексей',
                    '«Мы не знаем — почему?»', '0.5', '1.5', addressee='山田', language='Russian'),
            _speech('speech_02', 'yamada', 2, 2, '山田',
                    '山田は言った：「それは; 3.5 秒だ」', '2.0', '3.0', addressee='Алексей',
                    language='Japanese'),
        ]
        contract = _packet(characters, shots, speech)
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        self.assertEqual([item.event.actor_label for item in plan.events], ['Алексей', '山田'])
        assembled, report = expand_speech_slots(
            _document(context, {1: _slot(1) + ' ' + _slot(2)}, first='Алексей', second='山田'),
            context, plan)
        self.assertIn('<d>[Russian] «Мы не знаем — почему?»</d>', assembled)
        self.assertIn('<d>[Japanese] 山田は言った：「それは; 3.5 秒だ」</d>', assembled)
        self.assertEqual(report['failures'], [])

    def test_unusual_identifiers_are_keys_not_guesses(self):
        characters = [_character("xy'rr-17", "Xy'rr-17", 1),
                      _character('z-001', 'Z-001', 2),
                      _character('glyph', '𓀀', 3)]
        shots = [ShotSpec('shot_01', 0, 0, 95, {"xy'rr-17": 'visible', 'z-001': 'visible',
                                               'glyph': 'visible'})]
        speech = [_speech('e1', "xy'rr-17", 1, 1, "Xy'rr-17", 'The 3.5-second check; done.',
                          '0.5', '1.0', language='English'),
                  _speech('e2', 'z-001', 2, 2, 'Z-001', 'Second — line.', '1.5', '2.0',
                          language='English'),
                  _speech('e3', 'glyph', 3, 3, '𓀀', '𓀀 𓀁 𓀂', '2.5', '3.0',
                          language='Egyptian')]
        spec = base_spec(characters=characters, shots=shots, speech=speech,
                         duration_s=Decimal(4), environment_pictures=(4,))
        registry, rcs = build_take(spec)
        contract, _ = build_semantic_packet(rcs, contract_text(registry),
                                            reference_transport='{"previs":1,"pictures":[1,2,3,4],"audio":[]}')
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        self.assertEqual(len(plan.events), 3)
        bodies = {1: ' '.join(item.slot for item in plan.events)}
        assembled, report = expand_speech_slots(_document(context, bodies), context, plan)
        self.assertEqual(report['failures'], [])
        self.assertEqual(assembled.count('<d>'), 3)


class MontageTests(unittest.TestCase):
    """C. Shot membership and the declared cut convention."""

    def _speech_context(self, shots, speech, duration='4.000'):
        characters = [_character('niza', 'Niza', 1), _character('irma', 'Irma', 2)]
        contract = _packet(characters, shots, speech, duration=duration)
        return fv.context_from_contract(contract)

    def test_one_shot(self):
        context = self._speech_context(
            [ShotSpec('shot_01', 0, 0, 95, {'niza': 'visible', 'irma': 'visible'})],
            [_speech('e1', 'niza', 1, 1, 'Niza', 'One.', '0.5', '1.5')])
        plan = build_speech_plan(context)
        self.assertEqual([item.shot_number for item in plan.events], [1])

    def test_speech_from_zero(self):
        context = self._speech_context(
            [ShotSpec('shot_01', 0, 0, 95, {'niza': 'visible', 'irma': 'visible'})],
            [_speech('e1', 'niza', 1, 1, 'Niza', 'From the first frame.', '0.0', '1.0')])
        plan = build_speech_plan(context)
        self.assertIn('At 00:00.000,', plan.events[0].text)
        self.assertIn('At 00:00.000, <Subject 1> Niza (<Picture 1>)', plan.events[0].text)

    def test_speech_at_the_end_of_the_take(self):
        context = self._speech_context(
            [ShotSpec('shot_01', 0, 0, 95, {'niza': 'visible', 'irma': 'visible'})],
            [_speech('e1', 'niza', 1, 1, 'Niza', 'The last line.', '3.0', '4.0')])
        plan = build_speech_plan(context)
        self.assertEqual(format_h3_time(plan.events[0].event.end_s), '00:04.000')

    def test_a_line_ending_exactly_on_a_cut_does_not_cross_it(self):
        context = self._speech_context(
            [ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'}),
             ShotSpec('shot_02', 1, 48, 95, {'niza': 'visible', 'irma': 'visible'})],
            [_speech('e1', 'niza', 1, 1, 'Niza', 'Ends at the cut.', '1.0', '2.0')])
        plan = build_speech_plan(context)
        self.assertEqual(plan.events[0].crossings, ())

    def test_a_line_crossing_one_cut(self):
        context = self._speech_context(
            [ShotSpec('shot_01', 0, 0, 47, {'niza': 'visible', 'irma': 'visible'}),
             ShotSpec('shot_02', 1, 48, 95, {'niza': 'visible', 'irma': 'visible'})],
            [_speech('e1', 'niza', 1, 1, 'Niza', 'Across the cut.', '1.0', '3.0')])
        plan = build_speech_plan(context)
        self.assertEqual(plan.events[0].crossings, (Decimal('2.0'),))
        assembled, report = expand_speech_slots(
            _document(context, {1: _slot(1), 2: 'The view is closer.'}), context, plan)
        shot1 = assembled.split('[Shot 2]')[0]
        shot2 = assembled.split('[Shot 2]')[1]
        self.assertEqual(shot1.count('<scenetrans>'), 2)
        self.assertIn(render_speech_continuation(plan.events[0].event, context), shot2)
        self.assertEqual(shot2.count('<d>'), 0)
        self.assertEqual(report['failures'], [])

    def test_a_line_crossing_several_cuts(self):
        characters = [_character('niza', 'Niza', 1), _character('irma', 'Irma', 2)]
        shots = [ShotSpec('shot_01', 0, 0, 23, {'niza': 'visible', 'irma': 'visible'}),
                 ShotSpec('shot_02', 1, 24, 47, {'niza': 'visible', 'irma': 'visible'}),
                 ShotSpec('shot_03', 2, 48, 95, {'niza': 'visible', 'irma': 'visible'})]
        contract = _packet(characters, shots,
                           [_speech('e1', 'niza', 1, 1, 'Niza', 'Very long line.', '0.5', '3.5')])
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        self.assertEqual(plan.events[0].crossings, (Decimal('1.0'), Decimal('2.0')))
        assembled, report = expand_speech_slots(
            _document(context, {1: _slot(1)}), context, plan)
        self.assertEqual(assembled.count('<scenetrans>'), 4)
        self.assertEqual(report['failures'], [])

    def test_consecutive_speakers_and_repeated_words(self):
        characters = [_character('niza', 'Niza', 1), _character('irma', 'Irma', 2)]
        shots = [ShotSpec('shot_01', 0, 0, 95, {'niza': 'visible', 'irma': 'visible'})]
        contract = _packet(characters, shots, [
            _speech('e1', 'niza', 1, 1, 'Niza', 'Same words.', '0.5', '1.0'),
            _speech('e2', 'irma', 2, 2, 'Irma', 'Same words.', '1.5', '2.0')])
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        voices = context.voice_numbers()
        self.assertEqual(voices, {'niza': 1, 'irma': 2})
        assembled, report = expand_speech_slots(
            _document(context, {1: _slot(1) + ' ' + _slot(2)}), context, plan)
        self.assertEqual(assembled.count('<d>[English] Same words.</d>'), 2)
        self.assertIn('(S1)', plan.events[0].text)
        self.assertIn('(S2)', plan.events[1].text)
        self.assertEqual(report['failures'], [])

    def test_no_speech(self):
        characters = [_character('niza', 'Niza', 1), _character('irma', 'Irma', 2)]
        shots = [ShotSpec('shot_01', 0, 0, 95, {'niza': 'visible', 'irma': 'visible'})]
        contract = _packet(characters, shots, [])
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        self.assertEqual(plan.events, ())
        assembled, report = expand_speech_slots(
            _document(context, {1: '<d>[English] An invented line.</d>'}), context, plan)
        self.assertNotIn('<d>', assembled)
        self.assertEqual(len(report['removed_model_dialogue']), 1)
        self.assertEqual(report['failures'], [])


class ModelErrorTests(unittest.TestCase):
    """D. A model mistake never becomes a guess about the speaker."""

    def setUp(self):
        self.contract = _two_shot_packet()
        self.context = fv.context_from_contract(self.contract)
        self.plan = build_speech_plan(self.context)

    def _run(self, bodies):
        return expand_speech_slots(_document(self.context, bodies), self.context, self.plan)

    def test_a_missing_slot_is_restored_in_its_shot(self):
        assembled, report = self._run({1: 'Nothing here.', 2: 'Nothing either.'})
        self.assertIn(self.plan.events[0].text, assembled)
        self.assertIn(self.plan.events[1].text, assembled)
        self.assertEqual({item['slot'] for item in report['restored_slots']},
                         {_slot(1), _slot(2)})
        self.assertEqual(report['failures'], [])

    def test_a_duplicated_slot_is_written_once(self):
        assembled, report = self._run({1: f'{_slot(1)} {_slot(1)}', 2: _slot(2)})
        self.assertEqual(assembled.count(self.plan.events[0].text), 1)
        self.assertEqual(len(report['duplicate_slots_removed']), 1)

    def test_a_slot_in_the_wrong_shot_is_moved(self):
        assembled, report = self._run({1: _slot(2), 2: _slot(1)})
        shot1 = assembled.split('[Shot 2]')[0]
        shot2 = assembled.split('[Shot 2]')[1]
        self.assertIn(self.plan.events[0].text, shot1)
        self.assertIn(self.plan.events[1].text, shot2)
        self.assertEqual(len(report['relocated_slots']), 2)

    def test_an_unknown_slot_creates_no_speech(self):
        assembled, report = self._run({1: '{{SD:SPEECH:000099}} ' + _slot(1), 2: _slot(2)})
        self.assertNotIn('{{SD:SPEECH:000099}}', assembled)
        self.assertEqual(len(report['unknown_slots_removed']), 1)
        self.assertEqual(assembled.count('<d>'), 2)

    def test_reordered_slots_stay_with_their_events(self):
        assembled, report = self._run({1: f'{_slot(2)} {_slot(1)}', 2: ''})
        shot1 = assembled.split('[Shot 2]')[0]
        self.assertIn(render_speech_event(self.plan.events[1].event, self.context), assembled)
        self.assertEqual(len(report['relocated_slots']), 1)
        self.assertIn(self.plan.events[0].text, shot1)

    def test_a_model_written_line_is_not_a_speech_source(self):
        assembled, report = self._run({
            1: 'Irma whispers to Niza: <d>[English] a line nobody authored</d>',
            2: _slot(2)})
        self.assertNotIn('a line nobody authored', assembled)
        self.assertEqual(assembled.count('<d>'), 2)
        self.assertEqual(report['failures'], [])

    def test_every_protected_event_is_compiled_exactly_once(self):
        assembled, report = self._run({1: _slot(1), 2: _slot(2)})
        verification = verify_compiled_speech(assembled, self.context, self.plan)
        self.assertEqual(verification['expected_events'], 2)
        self.assertEqual(verification['compiled_events'], 2)
        for name in ('speaker_binding', 'dialogue_integrity', 'timing_integrity',
                     'voice_integrity', 'continuity_integrity'):
            self.assertEqual(verification[name], 'PASS')

    def test_recompiling_a_compiled_prompt_changes_nothing(self):
        contract = self.contract
        draft = _document(self.context, {1: _slot(1), 2: _slot(2)})
        first, gate, report, context, plan = _stage(contract, draft)
        second, gate2, report2, _, _ = _stage(contract, first)
        self.assertEqual(second, first)
        self.assertEqual(report2['restored_slots'], [])
        self.assertEqual(report2['duplicate_slots_removed'], [])
        self.assertEqual(report2['relocated_slots'], [])
        self.assertEqual(gate2.checks, gate.checks)


class NoHeuristicFallbackTests(unittest.TestCase):
    """E. The active mode never calls the old speaker/timing heuristics."""

    def test_the_structured_pipeline_without_any_heuristic(self):
        contract = _two_shot_packet()
        document = _document(self._context(contract), {1: _slot(1), 2: _slot(2)})
        targets = [
            ('spatial_director.speech_events._speaker_key', AssertionError('heuristic speaker')),
            ('spatial_director.speech_events._timing', AssertionError('heuristic timing')),
            ('spatial_director.director_compiler.final_validation._identify_tags',
             AssertionError('heuristic tag identification')),
            ('spatial_director.director_compiler.final_validation._attributed_speaker',
             AssertionError('heuristic attribution')),
            ('spatial_director.director_compiler.final_validation._repair_voice_binding',
             AssertionError('heuristic voice repair')),
            ('spatial_director.director_compiler.final_validation._repair_speech_time',
             AssertionError('heuristic time repair')),
        ]
        with patch(targets[0][0], side_effect=targets[0][1]), \
                patch(targets[1][0], side_effect=targets[1][1]), \
                patch(targets[2][0], side_effect=targets[2][1]), \
                patch(targets[3][0], side_effect=targets[3][1]), \
                patch(targets[4][0], side_effect=targets[4][1]), \
                patch(targets[5][0], side_effect=targets[5][1]):
            prompt, gate, report, context, plan = _stage(contract, document)
        self.assertEqual(dict(gate.checks)['speech'], fv.PASS)
        self.assertFalse(any(item.code.startswith('SPEECH_') for item in gate.findings))
        self.assertEqual(report['failures'], [])
        for item in plan.events:
            self.assertEqual(prompt.count(item.text), 1)

    def test_the_context_reports_the_structured_source(self):
        context = self._context(_two_shot_packet())
        self.assertEqual(context.speech_source, fv.SPEECH_SOURCE_IR)
        self.assertTrue(context.deterministic_speech)

    def test_a_legacy_contract_still_uses_the_archived_path(self):
        contract = replace(_two_shot_packet(), delivery_spec_json='')
        context = fv.context_from_contract(contract)
        self.assertEqual(context.speech_source, fv.SPEECH_SOURCE_LEGACY)
        self.assertFalse(context.deterministic_speech)

    def _context(self, contract):
        return fv.context_from_contract(contract)


class RealRegressionTests(unittest.TestCase):
    """F. The last failing artistic phrasing is irrelevant to speech."""

    def test_the_reported_phrasing_does_not_decide_the_speaker(self):
        contract = _two_shot_packet()
        context = fv.context_from_contract(contract)
        plan = build_speech_plan(context)
        paragraph = ('<Picture 3> (Irma) continues without pause; from 5.000 to 8.300 she says '
                     'in English: "why are its systems compatible with human biology?"')
        draft = _document(context, {1: paragraph, 2: 'Chara listens.'})
        assembled, report = expand_speech_slots(draft, context, plan)
        # The artistic paragraph is ordinary prose.  It stays verbatim, it is not a
        # <d> line, and it cannot move the speaker, the words, the language or the
        # protected interval.
        self.assertIn(paragraph, assembled)
        self.assertEqual(assembled.count('<d>'), 2)
        self.assertIn('<d>[English] why are its systems compatible?</d>', assembled)
        self.assertEqual(assembled.count(plan.events[0].text), 1)
        self.assertEqual(report['failures'], [])
        self.assertEqual(report['removed_model_voice_ids'], [])


class SkillRevisionTests(unittest.TestCase):
    """The two SKILL revisions carry the same mandatory section."""

    def test_the_section_is_identical_for_both_stages(self):
        from spatial_director.director_compiler.speech_assembly import skill_section
        self.assertEqual(skill_section('COMPILER'), SKILL_SECTION)
        self.assertTrue(CORRECTOR_SECTION.startswith(SKILL_SECTION))
        for line in SKILL_SECTION.splitlines():
            if not line.strip():
                continue
            self.assertIn(line, CORRECTOR_SECTION)

    def test_both_skill_documents_contain_the_mandatory_section(self):
        compiler = (SKILLS / 'compiler_deterministic_speech.md').read_text(encoding='utf-8')
        corrector = (SKILLS / 'corrector_deterministic_speech.md').read_text(encoding='utf-8')
        for line in SKILL_SECTION.splitlines():
            if not line.strip():
                continue
            self.assertIn(line, compiler)
            self.assertIn(line, corrector)
        self.assertIn('Do not assign speech to listeners.', corrector)
        self.assertIn('keep it byte for byte', corrector)


class GenerativeTests(unittest.TestCase):
    """G. Fixed-seed generative proof of the deterministic invariant."""

    STABLE = 'stable seed'

    def _context(self, characters, shots, events):
        subjects = tuple(fv.CanonicalSubject(key, label, subject, picture)
                         for key, label, subject, picture in characters)
        canonical = []
        by_id = {item.entity_id: item for item in subjects}
        for event in events:
            subject = by_id[event['actor']]
            addressee = by_id.get(event.get('addressee'))
            canonical.append(fv.CanonicalSpeech(
                event_id=event['event_id'], actor_id=event['actor'],
                actor_label=subject.label, subject_number=subject.subject_number,
                picture_number=subject.picture_number, language=event['language'],
                text=event['text'], start_s=Decimal(event['start']),
                end_s=Decimal(event['end']),
                addressee_id=addressee.entity_id if addressee else None,
                addressee_label=addressee.label if addressee else None,
                addressee_number=addressee.subject_number if addressee else None))
        return fv.PromptContext(
            source='generative', subjects=subjects, speech=tuple(canonical),
            shots=tuple(fv.CanonicalShot(f'shot_{number:02d}', number,
                                         Decimal(str(start)), Decimal(str(end)))
                        for number, (start, end) in enumerate(shots, 1)),
            duration_s=Decimal(str(shots[-1][1])),
            speech_source=fv.SPEECH_SOURCE_IR)

    ALPHABETS = ['Алексей', '山田', '𓀀', "Xy'rr-17", 'Z-001', 'Niza', 'Irma', 'Ada',
                 'Grace', 'Космос']
    LANGUAGES = ['English', 'Russian', 'Japanese', 'French', 'Arabic', 'Na’vi']
    PUNCTUATION = ['Why?', 'Because; it is 3.5 seconds.', 'A — B.', "Don't stop.",
                   'He said "go".', '(quietly)', 'One, two, three.', '山田。']

    def _scene(self, rng):
        count = rng.randint(1, 4)
        characters = [(f'char_{index}', rng.choice(self.ALPHABETS), index + 1, index + 1)
                      for index in range(count)]
        shot_count = rng.randint(1, 4)
        cuts = sorted(rng.sample(range(1, 10), shot_count - 1))
        bounds = [0.0] + [float(value) for value in cuts] + [10.0]
        shots = [(bounds[index], bounds[index + 1]) for index in range(shot_count)]
        events = []
        for index in range(rng.randint(0, 4)):
            actor = rng.choice(characters)
            start = rng.randint(0, 85) / 10
            end = min(start + rng.randint(2, 15) / 10, 10.0)
            if start >= end:
                continue
            addressee = rng.choice(characters)
            events.append({'event_id': f'e{index}', 'actor': actor[0],
                           'language': rng.choice(self.LANGUAGES),
                           'text': rng.choice(self.PUNCTUATION),
                           'start': f'{start:.1f}', 'end': f'{end:.1f}',
                           'addressee': addressee[0] if addressee[0] != actor[0] else None})
        return characters, shots, events

    def _draft(self, context, plan, rng):
        bodies = {}
        for shot in context.shots:
            base = rng.choice(['The camera holds.', 'A wide view.', 'Two figures stand.'])
            slots = [item.slot for item in plan.for_shot(shot.number)]
            if slots and rng.random() < 0.25:
                slots = []
            elif slots and rng.random() < 0.2:
                slots = slots + [slots[0]]
            elif slots and rng.random() < 0.2:
                slots = list(reversed(slots))
            chosen = list(slots)
            if chosen and rng.random() < 0.2:
                chosen[0] = '{{SD:SPEECH:999999}}'
            bodies[shot.number] = ' '.join([base] + chosen)
        if rng.random() < 0.2 and context.speech:
            bodies[context.shots[0].number] += ' <d>[Klingon] invented words</d>'
        return _document(context, bodies)

    def test_one_thousand_generated_scenes(self):
        rng = random.Random(20261213)
        for iteration in range(1000):
            characters, shots, events = self._scene(rng)
            context = self._context(characters, shots, events)
            plan = build_speech_plan(context)
            draft = self._draft(context, plan, rng)
            assembled, report = expand_speech_slots(draft, context, plan)
            with self.subTest(iteration=iteration):
                self.assertEqual(report['failures'], [])
                self.assertEqual(report['compiled_events'], len(plan.events))
                self.assertNotIn('{{SD:SPEECH:', assembled)
                self.assertEqual(assembled.count('<d>'), len(plan.events))
                for item in plan.events:
                    shot_text = assembled.split(f'[Shot {item.shot_number}]')[-1]
                    if item.shot_number < len(context.shots):
                        shot_text = shot_text.split(
                            f'[Shot {item.shot_number + 1}]')[0]
                    self.assertIn(item.text, shot_text)
                again, _ = expand_speech_slots(assembled, context, plan)
                self.assertEqual(again, assembled)


if __name__ == '__main__':
    unittest.main()
