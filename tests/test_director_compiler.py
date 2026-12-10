"""Director Compiler contract, performance, spatial and speech tests."""
from __future__ import annotations

from decimal import Decimal
import json
from pathlib import Path
import unittest

from spatial_director.director_compiler import (DirectorError, assemble_h3, build_packet,
                                                dump_packet, load_packet, packet_id,
                                                parse_rcs, validate_performance,
                                                verify_protected)
from spatial_director.director_compiler.contracts import format_seconds
from spatial_director.director_compiler.performance import PerformanceError
from spatial_director.director_compiler.rcs_adapter import RcsError

from director_fixtures import (Character, ShotSpec, TakeSpec, base_spec, build_take,
                               contract_text, response_for)

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / 'fixtures'


def packet_from(spec):
    registry, rcs = build_take(spec)
    packet, request = build_packet(rcs, contract_text(registry))
    return packet, request, rcs, registry


def event(source_id, kind, text, *, actor=None, start='0.000', end='2.000', target=None,
          speech=None):
    body = {'source_id': source_id, 'kind': kind, 'text': text,
            'start_s': start, 'end_s': end}
    if actor is not None:
        body['actor_id'] = actor
    if target is not None:
        body['target_id'] = target
    if speech is not None:
        body['speech_event_id'] = speech
    return body


class ContractTests(unittest.TestCase):
    def test_valid_rcs_parses_with_matching_facts(self):
        registry, rcs = build_take(base_spec())
        card = parse_rcs(rcs, registry)
        self.assertEqual(len(card.identities), 2)
        self.assertEqual(len(card.shots), 1)
        self.assertEqual(card.shots[0].first_frame, 0)
        self.assertEqual(card.shots[0].last_frame, 47)

    def test_unknown_rcs_format_is_rejected(self):
        registry, rcs = build_take(base_spec())
        broken = rcs.replace('RESOLVED CINEMATIC SCENE v1.0d', 'SOME OTHER SCENE', 1)
        with self.assertRaises(RcsError):
            parse_rcs(broken, registry)

    def test_broken_spatial_facts_are_rejected(self):
        registry, rcs = build_take(base_spec())
        with self.assertRaises(DirectorError):
            build_packet(rcs, '{"schema": "spatialdirector.semantic_facts/9.9"}')

    def test_mismatched_takes_are_rejected(self):
        registry, rcs = build_take(base_spec())
        broken = rcs.replace('Take: Test take / 2.000 s', 'Take: Test take / 3.000 s', 1)
        with self.assertRaises(RcsError):
            parse_rcs(broken, registry)
        registry2, rcs2 = build_take(base_spec(duration_s=Decimal(3)))
        broken = rcs2.replace('frames 0–47', 'frames 0–46', 1)
        with self.assertRaises(RcsError):
            parse_rcs(broken, registry2)

    def test_identities_pictures_and_subjects_are_stable(self):
        first, _, _, _ = packet_from(base_spec())
        second, _, _, _ = packet_from(base_spec())
        self.assertEqual([item.to_json() for item in first.subjects],
                         [item.to_json() for item in second.subjects])
        self.assertEqual([item.entity_id for item in first.subjects], ['niza', 'irma'])
        self.assertEqual([item.picture_number for item in first.subjects], [1, 2])
        self.assertEqual([item.subject_number for item in first.subjects], [1, 2])

    def test_video_reference_is_assigned_automatically(self):
        packet, request, _, _ = packet_from(base_spec(include_video_line=False))
        self.assertEqual(packet.video_number, 1)
        self.assertTrue(any('Video 1' in item for item in packet.diagnostics))
        prompt = self._prompt(packet)
        self.assertIn('<Video 1>', prompt)

    def test_director_request_is_json_only(self):
        packet, request, _, _ = packet_from(base_spec())
        payload = json.loads(request)
        self.assertEqual(payload['schema'], 'spatialdirector.director_request/1')
        self.assertEqual(payload['packet_id'], packet_id(packet))
        self.assertTrue(request.lstrip().startswith('{'))
        self.assertNotIn('cinematic performance editor', request)
        self.assertNotIn('[DIRECTOR REQUEST]', request)
        self.assertTrue((ROOT / 'spatial_director/skills/director_performance.md').exists())

    def test_packet_round_trip_and_tamper_detection(self):
        packet, _, _, _ = packet_from(base_spec())
        text = dump_packet(packet)
        restored, digest = load_packet(text)
        self.assertEqual(restored.to_json(), packet.to_json())
        self.assertEqual(digest, packet_id(packet))
        data = json.loads(text)
        data['packet']['world_text'] = data['packet']['world_text'] + ' tampered'
        with self.assertRaises(DirectorError):
            load_packet(json.dumps(data))

    @staticmethod
    def _prompt(packet):
        registry_events = {}
        for source in packet.performance_sources:
            registry_events.setdefault(source.shot_id, []).append(
                event(source.source_id, 'gesture', 'stays still',
                      actor=packet.subjects[0].entity_id,
                      start=str(packet.shot_map()[source.shot_id].start_s),
                      end=str(packet.shot_map()[source.shot_id].end_s)))
        response = response_for(packet, registry_events)
        performance = validate_performance(response, packet)
        return assemble_h3(packet, performance)


class PerformanceTests(unittest.TestCase):
    def setUp(self):
        self.packet, self.request, _, _ = packet_from(base_spec())
        self.source = self.packet.performance_sources[0].source_id

    def validate(self, events, **overrides):
        response = response_for(self.packet, {'shot_01': events}, **overrides)
        return validate_performance(response, self.packet)

    def assert_rejected(self, events, fragment, **overrides):
        with self.assertRaises(PerformanceError) as caught:
            self.validate(events, **overrides)
        self.assertIn(fragment, str(caught.exception))

    def test_emotion_and_expression_are_preserved(self):
        performance = self.validate([
            event(self.source, 'emotion', 'quietly afraid', actor='niza'),
            event(self.source, 'expression', 'thoughtful and uneasy', actor='irma'),
        ])
        prompt = assemble_h3(self.packet, performance)
        self.assertIn('Niza is quietly afraid', prompt)
        self.assertIn("Irma's expression is thoughtful and uneasy", prompt)

    def test_head_turn_and_gaze_use_target_ids(self):
        performance = self.validate([
            event(self.source, 'head_turn', 'lifts her head and turns it', actor='niza',
                  target='irma', start='1.000', end='1.000'),
            event(self.source, 'gaze', 'holds her gaze steady', actor='irma', target='niza'),
        ])
        prompt = assemble_h3(self.packet, performance)
        self.assertIn('Niza lifts her head and turns it toward Irma', prompt)
        self.assertIn('Irma holds her gaze steady toward Niza', prompt)
        self.assertIn('At 1.000 s', prompt)

    def test_anatomical_left_hand_is_a_valid_gesture(self):
        performance = self.validate([
            event(self.source, 'gesture', 'raises her left hand', actor='niza')])
        self.assertIn('Niza raises her left hand', assemble_h3(self.packet, performance))

    def test_body_turn_is_rejected(self):
        self.assert_rejected([event(self.source, 'gesture', 'turns her body toward the table',
                                    actor='niza')],
                             'changes body orientation')
        self.assert_rejected([event(self.source, 'gesture', 'turns left', actor='niza')],
                             'turns the body to a side')
        self.assert_rejected([event(self.source, 'body_orientation', 'faces north',
                                    actor='niza')],
                             'spatial instruction')
        performance = self.validate([
            event(self.source, 'head_turn', 'turns her head to the left', actor='niza')])
        self.assertIn('turns her head to the left', assemble_h3(self.packet, performance))

    def test_station_change_is_rejected(self):
        self.assert_rejected([event(self.source, 'gesture', 'moves to the left side of the table',
                                    actor='niza')], 'moves or re-stations')
        self.assert_rejected([event(self.source, 'gesture', 'steps behind the table',
                                    actor='niza')], 'moves or re-stations')

    def test_unknown_identity_shot_and_source_are_rejected(self):
        self.assert_rejected([event(self.source, 'gesture', 'waves', actor='stranger')],
                             'unknown actor_id')
        self.assert_rejected([event(self.source, 'gesture', 'waves', actor='niza',
                                    target='ghost')], 'unknown target_id')
        self.assert_rejected([event('performance_99_99', 'gesture', 'waves', actor='niza')],
                             'unknown source_id')
        response = response_for(self.packet, {'shot_99': [
            event(self.source, 'gesture', 'waves', actor='niza')]})
        with self.assertRaises(PerformanceError) as caught:
            validate_performance(response, self.packet)
        self.assertIn('unknown shot_id', str(caught.exception))

    def test_time_outside_the_shot_is_rejected(self):
        self.assert_rejected([event(self.source, 'gesture', 'waves', actor='niza',
                                    start='0.500', end='2.500')], 'outside shot_01')

    def test_lighting_and_fade_are_preserved(self):
        performance = self.validate([
            event(self.source, 'lighting',
                  'the laboratory lights dim progressively and the room fades to black',
                  start='0.000', end='2.000')])
        prompt = assemble_h3(self.packet, performance)
        self.assertIn('the laboratory lights dim progressively and the room fades to black',
                      prompt)

    def test_unresolved_action_blocks_compilation(self):
        performance = self.validate([], unresolved=[
            {'source_id': self.source, 'reason': 'no safe artistic wording'}])
        self.assertFalse(performance.complete)
        with self.assertRaises(DirectorError) as caught:
            assemble_h3(self.packet, performance)
        self.assertIn('performance is incomplete', str(caught.exception))

    def test_silently_dropped_source_is_rejected(self):
        self.assert_rejected([], 'silently dropped')

    def test_h3_headings_references_and_dialogue_cannot_be_added(self):
        for text, fragment in (
                ('subject_definitions: rewrite', 'H3 section heading'),
                ('she looks at <Picture 2>', 'Picture, Subject, Video'),
                ('she says "hello there"', 'quoted dialogue'),
                ('she counts to 3', 'numeric'),
        ):
            self.assert_rejected([event(self.source, 'gesture', text, actor='niza')], fragment)

    def test_packet_identity_must_be_echoed(self):
        response = response_for(self.packet, {'shot_01': [
            event(self.source, 'gesture', 'waves', actor='niza')]})
        data = json.loads(response)
        data['packet_id'] = '0' * 64
        with self.assertRaises(PerformanceError) as caught:
            validate_performance(json.dumps(data), self.packet)
        self.assertIn('packet_id does not match', str(caught.exception))


class SpatialTests(unittest.TestCase):
    def setUp(self):
        self.packet, self.request, self.rcs, self.registry = packet_from(base_spec())

    def test_protected_fragments_cannot_be_replaced(self):
        source = self.packet.performance_sources[0].source_id
        performance = validate_performance(response_for(self.packet, {'shot_01': [
            event(source, 'gesture', 'waves', actor='niza')]}), self.packet)
        prompt = assemble_h3(self.packet, performance)
        self.assertEqual(verify_protected(self.packet, prompt), ())
        tampered = prompt.replace(self.packet.shots[0].camera_text, 'A different camera.')
        self.assertTrue(verify_protected(self.packet, tampered))

    def test_cast_order_visibility_and_absent_characters(self):
        spec = base_spec()
        spec.shots[0].states = {'niza': 'visible', 'irma': 'unresolved'}
        packet, _, _, _ = packet_from(spec)
        shot = packet.shots[0]
        self.assertEqual(shot.visible_ids, ('niza',))
        self.assertEqual(dict(shot.character_states)['irma'], 'U')
        source = packet.performance_sources[0].source_id
        performance = validate_performance(response_for(packet, {'shot_01': [
            event(source, 'gesture', 'waves', actor='niza')]}), packet)
        prompt = assemble_h3(packet, performance)
        self.assertIn('niza', prompt.lower())
        self.assertIn('visibility unresolved', prompt)
        self.assertNotIn('Irma, visible in frame', prompt)
    def test_offscreen_character_is_not_added_to_the_frame(self):
        spec = base_spec()
        spec.shots[0].states = {'niza': 'visible', 'irma': 'outside'}
        packet, request, _, _ = packet_from(spec)
        self.assertEqual(packet.shots[0].visible_ids, ('niza',))
        self.assertIn('"position": "outside the frame"', request)
        source = packet.performance_sources[0].source_id
        performance = validate_performance(response_for(packet, {'shot_01': [
            event(source, 'gesture', 'waves', actor='niza')]}), packet)
        prompt = assemble_h3(packet, performance)
        self.assertIn('Irma | <Subject 2> | Picture 2 | outside the frame at opening.', prompt)
        self.assertNotIn('Irma, visible in frame', prompt)

    def test_camera_and_character_movement_are_preserved(self):
        spec = base_spec()
        spec.shots[0].camera_move = {'start': 0.0, 'end': 2.0, 'distance': 0.4,
                                     'toward': 'east'}
        spec.shots[0].changes_text = ('From 00:00.000 to 00:02.000, the camera moves 0.4 m '
                                      'toward east. Niza walks 0.5 m toward east.')
        spec.shots[0].character_moves = [
            {'key': 'niza', 'start': 0.5, 'end': 1.5, 'distance': 0.5, 'toward': 'east'}]
        packet, _, _, _ = packet_from(spec)
        source = packet.performance_sources[0].source_id
        performance = validate_performance(response_for(packet, {'shot_01': [
            event(source, 'gesture', 'waves', actor='niza')]}), packet)
        prompt = assemble_h3(packet, performance)
        self.assertIn('the camera moves 0.4 m toward east', prompt)
        self.assertIn('Niza walks 0.5 m toward east', prompt)

    def test_more_than_two_characters_and_no_support_still_compile(self):
        spec = TakeSpec(
            characters=[Character(f'c{index}', f'Actor {index}', index + 1, 'Appearance.',
                                  'blue', None) for index in range(1, 6)],
            objects=[],
            shots=[ShotSpec('shot_01', 0, 0, 23,
                            {f'c{index}': 'visible' for index in range(1, 6)},
                            performance_text='A one-shot take.')],
            staging='Five characters stand in the open space.',
            duration_s=Decimal(1),
        )
        packet, request, _, _ = packet_from(spec)
        self.assertEqual(len(packet.subjects), 5)
        self.assertIn('Five characters stand in the open space.', packet.world_text)
        source = packet.performance_sources[0].source_id
        performance = validate_performance(response_for(packet, {'shot_01': [
            event(source, 'gesture', 'stay still', actor=f'c{index}', start='0.000',
                  end='1.000')
            for index in range(1, 6)]}), packet)
        prompt = assemble_h3(packet, performance)
        for index in range(1, 6):
            self.assertIn(f'<Subject {index}>', prompt)

    def test_zero_character_take_compiles(self):
        spec = TakeSpec(characters=[], objects=[], duration_s=Decimal(1),
                        shots=[ShotSpec('shot_01', 0, 0, 23, {},
                                        performance_text='An empty room.')],
                        environment_pictures=(1,))
        packet, request, _, _ = packet_from(spec)
        performance = validate_performance(response_for(packet, {'shot_01': [
            {'source_id': packet.performance_sources[0].source_id, 'kind': 'atmosphere',
             'text': 'the room stays empty', 'start_s': '0.000', 'end_s': '1.000'}]}), packet)
        prompt = assemble_h3(packet, performance)
        self.assertIn('No characters are present in this take.', packet.world_text)
        self.assertNotIn('<Subject 1> is', prompt)

    def test_single_character_take_compiles(self):
        spec = TakeSpec(
            characters=[Character('solo', 'Solo', 1, 'Solo appearance.', 'blue', None)],
            objects=[],
            shots=[ShotSpec('shot_01', 0, 0, 23, {'solo': 'visible'},
                            performance_text='Solo waits.')],
            duration_s=Decimal(1))
        packet, _, _, _ = packet_from(spec)
        self.assertEqual(len(packet.subjects), 1)
        performance = validate_performance(response_for(packet, {'shot_01': [
            event('performance_01_01', 'emotion', 'quietly afraid', actor='solo',
                  start='0.000', end='1.000')]}), packet)
        prompt = assemble_h3(packet, performance)
        self.assertIn('<Subject 1> is Solo from <Picture 1>.', prompt)
        self.assertIn('Solo is quietly afraid', prompt)

    def test_five_shots_and_cross_cut_speech(self):
        characters = [Character('irma', 'Irma', 1, 'Irma.', 'blue',
                                {'parent': 'table', 'side': 'south', 'end': 'west',
                                 'direction': 'north'}),
                      Character('chara', 'Chara', 2, 'Chara.', 'orange',
                                {'parent': 'table', 'side': 'north', 'end': 'west',
                                 'direction': 'south'})]
        bounds = [(0, 38), (39, 62), (63, 121), (122, 167), (168, 239)]
        shots = [ShotSpec(f'shot_{index + 1:02d}', index, first, last,
                          {'irma': 'visible', 'chara': 'visible'},
                          performance_text='An authored moment.')
                 for index, (first, last) in enumerate(bounds)]
        spec = TakeSpec(
            characters=characters,
            objects=[{'key': 'table', 'label': 'Work table', 'kind': 'object'}],
            shots=shots, duration_s=Decimal(10),
            speech=[{'event_id': 'speech_01', 'actor': 'irma', 'label': 'Irma', 'subject': 1,
                     'picture': 1, 'start': 2.6, 'end': 5.05, 'text': 'Why is it compatible?',
                     'addressee': 'Chara', 'language': 'English'}])
        packet, _, _, _ = packet_from(spec)
        self.assertEqual([(format_seconds(shot.start_s), format_seconds(shot.end_s))
                          for shot in packet.shots],
                         [('0.000', '1.625'), ('1.625', '2.625'), ('2.625', '5.083333'),
                          ('5.083333', '7.000'), ('7.000', '10.000')])
        events = {}
        for shot in packet.shots:
            for source in packet.sources_for(shot.shot_id):
                events.setdefault(shot.shot_id, []).append(
                    event(source.source_id, 'gesture', 'stays still', actor='irma',
                          start=format_seconds(shot.start_s),
                          end=format_seconds(shot.end_s)))
        performance = validate_performance(response_for(packet, events), packet)
        prompt = assemble_h3(packet, performance)
        self.assertEqual(prompt.count('<d>[English] Why is it compatible?</d>'), 1)
        self.assertIn('continues the English line A1', prompt)
        self.assertEqual(prompt.count(', speaks'), 1)

    def test_no_dialogue_take_has_no_dialogue(self):
        packet, _, _, _ = packet_from(base_spec())
        performance = validate_performance(response_for(packet, {'shot_01': [
            event(packet.performance_sources[0].source_id, 'gesture', 'waves', actor='niza')]}),
            packet)
        prompt = assemble_h3(packet, performance)
        self.assertNotIn('<d>', prompt)
        self.assertIn('No dialogue is present in this take.', prompt)
        self.assertIn('N/A', prompt)


class SpeechTests(unittest.TestCase):
    def setUp(self):
        spec = base_spec()
        spec.speech = [{'event_id': 'speech_01', 'actor': 'irma', 'label': 'Irma',
                        'subject': 2, 'picture': 2, 'start': 0.5, 'end': 1.5,
                        'text': 'why are its systems compatible?', 'addressee': 'Niza',
                        'language': 'English'}]
        spec.shots[0].performance_text = 'Irma speaks quietly.'
        self.packet, _, self.rcs, self.registry = packet_from(spec)
        self.source = self.packet.performance_sources[0].source_id

    def test_speech_text_language_speaker_addressee_and_times(self):
        performance = validate_performance(response_for(self.packet, {'shot_01': [
            event(self.source, 'gesture', 'holds still', actor='irma'),
            event(self.source, 'articulation', 'speaks with only her lips moving',
                  actor='irma', speech='speech_01', start='0.500', end='1.500')]}),
            self.packet)
        prompt = assemble_h3(self.packet, performance)
        self.assertIn('<d>[English] why are its systems compatible?</d>', prompt)
        self.assertEqual(prompt.count('why are its systems compatible?'), 1)
        self.assertIn('Irma, visible in frame, speaks to Niza', prompt)
        self.assertIn('from 0.500 to 1.500 s', prompt)

    def test_dialogue_cannot_be_added_or_rewritten(self):
        with self.assertRaises(PerformanceError) as caught:
            validate_performance(response_for(self.packet, {'shot_01': [
                event(self.source, 'delivery', 'why are its systems compatible?',
                      actor='irma', speech='speech_01', start='0.500', end='1.500')]}),
                self.packet)
        self.assertIn('reproduces authored dialogue', str(caught.exception))

    def test_unknown_speech_event_is_rejected(self):
        with self.assertRaises(PerformanceError) as caught:
            validate_performance(response_for(self.packet, {'shot_01': [
                event(self.source, 'articulation', 'her lips move', actor='irma',
                      speech='speech_99', start='0.500', end='1.500')]}), self.packet)
        self.assertIn('unknown speech_event_id', str(caught.exception))

    def test_incomplete_speech_contract_is_rejected(self):
        registry, rcs = build_take(base_spec())
        from dataclasses import replace
        from spatial_director.semantic_v2.contract import contract_from_registry, dump_contract
        broken = replace(registry, speech_complete=False,
                         speech_unresolved=('unresolved speaker',))
        with self.assertRaises(DirectorError):
            build_packet(rcs, dump_contract(contract_from_registry(broken)))


@unittest.skipUnless((FIXTURES / 'director_rcs.txt').exists() and
                     (FIXTURES / 'director_spatial_facts.json').exists() and
                     (FIXTURES / 'director_response_example.json').exists(),
                     'real LAB-03 director fixtures are not present')
class RealTakeIntegrationTests(unittest.TestCase):
    """The saved LAB-03 take: four cuts, ten seconds, four characters."""

    @classmethod
    def setUpClass(cls):
        cls.rcs = (FIXTURES / 'director_rcs.txt').read_text(encoding='utf-8')
        cls.facts = (FIXTURES / 'director_spatial_facts.json').read_text(encoding='utf-8')
        cls.response = (FIXTURES / 'director_response_example.json').read_text(encoding='utf-8')
        cls.packet, cls.request = build_packet(cls.rcs, cls.facts)
        cls.performance = validate_performance(cls.response, cls.packet)
        cls.prompt = assemble_h3(cls.packet, cls.performance)

    def test_take_shape(self):
        self.assertEqual(len(self.packet.shots), 4)
        self.assertEqual(self.packet.duration_s, Decimal('10'))
        self.assertEqual(len(self.packet.subjects), 4)
        self.assertEqual([item.picture_number for item in self.packet.subjects], [1, 2, 3, 4])
        self.assertEqual(len(self.packet.environment_pictures), 5)
        self.assertEqual(self.packet.video_number, 1)

    def test_six_fields_appear_once(self):
        lines = self.prompt.splitlines()
        for heading in ('subject_definitions:', 'summary:', 'retention_analysis:',
                        'detailed_description:', 'overall_soundscape:',
                        'non_diegetic_music:'):
            self.assertEqual(lines.count(heading), 1, heading)

    def test_protected_scene_survives(self):
        self.assertEqual(verify_protected(self.packet, self.prompt), ())
        for shot in self.packet.shots:
            self.assertIn(shot.camera_text, self.prompt)
            self.assertIn(shot.composition_text, self.prompt)
        self.assertIn('Torso faces west toward Tair', self.prompt)
        self.assertIn('Torso faces east toward Chara', self.prompt)
        self.assertNotIn('torso faces south', self.prompt.lower())
        self.assertNotIn('body faces south', self.prompt.lower())

    def test_dialogue_is_written_once(self):
        self.assertEqual(
            self.prompt.count('<d>[English] why are its systems compatible with human biology?'
                              '</d>'), 1)

    def test_shot_three_visibility_and_shot_four_composition(self):
        shot_three = self.packet.shots[2]
        self.assertEqual(shot_three.visible_ids, ('tair',))
        self.assertEqual(dict(shot_three.character_states)['irma'], 'U')
        shot_four = self.packet.shots[3]
        self.assertEqual(len(shot_four.visible_ids), 3)
        self.assertIn('camera moves 0.57 m toward south', self.prompt)
        self.assertIn('laboratory lights dim progressively', self.prompt)
        self.assertIn('green elements glow softly', self.prompt)

    def test_length_statistics_are_modest(self):
        stats = dict(self.packet.stats)
        self.assertLess(stats['protected_characters'], stats['rcs_characters'])
        self.assertLess(len(self.prompt.split()), 6000)


if __name__ == '__main__':
    unittest.main()
