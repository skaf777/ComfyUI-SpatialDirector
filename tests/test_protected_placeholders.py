"""Protected placeholder mode of the Director Compiler.

The tests use the real LAB-03 RCS v2.1 card and the SPATIAL_FACTS_JSON of the same Render.
The intermediate answer is prepared by hand: it only places the canonical tokens.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import unittest

from spatial_director.director_compiler import (PLACEHOLDER_DRAFT_SCHEMA, DirectorError,
                                                PlaceholderError, assemble_h3, build_packet,
                                                build_placeholder_packet, coverage_report,
                                                dump_protected_packet, expand_placeholders,
                                                load_protected_packet, parse_placeholder_draft,
                                                placeholder_packet_id, validate_performance,
                                                validate_placeholder_usage)

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / 'fixtures'
RCS = FIXTURES / 'protected_lab03_rcs_v21.txt'
FACTS = FIXTURES / 'director_spatial_facts.json'
OLD_RCS = FIXTURES / 'director_rcs.txt'
OLD_RESPONSE = FIXTURES / 'director_response_example.json'

ARTISTIC = (
    'The mood is restrained and clinical: quiet breaths, steady eyes, and the faint tension of '
    'people who know more than they say.',
    'The exchange sharpens.',
    'The spoken question carries over the cut while the listeners hold their composure, and the '
    'tension settles into watchfulness.',
    'A pause.',
    'Attention narrows to a single listener, and the room seems to wait for an answer that is '
    'not coming.',
    'The answer never comes.',
    'The group keeps its composure as the light dims toward the close of the exchange.',
)


def draft_payload(packet) -> dict:
    """The hand-prepared intermediate answer for LAB-03."""
    return {
        'schema': PLACEHOLDER_DRAFT_SCHEMA,
        'packet_id': placeholder_packet_id(packet),
        'summary': ('A quiet ten-second laboratory exchange in four shots, where four armoured '
                    'researchers hold their ground around a glowing artefact and one of them '
                    'asks the question nobody wants to answer.'),
        'retention_analysis': ('The Pictures must keep every identity, costume and material '
                               'distinct, and the reference video must carry the cuts, the '
                               'physical arrangement and the represented occlusions.'),
        'world': '{{SD:WORLD:LAYOUT}} {{SD:WORLD:STAGING}}',
        'shots': [
            {'shot_id': 'shot_01',
             'body': ('{{SD:SHOT_01:CAMERA}} {{SD:SHOT_01:CAST}} '
                      '{{SD:SHOT_01:COMPOSITION}} ' + ARTISTIC[0] + ' {{SD:SPEECH:A1}}')},
            {'shot_id': 'shot_02',
             'body': ('{{SD:SHOT_02:CAMERA}} {{SD:SHOT_02:CAST}} '
                      '{{SD:SHOT_02:COMPOSITION}} ' + ARTISTIC[1] + ' ' + ARTISTIC[2])},
            {'shot_id': 'shot_03',
             'body': ('{{SD:SHOT_03:CAMERA}} {{SD:SHOT_03:CAST}} '
                      '{{SD:SHOT_03:COMPOSITION}} ' + ARTISTIC[3] + ' ' + ARTISTIC[4])},
            {'shot_id': 'shot_04',
             'body': ('{{SD:SHOT_04:CAMERA}} {{SD:SHOT_04:CAST}} '
                      '{{SD:SHOT_04:COMPOSITION}} ' + ARTISTIC[5] + ' ' + ARTISTIC[6])},
        ],
        'overall_soundscape': ('The laboratory hums quietly: ventilation, the soft tick of '
                               'cooling metal, and the close, dry sound of a single voice.'),
        'non_diegetic_music': 'N/A',
    }


@unittest.skipUnless(RCS.exists() and FACTS.exists(),
                     'the LAB-03 RCS v2.1 fixtures are not present')
class ProtectedPlaceholderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rcs = RCS.read_text(encoding='utf-8')
        cls.facts = FACTS.read_text(encoding='utf-8')
        cls.packet, cls.request = build_placeholder_packet(cls.rcs, cls.facts)
        cls.payload = draft_payload(cls.packet)
        cls.draft_text = json.dumps(cls.payload, ensure_ascii=False, indent=2)
        cls.draft = parse_placeholder_draft(cls.draft_text)
        cls.recovered = validate_placeholder_usage(cls.packet, cls.draft)
        cls.prompt, cls.notes = expand_placeholders(cls.packet, cls.draft, cls.recovered)

    # -- helpers ---------------------------------------------------------------------------------------------------

    def compile_payload(self, payload):
        text = json.dumps(payload, ensure_ascii=False)
        draft = parse_placeholder_draft(text)
        recovered = validate_placeholder_usage(self.packet, draft)
        return expand_placeholders(self.packet, draft, recovered)

    def assert_rejected(self, payload, fragment):
        with self.assertRaises(PlaceholderError) as caught:
            self.compile_payload(payload)
        self.assertIn(fragment, str(caught.exception))

    def body(self, payload, shot_id):
        return next(entry for entry in payload['shots'] if entry['shot_id'] == shot_id)

    # 1 --------------------------------------------------------------------------------------------------------------
    def test_substitution_inserts_the_canonical_fragments(self):
        self.assertEqual(self.recovered, ())
        self.assertNotIn('{{', self.prompt)
        for fragment in self.packet.fragments:
            self.assertIn(fragment.text, self.prompt)
        self.assertEqual(self.prompt.count('<d>[English] why are its systems compatible with '
                                           'human biology?</d>'), 1)
        for heading in ('subject_definitions:', 'summary:', 'retention_analysis:',
                        'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:'):
            self.assertEqual(self.prompt.count(heading), 1, heading)
        self.assertEqual(len(self.packet.fragments), 2 + 3 * len(self.packet.shots) +
                         len(self.packet.speech))

    # 2 --------------------------------------------------------------------------------------------------------------
    def test_missing_placeholder_is_rejected(self):
        payload = copy.deepcopy(self.payload)
        entry = self.body(payload, 'shot_02')
        entry['body'] = entry['body'].replace('{{SD:SHOT_02:CAMERA}}', '')
        self.assert_rejected(payload, 'required placeholder {{SD:SHOT_02:CAMERA}} is missing')

    def test_missing_world_placeholder_is_recovered_in_its_canonical_position(self):
        payload = copy.deepcopy(self.payload)
        payload['world'] = '{{SD:WORLD:LAYOUT}}'
        prompt, notes = self.compile_payload(payload)
        self.assertIn(self.packet.fragment_map()['{{SD:WORLD:STAGING}}'].text, prompt)
        self.assertTrue(any('WORLD:STAGING' in note for note in notes))

    # 3 --------------------------------------------------------------------------------------------------------------
    def test_unknown_placeholder_is_rejected(self):
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_01')['body'] += ' {{SD:SHOT_09:CAMERA}}'
        self.assert_rejected(payload, 'unknown placeholder {{SD:SHOT_09:CAMERA}}')

    # 4 --------------------------------------------------------------------------------------------------------------
    def test_duplicated_placeholder_is_rejected(self):
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_01')['body'] += ' {{SD:SHOT_01:CAMERA}}'
        self.assert_rejected(payload, 'appears 2 times')

    # 5 --------------------------------------------------------------------------------------------------------------
    def test_camera_of_another_shot_is_rejected(self):
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_02')['body'] += ' {{SD:SHOT_01:CAMERA}}'
        self.assert_rejected(payload, 'does not belong to this part of the draft')

    # 6 --------------------------------------------------------------------------------------------------------------
    def test_subject_and_picture_substitution_is_rejected(self):
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_01')['body'] += ' Another figure (<Subject 9>, <Picture 9>).'
        self.assert_rejected(payload, 'introduces a Picture, Subject or Video reference')
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_02')['body'] += ' The armour matches <Picture 4>.'
        self.assert_rejected(payload, 'introduces a Picture, Subject or Video reference')

    # 7 --------------------------------------------------------------------------------------------------------------
    def test_speaker_or_dialogue_substitution_is_rejected(self):
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_01')['body'] += ' Irma asks the question again.'
        self.assert_rejected(payload, 'uses the character name')
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_01')['body'] = self.body(payload, 'shot_01')['body'].replace(
            '{{SD:SPEECH:A1}}', 'She asks: "why are its systems compatible with human biology?"')
        self.assert_rejected(payload, 'must not contain quoted dialogue')
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_03')['body'] += ' Tair answers in her place.'
        self.assert_rejected(payload, 'uses the character name')

    # 8 --------------------------------------------------------------------------------------------------------------
    def test_a_line_that_crosses_a_cut_is_written_once(self):
        shot_one = self.prompt.split('[Shot 1]', 1)[1].split('[Shot 2]', 1)[0]
        shot_two = self.prompt.split('[Shot 2]', 1)[1].split('[Shot 3]', 1)[0]
        self.assertEqual(shot_one.count('<d>'), 1)
        self.assertEqual(shot_two.count('<d>'), 0)
        self.assertIn('Irma continues the English line A1 to 3.300 s', shot_two)
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_02')['body'] += ' {{SD:SPEECH:A1}}'
        self.assert_rejected(payload, 'does not belong to this part of the draft')

    # 9 --------------------------------------------------------------------------------------------------------------
    def test_draft_must_echo_the_packet_id(self):
        payload = copy.deepcopy(self.payload)
        payload['packet_id'] = '0' * 64
        self.assert_rejected(payload, 'packet_id does not match')

    # 10 -------------------------------------------------------------------------------------------------------------
    def test_a_damaged_protected_packet_is_rejected(self):
        envelope = json.loads(dump_protected_packet(self.packet))
        envelope['packet']['fragments'][0]['text'] += ' Rewritten by hand.'
        with self.assertRaises(PlaceholderError) as caught:
            load_protected_packet(json.dumps(envelope))
        self.assertIn('checksum does not match its body', str(caught.exception))

        envelope = json.loads(dump_protected_packet(self.packet))
        envelope['packet']['fragments'][0]['text'] += ' Rewritten by hand.'
        body = envelope['packet']
        envelope['sha256'] = hashlib.sha256(
            json.dumps(body, ensure_ascii=False, sort_keys=True,
                       separators=(',', ':')).encode('utf-8')).hexdigest()
        with self.assertRaises(PlaceholderError) as caught:
            load_protected_packet(json.dumps(envelope))
        self.assertIn('declared checksum', str(caught.exception))

    def test_a_mismatched_source_pair_is_rejected(self):
        other = (Path(__file__).resolve().parent / 'fixtures' /
                 'semantic_v2_lab03_real_fixture.json')
        if not other.exists():
            self.skipTest('the alternative facts fixture is not present')
        with self.assertRaises(DirectorError):
            build_placeholder_packet(self.rcs, other.read_text(encoding='utf-8'))

    # 11 -------------------------------------------------------------------------------------------------------------
    def test_the_result_is_deterministic(self):
        packet, request = build_placeholder_packet(self.rcs, self.facts)
        self.assertEqual(placeholder_packet_id(packet), placeholder_packet_id(self.packet))
        self.assertEqual(request, self.request)
        self.assertEqual(dump_protected_packet(packet), dump_protected_packet(self.packet))
        draft = json.loads(self.draft_text)
        draft['packet_id'] = placeholder_packet_id(packet)
        prompt, notes = self.compile_payload(draft)
        self.assertEqual(prompt, self.prompt)
        self.assertEqual(notes, self.notes)
        self.assertEqual(coverage_report(packet), coverage_report(self.packet))

    # 12 -------------------------------------------------------------------------------------------------------------
    def test_the_h3_prompt_carries_no_technical_identifiers(self):
        for marker in ('{{', '}}', 'LOCK', 'SCREEN MAP', 'GRID=', 'F=f_', 'CONTEXT HEADER',
                       'ENTITY REGISTRY', 'RELATION GRAPH', 'fact_id', 'record_id'):
            self.assertNotIn(marker, self.prompt, marker)
        self.assertIsNone(re.search(r'\bR\d{3}\b', self.prompt))
        self.assertIsNone(re.search(r'\bf_\d{3,}\b', self.prompt))
        self.assertNotIn('"schema"', self.prompt)

    # 13 -------------------------------------------------------------------------------------------------------------
    def test_the_published_mode_still_compiles(self):
        old_packet, old_request = build_packet(OLD_RCS.read_text(encoding='utf-8'),
                                               self.facts)
        self.assertEqual(old_packet.schema, 'spatialdirector.director_packet/1')
        self.assertEqual(json.loads(old_request)['schema'],
                         'spatialdirector.director_request/1')
        self.assertTrue(old_request.lstrip().startswith('{'))
        performance = validate_performance(OLD_RESPONSE.read_text(encoding='utf-8'), old_packet)
        prompt = assemble_h3(old_packet, performance)
        self.assertEqual(prompt.count('subject_definitions:'), 1)
        self.assertIn('[World]', prompt)

    # 14 -------------------------------------------------------------------------------------------------------------
    def test_the_render_outputs_are_not_touched(self):
        rcs_hash = hashlib.sha256(self.rcs.encode('utf-8')).hexdigest()
        facts_hash = hashlib.sha256(self.facts.encode('utf-8')).hexdigest()
        self.assertEqual(rcs_hash, self.packet.rcs_sha256)
        from spatial_director.semantic_v2.contract import parse_contract
        self.assertEqual(parse_contract(self.facts).sha256, self.packet.registry_sha256)
        packet, _ = build_placeholder_packet(self.rcs, self.facts)
        self.assertEqual(hashlib.sha256(RCS.read_text(encoding='utf-8').encode('utf-8'))
                         .hexdigest(), rcs_hash)
        self.assertEqual(hashlib.sha256(FACTS.read_text(encoding='utf-8').encode('utf-8'))
                         .hexdigest(), facts_hash)
        self.assertEqual(packet.rcs_sha256, rcs_hash)
        self.assertEqual(packet.registry_sha256, self.packet.registry_sha256)
        self.assertEqual(packet.subject_definitions, self.packet.subject_definitions)
        self.assertEqual(self.packet.rcs_version, 'v2.1')

    # 15 -------------------------------------------------------------------------------------------------------------
    def test_no_second_render_happens(self):
        import spatial_director.render as render_module

        original_render = render_module.render_frames

        def forbidden(*args, **kwargs):
            raise AssertionError('the protected placeholder path rendered a frame')

        render_module.render_frames = forbidden
        nodes_module = None
        original_execute = None
        try:
            import spatial_director.nodes as candidate
            nodes_module = candidate
            original_execute = candidate.SpatialDirectorRender.execute
            candidate.SpatialDirectorRender.execute = forbidden
        except ModuleNotFoundError:
            nodes_module = None
        try:
            packet, request = build_placeholder_packet(self.rcs, self.facts)
            draft = json.loads(self.draft_text)
            draft['packet_id'] = placeholder_packet_id(packet)
            prompt, _ = self.compile_payload(draft)
        finally:
            render_module.render_frames = original_render
            if nodes_module is not None:
                nodes_module.SpatialDirectorRender.execute = original_execute
        self.assertEqual(prompt, self.prompt)
        self.assertEqual(placeholder_packet_id(packet), placeholder_packet_id(self.packet))

    # 16 -------------------------------------------------------------------------------------------------------------
    def test_unique_artistic_text_survives_exactly_once(self):
        for sentence in ARTISTIC:
            self.assertEqual(self.prompt.count(sentence), 1, sentence)
        prose = ' '.join(ARTISTIC)
        for phrase in re.split(r'(?<=[.!?])\s+', prose):
            stripped = phrase.strip()
            if len(stripped.split()) < 6:
                continue
            self.assertEqual(self.prompt.count(stripped), 1,
                             f'the artistic sentence was repeated: {stripped[:90]}')

    # -- additional guards -----------------------------------------------------------------------------------------
    def test_reference_manifest_drives_subject_definitions(self):
        for subject in self.packet.subjects:
            self.assertIn(f'<Subject {subject.subject_number}> is {subject.label}', self.prompt)
            self.assertIn(f'from <Picture {subject.picture_number}>', self.prompt)
        for number in re.findall(r'<Picture\s+(\d+)>', self.prompt):
            allowed = {subject.picture_number for subject in self.packet.subjects} | \
                set(self.packet.environment_pictures)
            self.assertIn(int(number), allowed)

    def test_coverage_is_reported_against_the_source_facts(self):
        report = coverage_report(self.packet)
        self.assertEqual(report['facts_total'], 820)
        self.assertGreater(report['facts_protected'], 600)
        self.assertLess(report['facts_protected'], report['facts_total'])
        self.assertEqual(report['fragments'], len(self.packet.fragments))
        self.assertIn('visible body parts are not separate typed facts', ' '.join(
            report['limitations']))
        self.assertIn('not written in Latin script', ' '.join(report['limitations']))

    def test_fragment_trace_keeps_fact_and_record_ids(self):
        for fragment in self.packet.fragments:
            if fragment.section == 'SPEECH':
                continue
            self.assertTrue(fragment.fact_ids or fragment.record_ids, fragment.token)
        camera = self.packet.fragment_map()['{{SD:SHOT_01:CAMERA}}']
        self.assertIn('R074', camera.record_ids)
        staging = self.packet.fragment_map()['{{SD:WORLD:STAGING}}']
        self.assertTrue(any(fact.startswith('f_') for fact in staging.fact_ids))

    def test_the_shot_list_cannot_be_reordered_or_extended(self):
        payload = copy.deepcopy(self.payload)
        payload['shots'] = list(reversed(payload['shots']))
        self.assert_rejected(payload, 'must be exactly')
        payload = copy.deepcopy(self.payload)
        payload['shots'].append({'shot_id': 'shot_05', 'body': '{{SD:SHOT_01:CAMERA}}'})
        self.assert_rejected(payload, 'must be exactly')

    def test_measurements_in_the_artistic_prose_are_rejected(self):
        payload = copy.deepcopy(self.payload)
        self.body(payload, 'shot_01')['body'] += ' She keeps 0.5 m of distance.'
        self.assert_rejected(payload, 'states a measurement')


if __name__ == '__main__':
    unittest.main()
