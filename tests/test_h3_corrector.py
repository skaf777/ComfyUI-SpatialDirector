from decimal import Decimal
import hashlib
import json
import unittest
from pathlib import Path
from unittest.mock import patch
from director_fixtures import *
from test_final_validation import GOOD, take_packet
from spatial_director.director_compiler import final_validation as fv
from spatial_director.director_compiler import delivery_guard as guard
from test_h3_delivery_guard import fixture
from test_h3_delivery_guard import Findings, GOOD as GUARD_GOOD
from types import SimpleNamespace


class CorrectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.context = fv.prompt_context(take_packet())

    def test_exact_or_missing_shot_time(self):
        for source in ('[Shot 2] At 00:09.000, a cut.', '[Shot 2] a cut.'):
            edits, _ = fv._repair_shots(self.context, source, exact=True)
            self.assertIn('00:02.000', fv._apply_edits(source, edits))

    def test_local_identity_pair_and_ambiguous_pair(self):
        source = 'Niza (<Subject 1>, <Picture 2>); Irma (<Subject 1>, <Picture 1>); wall <Picture 2>.'
        result, _ = guard._repair_identity_pairs(source, self.context)
        self.assertIn('Niza (<Subject 1>, <Picture 1>)', result)
        self.assertIn('Irma (<Subject 1>, <Picture 1>)', result)
        self.assertIn('wall <Picture 2>', result)

    def test_partial_result_and_idempotence(self):
        source = GOOD.replace('[Shot 2] At 00:02.000', '[Shot 2] At 00:09.000')
        result, report = fv.finalize_h3_prompt(source, self.context, correction_mode=True)
        self.assertIn('[Shot 2] At 00:02.000', result)
        self.assertTrue(report.repairs)
        again, _ = fv.finalize_h3_prompt(result, self.context, correction_mode=True)
        self.assertEqual(result, again)

    def test_empty_document_fails(self):
        with self.assertRaises(fv.FinalPromptError):
            fv.finalize_h3_prompt('', self.context, correction_mode=True)

    def test_explicit_cast_comparison(self):
        _, _, spec, _ = fixture()
        shot = spec['shots'][0]
        self.assertEqual(guard._cast_declaration(
            '1 character is visible throughout the shot: Ava (<Subject 1>, <Picture 1>).', shot)[0], 'match')
        self.assertEqual(guard._cast_declaration(
            '2 characters are visible throughout the shot: Ava (<Subject 1>, <Picture 1>).', shot)[0], 'conflict')
        self.assertEqual(guard._cast_declaration('Ava looks up.', shot)[0], 'unknown')

    def test_anchor_changes_only_explicit_station(self):
        _, _, spec, _ = fixture()
        anchor = spec['shots'][0]['anchors'][0]
        text = 'Ava stands at the northern long edge of the work table, near the east end.'
        self.assertTrue(guard._anchor_conflicts(text, anchor))
        corrected = guard._repair_anchor(text, anchor)
        self.assertIn('southern long edge', corrected)
        self.assertFalse(guard._anchor_conflicts(corrected, anchor))
        moving = 'Ava stands at the northern long edge of the work table, then moves away.'
        self.assertEqual(guard._repair_anchor(moving, anchor), moving)

    def test_definition_grammar(self):
        for wording in ('supplies a reference.', 'provides a reference.',
                        'is a reference.', ': a reference.'):
            self.assertTrue(guard._has_definition('<Video 1> ' + wording, '<Video 1>'))

    def test_reference_owner_requires_unique_exact_name(self):
        spec = {'reference_owners': [
            {'entity_id': 'a', 'label': 'north wall', 'picture': 7, 'kind': 'wall'},
            {'entity_id': 'b', 'label': 'south passage', 'picture': 6, 'kind': 'object'}]}
        text = 'north wall (<Picture 6>); south passage (<Picture 6>); Picture 6 elsewhere.'
        mismatches = list(guard._owner_mismatches(text, spec))
        self.assertEqual([(o['entity_id'], m.group(1)) for o, m in mismatches], [('a', '6')])
        spec['reference_owners'].append({'entity_id': 'c', 'label': 'north wall', 'picture': 5, 'kind': 'wall'})
        self.assertEqual(list(guard._owner_mismatches(text, spec)), [])

    def test_delivery_spec_uses_registry_owners(self):
        reg, card, _, _ = fixture()
        reg.entities = [SimpleNamespace(source_id='wall', label='Wall (1)', kind='wall', picture=7),
                        SimpleNamespace(source_id='prop', label='Door', kind='object', picture=None)]
        spec = guard.build_spec(reg, card, guard.resolve_transport(card, ''), {'P1': 'a', 'P2': 'b'})
        self.assertEqual(spec['reference_owners'],
                         [{'entity_id': 'wall', 'label': 'Wall (1)', 'picture': 7, 'kind': 'wall'}])

    def test_opening_visibility_alone_does_not_prove_offscreen(self):
        _, _, spec, _ = fixture()
        subject = SimpleNamespace(entity_id='b', subject_number=2)
        context = SimpleNamespace(subjects=[subject])
        spec['shots'][0]['cast_scope'] = 'opening'
        spec['shots'][0].pop('absent_all_frames', None)
        self.assertEqual(guard._confirmed_offscreen(context, spec), set())
        spec['shots'][0]['absent_all_frames'] = ['b']
        self.assertEqual(guard._confirmed_offscreen(context, spec), {2})

    def test_subject_picture_provenance_preserves_detail(self):
        _, _, spec, ctx = fixture()
        parts = guard._parts(GUARD_GOOD)
        parts['retention_analysis'] += '\n<Picture 1>: fully_preserved - the silver trim.'
        notes = guard._repair_scoped_retention(parts, ctx, spec, correction_mode=True, single=True)
        self.assertEqual(notes[0][0], 'RETENTION_SUBJECT_PROVENANCE')
        self.assertIn('For <Picture 1>: the silver trim.', parts['retention_analysis'])
        self.assertNotIn('\n<Picture 1>:', parts['retention_analysis'])

    def test_independent_keyframe_is_not_folded_into_subject(self):
        _, _, spec, ctx = fixture()
        parts = guard._parts(GUARD_GOOD)
        parts['subject_definitions'] += '\n<Picture 1> is a separate keyframe.'
        parts['retention_analysis'] += '\n<Picture 1>: fully_preserved - the initial keyframe.'
        guard._repair_scoped_retention(parts, ctx, spec, correction_mode=True, single=True)
        self.assertIn('<Picture 1>: fully_preserved - the initial keyframe.', parts['retention_analysis'])

    def test_canonical_comma_is_not_rejected(self):
        _, _, spec, ctx = fixture()
        ctx.speech = [SimpleNamespace(language='English', text='Wait,', start_s=Decimal('0'),
                                      end_s=Decimal('1'))]
        parts = guard._parts(GUARD_GOOD)
        parts['detailed_description'] += ' <d>[English] Wait,</d>'
        findings = Findings()
        guard._check_h3_format(parts, ctx, spec, findings)
        self.assertNotIn('SPEECH_SOURCE_PUNCTUATION', [item[1] for item in findings.items])

    def test_independent_edits_in_same_line(self):
        text = '\n'.join(f'{name}:' for name in fv.HEADINGS) + '\nbadA badB\n'
        context = fv.PromptContext(source='fixture')
        def validate(value, _context):
            findings = []
            if 'badA' in value:
                findings.append(fv.Finding('A', 'critical', 'A'))
            if 'badB' in value:
                findings.append(fv.Finding('B', 'critical', 'B'))
            if 'broken' in value:
                findings.append(fv.Finding('NEW', 'critical', 'new'))
            return fv.FinalPromptReport('FAIL' if findings else 'PASS', findings=tuple(findings))
        def propose(value, _context, *args, **kwargs):
            return value.replace('badA', 'goodA').replace('badB', 'broken'), ()
        with patch.object(fv, 'validate_final_prompt', side_effect=validate), \
             patch.object(fv, 'repair_final_prompt', side_effect=propose):
            result, report = fv.finalize_h3_prompt(text, context, correction_mode=True)
        self.assertIn('goodA badB', result)
        self.assertNotIn('broken', result)
        self.assertEqual(report.status, 'PARTIALLY_REPAIRED')

    def test_historical_capture_with_reconstructed_context(self):
        directory = Path(__file__).parent / 'fixtures' / 'corrector_20261212'
        request = json.loads((directory / 'DIRECTOR_REQUEST_20261212-133536.json').read_text(encoding='utf-8-sig'))
        capture = next(directory.glob('*CORRECTOR*.txt')).read_text(encoding='utf-8-sig')
        prompt = capture.split('[PROMPT]\n', 1)[1].split('\n[FINAL GATE SPEECH DIAGNOSTICS]', 1)[0].strip()
        self.assertEqual(hashlib.sha256(prompt.encode()).hexdigest(),
                         '43cc8bb2700380724c6d0146223c5398aa7341d7ae4a59c510890a592142c1d8')
        spec = request['context']['h3_delivery_contract']
        # The saved delivery contract predates absent_all_frames. Reconstruct only
        # that field from the request's complete per-frame RCS scope records.
        rcs = request['context']['resolved_cinematic_scene']
        self.assertIn('R115 LOCK | VISIBILITY_SCOPE | frames=106 | present_in_all_frames=P4 | appears_in_some_frames=P2:94/106', rcs)
        self.assertIn('R180 LOCK | VISIBILITY_SCOPE | frames=134 | present_in_all_frames=P1,P4', rcs)
        spec['shots'][0]['absent_all_frames'] = ['chara', 'tair']
        spec['shots'][1]['absent_all_frames'] = ['niza', 'tair']
        subjects = tuple(fv.CanonicalSubject(eid, label, n, n) for eid, label, n in
                         [('niza', 'Niza', 1), ('chara', 'Chara', 2),
                          ('irma', 'Irma', 3), ('tair', 'Tair', 4)])
        speech = (fv.CanonicalSpeech('speech_01', 'irma', 'Irma', 3, 3, 'English',
                    'why are its systems compatible with human biology?', Decimal('5'), Decimal('8.3')),)
        shots = (fv.CanonicalShot('shot_01', 1, Decimal('0'), Decimal('4.417')),
                 fv.CanonicalShot('shot_02', 2, Decimal('4.417'), Decimal('10')))
        context = fv.PromptContext(source='reconstructed_request_fixture', subjects=subjects,
                  speech=speech, shots=shots, duration_s=Decimal('10'), video_number=1,
                  environment_subject_number=5, environment_pictures=(5, 6, 7, 8, 9),
                  pictures=tuple(range(1, 10)), delivery_spec_json=json.dumps(spec))
        corrected, report = fv.finalize_h3_prompt(prompt, context, correction_mode=True)
        self.assertIn('south side is pierced by a wide, unobstructed octagonal opening (<Picture 6>)', corrected)
        self.assertIn('north wall (<Picture 7>)', corrected)
        self.assertIn('<d>[English] why are its systems compatible with human biology?</d>', corrected)
        self.assertIn('<Subject 4>: weak_reference', corrected)
        self.assertIn('the unobstructed octagonal opening and the technical room seen beyond it', corrected)
        self.assertIn('its panelling, wall monitors and glazed plant storage at the right of [Shot 1]', corrected)
        self.assertIn('assigned, but behind the camera or outside the view in both shots', corrected)
        self.assertFalse(any(f.code in ('RETENTION_VALUE', 'RETENTION_UNDEFINED_LABEL',
                                       'RETENTION_SUBJECT_MISSING', 'REFERENCE_DUPLICATE_DEFINITION')
                             for f in report.findings))
        self.assertEqual(sum(line.startswith('<Video 1>') for line in
                             fv._section_text(fv._document(corrected), 'subject_definitions').splitlines()), 1)
        self.assertEqual(corrected, fv.finalize_h3_prompt(corrected, context, correction_mode=True)[0])
        self.assertIn(report.status, ('UNVERIFIED', 'PARTIALLY_REPAIRED', 'REPAIRED'))


if __name__ == '__main__':
    unittest.main()
