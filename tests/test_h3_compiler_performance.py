import json
import unittest
from pathlib import Path
from spatial_director.h3_compiler import CompileError, parse_v4
from spatial_director.h3_compiler.performance import validate_candidate_performance, validate_performance

ROOT = Path(__file__).parent / 'fixtures' / 'h3'


class PerformanceBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.facts = parse_v4((ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig'))
        cls.fixture = json.loads((ROOT / 'D04_performance.json').read_text(encoding='utf-8-sig'))

    def test_existing_events_fail_closed(self):
        with self.assertRaisesRegex(CompileError, 'controlled performance action grammar'):
            validate_performance(json.dumps(self.fixture), self.facts)

    def test_unknown_actor_and_fields_rejected(self):
        data = dict(self.fixture)
        data['appearance'] = [dict(data['appearance'][0], entity_id='unknown')]
        with self.assertRaisesRegex(CompileError, 'unknown character'):
            validate_performance(json.dumps(data), self.facts)
        data = dict(self.fixture, camera='changed')
        with self.assertRaisesRegex(CompileError, 'unknown'):
            validate_performance(json.dumps(data), self.facts)

    def test_quote_must_be_authoritative(self):
        data = dict(self.fixture)
        data['appearance'] = [dict(data['appearance'][0], source_quote='fabricated quote')]
        with self.assertRaisesRegex(CompileError, 'not present'):
            validate_performance(json.dumps(data), self.facts)

    def test_e01_other_performance_requires_manual_motion_review(self):
        facts = parse_v4((ROOT / 'E01_semantic_input.txt').read_text(encoding='utf-8-sig'))
        data = json.loads((ROOT / 'E01_performance.json').read_text(encoding='utf-8-sig'))
        with self.assertRaisesRegex(CompileError, 'other_performance requires manual review'):
            validate_performance(json.dumps(data), facts)

    def test_event_actor_and_interval_are_checked(self):
        for update, error in (({'actor_id': 'unknown'}, 'unknown actor'),
                              ({'end_s': '9.999'}, 'outside its resolved shot')):
            data = dict(self.fixture)
            data['events'] = [dict(data['events'][0], **update)]
            with self.subTest(update=update), self.assertRaisesRegex(CompileError, error):
                validate_performance(json.dumps(data), self.facts)

    def test_controlled_action_is_structured_and_requires_actor_evidence(self):
        data = dict(self.fixture)
        data['appearance'], data['labels'], data['environment'] = [], [], None
        data['events'] = [next(event for event in data['events'] if event['action'] == 'hands remain folded')]
        result = validate_performance(json.dumps(data), self.facts)
        self.assertEqual(result.events[0].action, 'keeps their hands folded')
        data['events'] = [dict(data['events'][0], actor_id='chara')]
        with self.assertRaisesRegex(CompileError, 'actor attribution'):
            validate_performance(json.dumps(data), self.facts)

    def test_candidate_performance_admits_evidence_backed_prose(self):
        result = validate_candidate_performance(json.dumps(self.fixture), self.facts)
        self.assertEqual(len(result.appearances), 4)
        self.assertTrue(result.dialogue)
        self.assertEqual(result.manual_review, ())
        e01 = parse_v4((ROOT / 'E01_semantic_input.txt').read_text(encoding='utf-8-sig'))
        data = json.loads((ROOT / 'E01_performance.json').read_text(encoding='utf-8-sig'))
        result = validate_candidate_performance(json.dumps(data), e01)
        self.assertTrue(any('requires manual review' in item for item in result.manual_review))

    def test_candidate_performance_still_rejects_unknown_evidence(self):
        data = dict(self.fixture)
        data['appearance'] = [dict(data['appearance'][0], source_quote='fabricated')]
        with self.assertRaisesRegex(CompileError, 'not present'):
            validate_candidate_performance(json.dumps(data), self.facts)
        data = dict(self.fixture)
        data['events'] = [dict(data['events'][0], actor_id='unknown')]
        with self.assertRaisesRegex(CompileError, 'unknown actor'):
            validate_candidate_performance(json.dumps(data), self.facts)
