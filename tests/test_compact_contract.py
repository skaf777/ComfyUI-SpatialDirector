"""Compact Semantic Fact Contract: presentation only, no loss of obligations.

The FULL contract stays the source of obligations and provenance.  The COMPACT
text must carry every obligation id, the complete requirement text and the
values a language model has to honour; provenance stays addressable through the
FULL contract identifier.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import unittest

from director_fixtures import base_spec, build_take, contract_text
from spatial_director.semantic_v2.compact_contract import (compact_contract_stats,
                                                           serialize_contract_compact,
                                                           serialize_compact_contract)
from spatial_director.semantic_v2.prompt_contract import (build_contract_from_sources,
                                                          obligation_facts,
                                                          serialize_prompt_contract,
                                                          validate_prompt_contract)

ROOT = Path(__file__).resolve().parent.parent
RCS = ROOT / 'artifacts/LAB03_RCS_v21_CONSISTENT.txt'
FACTS = ROOT / 'artifacts/LAB03_SPATIAL_FACTS_CONSISTENT.json'
_OBLIGATION_LINE = re.compile(r'^O\d{3} \| ')


def _mode_counts(text: str) -> dict:
    """Count obligation lines per mode by reading the section headers."""
    counts = {}
    mode = None
    for line in text.splitlines():
        if line.startswith('[') and line.endswith(']') and ' | ' in line:
            mode = line.rsplit(' | ', 1)[-1].rstrip(']')
        elif _OBLIGATION_LINE.match(line):
            counts[mode] = counts.get(mode, 0) + 1
    return counts


class SyntheticCompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = base_spec()
        registry, rcs = build_take(spec)
        cls.contract, cls.registry, cls.card = build_contract_from_sources(
            rcs, contract_text(registry))
        cls.compact = serialize_contract_compact(cls.contract)

    def test_every_obligation_keeps_its_id_and_full_requirement(self):
        self.assertTrue(self.contract.obligations)
        for obligation in self.contract.obligations:
            line = next((item for item in self.compact.splitlines()
                         if item.startswith(obligation.obligation_id + ' | ')), None)
            self.assertIsNotNone(line, obligation.obligation_id)
            self.assertIn(obligation.requirement, line, obligation.obligation_id)
            self.assertEqual(self.compact.count(obligation.obligation_id + ' | '), 1)

    def test_modes_are_preserved(self):
        counts = _mode_counts(self.compact)
        for mode in ('EXACT', 'SEMANTIC', 'CONTEXT_ONLY'):
            expected = len(self.contract.by_mode(mode))
            self.assertEqual(counts.get(mode, 0), expected, mode)

    def test_compact_is_deterministic(self):
        self.assertEqual(serialize_contract_compact(self.contract), self.compact)
        self.assertEqual(serialize_compact_contract(self.contract.obligations,
                                                    context={'context_id': self.contract.context_id,
                                                             'contract_sha256': self.contract.contract_sha256,
                                                             'registry_sha256': self.contract.registry_sha256}),
                         self.compact)

    def test_full_contract_identifier_is_addressable(self):
        self.assertIn('CONTEXT_ID=' + self.contract.context_id, self.compact)
        self.assertIn('FULL_CONTRACT_SHA256=' + self.contract.contract_sha256, self.compact)
        self.assertIn('REGISTRY_SHA256=' + self.contract.registry_sha256, self.compact)

    def test_contracts_carry_no_language_model_instructions(self):
        from spatial_director.semantic_v2.prompt_contract import serialize_prompt_contract
        full = serialize_prompt_contract(self.contract)
        for text in (full, self.compact):
            for instruction in ('RULES |', 'FIELDS |', 'SECTIONS |', 'EXACT: preserve',
                                'SEMANTIC: preserve', 'CONTEXT_ONLY: do not contradict',
                                'SCOPE: one line'):
                self.assertNotIn(instruction, text)
        # The compact header is the title plus machine identifiers and counts only.
        head = [line for line in self.compact.splitlines() if not line.startswith('[')][:6]
        self.assertEqual(head[0], 'SEMANTIC FACT CONTRACT — COMPACT')
        self.assertTrue(all(line == head[0] or '=' in line or line.startswith(('OBLIGATIONS=',
                                                                               'REQUIREMENT_'))
                            for line in head))


@unittest.skipUnless(RCS.exists() and FACTS.exists(),
                     'the hash-consistent LAB-03 package is not present')
class Lab03CompactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rcs = RCS.read_text(encoding='utf-8')
        cls.facts = FACTS.read_text(encoding='utf-8')
        cls.contract, cls.registry, cls.card = build_contract_from_sources(cls.rcs, cls.facts)
        cls.full = serialize_prompt_contract(cls.contract)
        cls.compact = serialize_contract_compact(cls.contract)

    def test_all_obligations_survive_compaction(self):
        self.assertEqual(len(self.contract.obligations), 246)
        ids = [item.obligation_id for item in self.contract.obligations]
        present = [identifier for identifier in ids
                   if f'\n{identifier} | ' in self.compact]
        self.assertEqual(present, ids)
        self.assertEqual(_mode_counts(self.compact),
                         {'EXACT': 30, 'SEMANTIC': 182, 'CONTEXT_ONLY': 34})

    def test_requirement_text_is_verbatim(self):
        for obligation in self.contract.obligations:
            self.assertIn(obligation.requirement, self.compact, obligation.obligation_id)

    def test_modes_keep_their_counts(self):
        stats = compact_contract_stats(self.contract, self.compact, self.full)
        self.assertEqual((stats['exact'], stats['semantic'], stats['context_only']),
                         (30, 182, 34))
        self.assertEqual(_mode_counts(self.compact),
                         {'EXACT': 30, 'SEMANTIC': 182, 'CONTEXT_ONLY': 34})
        self.assertEqual(stats['obligations_total'], 246)

    def test_compact_is_smaller_but_never_shorter_than_its_requirements(self):
        stats = compact_contract_stats(self.contract, self.compact, self.full)
        self.assertLess(stats['compact_characters'], stats['full_characters'])
        self.assertGreaterEqual(stats['compact_characters'],
                                stats['requirement_characters'])
        self.assertLess(stats['compact_characters'], 50000)

    def test_o192_traces_both_visibility_events_exactly(self):
        obligation = self.contract.obligation('O192')
        self.assertIsNotNone(obligation)
        self.assertEqual(obligation.fact_ids, ('f_0650', 'f_0651'))
        self.assertEqual(obligation.record_ids, ('R197', 'R198'))
        self.assertIn('5.000 s', obligation.requirement)
        self.assertIn('5.625 s', obligation.requirement)
        self.assertIn('near clip plane to outside the frame', obligation.requirement)
        self.assertIn('outside the frame to visible', obligation.requirement)
        records = {record.record_id: record for record in self.card.records}
        self.assertEqual(records['R197'].fact_ids, ('f_0650',))
        self.assertEqual(records['R198'].fact_ids, ('f_0651',))
        # The obligation must not be attached to every record of shot 3.
        shot_three = {record.record_id for record in self.card.records
                      if record.shot_id == 'shot_03'}
        self.assertLess(len(set(obligation.record_ids)), 4)
        self.assertTrue(set(obligation.record_ids) < shot_three)

    def test_no_cited_record_is_a_false_fact_link(self):
        for obligation in self.contract.obligations:
            addressed = {fact.fact_id for fact in obligation_facts(self.registry, obligation)}
            if not addressed:
                continue
            for record_id in obligation.record_ids:
                record = next(item for item in self.card.records
                              if item.record_id == record_id)
                self.assertTrue(set(record.fact_ids) & addressed,
                                f'{obligation.obligation_id} cites {record_id} without a '
                                'shared fact')

    def test_unresolved_record_links_are_declared_not_guessed(self):
        reported = json.loads(
            (ROOT / 'artifacts/LAB03_SEMANTIC_CONTRACT_DIAGNOSTICS.json')
            .read_text(encoding='utf-8'))['traceability']['record_links_unresolved']
        self.assertEqual(reported, self.contract.stat('record_links_unresolved'))
        self.assertTrue(any('record link is recorded as unresolved'
                            in item for item in self.contract.limitations))

    def test_validation_accepts_the_verified_package(self):
        self.assertEqual(validate_prompt_contract(self.contract, self.registry, self.card), ())


if __name__ == '__main__':
    unittest.main()
