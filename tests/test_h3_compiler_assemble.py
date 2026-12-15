import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from spatial_director.h3_compiler.assemble import compile_h3
from spatial_director.h3_compiler.assemble import _coverage, assemble_h3
from spatial_director.h3_compiler import CompileError, parse_v4
from spatial_director.h3_compiler.plan import plan_spatial
from spatial_director.h3_compiler.realize import realize_spatial

ROOT = Path(__file__).parent / 'fixtures' / 'h3'


class EndToEndBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'D04_semantic_input.txt').read_text(encoding='utf-8-sig')
        cls.performance = (ROOT / 'D04_performance.json').read_text(encoding='utf-8-sig')

    def test_partial_result_cannot_be_published_as_a_prompt(self):
        result = compile_h3(self.source, self.performance)
        self.assertEqual(result.status, 'FAIL')
        self.assertIsNone(result.prompt)
        self.assertIn('Irma (<Picture 3>) occupies 31–66%', result.spatial)
        self.assertTrue(any(row['status'] == 'UNVERIFIED' for row in result.fact_trace['source_lines']))

    def test_deterministic_preview_and_hash(self):
        a = compile_h3(self.source, self.performance)
        b = compile_h3(self.source, self.performance)
        self.assertEqual((a.spatial, a.spatial_sha256, a.fact_trace), (b.spatial, b.spatial_sha256, b.fact_trace))

    def test_only_identical_scoped_facts_are_deduplicated(self):
        facts = parse_v4(self.source)
        original = next(f for f in facts.facts if f.relation == 'ALONG_FRACTION')
        duplicate = replace(original, id='copy', evidence_lines=(9999,))
        altered = replace(original, id='changed', evidence_lines=(10000,), shot_id='shot_01')
        facts = replace(facts, facts=facts.facts + (duplicate, altered))
        report = _coverage(facts, [], set())
        group = next(f for f in report['unique_spatial_facts'] if original.id in f['fact_ids'])
        self.assertIn('copy', group['fact_ids'])
        self.assertNotIn('changed', group['fact_ids'])

    def test_cli_writes_trace_and_fails_without_emitting_h3(self):
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp) / 'D04'
            bootstrap = ("import runpy,sys; "
                         f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                         "runpy.run_module('spatial_director.h3_compiler.cli', run_name='__main__')")
            run = subprocess.run([sys.executable, '-c', bootstrap,
                                  '--input', str(ROOT / 'D04_semantic_input.txt'),
                                  '--performance', str(ROOT / 'D04_performance.json'),
                                  '--out', str(prefix)], capture_output=True, text=True, encoding='utf-8')
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertFalse(prefix.with_suffix('.h3.txt').exists())
            self.assertEqual(json.loads(prefix.with_suffix('.trace.json').read_text(encoding='utf-8'))['status'], 'FAIL')
            self.assertTrue(prefix.with_suffix('.spatial.txt').exists())

    def test_modified_spatial_clause_fails_hash_check(self):
        facts = parse_v4(self.source)
        labels = {e.source_id: e.name for e in facts.entities}
        blocks = realize_spatial(plan_spatial(facts), labels)
        altered = replace(blocks.clauses[0], text=blocks.clauses[0].text + ' changed')
        blocks = replace(blocks, clauses=(altered,) + blocks.clauses[1:])
        with self.assertRaisesRegex(CompileError, 'spatial blocks or labels changed'):
            assemble_h3(facts, blocks, None)
