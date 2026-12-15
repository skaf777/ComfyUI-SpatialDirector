import json
import hashlib
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from spatial_director.h3_compiler.candidate import candidate
from spatial_director.h3_compiler.plan import plan_composition
from spatial_director.h3_compiler.realize import Context, _opening_v2
from spatial_director.h3_compiler import parse_v4

ROOT = Path(__file__).parent / 'fixtures' / 'h3'
HEADINGS = ('subject_definitions:', 'summary:', 'retention_analysis:',
            'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')


def read(name):
    return (ROOT / name).read_text(encoding='utf-8-sig')


def detail_words(prompt):
    return len(prompt.split('detailed_description:', 1)[1].split('overall_soundscape:', 1)[0].split())


class CandidateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prompt, cls.trace = candidate(read('D04_semantic_input.txt'),
                                          read('D04_performance.json'))

    def test_six_fields_and_strict_failure(self):
        self.assertEqual([self.prompt.index(h) for h in HEADINGS],
                         sorted(self.prompt.index(h) for h in HEADINGS))
        self.assertEqual(self.trace['candidate_status'], 'EXPERIMENTAL_NOT_ACCEPTED')
        self.assertEqual(self.trace['validator_status'], 'FAIL')
        self.assertTrue(all(clause['text'] in self.prompt for clause in self.trace['clauses']))

    def test_speech_and_reference_plane(self):
        phrase = ("There's still one question. If this technology belongs to a civilisation "
                  "that existed millions of years ago,")
        self.assertEqual(self.prompt.count(phrase), 1)
        self.assertEqual(self.prompt.count('<d>'), 1)
        self.assertEqual(self.prompt.count('(S1)'), 1)
        shot2 = self.prompt.split('\n[Shot 2]', 1)[1].split('\n[Shot 3]', 1)[0]
        self.assertIn('<Picture 6>', shot2)
        self.assertIn('<Picture 8>', shot2)
        self.assertIn('Behind Irma, the south passage', shot2)
        self.assertIn('occupies the left side, 0%–69% of the frame at full height', shot2)
        self.assertIn('west wall from <Picture 8> closes the right side of the background', shot2)
        self.assertNotIn('raster-confirmed', self.prompt)
        self.assertNotIn('depth-tested', self.prompt)
        self.assertNotIn('camera-space', self.prompt)
        self.assertIn('<Subject 5> Environment, <Picture 5>', self.prompt)

    def test_groups_not_isolated_facts(self):
        self.assertIn('Its western end carries', self.prompt)
        self.assertIn('its eastern end carries', self.prompt)
        self.assertIn('Farther back, Niza', self.prompt)
        self.assertIn('the worktop hides the rest', self.prompt)
        self.assertIn('In projection Tair and Chara are much smaller', self.prompt)
        self.assertIn('On the worktop', self.prompt)
        self.assertNotIn('L346', self.prompt)

    def test_prose_stays_compact(self):
        self.assertLess(len(self.prompt.split()), 2800)
        self.assertLess(detail_words(self.prompt), 2000)

    def test_reflected_opening_is_described_from_its_screen_side(self):
        facts = parse_v4(read('D04_semantic_input.txt'))
        composition = plan_composition(facts)
        shot = composition.shots[1]
        labels = {entity.source_id: entity.name for entity in facts.entities}
        pictures = {entity.source_id: entity.picture for entity in facts.entities
                    if entity.picture is not None}
        context = Context(labels, pictures, {}, {}, {})
        mirrored = replace(shot, opening=replace(shot.opening,
                                                 x0=100 - shot.opening.x1,
                                                 x1=100 - shot.opening.x0))
        text = _opening_v2(mirrored, composition.scene, context)[0].text
        self.assertIn('occupies the right side, 31%–100%', text)
        self.assertIn('through it', text)

    def test_candidate_file_hash_matches_trace(self):
        with tempfile.TemporaryDirectory() as temp:
            prefix = Path(temp) / 'D04'
            bootstrap = ("import runpy,sys; "
                         f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                         "runpy.run_module('spatial_director.h3_compiler.candidate', run_name='__main__')")
            subprocess.run([sys.executable, '-c', bootstrap,
                            '--input', str(ROOT / 'D04_semantic_input.txt'),
                            '--performance', str(ROOT / 'D04_performance.json'),
                            '--out', str(prefix)], check=True, capture_output=True)
            payload = prefix.with_suffix('.candidate.txt').read_bytes()
            trace = json.loads(prefix.with_suffix('.candidate.trace.json').read_text(encoding='utf-8'))
            self.assertEqual(hashlib.sha256(payload).hexdigest(), trace['candidate_sha256'])


class OtherFixtureTests(unittest.TestCase):
    def test_c01_and_e01_compile_and_keep_declared_marks(self):
        for name in ('C01', 'E01'):
            with self.subTest(name=name):
                prompt, trace = candidate(read(name + '_semantic_input.txt'),
                                          read(name + '_performance.json'))
                self.assertEqual([prompt.index(h) for h in HEADINGS],
                                 sorted(prompt.index(h) for h in HEADINGS))
                self.assertEqual(prompt.count('<d>'), 1)
                self.assertEqual(prompt.count('(S1)'), 1)
                self.assertNotIn('raster-confirmed', prompt)
                self.assertNotIn('depth-tested', prompt)
                self.assertLess(len(prompt.split()), 3200)
                self.assertTrue(trace['clauses'])

    def test_e01_other_performance_is_flagged_not_hidden(self):
        prompt, trace = candidate(read('E01_semantic_input.txt'), read('E01_performance.json'))
        self.assertTrue(trace['performance_review'])
        self.assertIn('turns her head and upper body toward the group', prompt)
