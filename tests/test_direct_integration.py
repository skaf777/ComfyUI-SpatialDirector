from pathlib import Path
import hashlib
import json
import unittest
from unittest.mock import patch

from spatial_director.semantic_v2.direct_pipeline import _author_source, compile_direct_contract
from spatial_director.semantic_v2.pipeline import compile_contract

FIXTURE = Path(__file__).parent / 'fixtures' / 'direct_template' / 'lab03_latest.json'
HEADINGS = ('subject_definitions:', 'summary:', 'retention_analysis:',
            'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')


class DirectIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = FIXTURE.read_text(encoding='utf-8-sig')
        cls.output = compile_direct_contract(cls.source)

    def test_six_fields_and_separate_source(self):
        h3, author = self.output.split('[AUTHOR PERFORMANCE SOURCE]\n', 1)
        self.assertTrue(author.endswith('\n[/AUTHOR PERFORMANCE SOURCE]\n'))
        self.assertIn('[TAKE PROMPT]', author)
        source_text = json.loads(self.source)['registry']['author_text']
        scene = source_text[source_text.index('[SCENE LOCK]'):source_text.index('WORLD SPATIAL RELATIONS')]
        self.assertIn(scene, author)
        self.assertLess(author.index('[SCENE LOCK]'), author.index('[TAKE PROMPT]'))
        self.assertNotIn('WORLD SPATIAL RELATIONS', author)
        self.assertIn('Framing goal:', author)
        self.assertNotIn('Framing goal:', h3)
        self.assertNotIn('body facing south toward the table', h3)
        self.assertEqual([h3.count(heading) for heading in HEADINGS], [1] * 6)
        self.assertEqual([h3.index(heading) for heading in HEADINGS],
                         sorted(h3.index(heading) for heading in HEADINGS))
        self.assertEqual(h3.count('<d>[English] why are its systems compatible with human biology?</d>'), 1)
        self.assertIn('<Subject 3> Irma (<Picture 3>), addressing Chara (S1)', h3)
        self.assertIn('Through South open passage to technical room', h3)
        self.assertIn('faces west with the torso', h3)
        self.assertIn('faces east with the torso', h3)
        self.assertEqual(sum(h3.count(f'[Shot {i}] At') for i in range(2, 6)), 4)

    def test_scene_lock_boundary_without_world_relations(self):
        text = '[SCENE LOCK]\r\n\r\nOriginal text.  \r\n\r\n[TAKE PROMPT]\r\nAction.\r\n[SPEECH EVENTS]\r\n{}'
        self.assertEqual(_author_source(text),
                         '[SCENE LOCK]\r\n\r\nOriginal text.  \r\n\r\n[TAKE PROMPT]\r\nAction.')
        self.assertEqual(_author_source('[TAKE PROMPT]\nAction.'), '[TAKE PROMPT]\nAction.')

    def test_no_legacy_compilation_for_direct(self):
        with patch('spatial_director.semantic_v2.pipeline.plan_facts', side_effect=AssertionError), \
             patch('spatial_director.semantic_v2.realize.Realizer.realize', side_effect=AssertionError):
            self.assertEqual(compile_direct_contract(self.source), self.output)

    def test_speech_continues_across_cut_without_repeating_line(self):
        data = json.loads(self.source)
        data['registry']['speech'][0]['end_s'] = 5.3
        encoded = json.dumps(data['registry'], ensure_ascii=False, sort_keys=True,
                             separators=(',', ':')).encode('utf-8')
        data['sha256'] = hashlib.sha256(encoded).hexdigest()
        h3 = compile_direct_contract(json.dumps(data, ensure_ascii=False)).split(
            '[AUTHOR PERFORMANCE SOURCE]', 1)[0]
        self.assertIn('<scenetrans>\n<scenetrans>', h3)
        self.assertEqual(h3.count('<d>[English] why are its systems compatible with human biology?</d>'), 1)
        self.assertIn('continues into this shot', h3)

    def test_legacy_repeatable(self):
        self.assertEqual(compile_contract(self.source).prompt, compile_contract(self.source).prompt)


if __name__ == '__main__':
    unittest.main()
