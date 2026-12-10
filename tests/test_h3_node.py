import hashlib
import unittest
from pathlib import Path

try:
    from spatial_director.h3_node import SpatialDirectorH3Compiler
    from spatial_director.h3_compiler.candidate import candidate
    from spatial_director.h3_compiler.ir import CompileError
    from spatial_director.speech_events import render_speech_block
    HAVE_COMFY = True
except ModuleNotFoundError:
    HAVE_COMFY = False

ROOT = Path(__file__).parent / 'fixtures' / 'h3'
HEADINGS = ('subject_definitions:', 'summary:', 'retention_analysis:',
            'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')


def read(name):
    return (ROOT / name).read_text(encoding='utf-8-sig')


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI API is not available in this interpreter')
class H3NodeTests(unittest.TestCase):
    def test_schema_contract(self):
        schema = SpatialDirectorH3Compiler.define_schema()
        self.assertEqual(schema.node_id, 'SpatialDirectorH3Compiler')
        self.assertEqual(schema.display_name, 'SpatialDirector H3 Compiler')
        self.assertEqual(schema.category, 'SpatialDirector')
        self.assertEqual(len(schema.inputs), 3)
        self.assertEqual(len(schema.outputs), 1)

    def test_direct_mode_and_default_off(self):
        source = (Path(__file__).parent / 'fixtures' / 'direct_template' /
                  'lab03_latest.json').read_text(encoding='utf-8-sig')
        from spatial_director.semantic_v2.pipeline import compile_contract
        from spatial_director.semantic_v2.direct_pipeline import compile_direct_contract
        self.assertEqual(SpatialDirectorH3Compiler.execute(source).result[0],
                         compile_contract(source).prompt)
        self.assertEqual(SpatialDirectorH3Compiler.execute(source, direct_template=False).result[0],
                         compile_contract(source).prompt)
        self.assertEqual(SpatialDirectorH3Compiler.execute(source, direct_template=True).result[0],
                         compile_direct_contract(source))
        with self.assertRaisesRegex(ValueError, 'requires SPATIAL_FACTS_JSON'):
            SpatialDirectorH3Compiler.execute(read('D04_semantic_input.txt'), direct_template=True)

    def test_node_matches_standalone_compiler_on_identical_inputs(self):
        source = read('D04_semantic_input.txt')
        performance = read('D04_performance.json')
        output = SpatialDirectorH3Compiler.execute(source, performance).result[0]
        reference, _trace = candidate(source, performance)
        self.assertEqual(output, reference)
        # The audit adds physical stations to every per-shot character,
        # the wall world side and Picture binding, the objects visible
        # through the opening, and screen-oriented projected axes.
        # The old 2281-word edition is preserved in
        # artifacts/h3_checkpoint_2026-12-06_pre_audit/.
        self.assertEqual(len(output.split()), 2316)
        self.assertEqual(hashlib.sha256(output.encode('utf-8')).hexdigest(),
                         '32155f8dce199d64ec609f01fc88746d3885f19d5176e1b3ce5b003cf6bf13aa')

    def test_derived_performance_produces_six_sections(self):
        output = SpatialDirectorH3Compiler.execute(read('D04_semantic_input.txt')).result[0]
        positions = [output.index(heading) for heading in HEADINGS]
        self.assertEqual(positions, sorted(positions))
        self.assertTrue(len(output.split()) > 500)

    def test_derived_performance_reads_speech_block(self):
        source = read('D04_semantic_input.txt')
        quote = ('00:01.500–00:08.600: <Picture 3> (Irma) says in English: '
                 '"There\'s still one question. If this technology belongs to a civilisation '
                 'that existed millions of years ago,"')
        data = {
            'schema': 'spatialdirector.speech/1',
            'source': 'test',
            'complete': True,
            'events': [{
                'event_id': 'speech_01',
                'actor_id': 'irma',
                'actor_name': 'Irma',
                'picture': 3,
                'language': 'English',
                'start_s': '1.500',
                'end_s': '8.600',
                'text': ("There's still one question. If this technology belongs to a "
                         'civilisation that existed millions of years ago,'),
                'source_quote': quote,
            }],
            'unresolved': [],
        }
        block = '\n'.join(render_speech_block(data))
        source = source.replace('[APPEARANCE AND PERFORMANCE]',
                                block + '\n[APPEARANCE AND PERFORMANCE]', 1)
        output = SpatialDirectorH3Compiler.execute(source).result[0]
        self.assertIn("<d>[English] There's still one question", output)
        self.assertNotIn('[SPEECH EVENTS]', output)
        positions = [output.index(heading) for heading in HEADINGS]
        self.assertEqual(positions, sorted(positions))

    def test_compilation_errors_are_explicit(self):
        with self.assertRaises(ValueError):
            SpatialDirectorH3Compiler.execute('not a V4 package')
        with self.assertRaises(ValueError):
            SpatialDirectorH3Compiler.execute('')

    def test_registration(self):
        import asyncio
        from spatial_director.nodes import SpatialDirectorExtension
        nodes = asyncio.run(SpatialDirectorExtension().get_node_list())
        self.assertIn(SpatialDirectorH3Compiler, nodes)
