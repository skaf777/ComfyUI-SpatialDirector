"""End-to-end integration: Render -> SPATIAL_FACTS_JSON -> H3 compiler V2.0."""
import json
import unittest

try:
    import spatial_director.nodes as nodes
    from spatial_director.h3_node import SpatialDirectorH3Compiler
    from spatial_director.previs_cache import ResultCache
    from spatial_director.semantic_v2.contract import looks_like_contract, parse_contract
    from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
    HAVE_COMFY = True
except ModuleNotFoundError:
    HAVE_COMFY = False

AUTHOR = ('[SCENE LOCK]\n'
          'A narrow laboratory with a long worktable and pale walls.\n\n'
          '<Picture 1>: Niza, dark hair, wearing a grey jacket.\n'
          '<Picture 2>: Irma, red hair, wearing a white coat.')
PERFORMANCE = json.dumps({
    'schema': 'spatialdirector.h3.performance/1',
    'appearance': [
        {'entity_id': 'niza', 'description': 'Niza, dark hair, wearing a grey jacket.',
         'pronoun': 'she', 'source_quote': '<Picture 1>: Niza, dark hair, wearing a grey jacket.'},
        {'entity_id': 'irma', 'description': 'Irma, red hair, wearing a white coat.',
         'pronoun': 'she', 'source_quote': '<Picture 2>: Irma, red hair, wearing a white coat.'}],
    'labels': [],
    'environment': {'description': 'A narrow laboratory with a long worktable and pale walls.',
                    'source_quote': 'A narrow laboratory with a long worktable and pale walls.'},
    'events': [], 'dialogue': [], 'soundscape': None, 'music': None,
})
HEADINGS = ('subject_definitions:', 'summary:', 'retention_analysis:',
            'detailed_description:', 'overall_soundscape:', 'non_diegetic_music:')


def document():
    return scene(
        objects=[box('table', 'Work table', (0, .45, 3), (3.0, .9, .8))],
        characters=[character('niza', 'Niza', (-1.1, 0, 3.8), orientation_deg=0,
                              picture='Picture 1'),
                    character('irma', 'Irma', (0.9, 0, 3.8), orientation_deg=0,
                              picture='Picture 2')],
        walls=[box('wall_n', 'North wall', (0, 1.5, 6), (8, 3, .2)),
               box('wall_s', 'South wall', (0, 1.5, -1), (8, 3, .2))])


def camera():
    return camera_doc([shot('s1', 0, 2, [keyframe(0, (0, 1.6, 0), (0, 1.2, 3.8), 40),
                                        keyframe(2, (.4, 1.6, .2), (.4, 1.2, 3.8), 36)])], 2)


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI API is not available in this interpreter')
class SemanticV2IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
            ResultCache(), ResultCache(), ResultCache())

    def tearDown(self):
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = self.old

    def render(self):
        return nodes.SpatialDirectorRender.execute(storyboard(camera(), AUTHOR),
                                                   json.dumps(document()), 2)

    def test_contract_output_is_structured_and_deterministic(self):
        first = self.render()
        second = self.render()
        contract_text = first.args[7]
        self.assertTrue(looks_like_contract(contract_text))
        parsed = parse_contract(contract_text)
        self.assertEqual(parsed.sha256, parse_contract(second.args[7]).sha256)
        self.assertTrue(parsed.registry.facts)
        self.assertTrue(parsed.registry.speech_complete)
        frames = first.args[4]
        self.assertIsNotNone(frames)

    def test_contract_is_independent_of_the_ascii_map_toggle(self):
        story, scene_json = storyboard(camera(), AUTHOR), json.dumps(document())
        off = nodes.SpatialDirectorRender.execute(story, scene_json, 2, ascii_spatial_map=False)
        on = nodes.SpatialDirectorRender.execute(story, scene_json, 2, ascii_spatial_map=True)
        self.assertEqual(off.args[7], on.args[7])
        self.assertEqual(off.args[1], on.args[1])
        self.assertEqual(off.args[2], on.args[2])

    def test_contract_compiles_to_six_field_prompt(self):
        output = self.render().args[7]
        prompt = SpatialDirectorH3Compiler.execute(output, PERFORMANCE).result[0]
        positions = [prompt.index(heading) for heading in HEADINGS]
        self.assertEqual(positions, sorted(positions))
        self.assertIn('<Subject 1>', prompt)
        self.assertIn('<Video 1>', prompt)
        for marker in ('spatialdirector.', 'fact_id', '[SPATIAL', '[SCENE JSON]', '{', '}'):
            self.assertNotIn(marker, prompt)
        self.assertIn('Niza', prompt)
        self.assertIn('Irma', prompt)

    def test_editor_additions_are_restricted_without_losing_the_prompt(self):
        from spatial_director.semantic_v2.pipeline import compile_contract
        contract = self.render().args[7]
        data = json.loads(PERFORMANCE)
        data['artistic_additions'] = [
            {'shot_id': 's1', 'character_id': 'niza', 'kind': 'gesture', 'start_s': 0,
             'end_s': 1, 'text': 'moves to the left of the table'},
            {'shot_id': 's1', 'character_id': 'irma', 'kind': 'expression', 'start_s': 0,
             'end_s': 2, 'text': 'quiet and resolute'}]
        result = compile_contract(contract, json.dumps(data))
        self.assertTrue(result.editor_diagnostics)
        self.assertIn('quiet and resolute', result.prompt)
        for heading in HEADINGS:
            self.assertEqual(result.prompt.count(heading), 1)

    def test_protocol_errors_are_explicit(self):
        broken = json.dumps({'schema': 'spatialdirector.semantic_facts/2.0',
                             'registry': {}})
        with self.assertRaises(ValueError):
            SpatialDirectorH3Compiler.execute(broken)


if __name__ == '__main__':
    unittest.main()
