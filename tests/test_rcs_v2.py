"""RCS v2.0/v2.1 regression tests: authored appearance parsing and shared spatial context."""
import json
import unittest
import warnings
from unittest.mock import patch

from spatial_director.semantic_v2.author import environment, likeness
from spatial_director.semantic_v2.facts import EntityRecord, FactRegistry, ShotRecord, d

try:
    import torch
    import spatial_director.nodes as nodes
    from spatial_director.previs_cache import ResultCache
    from spatial_director.director_compiler.rcs_adapter import parse_rcs
    from spatial_director.semantic_v2.contract import parse_contract
    from scene_fixtures import camera_doc, character, keyframe, scene, shot, storyboard
    HAVE_COMFY = True
except ModuleNotFoundError:
    HAVE_COMFY = False


def E(identity, label, kind='object', picture=None):
    return EntityRecord(identity, label, label, kind, picture, True,
                        d(0), d(0), d(0), d(1), d(1), d(1), d(0), 'box')


def R(entities, author=''):
    shot = ShotRecord('s1', 0, d(0), d(4), 'metric', 'rendered', d(0), d(0), d(-2),
                      d(0), d(1), d(2), d(40), ())
    return FactRegistry(tuple(entities), (shot,), (), (), author, d(4), d(24), '16:9', (), ())


def _registry(author, pictures=()):
    entities = [E(f'c{index}', f'C{index}', kind='character', picture=picture)
                for index, picture in enumerate(pictures, 1)]
    return R(entities, author=author)


class LikenessDefinitionTests(unittest.TestCase):
    def test_four_definitions_on_one_line(self):
        found = likeness(_registry(
            '<Picture 1>: Niza. Long hair. <Picture 2>: Chara. Short hair. '
            '<Picture 3>: Irma. Curly hair. <Picture 4>: Tair. Broad build.',
            (1, 2, 3, 4)))
        self.assertEqual({key: item['description'] for key, item in found.items()},
                         {'c1': 'Long hair.', 'c2': 'Short hair.',
                          'c3': 'Curly hair.', 'c4': 'Broad build.'})

    def test_multiline_definitions_keep_their_own_text(self):
        found = likeness(_registry(
            '<Picture 1>: Niza.\nLong dark hair,\nwhite armour.\n\n'
            '<Picture 2>: Chara. Short chestnut hair,\nviolet modules.',
            (1, 2)))
        self.assertEqual(found['c1']['description'], 'Long dark hair, white armour.')
        self.assertEqual(found['c2']['description'], 'Short chestnut hair, violet modules.')

    def test_picture_binding_does_not_follow_subject_order(self):
        found = likeness(_registry(
            '<Picture 4>: Tair. Broad build. <Picture 2>: Chara. Short hair.',
            (4, 2)))
        self.assertEqual(found['c1']['description'], 'Broad build.')
        self.assertEqual(found['c2']['description'], 'Short hair.')

    def test_plain_picture_mention_is_not_a_definition(self):
        found = likeness(_registry(
            '<Picture 1>: Niza. Long hair.\n\nInitial staging: <Picture 2> — Chara stands '
            'east and <Picture 3> is visible.', (1, 2, 3)))
        self.assertEqual(set(found), {'c1'})
        self.assertEqual(found['c1']['description'], 'Long hair.')

    def test_conflicting_definition_is_not_silently_overwritten(self):
        found = likeness(_registry(
            '<Picture 1>: Niza. First description.\n<Picture 1>: Niza. Second description.',
            (1,)))
        self.assertEqual(found['c1']['description'], 'First description.')
        self.assertEqual(found['c1']['conflicting_definitions'],
                         ['<Picture 1>: Niza. Second description.'])

    def test_source_authority_mention_does_not_truncate_appearance(self):
        source = (
            '[SCENE LOCK]\n'
            'SOURCE AUTHORITY: The supplied WORLD SPATIAL RELATIONS subsection records '
            'the start-of-take geometry.\n\n'
            'A pale grey laboratory.\n'
            '<Picture 1>: Niza. Long dark hair, white armour.\n'
            '<Picture 2>: Chara. Short chestnut hair, violet modules.\n\n'
            'WORLD SPATIAL RELATIONS\n\n'
            'Wall 1 (north) runs east–west.\n'
            '[/SCENE LOCK]\n')
        registry = _registry(source, (1, 2))
        found = likeness(registry)
        self.assertEqual(found['c1']['description'], 'Long dark hair, white armour.')
        self.assertEqual(found['c2']['description'], 'Short chestnut hair, violet modules.')
        self.assertEqual(environment(registry)['description'], 'A pale grey laboratory.')


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI runtime unavailable')
class RcsV2NodeTests(unittest.TestCase):
    def setUp(self):
        self.previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
            ResultCache(), ResultCache(), ResultCache())

    def tearDown(self):
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = self.previous

    def _inputs(self):
        sc = scene(characters=[character('niza', 'Niza', (0, 0, 3), picture='Picture 1'),
                               character('chara', 'Chara', (1, 0, 3), picture='Picture 2')])
        cam = camera_doc([shot('one', 0, 1, [keyframe(0, (0, 1.6, 0), (0, 1, 3), 40)])], 1)
        story = storyboard(
            cam,
            '[SCENE LOCK]\nA simple interior.\n\n'
            '<Picture 1>: Niza. Red jacket. <Picture 2>: Chara. Blue coat.\n\n'
            '[TAKE PROMPT]\nShot 1 | 00:00.000–00:01.000 | static | Niza smiles.')
        return sc, cam, story

    def _run(self, **kwargs):
        sc, cam, story = self._inputs()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return nodes.SpatialDirectorRender.execute(story, json.dumps(sc), 1, **kwargs)

    def test_maps_present_in_rcs_when_ascii_output_is_off(self):
        result = self._run()
        self.assertNotIn('[SPATIAL SYMBOLIC MAP', result.args[0])
        text = result.args[8]
        self.assertIn('CONTEXT STATUS: COMPLETE', text)
        self.assertIn('[ENTITY REGISTRY]', text)
        self.assertIn('[WORLD MAP]', text)
        self.assertIn('[RELATION GRAPH]', text)
        self.assertIn('SCREEN MAP', text)

    def test_full_context_off_keeps_the_global_registry_in_rcs(self):
        result = self._run(full_spatial_context=False)
        text = result.args[8]
        registry = text.split('[ENTITY REGISTRY]', 1)[1].split('[/ENTITY REGISTRY]', 1)[0]
        self.assertIn('| niza |', registry)
        self.assertIn('| chara |', registry)

    def test_repeat_run_is_identical(self):
        first = self._run()
        nodes.PREVIS_RESULT = ResultCache()
        second = self._run()
        self.assertEqual(first.args[8], second.args[8])

    def test_blocks_are_reused_when_prompt_configuration_matches(self):
        with patch('spatial_director.nodes.spatial_context_blocks',
                   side_effect=AssertionError('second serialization must not run')):
            result = self._run(full_spatial_context=True, ascii_spatial_map=True)
        self.assertIn('CONTEXT STATUS: COMPLETE', result.args[8])

    def test_parse_rcs_accepts_the_v2_layout(self):
        result = self._run()
        registry = parse_contract(result.args[7]).registry
        card = parse_rcs(result.args[8], registry)
        self.assertEqual(card.version, 'v2.1')
        self.assertEqual(len(card.shots), 1)
        self.assertEqual(len(card.identities), 2)
        self.assertGreater(len(card.records), 0)

    def test_incomplete_fallback_is_marked_and_not_cached(self):
        from spatial_director import resolved_cinematic_scene as rcs_module
        real = rcs_module.serialize

        def flaky(registry, **kwargs):
            if kwargs.get('spatial_context') is not None:
                raise RuntimeError('forced state-shape failure')
            return real(registry, **kwargs)

        with patch('spatial_director.resolved_cinematic_scene.serialize', side_effect=flaky):
            broken = self._run()
        self.assertIn('CONTEXT STATUS: INCOMPLETE', broken.args[8])
        self.assertNotIn('[ENTITY REGISTRY]', broken.args[8])
        recovered = self._run()
        self.assertIn('CONTEXT STATUS: COMPLETE', recovered.args[8])


if __name__ == '__main__':
    unittest.main()
