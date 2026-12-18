"""RCS v2.1 regression tests: compact Context-IR, addressability and compatibility."""
import json
import re
import unittest
import warnings
from unittest.mock import patch

from spatial_director import rcs_context_ir as ir
from spatial_director.resolved_cinematic_scene import RCS_VERSION

try:
    import torch  # noqa: F401
    import spatial_director.nodes as nodes
    from spatial_director.previs_cache import ResultCache
    from spatial_director.director_compiler.rcs_adapter import (context_header,
                                                                parse_context_records,
                                                                parse_rcs)
    from spatial_director.semantic_v2.contract import parse_contract
    from scene_fixtures import box, camera_doc, character, keyframe, scene, shot, storyboard
    HAVE_COMFY = True
except ModuleNotFoundError:
    HAVE_COMFY = False


SECTION = re.compile(r'(?m)^\[([A-Z][A-Z0-9 /]*)\]$')


def section(text, name):
    opened = text.index(f'[{name}]')
    closed = text.index(f'[/{name}]', opened)
    return text[opened + len(name) + 2:closed]


def header_fields(text):
    found = {}
    for key, value in context_header(text):
        found[key] = value
    return found


# --- pure unit tests -------------------------------------------------------------------------------------------


class FormattingTests(unittest.TestCase):
    def test_picture_label_normalises_authored_and_prefixed_forms(self):
        class E:
            picture = 'Picture 3'
        self.assertEqual(ir._picture_label(E()), 'Picture 3')

        class F:
            picture = '<Picture 4>'
        self.assertEqual(ir._picture_label(F()), 'Picture 4')

        class G:
            picture = None
        self.assertEqual(ir._picture_label(G()), 'Picture unassigned')

    def test_direction_word_uses_a_compass_name(self):
        self.assertEqual(ir._direction_word('world +X', {'positive_x': 'east'}), 'east')
        self.assertEqual(ir._direction_word('world +Z', {}), '+Z')
        self.assertEqual(ir._direction_word(None, {}), 'unresolved')

    def test_record_ids_are_sequential_and_deterministic(self):
        first, second = ir._Index(), ir._Index()
        for index in (first, second):
            index.add('S', 'A | 1', entity_ids=('a',), fact_ids=('f_1',))
            index.add('S', 'B | 2', fact_ids=('f_2',), protected=False)
        self.assertEqual([record.record_id for record in first.records], ['R001', 'R002'])
        self.assertEqual(first.lines, second.lines)
        self.assertTrue(first.records[0].protected)
        self.assertFalse(first.records[1].protected)

    def test_context_digest_ignores_its_own_field(self):
        body = {'sections': {'A': ['x']}, 'registry_sha256': 'abc'}
        self.assertEqual(ir._context_digest(body),
                         ir._context_digest({**body, 'context_sha256': 'ignored'}))

    def test_context_digest_changes_with_content(self):
        self.assertNotEqual(ir._context_digest({'sections': {'A': ['1 m']}}),
                            ir._context_digest({'sections': {'A': ['2 m']}}))

    def test_record_parser_reads_ids_and_facts(self):
        text = ('RESOLVED CINEMATIC SCENE v2.1\nTake: t / 1.000 s / 16:9 / 24 fps\n'
                '[SHOTS]\nSHOT 01 | 0.000–1.000 s | frames 0–23\n'
                'CAMERA: R001 LOCK | shot_01 | static\n'
                'R002 | AUTHOR_CONFLICT | author_requires=P1\n[/SHOTS]\n'
                '[ENTITY REGISTRY]\nP1 | niza | Niza | character | 0,0,0 | 0,0,0 | 1,1,1 | 0 | Picture 1 | F=f_0001,f_0002\n'
                '[/ENTITY REGISTRY]\n')
        records = parse_context_records(text, ('shot_01',))
        self.assertEqual([record.record_id for record in records], ['R001', 'R002'])
        self.assertEqual(records[0].shot_id, 'shot_01')
        self.assertTrue(records[0].protected)
        self.assertFalse(records[1].protected)
        self.assertEqual(records[0].section, 'SHOTS')
        self.assertEqual(parse_context_records(text)[1].entity_ids, ())

    def test_context_header_reader(self):
        text = '[CONTEXT HEADER]\nSCHEMA=rcs-context-ir/1\nCONTEXT_SHA256=abc\n[/CONTEXT HEADER]'
        self.assertEqual(dict(context_header(text)),
                         {'SCHEMA': 'rcs-context-ir/1', 'CONTEXT_SHA256': 'abc'})


@unittest.skipUnless(HAVE_COMFY, 'ComfyUI runtime unavailable')
class RcsV21NodeTests(unittest.TestCase):
    def setUp(self):
        self.previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
            ResultCache(), ResultCache(), ResultCache())

    def tearDown(self):
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = self.previous

    # --- scene builders -------------------------------------------------------------------------------------

    def _room(self, objects=(), characters=None, walls=None, openings=()):
        walls = walls if walls is not None else [box('w1', 'North wall', (0, 0, -6), (12, 3, .2)),
                                                 box('w2', 'South wall', (0, 0, 6), (12, 3, .2))]
        characters = characters if characters is not None else [
            character('niza', 'Niza', (0, 0, 2), picture='Picture 1'),
            character('chara', 'Chara', (1.2, 0, 2), picture='Picture 2')]
        return scene(objects=list(objects), characters=list(characters),
                     walls=list(walls), openings=list(openings))

    def _camera(self, keyframes=None, duration=1):
        keyframes = keyframes or [keyframe(0, (0, 1.6, -1), (0, 1.2, 2), 40)]
        return camera_doc([shot('one', 0, duration, keyframes)], duration)

    def _prompt(self, camera, extra='', name='A simple interior.'):
        body = f'[SCENE LOCK]\n{name}\n\n<Picture 1>: Niza. Red jacket.\n' \
               f'<Picture 2>: Chara. Blue coat.\n\n{extra}'
        return storyboard(camera, body + '\n\n[TAKE PROMPT]\nShot 1 | 00:00.000–00:01.000 | static | Niza smiles.')

    def _run(self, doc=None, camera=None, prompt=None, **kwargs):
        doc = doc if doc is not None else self._room()
        camera = camera or self._camera()
        prompt = prompt or self._prompt(camera)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            return nodes.SpatialDirectorRender.execute(prompt, json.dumps(doc),
                                                       camera['duration_s'], **kwargs)

    def _text(self, result):
        return result.args[8]

    # --- 1/2: determinism and hash sensitivity --------------------------------------------------------------

    def test_record_ids_and_hashes_are_deterministic(self):
        first = self._text(self._run())
        nodes.PREVIS_RESULT = ResultCache()
        second = self._text(self._run())
        self.assertEqual(first, second)
        fields = header_fields(first)
        self.assertEqual(fields['SCHEMA'], ir.CONTEXT_SCHEMA)
        self.assertEqual(fields['CONTEXT STATUS'], 'COMPLETE')
        self.assertEqual(len(fields['REGISTRY_SHA256']), 64)
        self.assertEqual(len(fields['CONTEXT_SHA256']), 64)
        identifiers = [record.record_id for record in parse_context_records(first)]
        self.assertEqual(identifiers,
                         [f'R{index:03d}' for index in range(1, len(identifiers) + 1)])

    def test_context_hash_changes_when_a_spatial_fact_changes(self):
        base = self._text(self._run())
        moved = self._text(self._run(doc=self._room(objects=[
            box('table', 'Table', (0, 0, 2), (1.6, .8, .8))])))
        shifted = self._text(self._run(doc=self._room(objects=[
            box('table', 'Table', (0, 0, 2.9), (1.6, .8, .8))])))
        self.assertNotEqual(header_fields(moved)['CONTEXT_SHA256'],
                            header_fields(shifted)['CONTEXT_SHA256'])
        self.assertNotEqual(header_fields(base)['REGISTRY_SHA256'],
                            header_fields(moved)['REGISTRY_SHA256'])

    # --- 3: one representation ------------------------------------------------------------------------------

    def test_no_repeated_full_spatial_layer(self):
        text = self._text(self._run())
        self.assertNotIn('[SPATIAL CONTEXT', text)
        self.assertNotIn('[SHOT COMPOSITIONS]', text)
        self.assertNotIn('[CHARACTER STAGING]\n[CHARACTER STAGING]', text)
        for name in ('WORLD LAYOUT', 'CHARACTER STAGING', 'SHOTS', 'ENTITY REGISTRY',
                     'WORLD MAP', 'RELATION GRAPH', 'AUDIO', 'DATA LIMITATIONS'):
            self.assertEqual(text.count(f'[{name}]'), 1, name)
        self.assertNotIn('[CAMERA KEYFRAMES]', text)

    # --- 4/5/6: identity and reference spaces ---------------------------------------------------------------

    def test_entity_registry_is_complete(self):
        result = self._run(doc=self._room(objects=[box('table', 'Table', (0, 0, 2), (1.6, .8, .8)),
                                                   box('lamp', 'Lamp', (1, 0, 2), (.2, .6, .2))]))
        text = self._text(result)
        registry = parse_contract(result.args[7]).registry
        block = section(text, 'ENTITY REGISTRY')
        for entity in registry.entities:
            self.assertIn(f'| {entity.source_id} |', block, entity.source_id)
        self.assertIn('CAMERAS', block)

    def test_reference_bindings_are_unique(self):
        text = self._text(self._run())
        block = section(text, 'REFERENCE MANIFEST')
        rows = [line for line in block.splitlines() if line.startswith('R') and 'CHARACTER' in line]
        self.assertEqual(len(rows), 2)
        sources = [line.split('|')[2].strip() for line in rows]
        pictures = [line.split('|')[5].strip() for line in rows]
        self.assertEqual(len(set(sources)), len(sources))
        self.assertEqual(len(set(pictures)), len(pictures))
        self.assertIn('TRANSPORT | declared bindings', block)

    def test_subject_picture_and_code_spaces_differ(self):
        doc = self._room(characters=[character('niza', 'Niza', (0, 0, 2), picture='Picture 4'),
                                     character('chara', 'Chara', (1.2, 0, 2), picture='Picture 2')])
        camera = self._camera()
        prompt = self._prompt(camera).replace('<Picture 1>: Niza. Red jacket.',
                                              '<Picture 4>: Niza. Red jacket.')
        text = self._text(self._run(doc=doc, camera=camera, prompt=prompt))
        manifest = section(text, 'REFERENCE MANIFEST')
        niza = next(line for line in manifest.splitlines() if '| niza |' in line)
        chara = next(line for line in manifest.splitlines() if '| chara |' in line)
        self.assertIn('Picture 4', niza)
        self.assertIn('Picture 2', chara)
        # Subjects follow picture order, codes follow scene order: the three spaces differ.
        self.assertIn('S2', niza)
        self.assertIn('S1', chara)
        self.assertIn('| P1 |', niza)
        self.assertIn('| P2 |', chara)

    # --- 7: maps -------------------------------------------------------------------------------------------

    def test_screen_and_world_maps_are_present(self):
        text = self._text(self._run())
        self.assertIn('[WORLD MAP]', text)
        self.assertIn('GRID=', section(text, 'WORLD MAP'))
        self.assertIn('SCREEN MAP |', text)
        self.assertEqual(text.count('SCREEN MAP |'), 1)
        self.assertIn('VISIBLE_RASTER:', text)
        self.assertIn('DOTS=n means', text)

    # --- 8/9/10/11: scene shapes ---------------------------------------------------------------------------

    def test_two_rooms_and_two_anchors(self):
        doc = self._room(objects=[box('t1', 'Table one', (-3, 0, 2), (1.4, .8, .8)),
                                  box('t2', 'Table two', (3, 0, 2), (1.4, .8, .8))],
                         characters=[character('niza', 'Niza', (-3, 0, 2.8), picture='Picture 1'),
                                     character('chara', 'Chara', (3, 0, 2.8), picture='Picture 2')],
                         walls=[box('w1', 'North wall', (0, 0, -6), (12, 3, .2)),
                                box('w2', 'South wall', (0, 0, 6), (12, 3, .2)),
                                box('w3', 'Divider', (0, 0, 0), (.2, 3, 6))])
        text = self._text(self._run(doc=doc))
        self.assertIn('PLACEMENT |', section(text, 'WORLD LAYOUT'))
        self.assertEqual(text.count('PERSON |'), 2)
        self.assertIn('NOT_MAPPED=0', text)

    def test_scene_without_furniture_or_walls(self):
        text = self._text(self._run(doc=self._room(walls=[])))
        self.assertIn('WORLD LAYOUT', text)
        self.assertIn('NOT_MAPPED=0', text)

    def test_scene_without_characters(self):
        text = self._text(self._run(doc=self._room(characters=[],
                                                   objects=[box('table', 'Table', (0, 0, 2),
                                                                (1.6, .8, .8))])))
        self.assertIn('CHARACTER STAGING', text)
        self.assertIn('NOT_MAPPED=0', text)
        self.assertEqual(text.count('CAST:'), 1)

    def test_several_characters_stay_distinct(self):
        characters = [character(f'c{index}', f'Character {index}', (index * .8 - 1.2, 0, 2),
                                picture=f'Picture {index + 1}') for index in range(4)]
        camera = self._camera([keyframe(0, (0, 1.8, -2), (0, 1.2, 2), 60)])
        prompt = self._prompt(camera) + ''.join(
            f'<Picture {index + 3}>: Character {index + 2}. Distinct look.\n' for index in range(2))
        text = self._text(self._run(doc=self._room(characters=characters), camera=camera,
                                    prompt=prompt))
        self.assertEqual(len(re.findall(r'(?m)^Character \d \| <Subject', text)), 4)
        self.assertIn('NOT_MAPPED=0', text)

    # --- 12/13: motion ------------------------------------------------------------------------------------

    def test_dynamic_camera_writes_resolved_keyframes(self):
        camera = self._camera([keyframe(0, (0, 1.6, -1), (0, 1.2, 2), 40),
                               keyframe(1, (2, 1.6, -1), (0, 1.2, 2), 40)])
        text = self._text(self._run(camera=camera))
        self.assertIn('motion=moving', text)
        self.assertIn('CAMERA_KEYFRAMES', text)
        self.assertIn('PROJECTION |', section(text, 'SHOTS'))

    def test_dynamic_character_motion_is_reported(self):
        doc = self._room(characters=[character('niza', 'Niza', (0, 0, 2), picture='Picture 1')])
        camera = self._camera([keyframe(0, (0, 1.6, -2), (0, 1.2, 2), 50),
                               keyframe(1, (0, 1.6, -2), (0, 1.2, 2), 50)])
        camera['character_actions'] = [dict(char_id='niza', action='move_to',
                                            position_m=[1.2, 2.0], start_s=0, end_s=1)]
        text = self._text(self._run(doc=doc, camera=camera))
        self.assertIn('character_move', text)

    # --- 14/15: visibility and screen order ---------------------------------------------------------------

    def test_second_character_appears_only_later(self):
        doc = self._room(characters=[character('niza', 'Niza', (0, 0, 2), picture='Picture 1'),
                                     character('chara', 'Chara', (8, 0, 2), picture='Picture 2')])
        camera = self._camera([keyframe(0, (0, 1.6, -1), (0, 1.2, 2), 40),
                               keyframe(1, (8, 1.6, -1), (8, 1.2, 2), 40)])
        text = self._text(self._run(doc=doc, camera=camera))
        scope = section(text, 'SHOTS')
        self.assertIn('VISIBILITY_SCOPE', scope)
        self.assertNotIn('confirmed=', scope)
        self.assertIn('no character is present in every sampled frame', scope)
        self.assertIn('union=', scope)

    def test_moving_camera_does_not_claim_an_unchanged_screen_order(self):
        camera = self._camera([keyframe(0, (0, 1.6, -1), (0, 1.2, 2), 50),
                               keyframe(1, (2.4, 1.6, .5), (0, 1.2, 2), 50)])
        text = self._text(self._run(camera=camera))
        self.assertNotIn('unchanged', text.lower())

    # --- 16: speech across a cut -------------------------------------------------------------------------

    def test_speech_crossing_a_cut_stays_one_event(self):
        camera = camera_doc([shot('one', 0, 1, [keyframe(0, (0, 1.6, -1), (0, 1.2, 2), 40)]),
                             shot('two', 1, 2, [keyframe(1, (0, 1.6, -1), (0, 1.2, 2), 40)])], 2)
        prompt = self._prompt(camera).replace(
            'Shot 1 | 00:00.000–00:01.000 | static | Niza smiles.',
            'Shot 1 | 00:00.000–00:01.000 | static | Niza smiles.\n'
            'Shot 2 | 00:01.000–00:02.000 | static | Chara listens.')
        block = {'schema': 'spatialdirector.speech/1', 'source': 'test', 'complete': True,
                 'unresolved': [],
                 'events': [{'event_id': 'speech_01', 'actor_id': 'niza', 'actor_name': 'Niza',
                             'picture': 1, 'language': 'English', 'start_s': 0.2,
                             'end_s': 1.8, 'text': 'Is it compatible with human biology?',
                             'source_quote': 'Is it compatible with human biology?'}]}
        prompt += '\n[SPEECH EVENTS]\n' + json.dumps(block) + '\n[/SPEECH EVENTS]\n'
        doc = self._room(characters=[character('niza', 'Niza', (0, 0, 2), picture='Picture 1'),
                                     character('chara', 'Chara', (1.2, 0, 2), picture='Picture 2')])
        text = self._text(self._run(doc=doc, camera=camera, prompt=prompt))
        audio = section(text, 'AUDIO')
        self.assertEqual(audio.count('Exact dialogue:'), 1)
        self.assertIn('CUT_CROSSING', audio)
        self.assertIn('not split into separate utterances', audio)
        self.assertIn('SPEECH A1 active', section(text, 'SHOTS'))

    # --- 17: conflicting author intent --------------------------------------------------------------------

    def test_conflicting_author_requirement_is_marked(self):
        doc = self._room(characters=[character('niza', 'Niza', (0, 0, 2), picture='Picture 1'),
                                     character('chara', 'Chara', (0.6, 0, -14),
                                               picture='Picture 2')])
        prompt = self._prompt(self._camera()).replace(
            'static | Niza smiles.',
            'static | Niza fills the frame while Chara is slow to appear.')
        text = self._text(self._run(doc=doc, prompt=prompt))
        self.assertIn('AUTHOR_CONFLICT', text)
        self.assertIn('UNRESOLVED AUTHOR INTENT', text)
        self.assertIn('resolved geometry wins', text)

    # --- 18/19: unresolved states and disabled switches ---------------------------------------------------

    def test_unknown_spatial_state_is_addressable(self):
        doc = self._room(objects=[box('ghost', 'Ghost', (0, 0, 40), (.4, .4, .4))])
        text = self._text(self._run(doc=doc))
        self.assertIn('UNRESOLVED | O1', text)
        self.assertIn('NOT_MAPPED=0', text)

    def test_peripheral_and_occlusion_switches_are_stated(self):
        text = self._text(self._run(peripheral_vision=False, report_object_occlusion=False))
        limits = section(text, 'DATA LIMITATIONS')
        self.assertIn('PERIPHERAL |', limits)
        self.assertIn('OCCLUSION |', limits)

    # --- 20/21/22: compatibility -------------------------------------------------------------------------

    def test_director_compiler_reads_the_v21_card(self):
        result = self._run()
        registry = parse_contract(result.args[7]).registry
        card = parse_rcs(self._text(result), registry)
        self.assertEqual(card.version, 'v2.1')
        self.assertEqual(len(card.shots), 1)
        self.assertGreater(len(card.records), 0)
        self.assertIn('CONTEXT_SHA256', dict(card.context_header))
        self.assertTrue(any(record.shot_id for record in card.records))

    def test_director_compiler_keeps_a_world_and_staging_statement(self):
        from spatial_director.director_compiler import build_protected_scene
        result = self._run(doc=self._room(objects=[box('table', 'Table', (0, 0, 2),
                                                       (1.6, .8, .8))]))
        registry = parse_contract(result.args[7]).registry
        card = parse_rcs(self._text(result), registry)
        self.assertIn('WALL', card.architecture_text)
        self.assertIn('PERSON', card.staging_text)
        scene = build_protected_scene(registry, card)
        self.assertIn('WALL', scene.world_text)
        self.assertIn('STAGING:', scene.world_text)

    def test_previous_outputs_are_intact(self):
        result = self._run()
        self.assertEqual(len(result.args), 10)
        self.assertIn('RESOLVED CINEMATIC SCENE v2.1', result.args[8])
        self.assertTrue(result.args[0])
        self.assertTrue(len(result.args[1]) > 0)
        self.assertTrue(len(result.args[4].shape) > 0)
        self.assertTrue(result.args[7])

    def test_previs_frames_are_identical_across_runs(self):
        first = self._run()
        nodes.PREVIS_RESULT = ResultCache()
        nodes.PREVIS_BASE = ResultCache()
        nodes.PREVIS_DESCRIPTION = ResultCache()
        second = self._run()
        self.assertEqual(tuple(first.args[4].shape), tuple(second.args[4].shape))
        self.assertEqual(first.args[1], second.args[1])
        if first.args[8] != second.args[8]:
            import tempfile
            import difflib
            from pathlib import Path

            folder = Path(tempfile.mkdtemp(prefix='spatialdirector_rcs_diff_'))

            for index, result in enumerate((first, second), 1):
                for slot, name in (
                    (8, 'rcs.txt'),
                    (7, 'facts.json'),
                    (6, 'debug.json'),
                    (1, 'camera.json'),
                ):
                    (folder / f'{index}_{name}').write_text(
                        str(result.args[slot]), encoding='utf-8'
                    )

            diff = ''.join(difflib.unified_diff(
                first.args[8].splitlines(keepends=True),
                second.args[8].splitlines(keepends=True),
                fromfile='first',
                tofile='second'
            ))

            (folder / 'difference.txt').write_text(
                diff, encoding='utf-8'
            )
            print(f'RCS DETERMINISM FAILURE: {folder}')
        self.assertEqual(first.args[8], second.args[8])

    def test_incomplete_fallback_is_marked_and_not_cached(self):
        from spatial_director import resolved_cinematic_scene as rcs_module
        real = rcs_module.serialize

        def flaky(registry, **kwargs):
            if kwargs.get('spatial_context') is not None:
                raise RuntimeError('forced state-shape failure')
            return real(registry, **kwargs)

        with patch('spatial_director.resolved_cinematic_scene.serialize',
                   side_effect=flaky):
            broken = self._run()
        text = broken.args[8]
        self.assertIn('CONTEXT STATUS: INCOMPLETE', text)
        self.assertIn('RESOLVED CINEMATIC SCENE v2.1', text)
        self.assertNotIn('[SHOTS]', text)
        recovered = self._run()
        self.assertIn('CONTEXT STATUS: COMPLETE', recovered.args[8])


class VersionTests(unittest.TestCase):
    def test_module_version_matches_the_card_header(self):
        self.assertEqual(RCS_VERSION, '2.1')
        self.assertEqual(ir.RCS_VERSION, '2.1')


if __name__ == '__main__':
    unittest.main()
