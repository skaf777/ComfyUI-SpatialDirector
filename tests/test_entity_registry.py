"""One canonical entity identity across every SpatialDirector representation."""

import json
import unittest

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot

from spatial_director.compiler import (compact_peripheral_data, finish_compiler_input,
                                       prepare_compiler_input)
from spatial_director.composition import spatial_text
from spatial_director.display_names import EntityRegistry, labels_for
from spatial_director.projection import scene_entities
from spatial_director.render import render_frames
from spatial_director.rendered_composition import rendered_shot_composition
from spatial_director.scene_projection import scene_projection
from spatial_director.spatial_facts import _ref_label, names_scope, parent_name, serialize


def camera(duration=.125, shots=None):
    if shots is None:
        shots = [shot('s', 0, duration, [keyframe(0, (0, 1.5, -2), (0, 1.4, 3), 60)])]
    return camera_doc(shots, duration)


def build(doc, cam, full=True, peripheral=True, occlusion=False):
    analysis, _ = analyze(doc, cam, cam['duration_s'])
    prepared = prepare_compiler_input('prompt', analysis, collect_compact=True,
                                      report_object_occlusion=occlusion,
                                      full_spatial_context=full)
    data = compact_peripheral_data(prepared, analysis, peripheral, 20, 21, None, None)
    prompt = serialize('prompt', analysis, prepared['compact'], data, full, peripheral,
                       report_object_occlusion=occlusion)
    return analysis, prepared, data, prompt


class RegistryNamingTests(unittest.TestCase):
    def test_duplicate_names_get_one_readable_numbered_name(self):
        registry = EntityRegistry.from_scene(scene(
            objects=[box('plant_01', 'Tall plant chamber', (-1, 0, 3), (.5, 1.7, .5)),
                     box('plant_02', 'Tall plant chamber', (1, 0, 3), (.5, 1.7, .5))],
            walls=[box('wall_01', 'Wall', (0, 0, 5), (4, 2.7, .15)),
                   box('wall_02', 'Wall', (0, 0, -5), (4, 2.7, .15))],
            characters=[character('chara', 'Chara', (0, 0, 1))]))
        self.assertEqual(registry.label('plant_01'), 'Tall plant chamber (1)')
        self.assertEqual(registry.label('plant_02'), 'Tall plant chamber (2)')
        self.assertEqual(registry.label('wall_01'), 'Wall (1)')
        self.assertEqual(registry.label('wall_02'), 'Wall (2)')
        self.assertEqual(registry.label('chara'), 'Chara')
        self.assertEqual(len({entry.label for entry in registry.entries}), len(registry.entries))

    def test_same_name_on_different_kinds_is_not_merged(self):
        registry = EntityRegistry.from_scene(scene(
            objects=[box('object_wall', 'Wall', (0, 0, 3), (1, 1, .2))],
            walls=[box('wall_01', 'Wall', (0, 0, 5), (4, 2.7, .15))]))
        self.assertEqual(registry.label('wall_01'), 'Wall (1)')
        self.assertEqual(registry.label('object_wall'), 'Wall (2)')
        self.assertNotEqual(registry.get('wall_01'), registry.get('object_wall'))
        self.assertEqual(registry.get('wall_01').kind, 'wall')
        self.assertEqual(registry.get('object_wall').kind, 'object')

    def test_already_numbered_names_stay_unique(self):
        registry = EntityRegistry.from_scene(scene(objects=[
            box('a', 'Plant (1)', (0, 0, 3), (.5, 1, .5)),
            box('b', 'Plant (2)', (1, 0, 3), (.5, 1, .5)),
            box('c', 'Plant', (2, 0, 3), (.5, 1, .5)),
            box('lonely', 'Lamp (2)', (3, 0, 3), (.5, 1, .5))]))
        labels = [entry.label for entry in registry.entries]
        self.assertEqual(len(labels), len(set(labels)))
        self.assertEqual(registry.label('lonely'), 'Lamp (2)')
        self.assertEqual({registry.label('a'), registry.label('b'), registry.label('c')},
                         {'Plant (1)', 'Plant (2)', 'Plant (3)'})

    def test_empty_names_fall_back_to_a_natural_kind_name(self):
        registry = EntityRegistry.from_scene(scene(
            objects=[box('a', '', (0, 0, 3), (.5, 1, .5)),
                     box('b', '   ', (1, 0, 3), (.5, 1, .5))],
            characters=[character('c', '', (0, 0, 1))]))
        self.assertEqual(registry.label('a'), 'Object 1')
        self.assertEqual(registry.label('b'), 'Object 2')
        self.assertEqual(registry.label('c'), 'Character 1')

    def test_duplicate_ids_remain_separate_entries(self):
        registry = EntityRegistry.from_scene(scene(objects=[
            box('dup', 'First copy', (0, 0, 3), (.5, 1, .5)),
            box('dup', 'First copy', (1, 0, 3), (.5, 1, .5))]))
        self.assertEqual(len(registry.entries), 2)
        self.assertEqual(registry.label('dup'), 'First copy (1)')
        self.assertEqual(registry.label_for('dup', 1), 'First copy (2)')
        self.assertEqual(len({entry.label for entry in registry.entries}), 2)

    def test_entries_are_prepared_for_the_ascii_spatial_map(self):
        registry = EntityRegistry.from_scene(scene(objects=[{
            'id': 'plant', 'name': 'Tall plant chamber',
            'reference_ref_id': 'ref_7', 'picture': '<Picture 3>',
            'position': {'x': 1, 'y': 0, 'z': 2},
            'size': {'x': .5, 'y': 1.7, 'z': .5}, 'orientation_deg': 90,
        }]))
        entry = registry.get('plant')
        self.assertEqual(entry.kind, 'object')
        self.assertEqual(entry.reference, 'ref_7')
        self.assertEqual(entry.picture, 'Picture 3')
        self.assertEqual(entry.position, {'x': 1, 'y': 0, 'z': 2})
        self.assertEqual(entry.size, {'x': .5, 'y': 1.7, 'z': .5})
        self.assertEqual(entry.orientation_deg, 90)

    def test_labels_for_keeps_every_duplicate_key(self):
        labels = labels_for([('a', 'Lamp'), ('a', 'Lamp')])
        self.assertEqual(labels, ['Lamp (1)', 'Lamp (2)'])

    def test_parent_wall_and_authored_references_use_the_registry_name(self):
        doc = scene(objects=[box('table_a', 'Worktop', (-1, 0, 3), (1, .9, .6)),
                             box('table_b', 'Worktop', (1, 0, 3), (1, .9, .6))])
        registry = EntityRegistry.from_scene(doc)
        entities = scene_entities(doc, [], registry)
        with names_scope(registry.label_map()):
            self.assertEqual([parent_name(entity) for entity in entities],
                             ['Worktop (1)', 'Worktop (2)'])
            self.assertEqual(_ref_label(registry.label_map(), 'table_b'), 'Worktop (2)')
            self.assertEqual(_ref_label(registry.label_map(), 'table_a'), 'Worktop (1)')


class SceneIdentityTests(unittest.TestCase):
    def test_registry_is_created_once_before_entities_and_used_by_them(self):
        doc = scene(objects=[box('plant_01', 'Tall plant chamber', (-1, 0, 3), (.5, 1.7, .5)),
                             box('plant_02', 'Tall plant chamber', (1, 0, 3), (.5, 1.7, .5))],
                    characters=[character('chara', 'Chara', (0, 0, 1))])
        analysis, _ = analyze(doc, camera())
        registry = analysis['entity_registry']
        self.assertIsInstance(registry, EntityRegistry)
        self.assertEqual({entry.id for entry in registry.entries},
                         {'plant_01', 'plant_02', 'chara'})
        for entity in analysis['entities']:
            self.assertEqual(entity.label, registry.label(entity.key))
            self.assertEqual(entity.name, next(raw.get('name') for raw in
                                               doc['geometry']['objects'] + doc['characters']
                                               if (raw.get('id') or raw.get('char_id')) == entity.key))

    def test_identity_is_identical_in_every_shot(self):
        doc = scene(objects=[box('p1', 'Plant chamber', (1, 0, 4), (.5, 1.7, .5)),
                             box('p2', 'Plant chamber', (-1, 0, 4), (.5, 1.7, .5))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        cam = camera(.25, [shot('a', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1.4, 4), 60)]),
                           shot('b', .125, .25, [keyframe(.125, (0, 1.5, 0), (0, 1.4, 4), 60)])])
        analysis, _ = analyze(doc, cam, .25)
        registry = analysis['entity_registry']
        for key, label in (('p1', 'Plant chamber (1)'), ('p2', 'Plant chamber (2)')):
            self.assertEqual(registry.label(key), label)
            self.assertEqual(next(e.label for e in analysis['entities'] if e.key == key), label)
        text = spatial_text(analysis)
        for shot_name in ('SHOT a', 'SHOT b'):
            section = text.split(shot_name, 1)[1].split('SHOT ', 1)[0]
            self.assertIn('Plant chamber (1)', section)
            self.assertIn('Plant chamber (2)', section)

    def test_identity_survives_character_movement(self):
        doc = scene(characters=[character('a', 'Alice', (0, 0, 3))])
        cam = camera(.5, [shot('s', 0, .5, [keyframe(0, (0, 1.5, 2.5), (0, 1.4, 3), 60)])])
        cam['character_actions'] = [{'char_id': 'a', 'action': 'turn', 'angle_deg': 90,
                                     'start_s': 0, 'end_s': .4}]
        analysis, _ = analyze(doc, cam, .5)
        registry = analysis['entity_registry']
        for frame in analysis['frames']:
            for entity in frame['scene_entities']:
                self.assertEqual(entity.label, registry.label(entity.key))
                self.assertEqual(entity.label, 'Alice')

    def test_identity_does_not_depend_on_full_context_or_peripheral_vision(self):
        doc = scene(objects=[box('p1', 'Plant chamber', (1, 0, 4), (.5, 1.7, .5)),
                             box('p2', 'Plant chamber', (-1, 0, 4), (.5, 1.7, .5)),
                             box('far', 'Plant chamber', (6, 0, 12), (.5, 1.7, .5))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        cam = camera()
        full_analysis, _, _, full_prompt = build(doc, cam, full=True, peripheral=True)
        narrow_analysis, _, _, narrow_prompt = build(doc, cam, full=False, peripheral=False)
        self.assertEqual(full_analysis['entity_registry'].labels,
                         narrow_analysis['entity_registry'].labels)
        # The amount of context may differ, but a shared entity never changes name.
        for label in ('Plant chamber (1)', 'Plant chamber (2)', 'Alice'):
            self.assertIn(label, narrow_prompt)
        self.assertIn('Plant chamber (3)', full_prompt)
        self.assertNotIn('Plant chamber (far)', full_prompt)
        self.assertNotIn('Plant chamber (far)', narrow_prompt)


class CrossOutputConsistencyTests(unittest.TestCase):
    def test_prompt_compiler_input_and_spatial_text_share_one_name(self):
        doc = scene(objects=[box('plant_01', 'Tall plant chamber', (-1, 0, 3), (.5, 1.7, .5)),
                             box('plant_02', 'Tall plant chamber', (1, 0, 3), (.5, 1.7, .5))],
                    characters=[character('chara', 'Chara', (0, 0, 1))])
        analysis, prepared, data, prompt = build(doc, camera(), full=True, peripheral=True)
        compiler = finish_compiler_input(prepared, analysis, True, 20, 21, peripheral_data=data)
        spatial = prepared['spatial']
        for label in ('Tall plant chamber (1)', 'Tall plant chamber (2)', 'Chara'):
            self.assertIn(label, prompt)
            self.assertIn(label, spatial)
            self.assertIn(label, compiler)
        for legacy in ('Tall plant chamber (plant_01)', 'Tall plant chamber (plant_02)'):
            self.assertNotIn(legacy, prompt)
            self.assertNotIn(legacy, spatial)
            self.assertNotIn(legacy, compiler)

    def test_wall_background_parent_and_occluder_use_the_registry_name(self):
        doc = scene(objects=[box('front', 'Panel', (0, 0, 2), (1, 2, .1)),
                             box('hidden', 'Panel', (0, 0, 4), (.5, 1, .1))],
                    walls=[box('wall_a', 'Wall', (0, 0, 6), (4, 2.7, .15)),
                           box('wall_b', 'Wall', (0, 0, -6), (4, 2.7, .15))])
        analysis, prepared, data, prompt = build(doc, camera(), full=True, peripheral=True,
                                                 occlusion=True)
        composition = rendered_shot_composition(analysis, report_object_occlusion=True)
        self.assertIn('"Panel (2)"', composition)
        self.assertIn('occluded by "Panel (1)"', composition)
        self.assertNotIn('occluded by "front"', composition)
        projection = scene_projection(analysis, report_object_occlusion=True)
        object_state = next(item for item in projection['shots'][0]['objects']
                            if item['id'] == 'hidden')
        visibility = object_state['initial']['visibility']
        if visibility['state'] != 'visible_sampled':
            self.assertEqual(visibility['occluders'][0]['id'], 'front')
            self.assertEqual(visibility['occluders'][0]['name'], 'Panel (1)')
        self.assertIn('Wall (1)', prompt)
        self.assertIn('Wall (2)', prompt)
        self.assertIn('Wall (1)', prepared['spatial'])
        self.assertIn('Wall (2)', prepared['spatial'])
        self.assertNotIn('Wall (wall_a)', prompt)
        self.assertNotIn('Wall (wall_b)', prepared['spatial'])

    def test_camera_json_and_previs_frames_ignore_entity_names(self):
        def document(first, second):
            return scene(objects=[box('o1', first, (-1, 0, 3), (.5, 1.7, .5)),
                                  box('o2', second, (1, 0, 3), (.5, 1.7, .5))],
                         characters=[character('a', 'Alice', (0, 0, 1))])
        first = document('Lamp', 'Lamp')
        second = document('Different name', 'Different name')
        first_analysis, _ = analyze(first, camera(), .125)
        second_analysis, _ = analyze(second, camera(), .125)
        self.assertEqual(json.dumps(first_analysis['camera_document'], sort_keys=True),
                         json.dumps(second_analysis['camera_document'], sort_keys=True))
        self.assertEqual([(frame['position'], frame['target'], frame['fov_y_deg'])
                          for frame in first_analysis['frames']],
                         [(frame['position'], frame['target'], frame['fov_y_deg'])
                          for frame in second_analysis['frames']])
        first_frames = render_frames(first_analysis, width=64, height=36).numpy()
        second_frames = render_frames(second_analysis, width=64, height=36).numpy()
        self.assertEqual(first_frames.tolist(), second_frames.tolist())


if __name__ == '__main__':
    unittest.main()
