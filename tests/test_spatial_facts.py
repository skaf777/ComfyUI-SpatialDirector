import json
import re
import unittest
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import patch

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot
from spatial_director.compiler import (compact_peripheral_data, finish_compiler_input,
                                       prepare_compiler_input)
from spatial_director.h3_compiler import parse_v4
from spatial_director.h3_compiler.dialogue import extract_authored_speech
from spatial_director.projection import CameraPose, scene_entities
from spatial_director.spatial_facts import (_architecture_background_lines, _furniture_body_line,
                                            _layer_lines, _metres, _pct, serialize)
from spatial_director.unified_spatial_facts import SpatialFact

BLOCKS = ('[REFERENCE BINDINGS]', '[WORLD LAYOUT]', '[CHARACTER STAGING]',
          '[SHOT COMPOSITIONS]', '[APPEARANCE AND PERFORMANCE]')
UUID = re.compile(r'(?:obj|char)_[0-9a-f]{8,}')


def build(doc, cam, prompt='[SCENE LOCK]\n\nAppearance.\n\n[TAKE PROMPT]\nAlice: "Exact words."',
          full=True, peripheral=True, occlusion=False, duration=None):
    with patch('spatial_director.projection._prepare_metric',
               side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
        analysis, _ = analyze(doc, cam, duration or cam['duration_s'])
    prepared = prepare_compiler_input(prompt, analysis, collect_compact=True,
                                      report_object_occlusion=occlusion,
                                      full_spatial_context=full)
    data = compact_peripheral_data(prepared, analysis, peripheral, 20, 21, None, None)
    text = serialize(prompt, analysis, prepared['compact'], data, full, peripheral,
                     report_object_occlusion=occlusion)
    return analysis, prepared, data, text


def tables(doc, cam):
    return camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], .125)


def depth_fact(key, near, far, frame='frame 0'):
    return SpatialFact((key,), ('visible ID pixels',), 'camera Z', 'depth',
                       'centre, bounds and visible surface depth', 'ID/depth buffer',
                       {'centre_m': (near + far) / 2, 'bounds_near_m': near, 'bounds_far_m': far,
                        'visible_surface': {'near_m': near, 'median_m': (near + far) / 2,
                                            'far_m': far}},
                       'm', frame, 'raster_confirmed')


def layer_state(key, near, far, area=1.2):
    return {'category': 'V', 'bounds': [.1, .2, .6, .9],
            'depth_fact': depth_fact(key, near, far),
            'surface_depth': {'near_m': near, 'median_m': (near + far) / 2, 'far_m': far},
            'depth': (near + far) / 2, 'basis': 'raster_confirmed',
            'raw': {'visible_frame_area_pct': area}, 'frame_edges': ['left'],
            'occluders': [], 'visible_fraction': 100.0}


class SemanticCompilerInputTests(unittest.TestCase):
    def test_both_outputs_share_sampled_surface_depth(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        analysis, prepared, data, text = build(doc, tables(doc, None))
        compact = prepared['compact']
        frame = analysis['shots'][0]['frames'][0]
        facts = compact['facts'].for_frame(frame['frame_index'])
        self.assertIn(frame['frame_index'], compact['facts'].frames)
        self.assertTrue(any(fact.source == 'raster_confirmed' for fact in facts['depth'].values()))
        self.assertIn('visible surface camera-space depth', text)
        full = finish_compiler_input(prepared, analysis, True, 20, 21, peripheral_data=data)
        self.assertIn('raster-visible camera-Z=', full)

    def test_world_and_staging_reuse_shared_architecture_facts(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3, 1, 1))],
                    walls=[box('wall', 'Wall', (0, 0, 6), (6, 3, .15)),
                           box('wall2', 'Back wall', (0, 0, -2), (6, 3, .15))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        analysis, prepared, data, text = build(doc, tables(doc, None))
        memo = prepared['compact']['facts'].memo
        self.assertTrue(any(key[0] == 'wall_descriptors' for key in memo))
        self.assertTrue(any(key[0] == 'architecture_relations' for key in memo))
        self.assertTrue(any(key[0] == 'footprint_position' for key in memo))
        frame = analysis['shots'][0]['frames'][0]
        self.assertIn(frame['frame_index'], prepared['compact']['facts'].frames)

    def test_nonzero_measurements_are_never_printed_as_zero(self):
        self.assertEqual(_metres(0), '0 m')
        self.assertEqual(_metres(.004), '<0.01 m')
        self.assertEqual(_metres(-.004), '<0.01 m')
        self.assertEqual(_metres(.006), '0.01 m')
        self.assertEqual(_pct(0), '0%')
        self.assertEqual(_pct(.04, 1), '<0.1%')
        self.assertEqual(_pct(.4, 1), '0.4%')

    def test_layer_lines_describe_each_entity_once_across_depth_zones(self):
        doc = scene(objects=[box('span', 'Workstation', (0, 0, 4), (2, 1, 6)),
                             box('near', 'Near panel', (-3, 0, 1), (.5, 1, .5)),
                             box('far', 'Far panel', (3, 0, 7), (.5, 1, .5))],
                    characters=[character('p', 'Person', (0, 0, 2))])
        found = {entity.key: entity for entity in scene_entities(doc, [])}
        names = {'span': 'Workstation', 'near': 'Near panel', 'far': 'Far panel', 'p': 'Person'}
        states = {'span': layer_state('span', 1.9, 3.6, area=1.2),
                  'near': layer_state('near', .5, 1.5),
                  'far': layer_state('far', 7, 8),
                  'p': layer_state('p', 1.8, 3.7)}
        lines = _layer_lines(states, names, found, False)
        text = '\n'.join(lines)
        workstation = [line for line in lines if 'Workstation' in line]
        self.assertEqual(len(workstation), 1)
        self.assertIn('spans foreground and midground', workstation[0])
        self.assertIn('visible surface camera-space depth 1.9–3.6 m', workstation[0])
        self.assertIn('visible area 1.2% of frame', workstation[0])
        foreground = text.split('FOREGROUND:', 1)[1].split('MIDGROUND:', 1)[0]
        midground = text.split('MIDGROUND:', 1)[1].split('BACKGROUND:', 1)[0]
        self.assertNotIn('Workstation', foreground)
        self.assertNotIn('Workstation', midground)
        self.assertIn('Near panel', foreground)
        self.assertEqual(text.count('Person — spans foreground and midground'), 1)

    def test_small_body_offset_is_a_bound_not_zero(self):
        doc = scene(objects=[box('t', 'Table', (0, 0, 0), (4, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, -.504))])
        found = {entity.key: entity for entity in scene_entities(doc, [])}
        line = _furniture_body_line(found['a'], found['t'])
        self.assertIn('<0.01 m ahead', line)
        self.assertNotIn('0 m ahead', line)
        self.assertNotIn('0 m behind', line)
        self.assertIn('nearest footprint distance <0.01 m', line)

    def test_background_wall_uses_registry_identity_and_orientation_property(self):
        doc = scene(walls=[box('w1', 'Wall', (0, 0, 6), (6, 3, .15)),
                           box('w2', 'Wall', (-4, 0, 0), (.15, 3, 6), orientation_deg=90)],
                    characters=[character('p', 'Person', (0, 0, 2))])
        found = {entity.key: entity for entity in scene_entities(doc, [])}
        names = {'w1': 'Wall (1)', 'w2': 'Wall (2)', 'p': 'Person'}
        descriptors = {'w1': {'text': 'north-south normal-axis long wall segment'},
                       'w2': {'text': 'east-west normal-axis long wall segment'}}
        pose = CameraPose((0, 1.5, 0), (0, 1.4, 2), 55, distortion=0)
        samples = {'w1': [6.0, 6.5, 10], 'w2': [6.2, 6.8, 5]}
        lines = _architecture_background_lines(
            found['p'], {'depth_fact': depth_fact('p', 1.0, 4.0)},
            {'background': {'p': samples}}, found, pose, names, descriptors, [])
        text = '\n'.join(lines)
        self.assertIn('Wall (1) (north-south normal-axis long wall segment)', text)
        self.assertIn('Wall (2) (east-west normal-axis long wall segment)', text)
        self.assertNotIn('(Wall (1))', text)
        self.assertNotIn('north-south normal-axis long wall segment (Wall', text)

    def test_full_compiler_input_preserves_centre_relation_values(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3, 1, 1)),
                             box('item', 'Item', (1, 1, 4), (.3, .3, .3))],
                    characters=[character('a', 'Alice', (-.5, 0, 3), orientation_deg=37),
                                character('b', 'Bob', (7, 0, 4), orientation_deg=180)])
        cam = tables(doc, None)
        analysis, prepared, data, _ = build(doc, cam)
        current = finish_compiler_input(prepared, analysis, True, 20, 21, peripheral_data=data)

        def original_centre_measurement(person, target, time_scope='sampled state'):
            dx = target.center[0] - person.center[0]
            dz = target.center[2] - person.center[2]
            import math
            return SimpleNamespace(value={'forward_m': dx * person.forward[0] + dz * person.forward[2],
                                          'left_m': dx * person.right[0] + dz * person.right[2],
                                          'distance_m': math.hypot(dx, dz)})

        with patch('spatial_director.composition.anatomical_offset', original_centre_measurement), \
             patch('spatial_director.unified_spatial_facts.anatomical_offset', original_centre_measurement):
            previous_analysis, previous, previous_data, _ = build(doc, cam)
            original = finish_compiler_input(previous, previous_analysis, True, 20, 21,
                                             peripheral_data=previous_data)
        self.assertEqual(current, original)

    def test_five_blocks_no_technical_ids_and_smaller_than_full_input(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        analysis, prepared, data, text = build(doc, tables(doc, None))
        positions = [text.index(block) for block in BLOCKS]
        self.assertEqual(positions, sorted(positions))
        self.assertIsNone(UUID.search(text))
        for noise in ('INITIAL |', 'CHANGE |', 'FINAL CHANGE |', 'state="V"',
                      'visible_bounds=', 'operation='):
            self.assertNotIn(noise, text)
        full = finish_compiler_input(prepared, analysis, True, 20, 21, peripheral_data=data)
        self.assertLess(len(text), len(full) * .7)

    def test_references_dialogue_and_generated_geometry_removed(self):
        prompt = ('[SCENE LOCK]\n\nSOURCE AUTHORITY: stale generated instructions.\n\n'
                  'Alice wears a red coat. <Picture 7> is the far wall.\n\n'
                  'WORLD SPATIAL RELATIONS\n\n'
                  'Computed from the saved Blocking Map and the resolved state at the start of the take; '
                  'this generated claim must not survive.\n\nThe table is wrong.\n\n'
                  '[TAKE PROMPT]\nAlice: "Exact words, unchanged."')
        wall = box('far', 'Far wall', (0, 0, 6), (5, 3, .2))
        wall['picture'] = '<Picture 7>'
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    walls=[wall], characters=[character('a', 'Alice', (0, 0, 2), picture='<Picture 2>')])
        _, _, _, text = build(doc, tables(doc, None), prompt)
        self.assertNotIn('SOURCE AUTHORITY', text)
        self.assertNotIn('generated claim', text)
        self.assertNotIn('WORLD SPATIAL RELATIONS', text)
        self.assertIn('Alice: Picture 2;', text)
        self.assertIn('Far wall: Picture 7.', text)
        self.assertIn('Alice wears a red coat.', text)
        self.assertIn('Alice: "Exact words, unchanged."', text)

    def test_unrecognised_world_relations_text_is_preserved(self):
        prompt = ('[SCENE LOCK]\n\nAppearance.\n\nWORLD SPATIAL RELATIONS\n\n'
                  'The author wrote this prose by hand.\n\n[TAKE PROMPT]\nSpeech.')
        doc = scene(characters=[character('a', 'Alice', (0, 0, 2))])
        _, _, _, text = build(doc, tables(doc, None), prompt)
        self.assertIn('The author wrote this prose by hand.', text)

    def test_camera_reversal_changes_screen_axis_not_world_geometry(self):
        doc = scene(objects=[box('east', 'East display', (1, 0, 4), (.3, 1, .2)),
                             box('west', 'West display', (-1, 0, 4), (.3, 1, .2))],
                    characters=[character('a', 'Alice', (0, 0, 4))])
        cam = camera_doc([shot('front', 0, .125, [keyframe(0, (0, 1, 0), (0, 1, 4), 60)]),
                          shot('back', .125, .25, [keyframe(.125, (0, 1, 8), (0, 1, 4), 60)])], .25)
        _, _, _, text = build(doc, cam)
        axes = [line for line in text.splitlines() if 'Camera looks' in line]
        self.assertIn('screen-left', axes[0])
        self.assertIn('screen-right', axes[1])
        self.assertEqual(text.count('world +X appears screen-left'), 0)
        self.assertIn('world +X has a screen-left camera-basis component', axes[0])
        self.assertIn('world +X has a screen-right camera-basis component', axes[1])

    def test_rotated_furniture_uses_local_long_side(self):
        table = box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5), orientation_deg=90)
        entity = scene_entities(scene(objects=[table]), [])[0]
        point = [entity.center[i] + .8 * entity.right[i] + 1.02 * entity.forward[i] for i in range(3)]
        doc = scene(objects=[table], characters=[character('a', 'Alice', (point[0], 0, point[2]))])
        doc['coordinate_system']['cardinal_directions'] = {'positive_x': 'east', 'positive_z': 'north'}
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (point[0] - .2, 1.5, point[2] - 2),
                                                  (point[0], 1.4, point[2]), 60)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('long axis along south–north', text)
        self.assertIn('Station: long side of Table toward east', text)
        self.assertIn('base point to the long edge 0.27 m', text)
        self.assertIn('Body: north, facing along the Table toward the north end', text)

    def test_characters_on_same_and_opposite_long_sides(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))],
                    characters=[character('t', 'Tair', (-1.2, 0, 3)),
                                character('c', 'Chara', (1.2, 0, 3)),
                                character('n', 'Niza', (-1.2, 0, 5), orientation_deg=180),
                                character('i', 'Irma', (1.2, 0, 5), orientation_deg=180)])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.6, 0), (0, 1.3, 4), 50)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('On the long side of Table toward world -Z: Tair, Chara', text)
        self.assertIn('On the long side of Table toward world +Z: Niza, Irma', text)
        self.assertIn('The two groups occupy opposite long sides of Table.', text)
        self.assertNotIn('face across it', text)

    def test_partial_and_full_occlusion(self):
        doc = scene(objects=[box('desk', 'Desk', (0, 0, 3), (4, 1, 1)),
                             box('block', 'Block', (4, 0, 4), (3, 3, .3))],
                    characters=[character('a', 'Alice', (0, 0, 4.2)),
                                character('b', 'Bob', (4, 0, 6))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4.5), 60)])], .125)
        _, _, _, text = build(doc, cam, occlusion=True)
        self.assertIn('Visible characters: 1.', text)
        self.assertIn('Alice: horizontal', text)
        self.assertIn('Partly hidden by Desk.', text)
        self.assertIn('Occluded:', text)
        self.assertIn('Bob: fully hidden behind', text)

    def test_opening_is_an_approximate_plane_not_a_surface(self):
        doc = scene(walls=[box('far', 'Far wall', (0, 0, 6), (5, 3, .2))],
                    openings=[box('door', 'Passage', (0, 1, 3), (2, 2, .1))],
                    characters=[character('a', 'Alice', (0, 0, 1))])
        _, _, _, text = build(doc, tables(doc, None))
        self.assertIn('SPATIAL OPENINGS / REFERENCE PLANES', text)
        self.assertIn('approximate projected plane', text)
        self.assertIn('Surfaces observed beyond the plane through this opening:', text)
        self.assertIn('Far wall', text)
        self.assertIn('The Passage is the nearest passage:', text)

    def test_peripheral_object_stays_outside_the_real_frame(self):
        doc = scene(objects=[box('side', 'Side object', (-4.5, 0, 2.5), (.5, 1, .5))],
                    characters=[character('a', 'Alice', (0, 0, 4))])
        _, _, _, text = build(doc, tables(doc, None))
        self.assertIn('Peripheral (outside the real frame, inside the extended view):', text)
        self.assertIn('Side object: beyond the screen-right edge', text)
        self.assertIn('OFFSCREEN', text)

    def test_rejected_ots_foreground_is_not_named(self):
        from spatial_director.spatial_facts import _correction_text
        entity = scene_entities(scene(characters=[character('t', 'Target', (0, 0, 4))]), [])[0]
        value = _correction_text({'status': 'fallback', 'actual_composition': 'frontal_portrait',
                                  'foreground_id': 'rejected', 'target_id': 't'}, entity, [entity], {}, [])
        self.assertIn('frontal portrait', value)
        self.assertIn('Target', value)
        self.assertNotIn('rejected', value)

    def test_same_side_pair_facing_each_other_along_furniture(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))],
                    characters=[character('t', 'Tair', (-1.2, 0, 3), orientation_deg=90),
                                character('c', 'Chara', (1.2, 0, 3), orientation_deg=270)])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('Body: world +X, facing Chara along the Table.', text)
        self.assertIn('Body: world -X, facing Tair along the Table.', text)
        self.assertIn('They face each other along the longitudinal axis.', text)
        self.assertNotIn('Both face the worktop.', text)

    def test_opposite_sides_do_not_imply_facing_each_other(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))],
                    characters=[character('t', 'Tair', (-1.2, 0, 3), orientation_deg=90),
                                character('c', 'Chara', (1.2, 0, 3), orientation_deg=270),
                                character('n', 'Niza', (-1.2, 0, 5), orientation_deg=180),
                                character('i', 'Irma', (1.2, 0, 5), orientation_deg=180)])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('They face each other along the longitudinal axis.', text)
        self.assertIn('Both face the worktop.', text)
        self.assertIn('The two groups occupy opposite long sides of Table.', text)
        self.assertNotIn('Both groups face the worktop from opposite sides.', text)
        self.assertNotIn('face across it', text)

    def test_turn_inside_shot_is_reported_as_intervals(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))],
                    characters=[character('a', 'A', (-1, 0, 3), orientation_deg=90),
                                character('b', 'B', (1, 0, 3), orientation_deg=270)])
        cam = camera_doc([shot('s', 0, 10, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], 10)
        cam['character_actions'] = [{'char_id': 'a', 'action': 'turn', 'angle_deg': 0,
                                     'start_s': 3.2, 'end_s': 4.0}]
        _, _, _, text = build(doc, cam)
        self.assertIn('0.000–3.200: A world +X, facing B along the Table.', text)
        self.assertIn('3.200–4.000: A turns from world +X, facing B along the Table to world +Z, '
                      'facing the worktop of Table.', text)
        self.assertIn('4.000–10.000: A world +Z, facing the worktop of Table.', text)
        self.assertIn('Start-of-take staging; later orientation changes are in SHOT COMPOSITIONS.', text)
        self.assertIn('They face each other along the longitudinal axis.', text)

    def test_orientation_change_between_shots_uses_next_shot_state(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))],
                    characters=[character('a', 'A', (-1, 0, 3), orientation_deg=90),
                                character('b', 'B', (1, 0, 3), orientation_deg=270)])
        cam = camera_doc([shot('first', 0, .25, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)]),
                          shot('second', .25, .5, [keyframe(.25, (0, 1.5, 0), (0, 1, 3), 60)])], .5)
        cam['character_actions'] = [{'char_id': 'a', 'action': 'turn', 'angle_deg': 0,
                                     'start_s': .125, 'end_s': .25}]
        _, _, _, text = build(doc, cam)
        first = text.split('SHOT first', 1)[1].split('SHOT second', 1)[0]
        second = text.split('SHOT second', 1)[1].split('[/SHOT COMPOSITIONS]', 1)[0]
        self.assertIn('Body: world +X, facing B along the Table.', first)
        self.assertIn('Body: world +Z, facing the worktop of Table.', second)

    def test_equipment_world_and_screen_order_are_separate(self):
        doc = scene(objects=[box('table', 'Workstation', (0, 0, 4), (3.2, 1, 1.5)),
                             box('scanner', 'Scanner', (-.4, 1, 4), (.6, .3, .3)),
                             box('terminal', 'Terminal', (.4, 1, 4), (.6, .3, .3))])
        cam = camera_doc([shot('front', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 50)]),
                          shot('back', .125, .25, [keyframe(.125, (0, 1.5, 8), (0, 1, 4), 50)])], .25)
        _, _, _, text = build(doc, cam)
        world = text.split('[WORLD LAYOUT]', 1)[1].split('[/WORLD LAYOUT]', 1)[0]
        shots = text.split('[SHOT COMPOSITIONS]', 1)[1].split('[/SHOT COMPOSITIONS]', 1)[0]
        self.assertIn('in order from the world -X end to the world +X end', world)
        self.assertNotIn('world order from', shots)
        self.assertIn('Screen order left to right', text)
        self.assertIn('Screen order differs from the world order.', text)

    def test_equipment_overlapping_screen_spans_are_grouped(self):
        doc = scene(objects=[box('table', 'Workstation', (0, 0, 4), (3.2, 1, 1.5)),
                             box('scanner', 'Scanner', (-.2, 1, 4), (.6, .3, .3)),
                             box('terminal', 'Terminal', (.2, 1, 4), (.6, .3, .3))])
        cam = camera_doc([shot('front', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 50)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('overlap connections do not imply every pair overlaps', text)
        self.assertIn('no total left-right order inside this group', text)
        self.assertNotIn('Screen order left to right', text)

    def test_unapplied_storyboard_sync_keeps_blocking_map_state(self):
        person = character('a', 'Alice', (0, 0, 2), picture='<Picture 2>')
        person['sync'] = {'applied': False, 'orientation_applied': False,
                          'fallback': 'blocking_map_initial_placement',
                          'reasons': ['coordinate_frame_unverified'],
                          'storyboard_take_start': {'x': 0, 'y': 0, 'z': 2, 'facing': 90}}
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))], characters=[person])
        doc['limitations'] = ['The coordinate frame could not be verified (coordinate_frame_unverified).'] * 4
        _, _, _, text = build(doc, tables(doc, None))
        self.assertIn('Sync: Storyboard change not applied (coordinate frame unverified); '
                      'the Blocking Map state above is used.', text)
        self.assertNotIn('Sync limitation:', text)
        self.assertEqual(text.count('coordinate frame unverified'), 1)
        self.assertNotIn('turns from', text)

    def test_shared_sync_reason_is_one_compact_statement(self):
        first = character('a', 'Alice', (0, 0, 2), picture='<Picture 2>')
        second = character('b', 'Bob', (1, 0, 2), picture='<Picture 3>')
        for person in (first, second):
            person['sync'] = {'applied': False, 'orientation_applied': False,
                              'fallback': 'blocking_map_initial_placement',
                              'reasons': ['coordinate_frame_unverified']}
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[first, second])
        _, _, _, text = build(doc, tables(doc, None))
        self.assertEqual(text.count('Sync: Storyboard changes were not applied for Alice, Bob'), 1)
        self.assertIn('(coordinate frame unverified); the Blocking Map state above is used.', text)
        self.assertEqual(text.count('Sync: Storyboard change not applied'), 0)

    def test_duplicate_character_names_keep_registry_identity_in_staging(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3, 1, 1))],
                    characters=[character('a', 'Person', (0, 0, 2)),
                                character('b', 'Person', (1, 0, 2))])
        _, _, _, text = build(doc, tables(doc, None))
        staging = text.split('[CHARACTER STAGING]', 1)[1].split('[SHOT COMPOSITIONS]', 1)[0]
        self.assertIn('Person (1):', staging)
        self.assertIn('Person (2):', staging)
        self.assertNotIn('\nPerson:', staging)

    def test_duplicate_names_are_stable_and_distinct(self):
        doc = scene(objects=[box('p1', 'Plant chamber', (1, 0, 4), (.5, 1.7, .5)),
                             box('p2', 'Plant chamber', (-1, 0, 4), (.5, 1.7, .5))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        _, _, _, text = build(doc, tables(doc, None))
        self.assertIn('Plant chamber (1)', text)
        self.assertIn('Plant chamber (2)', text)
        self.assertIsNone(UUID.search(text))

    def test_edit_times_and_moving_camera(self):
        doc = scene(characters=[character('a', 'Alice', (0, 0, 4))])
        cam = camera_doc([shot('move', 0, .25, [keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 35),
                                                 keyframe(.25, (0, 1.5, 1), (0, 1.5, 4), 30)]),
                          shot('hold', .25, .5, [keyframe(.25, (0, 1.5, 1), (0, 1.5, 4), 30)])], .5)
        _, _, _, text = build(doc, cam)
        self.assertIn('EDIT | move 0.000–', text)
        self.assertIn('hold', text)
        self.assertIn('camera moves', text)
        self.assertIn('Cuts are hard and instantaneous.', text)

    def test_camera_direction_change_creates_segments(self):
        doc = scene(characters=[character('a', 'Alice', (0, 0, 4))])
        cam = camera_doc([shot('turn', 0, .375, [keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 35),
                                                  keyframe(.125, (0, 1.5, 0), (8, 1.5, 1), 35),
                                                  keyframe(.25, (0, 1.5, 0), (-8, 1.5, 1), 35),
                                                  keyframe(.375, (0, 1.5, 0), (0, 1.5, 4), 35)])], .375)
        _, _, _, text = build(doc, cam)
        movement = text[text.index('MOVEMENT AND CHANGES'):]
        self.assertIn('view direction turns', movement)
        self.assertGreaterEqual(movement.count('view direction turns'), 2)

    def test_wall_designations_use_declared_cardinal_and_picture(self):
        north = box('n', 'Wall', (0, 0, 3), (8, 2.7, .15))
        north['picture'] = '<Picture 7>'
        south = box('s', 'Wall', (0, 0, -3), (8, 2.7, .15))
        east = box('e', 'Wall', (4, 0, 0), (8, 2.7, .15), orientation_deg=90)
        west = box('w', 'Wall', (-4, 0, 0), (8, 2.7, .15), orientation_deg=90)
        doc = scene(walls=[north, south, east, west], characters=[character('a', 'Alice', (0, 0, 1))])
        doc['coordinate_system']['cardinal_directions'] = {'positive_x': 'east', 'positive_z': 'north'}
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.6, 0), (0, 1.4, 1), 50)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('North–south normal-axis long wall segment (Wall', text)
        self.assertIn('Picture 7', text)
        self.assertIn('are parallel', text)
        self.assertIn('are perpendicular', text)

    def test_wall_gap_uses_boundary_distance_not_a_shared_normal_projection(self):
        first = box('w6', 'Wall 6', (0, 0, -2.48), (6, 3, .1))
        second = box('w7', 'Wall 7', (0, 0, 2.48), (6, 3, .1))
        doc = scene(walls=[first, second])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.6, -6), (0, 1.4, -2.48), 50)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('is 4.86 m', text)
        self.assertNotIn('is 0.02 m', text)

    def test_camera_and_character_have_separate_position_categories(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 0), (3.2, 1, 1.5))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (2.6, 1.5, 0), (0, 1.3, 2), 60)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertNotIn('different corner sectors', text)
        self.assertIn('The camera is at the Table\'s world +X end.', text)
        self.assertIn('Alice is at the Table\'s world +Z long side.', text)

    def test_camera_and_character_on_same_side_do_not_put_furniture_between(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3.2, 1, 1.5))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1.3, 2), 50)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('Camera and Alice are on the same long side of the Table (world -Z long side).', text)
        self.assertIn('The Table does not stand between the camera and Alice.', text)
        self.assertNotIn('Camera views Alice across the Table', text)

    def test_overlapping_screen_ranges_are_not_declared_as_occlusion(self):
        doc = scene(objects=[box('table', 'Workstation', (0, 0, 4), (3.2, 1, 1.5)),
                             box('scanner', 'Scanner', (-.2, 1, 4), (.6, .3, .3)),
                             box('terminal', 'Terminal', (.2, 1, 4), (.6, .3, .3))])
        cam = camera_doc([shot('front', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 50)])], .125)
        _, _, _, text = build(doc, cam)
        self.assertIn('Horizontal screen overlap is a screen relationship, not physical occlusion.', text)
        self.assertNotIn('hidden by Scanner', text)
        self.assertNotIn('hidden by Terminal', text)

    def test_character_motion_and_blocked_motion_are_explained(self):
        doc = scene(characters=[character('a', 'Alice', (-.5, 0, 4))])
        cam = camera_doc([shot('s', 0, 2.0, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], 2.0)
        cam['character_actions'] = [{'char_id': 'a', 'action': 'move_to',
                                     'position_m': [.5, 4], 'start_s': 0, 'end_s': 2.0}]
        _, _, _, text = build(doc, cam)
        self.assertIn('moves', text)
        self.assertIn('moves 1 m from X -0.5, Z 4 to X 0.5, Z 4 m', text)
        blocked = scene(objects=[box('table', 'Table', (0, 0, 4), (3, 1, 1))],
                        characters=[character('b', 'Bob', (-1.2, 0, 4))])
        cam2 = camera_doc([shot('s', 0, .25, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], .25)
        cam2['character_actions'] = [{'char_id': 'b', 'action': 'move_to',
                                      'position_m': [1.2, 4], 'start_s': 0, 'end_s': .25}]
        _, _, _, blocked_text = build(blocked, cam2)
        self.assertIn('authored motion was not applied', blocked_text)
        self.assertIn('Blocking Map', blocked_text)

    def test_entry_and_exit_event_after_pan(self):
        doc = scene(characters=[character('a', 'Alice', (0, 0, 4))])
        cam = camera_doc([shot('pan', 0, .25, [keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 35),
                                                keyframe(.25, (0, 1.5, 0), (8, 1.5, 1), 35)])], .25)
        _, _, _, text = build(doc, cam)
        self.assertIn('leaves the real frame', text)

    def test_full_context_and_peripheral_modes(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1)),
                             box('back', 'Behind object', (0, 0, -3), (1, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        for full in (True, False):
            for peripheral in (True, False):
                for occlusion in (False, True):
                    _, _, _, text = build(doc, tables(doc, None), full=full,
                                          peripheral=peripheral, occlusion=occlusion)
                    self.assertIn('[SHOT COMPOSITIONS]', text)
                    if not peripheral:
                        self.assertIn('Peripheral vision is off', text)
                    if not occlusion:
                        self.assertIn('Object occlusion reporting is off', text)

    def test_object_occlusion_off_keeps_character_visibility(self):
        doc = scene(objects=[box('desk', 'Desk', (0, 0, 3), (4, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 4.2))])
        _, _, _, text = build(doc, tables(doc, None), occlusion=False)
        self.assertIn('Visible characters: 1.', text)
        self.assertIn('Object occlusion reporting is off', text)
        self.assertIn('proxy objects are confirmed only by depth-tested bounds', text)
        self.assertIn('Partly hidden by Desk.', text)
        desk = next(line for line in text.splitlines() if line.startswith('- Desk:'))
        self.assertNotIn('partly hidden', desk)
        self.assertNotIn('projected area visible', desk)
        self.assertNotIn('projected, not confirmed visible', desk)

    def test_unknown_geometry_stays_unresolved(self):
        doc = scene(objects=[{'id': 'missing', 'name': 'Unknown object'}],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        _, _, _, text = build(doc, tables(doc, None))
        self.assertIn('Unknown object', text)
        self.assertIn('geometry unresolved', text)
        self.assertIn('visibility unresolved', text)

    def test_deterministic_output(self):
        prompt = '[SCENE LOCK]\n\nAppearance.\n\n[TAKE PROMPT]\nAlice: "Exact words."'
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2), picture='<Picture 2>')])
        analysis, prepared, data, text = build(doc, tables(doc, None), prompt)
        again = serialize(prompt, analysis, prepared['compact'], data, True, True)
        self.assertEqual(text, again)

    def test_speech_events_block_is_emitted_and_readable(self):
        prompt = ('[SCENE LOCK]\n\nA room.\n\n[TAKE PROMPT]\n'
                  'Shot 1 | 00:00.000–00:10.000 | medium | '
                  'Alice says in Russian, from 00:01.000 to 00:03.000: "Привет."\n')
        doc = scene(characters=[character('a', 'Alice', (0, 0, 2), picture='<Picture 1>')])
        cam = camera_doc([shot('s', 0, 10, [keyframe(0, (0, 1.5, 0), (0, 1, 4), 60)])], 10)
        _, _, _, text = build(doc, cam, prompt)
        self.assertIn('[SPEECH EVENTS]', text)
        body = text.split('[SPEECH EVENTS]', 1)[1].split('[/SPEECH EVENTS]', 1)[0]
        data = json.loads(body)
        self.assertTrue(data['complete'])
        self.assertEqual(data['events'][0]['language'], 'Russian')
        self.assertEqual((data['events'][0]['start_s'], data['events'][0]['end_s']),
                         ('1.000', '3.000'))
        self.assertEqual(data['events'][0]['text'], 'Привет.')
        facts = parse_v4(text)
        speech = extract_authored_speech(facts)
        self.assertEqual(len(speech), 1)
        self.assertEqual(speech[0].actor_id, 'Alice')
        self.assertEqual((speech[0].start_s, speech[0].end_s),
                         (Decimal('1.000'), Decimal('3.000')))

    def test_full_compiler_input_does_not_depend_on_semantic_output(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        prompt = '[SCENE LOCK]\n\nAppearance.\n\n[TAKE PROMPT]\nAlice: "Exact words."'
        analysis, prepared, data, _ = build(doc, tables(doc, None), prompt)
        baseline = prepare_compiler_input(prompt, analysis, report_object_occlusion=False)
        self.assertEqual(finish_compiler_input(prepared, analysis, True, 20, 21, peripheral_data=data),
                         finish_compiler_input(baseline, analysis, True, 20, 21))


if __name__ == '__main__':
    unittest.main()
