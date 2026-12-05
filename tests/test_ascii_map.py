"""Symbolic Spatial Map (SSM 1.0) behaviour and integration tests."""

import json
import math
import re
import unittest
from unittest.mock import patch

from scene_fixtures import analyze, box, camera_doc, character, keyframe, scene, shot, storyboard
from spatial_director.ascii_map import (MAX_GRID_CELLS, base36, build_symbol_registry,
                                        serialize_screen_map, serialize_world_map)
from spatial_director.compiler import compact_peripheral_data, prepare_compiler_input
from spatial_director.display_names import EntityRegistry
from spatial_director.previs_cache import ResultCache
from spatial_director.projection import scene_entities
from spatial_director.spatial_facts import serialize
from spatial_director.spatial_relationships import inside_footprint, rectangle_corners_xz

PROMPT = '[SCENE LOCK]\n\nAppearance.\n\n[TAKE PROMPT]\nExact words, unchanged.'
CARDINAL = {'positive_x': 'east', 'negative_x': 'west',
            'positive_z': 'north', 'negative_z': 'south'}


def tables(keys=None, duration=.125, fov=50):
    keys = keys or [keyframe(0, (0, 1.6, 0), (0, 1.3, 4), fov)]
    return camera_doc([shot('s', 0, duration, keys)], duration)


def analysis_of(doc, cam=None):
    cam = cam or tables()
    with patch('spatial_director.projection._prepare_metric',
               side_effect=lambda shot, *args: (shot.keyframes, 'ok', None)):
        result, _ = analyze(doc, cam, cam['duration_s'])
    return result


def build(doc, cam=None, full=True, peripheral=True, occlusion=False, ascii_map=False, duration=None):
    cam = cam or tables(duration=duration or .125)
    analysis = analysis_of(doc, cam)
    prepared = prepare_compiler_input(PROMPT, analysis, collect_compact=True,
                                      report_object_occlusion=occlusion,
                                      full_spatial_context=full)
    data = compact_peripheral_data(prepared, analysis, peripheral, 20, 21, None, None)
    text = serialize(PROMPT, analysis, prepared['compact'], data, full, peripheral,
                     report_object_occlusion=occlusion, ascii_spatial_map=ascii_map)
    return analysis, prepared, data, text


def section(text, name):
    marker = f'[{name}]'
    return text.split(marker, 1)[1].split(f'[/{name}]', 1)[0]


def screen_blocks(text):
    """Every SCREEN MAP body, avoiding the SSM preamble sentence of the same name."""
    return ['SHOT=' + block.split('[/SCREEN MAP]', 1)[0]
            for block in text.split('\nSCREEN MAP\nSHOT=')[1:]]


def world_values(block):
    values = {}
    for line in block.splitlines():
        if '=' in line and not line.startswith('CARDINAL'):
            key, value = line.split('=', 1)
            values.setdefault(key.strip(), value.strip())
    return values


def world_grid(block):
    values = world_values(block)
    cols, rows = (int(value) for value in values['GRID'].split('x'))
    rows_text = [line for line in block.splitlines() if re.match(r'^\d+ ', line)]
    assert len(rows_text) == rows, (len(rows_text), rows)
    cells = [line.split()[1:] for line in rows_text]
    for line in cells:
        assert len(line) == cols, (len(line), cols)
    return cols, rows, cells, values


def screen_grid(lines):
    block = '\n'.join(lines)
    values = world_values(block)
    cols, rows = (int(value) for value in values['GRID'].split('x'))
    rows_text = [line for line in block.splitlines() if re.match(r'^\d+ ', line)]
    assert len(rows_text) == rows
    cells = [line.split()[1:] for line in rows_text]
    for line in cells:
        assert len(line) == cols
    return cols, rows, cells, values


def cell_at(cells, values, x, z):
    cell = float(values['CELL_M'])
    col = min(len(cells[0]) - 1, max(0, int(math.floor((x - float(values['ORIGIN_X'])) / cell))))
    row = min(len(cells) - 1, max(0, int(math.floor((z - float(values['ORIGIN_Z'])) / cell))))
    return cells[row][col]


def tokens(cells):
    return {token for row in cells for token in row}


class SymbolCodeTests(unittest.TestCase):
    def test_base36_numbering_matches_the_standard(self):
        self.assertEqual([base36(value) for value in (1, 9, 10, 11, 35, 36, 37, 47)],
                         ['1', '9', 'A', 'B', 'Z', '10', '11', '1B'])

    def test_codes_are_deterministic_and_per_category(self):
        doc = scene(objects=[box('a', 'A', (0, 0, 4), (1, 1, 1)),
                             box('b', 'B', (2, 0, 4), (1, 1, 1)),
                             box('c', 'C', (4, 0, 4), (1, 1, 1))],
                    walls=[box('w', 'Wall', (0, 0, 8), (8, 3, .15))],
                    characters=[character('p', 'Person', (0, 0, 2))])
        analysis = analysis_of(doc)
        first = build_symbol_registry(analysis)
        second = build_symbol_registry(analysis)
        self.assertEqual([entry.code for entry in first.entries], [entry.code for entry in second.entries])
        self.assertEqual(first.code('w'), 'W1')
        self.assertEqual([first.code(key) for key in ('a', 'b', 'c')], ['O1', 'O2', 'O3'])
        self.assertEqual(first.code('p'), 'P1')
        self.assertEqual(first.cameras[0].code, 'C1')

    def test_arbitrary_entity_count_keeps_adding_base36_digits(self):
        objects = [box(f'o{index}', f'Object {index}', (index, 0, 4), (.2, .2, .2))
                   for index in range(1, 48)]
        doc = scene(objects=objects)
        analysis = analysis_of(doc, tables(duration=.125))
        symbols = build_symbol_registry(analysis)
        self.assertEqual(symbols.code('o1'), 'O1')
        self.assertEqual(symbols.code('o9'), 'O9')
        self.assertEqual(symbols.code('o10'), 'OA')
        self.assertEqual(symbols.code('o36'), 'O10')
        self.assertEqual(symbols.code('o47'), 'O1B')

    def test_explicit_types_drive_door_and_window_codes(self):
        door = {**box('door', 'Main door', (0, 0, 4), (1, 2, .15)), 'type': 'door'}
        window = {**box('window', 'Window', (2, 1, 4), (1, 1, .15)), 'type': 'window'}
        named_door = box('replica', 'Service door replica', (-2, 0, 4), (1, 2, .15))
        doc = scene(objects=[door, window, named_door],
                    openings=[box('passage', 'Passage', (4, 1, 4), (1, 2, .1))])
        doc['geometry']['placeholders'] = [box('mark', 'Landmark', (0, 2.4, 0), (.4, .4, .4))]
        symbols = build_symbol_registry(analysis_of(doc))
        self.assertEqual(symbols.code('door'), 'D1')
        self.assertEqual(symbols.code('window'), 'V1')
        self.assertEqual(symbols.code('replica'), 'O1')
        self.assertEqual(symbols.code('passage'), 'A1')
        self.assertEqual(symbols.code('mark'), 'L1')

    def test_duplicate_source_ids_are_reported_not_silently_unique(self):
        doc = scene(objects=[box('same', 'First', (0, 0, 4), (1, 1, 1)),
                             box('same', 'Second', (2, 0, 4), (1, 1, 1))])
        registry = EntityRegistry.from_scene(doc)
        analysis = {'scene': doc, 'entity_registry': registry,
                    'entities': scene_entities(doc, [], registry), 'frames': [], 'shots': []}
        symbols = build_symbol_registry(analysis)
        self.assertEqual([entry.code for entry in symbols.entries if entry.id == 'same'], ['O1', 'O2'])
        self.assertEqual([entry.label for entry in symbols.entries if entry.id == 'same'],
                         ['First', 'Second'])
        self.assertTrue(any('occurs 2 times' in warning for warning in symbols.warnings))


class RegistryTests(unittest.TestCase):
    def test_registry_rows_carry_identity_geometry_base_and_picture(self):
        doc = scene(objects=[box('table', 'Workstation', (0, 0, 4), (3, 1, 1))],
                    characters=[character('a', 'Niza', (-1, 0, 3), picture='<Picture 1>')])
        _, _, _, text = build(doc, ascii_map=True)
        block = section(text, 'ENTITY REGISTRY')
        self.assertIn('CODE | SOURCE_ID | NAME | KIND | CENTER_XYZ_M | BASE_XYZ_M | SIZE_XYZ_M | YAW_DEG | PICTURE', block)
        row = next(line for line in block.splitlines() if line.startswith('O1 |'))
        self.assertIn('| table | Workstation | object | 0,0.5,4 | 0,0,4 | 3,1,1 |', row)
        person = next(line for line in block.splitlines() if line.startswith('P1 |'))
        self.assertIn('| Niza | character |', person)
        self.assertIn('<Picture 1>', person)
        self.assertIn('CAMERAS (not physical scene entities', block)
        self.assertIn('C1 | s | 0 | 0.000 | 0,1.6,0 | 0,1.3,4 | 50', block)

    def test_unresolved_geometry_is_registered_but_not_placed(self):
        doc = scene(objects=[{'id': 'missing', 'name': 'Unknown object'},
                             box('known', 'Known', (0, 0, 4), (1, 1, 1))])
        _, _, _, text = build(doc, ascii_map=True)
        registry = section(text, 'ENTITY REGISTRY')
        self.assertIn('GEOMETRY=unresolved', registry)
        self.assertIn('Unknown object', registry)
        world = section(text, 'WORLD MAP')
        self.assertIn('UNRESOLVED GEOMETRY is listed in ENTITY REGISTRY and is not placed here.', world)
        cols, rows, cells, values = world_grid(world)
        self.assertIn('O2', tokens(cells))       # the known object keeps its own code
        self.assertNotIn('O1', tokens(cells))    # the unresolved entry gets a code but no cell


class WorldMapTests(unittest.TestCase):
    def tiny_scene(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        _, _, _, text = build(doc, ascii_map=True)
        return text

    def test_header_and_rows_are_complete(self):
        text = self.tiny_scene()
        block = section(text, 'WORLD MAP')
        for line in ('WORLD MAP', 'TIME=0.000', 'GRID=', 'CELL_M=', 'ORIGIN_X=', 'ORIGIN_Z=',
                     'RIGHT=+X', 'DOWN=+Z', 'EMPTY=.', 'SHARED_CELL=+'):
            self.assertIn(line, block)
        cols, rows, cells, values = world_grid(block)
        self.assertGreater(rows, 0)
        self.assertEqual(len(cells), rows)
        self.assertNotIn('|', block)
        self.assertIn('P1', tokens(cells))

    def test_rotated_footprint_is_not_drawn_as_its_axis_aligned_bounds(self):
        table = box('table', 'Diagonal', (0, 0, 4), (4, 1, .4), orientation_deg=45)
        doc = scene(objects=[table])
        analysis = analysis_of(doc)
        entity = next(entity for entity in scene_entities(doc, []) if entity.key == 'table')
        block = section(build(doc, ascii_map=True)[3], 'WORLD MAP')
        _, rows, cells, values = world_grid(block)
        corners = rectangle_corners_xz(entity)
        xs = [float(corner[0]) for corner in corners]
        zs = [float(corner[1]) for corner in corners]
        # A cell inside the axis-aligned box but beside the thin diagonal footprint is empty.
        probe = (max(xs) - .05, float(entity.center[2]))
        self.assertFalse(inside_footprint((probe[0], 0.0, probe[1]), entity))
        self.assertNotIn('O1', cell_at(cells, values, *probe))
        aabb_cells = ((math.ceil((max(xs) - min(xs)) / float(values['CELL_M'])) + 1)
                      * (math.ceil((max(zs) - min(zs)) / float(values['CELL_M'])) + 1))
        self.assertLess(sum('O1' in cell for row in cells for cell in row), aabb_cells)
        self.assertEqual(analysis['scene']['schema'], doc['schema'])

    def test_sub_cell_object_keeps_a_representation(self):
        doc = scene(objects=[box('chip', 'Chip', (1, 0, 4), (.04, .04, .04))])
        _, _, _, text = build(doc, ascii_map=True)
        cols, rows, cells, values = world_grid(section(text, 'WORLD MAP'))
        self.assertIn('O1', tokens(cells))

    def test_every_entity_in_one_cell_is_listed_together(self):
        doc = scene(objects=[box('a', 'A', (0, 0, 4), (.6, .6, .6)),
                             box('b', 'B', (0, 0, 4), (.6, .6, .6)),
                             box('c', 'C', (0, 0, 4), (.6, .6, .6))])
        _, _, _, text = build(doc, ascii_map=True)
        cols, rows, cells, values = world_grid(section(text, 'WORLD MAP'))
        joined = [cell for row in cells for cell in row if '+' in cell]
        self.assertTrue(joined)
        shared = next(cell for cell in joined if 'O1' in cell)
        for code in ('O1', 'O2', 'O3'):
            self.assertIn(code, shared.split('+'))

    def test_negative_coordinates_are_placed_with_a_negative_origin(self):
        doc = scene(objects=[box('probe', 'Probe', (-12, 0, -8), (.5, .5, .5))])
        _, _, _, text = build(doc, ascii_map=True)
        cols, rows, cells, values = world_grid(section(text, 'WORLD MAP'))
        self.assertTrue(values['ORIGIN_X'].startswith('-'))
        self.assertTrue(values['ORIGIN_Z'].startswith('-'))
        self.assertIn('O1', cell_at(cells, values, -12, -8))

    def test_large_scene_grows_the_cell_and_stays_within_the_cap(self):
        doc = scene(objects=[box('long', 'Long hall', (0, 0, 20), (200, 1, 2))])
        _, _, _, text = build(doc, ascii_map=True)
        cols, rows, cells, values = world_grid(section(text, 'WORLD MAP'))
        self.assertLessEqual(cols, MAX_GRID_CELLS)
        self.assertLessEqual(rows, MAX_GRID_CELLS)
        self.assertGreater(float(values['CELL_M']), .5)

    def test_compact_scene_uses_finer_cells(self):
        doc = scene(objects=[box('small', 'Small', (0, 0, 4), (.4, .4, .4))])
        cam = camera_doc([shot('s', 0, .125, [keyframe(0, (0, 1.5, 3.4), (0, 1.5, 4), 50)])], .125)
        _, _, _, text = build(doc, cam, ascii_map=True)
        cols, rows, cells, values = world_grid(section(text, 'WORLD MAP'))
        self.assertLess(float(values['CELL_M']), .5)
        self.assertGreaterEqual(max(cols, rows), 6)

    def test_declared_cardinal_directions_are_stated_only_when_confirmed(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))])
        doc['coordinate_system']['cardinal_directions'] = CARDINAL
        _, _, _, text = build(doc, ascii_map=True)
        block = section(text, 'WORLD MAP')
        self.assertIn('CARDINAL_X=+X EAST, -X WEST', block)
        self.assertIn('CARDINAL_Z=+Z NORTH, -Z SOUTH', block)
        plain = section(build(scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))]),
                              ascii_map=True)[3], 'WORLD MAP')
        self.assertNotIn('CARDINAL_', plain)

    def test_start_of_take_position_is_used_for_a_moving_character(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (3, 1, 1))],
                    characters=[character('a', 'Alice', (-2, 0, 2))])
        cam = tables(duration=2.0)
        cam['character_actions'] = [{'char_id': 'a', 'action': 'move_to',
                                     'position_m': [-1, 2], 'start_s': 0, 'end_s': 2.0}]
        analysis, _, _, text = build(doc, cam, ascii_map=True)
        symbols = build_symbol_registry(analysis)
        _, rows, cells, values = world_grid(
            '\n'.join(serialize_world_map(analysis, symbols, {'a', 'table'}, {})))
        self.assertIn('P1', cell_at(cells, values, -2, 2))
        self.assertNotIn('P1', cell_at(cells, values, -1, 2))
        self.assertIn('moves', text)
        self.assertIn('1 m from X -2, Z 2 to X -1, Z 2 m', text)


class RelationGraphTests(unittest.TestCase):
    def build_scene(self):
        doc = scene(objects=[box('table', 'Workstation', (0, 0, 4), (3.2, 1, 1.5)),
                             box('scanner', 'Scanner', (-.4, 1, 4), (.6, .3, .3)),
                             box('terminal', 'Terminal', (.4, 1, 4), (.6, .3, .3))],
                    walls=[box('north', 'North wall', (0, 0, 7), (6, 3, .15)),
                           box('south', 'South wall', (0, 0, -1), (6, 3, .15))],
                    characters=[character('a', 'Niza', (-.8, 0, 3), orientation_deg=0),
                                character('b', 'Tair', (.8, 0, 3), orientation_deg=180)])
        doc['coordinate_system']['cardinal_directions'] = CARDINAL
        return doc

    def test_relations_are_the_existing_structured_facts(self):
        doc = self.build_scene()
        _, _, _, text = build(doc, ascii_map=True)
        block = section(text, 'RELATION GRAPH')
        for expected in ('LONG_AXIS(O1)=EAST_WEST',
                         'PARALLEL(W1,W2)',
                         'ABOVE_BOUNDS(O2,O1)',
                         'ABOVE_BOUNDS(O3,O1)',
                         'ORDER_WEST_TO_EAST(O2,O3)',
                         'NEAR_LONG_SIDE(P1,O1,SOUTH)',
                         'BODY_DIRECTION(P1,NORTH)',
                         'BODY_FACING_WORKTOP(P1,O1)',
                         'BODY_DIRECTION(P2,SOUTH)',
                         'BODY_FACING_AWAY(P2,O1)'):
            self.assertIn(expected, block)
        self.assertNotRegex(block, r'\bMOUNTED_ON\b|\bATTACHED_TO\b|\bLOOKING_AT\b')

    def test_ambiguous_parent_keeps_both_candidates(self):
        doc = scene(objects=[box('t1', 'Table', (0, 0, 4), (3, 1, 1)),
                             box('t2', 'Table', (0, 0, 4), (3, 1, 1)),
                             box('item', 'Item', (0, 1, 4), (.4, .2, .4))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        _, _, _, text = build(doc, ascii_map=True)
        block = section(text, 'RELATION GRAPH')
        self.assertIn('ABOVE_BOUNDS(O3,O1)', block)
        self.assertIn('ABOVE_BOUNDS(O3,O2)', block)
        ambiguous = [line for line in block.splitlines() if line.startswith('AMBIGUOUS_PARENT(')]
        self.assertTrue(ambiguous)
        self.assertIn('O1', ambiguous[0])
        self.assertIn('O2', ambiguous[0])

    def test_opening_and_wall_relations_use_the_shared_candidates(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    walls=[box('w', 'Wall', (0, 0, 6), (6, 3, .15))],
                    openings=[box('door', 'Passage', (0, 1, 5.8), (1, 2, .1))])
        _, _, _, text = build(doc, ascii_map=True)
        block = section(text, 'RELATION GRAPH')
        self.assertIn('OPENING_WALL(A1,W1,', block)
        self.assertNotIn('NEAR_WALL(A1,W1', block)


class ScreenMapTests(unittest.TestCase):
    def test_grid_dimensions_follow_the_frame_aspect(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))])
        analysis = analysis_of(doc)
        symbols = build_symbol_registry(analysis)
        frame = analysis['frames'][0]
        wide = serialize_screen_map(frame, {}, symbols, aspect=16 / 9)
        cols, rows, _, values = screen_grid(wide)
        self.assertEqual((cols, rows), (32, 18))
        _, rows43, _, _ = screen_grid(serialize_screen_map(frame, {}, symbols, aspect=4 / 3))
        self.assertEqual(rows43, 24)

    def test_visible_proxy_reference_and_hidden_categories_are_separate(self):
        doc = scene(objects=[box('desk', 'Desk', (0, 0, 3), (4, 1, 1)),
                             box('block', 'Block', (4, 0, 4), (3, 3, .3))],
                    walls=[box('wall', 'Wall', (-4, 0, 0), (.15, 3, 8), orientation_deg=90)],
                    characters=[character('a', 'Alice', (0, 0, 4.2)),
                                character('b', 'Bob', (4, 0, 6))])
        _, _, _, text = build(doc, ascii_map=True, occlusion=True)
        screen = screen_blocks(text)[0]
        lines = screen.splitlines()
        raster = next(line for line in lines if line.startswith('VISIBLE_RASTER:'))
        occluded = next(line for line in lines if line.startswith('OCCLUDED:'))
        self.assertIn('P1=Alice', raster)
        self.assertIn('P2=Bob', occluded)
        cols, rows, cells, values = screen_grid(screen.splitlines())
        self.assertIn('P1', tokens(cells))
        self.assertNotIn('P2', tokens(cells))

    def test_unresolved_and_peripheral_entities_are_not_placed(self):
        doc = scene(objects=[box('side', 'Side object', (-5, 0, 4), (.5, 1, .5)),
                             box('scanner', 'Scanner', (-.4, 1, 4), (.6, .3, .3))],
                    characters=[character('a', 'Alice', (0, 0, 4))])
        _, _, _, text = build(doc, ascii_map=True)
        screen = screen_blocks(text)[0]
        self.assertIn('PERIPHERAL:', screen)
        cols, rows, cells, values = screen_grid(screen.splitlines())
        self.assertNotIn('O1', tokens(cells))

    def test_codes_are_stable_between_shots(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        cam = camera_doc([shot('front', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1.3, 2), 50)]),
                          shot('back', .125, .25, [keyframe(.125, (0, 1.5, 4), (0, 1.3, 2), 50)])], .25)
        _, _, _, text = build(doc, cam, ascii_map=True)
        shots = text.split('[SHOT COMPOSITIONS]', 1)[1].split('[/SHOT COMPOSITIONS]', 1)[0]
        maps = shots.split('SCREEN MAP\nSHOT=')[1:]
        self.assertEqual(len(maps), 2)
        for block in maps:
            self.assertIn('P1=Alice', block)
        self.assertEqual(text.count('P1 | a | Alice | character'), 1)
        registry = section(text, 'ENTITY REGISTRY')
        self.assertIn('C1 | front | 0 | 0.000 | 0,1.5,0 | 0,1.3,2 | 50', registry)
        self.assertIn('C2 | back | 3 | 0.125 | 0,1.5,4 | 0,1.3,2 | 50', registry)
        cols, rows, cells, values = world_grid(section(text, 'WORLD MAP'))
        self.assertIn('C1', tokens(cells))
        self.assertNotIn('C2', tokens(cells))


class IntegrationTests(unittest.TestCase):
    def test_ascii_off_is_byte_identical_and_never_builds_the_map(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        analysis, prepared, data, first = build(doc, ascii_map=False)
        again = serialize(PROMPT, analysis, prepared['compact'], data, True, True,
                          ascii_spatial_map=False)
        self.assertNotIn('[SPATIAL SYMBOLIC MAP', first)
        self.assertEqual(first, again)
        with patch('spatial_director.ascii_map.serialize',
                   side_effect=AssertionError('ASCII map built while OFF')):
            off = serialize(PROMPT, analysis, prepared['compact'], data, True, True,
                            ascii_spatial_map=False)
        self.assertEqual(first, off)
        on = serialize(PROMPT, analysis, prepared['compact'], data, True, True,
                       ascii_spatial_map=True)
        self.assertIn('[SPATIAL SYMBOLIC MAP v1.0]', on)
        self.assertEqual(on, serialize(PROMPT, analysis, prepared['compact'], data, True, True,
                                       ascii_spatial_map=True))
        self.assertEqual(first, serialize(PROMPT, analysis, prepared['compact'], data, True, True,
                                          ascii_spatial_map=False))

    def test_block_order_places_ssm_after_staging_and_before_shots(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        _, _, _, text = build(doc, ascii_map=True)
        positions = [text.index(marker) for marker in
                     ('[CHARACTER STAGING]', '[SPATIAL SYMBOLIC MAP v1.0]', '[SHOT COMPOSITIONS]')]
        self.assertEqual(positions, sorted(positions))
        block = section(text, 'SPATIAL SYMBOLIC MAP v1.0')
        for line in ('WORLD MAP represents physical XZ layout.',
                     'SCREEN MAP represents a specific rendered frame.',
                     'Grid cells are quantized representations.',
                     'Exact spatial facts override grid approximations.',
                     'Shared cells do not establish physical contact or occlusion.',
                     'Entity identity is defined by the canonical registry.',
                     '[ENTITY REGISTRY]', '[WORLD MAP]', '[RELATION GRAPH]'):
            self.assertIn(line, block)

    def test_screen_map_is_inside_every_rendered_shot(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        cam = camera_doc([shot('one', 0, .125, [keyframe(0, (0, 1.5, 0), (0, 1.3, 2), 50)]),
                          shot('two', .125, .25, [keyframe(.125, (0, 1.5, 4), (0, 1.3, 2), 50)])], .25)
        _, _, _, text = build(doc, cam, ascii_map=True)
        shots = text.split('[SHOT COMPOSITIONS]', 1)[1].split('[/SHOT COMPOSITIONS]', 1)[0]
        self.assertEqual(shots.splitlines().count('SCREEN MAP'), 2)
        self.assertEqual(shots.splitlines().count('[/SCREEN MAP]'), 2)
        self.assertIn('FRAME=0', shots)
        self.assertIn('FRAME=3', shots)

    def test_all_toggle_combinations_keep_the_map_and_the_other_blocks(self):
        doc = scene(objects=[box('table', 'Table', (0, 0, 4), (2, 1, 1)),
                             box('back', 'Behind object', (0, 0, -3), (1, 1, 1))],
                    characters=[character('a', 'Alice', (0, 0, 2))])
        for full in (True, False):
            for peripheral in (True, False):
                for occlusion in (False, True):
                    _, _, _, text = build(doc, full=full, peripheral=peripheral,
                                          occlusion=occlusion, ascii_map=True)
                    for marker in ('[REFERENCE BINDINGS]', '[WORLD LAYOUT]', '[CHARACTER STAGING]',
                                   '[SPATIAL SYMBOLIC MAP v1.0]', '[SHOT COMPOSITIONS]',
                                   '[APPEARANCE AND PERFORMANCE]'):
                        self.assertIn(marker, text)
                    self.assertIn('SCREEN MAP', text)

    def test_cache_key_is_backward_compatible_and_ascii_aware(self):
        self.assertEqual(ResultCache.key('p', 's', 1),
                         ResultCache.key('p', 's', 1, ascii_spatial_map=False))
        self.assertNotEqual(ResultCache.key('p', 's', 1),
                            ResultCache.key('p', 's', 1, ascii_spatial_map=True))


class NodeIntegrationTests(unittest.TestCase):
    def test_toggle_reuses_base_and_description_and_preserves_outputs(self):
        import numpy as np
        import spatial_director.nodes as nodes

        old = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (ResultCache() for _ in range(3))
        try:
            doc = scene(objects=[box('front', 'Front', (0, 0, 2), (3, 3, .5)),
                                 box('back', 'Back', (0, 0, 4), (.5, 1, .5))])
            cam = camera_doc([shot('s', 0, .25, [keyframe(0, (0, 1.5, 0), (0, 1.5, 4), 50),
                                                 keyframe(.25, (.2, 1.5, 0), (.2, 1.5, 4), 50)])], .25)
            story, scene_json = storyboard(cam), json.dumps(doc)
            with patch.object(nodes, 'render_frames', wraps=nodes.render_frames) as render, \
                 patch.object(nodes, 'prepare_compiler_input',
                              wraps=nodes.prepare_compiler_input) as prepare:
                off = nodes.SpatialDirectorRender.execute(story, scene_json, .25,
                                                          ascii_spatial_map=False)
                on = nodes.SpatialDirectorRender.execute(story, scene_json, .25,
                                                         ascii_spatial_map=True)
                self.assertEqual(render.call_count, 1)
                self.assertEqual(prepare.call_count, 1)
            self.assertEqual(off.args[1], on.args[1])
            np.testing.assert_array_equal(off.args[4].numpy(), on.args[4].numpy())
            self.assertEqual(off.args[2], on.args[2])
            self.assertEqual(off.args[5], on.args[5])
            self.assertNotIn('[SPATIAL SYMBOLIC MAP', off.args[0])
            self.assertIn('[SPATIAL SYMBOLIC MAP v1.0]', on.args[0])
        finally:
            nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = old

    def test_schema_declares_the_optional_toggle_off_by_default(self):
        import spatial_director.nodes as nodes
        schema = {item.id: item for item in nodes.SpatialDirectorRender.define_schema().inputs}
        self.assertIn('ascii_spatial_map', schema)
        self.assertFalse(schema['ascii_spatial_map'].default)


if __name__ == '__main__':
    unittest.main()
