"""SpatialDirector H3 wall masks: LUT, raster pass, tail alignment, node cache."""

import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene_fixtures import (analyze, box, camera_doc, character, keyframe, scene, shot,
                            static_camera, storyboard)
import spatial_director.render as renderer
from spatial_director.camera import read_camera
from spatial_director.debug_log import OUTPUT_NAMES, _value_summary
from spatial_director.previs_cache import ResultCache
from spatial_director.projection import analyze_scene, pose_from_frame
from spatial_director.render import build_mesh, render_frame, render_frames
from spatial_director.spatial_masks import (SCHEMA, SpatialMaskPacket, WallBinding,
                                            build_wall_lut, finalize_packet, picture_ordinal,
                                            validate_packet)


def wall(object_id, name, position, size, orientation_deg=0, picture="", present=True):
    item = box(object_id, name, position, size, orientation_deg=orientation_deg)
    item["picture"] = picture
    if not present:
        item["present_in_take"] = False
    return item


def room_scene(extra_objects=(), extra_characters=(), extra_walls=()):
    walls = [
        wall('w_north', 'North wall', (0, 0, 4), (10, 2.7, .15), picture='<Picture 7>'),
        wall('w_east', 'East wall', (3, 0, 0), (.15, 2.7, 8), picture='<Picture 9>'),
        wall('w_west', 'West wall', (-3, 0, 0), (.15, 2.7, 8), picture='<Picture 8>'),
        wall('w_plain', 'Plain wall', (0, 0, -5), (10, 2.7, .15), picture=''),
        *extra_walls,
    ]
    chars = [
        character('p1', 'Person One', (-1.2, 0, 1.2), orientation_deg=180, picture='<Picture 1>'),
        *extra_characters,
    ]
    objects = [box('table', 'Table', (0, 0, 2), (2.4, .95, 1.2)), *extra_objects]
    return scene(objects=objects, characters=chars, walls=walls)


def analyze_doc(doc, cameras, duration, perspective=None):
    camera, _ = read_camera(storyboard(cameras))
    if perspective is None:
        return analyze_scene(doc, camera, duration)
    return analyze_scene(doc, camera, duration, perspective)


def expected_surface_codes(analysis, width, height, wall_lut):
    mesh, ranges = build_mesh(analysis["entities"], with_ranges=True)
    background = renderer._background(width, height)
    result = []
    for frame in analysis["frames"]:
        if "scene_entities" in frame:
            frame_mesh = renderer.transform_character_mesh(mesh, ranges, frame["scene_entities"])
        else:
            frame_mesh = mesh
        pose = pose_from_frame(frame)
        _, _, surface, _ = renderer._render_buffers(pose, frame_mesh, width, height, background)
        result.append((surface, wall_lut[surface]))
    return result


class PictureOrdinalTests(unittest.TestCase):
    def test_valid_bindings(self):
        for text, expected in {
            '<Picture 1>': 1, '<Picture 7>': 7, 'Picture 9': 9,
            '  <picture 3> ': 3, 'Picture 2': 2, '< Picture 4 >': 4,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(picture_ordinal(text), expected)

    def test_malformed_bindings_are_not_guessed(self):
        for value in ('Subject 7', 'Picture 0', 'Picture 10', 'Picture 07',
                      '<Picture 7> <Picture 8>', 'see Picture 7', '<Picture 7',
                      'Picture', '', None, 7, ['<Picture 7>'], '<Audio 7>'):
            with self.subTest(value=value):
                self.assertIsNone(picture_ordinal(value))


class WallLutTests(unittest.TestCase):
    def test_explicit_wall_bindings_and_scene_ordinals(self):
        north = wall('w1', 'Wall 1', (0, 0, 4), (8, 2.4, .2), picture='<Picture 7>')
        east = wall('w2', 'Wall 2', (3, 0, 0), (.2, 2.4, 8), picture='<Picture 9>')
        plain = wall('w3', 'Wall 3', (-3, 0, 0), (.2, 2.4, 8), picture='')
        malformed = wall('w4', 'Wall 4', (0, 0, -4), (8, 2.4, .2), picture='Subject 7')
        opening = {'id': 'o1', 'name': 'Passage', 'primitive_type': 'box',
                   'occlusion_geometry': {'mode': 'open'}, 'picture': '<Picture 6>',
                   'position': {'x': 0, 'y': 0, 'z': 6}, 'size': {'x': 2, 'y': 2.4, 'z': .2},
                   'orientation_deg': 0}
        doc = scene(objects=[box('obj', 'Equipment', (1, 0, 1), (1, 1, 1))],
                    characters=[character('c1', 'Char', (0, 0, 1), picture='<Picture 1>')],
                    walls=[north, east, plain, malformed],
                    openings=[opening])
        doc['geometry']['objects'][0]['picture'] = '<Picture 5>'
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, bindings, min_count, notes = build_wall_lut(mesh, ranges, analysis['entities'])
        self.assertEqual(min_count, 9)
        self.assertEqual([(b.entity_key, b.picture_index) for b in bindings],
                         [('w1', 7), ('w2', 9)])
        self.assertEqual(bindings[0].label, 'Wall 1')
        self.assertEqual(lut.dtype, np.uint8)
        self.assertFalse(lut.flags.writeable)
        self.assertTrue(any('w3: no explicit native Picture' in note for note in notes))
        self.assertTrue(any('w4: no explicit native Picture' in note for note in notes))
        self.assertFalse(any('o1' in note for note in notes))
        self.assertNotIn(6, set(int(v) for v in np.unique(lut)))
        wall_parts = {}
        for entity, start, end in ranges:
            wall_parts[entity.key] = np.unique(mesh.parts[start:end]) + 1
        self.assertTrue(np.all(lut[wall_parts['w1']] == 7))
        self.assertTrue(np.all(lut[wall_parts['w2']] == 9))
        self.assertTrue(np.all(lut[wall_parts['w3']] == 0))
        self.assertTrue(np.all(lut[wall_parts['obj']] == 0))

    def test_union_same_picture_and_wall_furniture_sharing(self):
        walls = [
            wall('wa', 'Wall A', (0, 0, 4), (8, 2.4, .2), picture='<Picture 7>'),
            wall('wb', 'Wall B', (3, 0, 0), (.2, 2.4, 8), picture='<Picture 7>'),
        ]
        furniture = box('equipment', 'Equipment', (1, 0, 3), (1, 1, 1))
        furniture['picture'] = '<Picture 7>'
        doc = scene(objects=[furniture], walls=walls,
                    characters=[character('c1', 'Char', (0, 0, 1), picture='<Picture 1>')])
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, bindings, min_count, notes = build_wall_lut(mesh, ranges, analysis['entities'])
        self.assertEqual([(b.entity_key, b.picture_index) for b in bindings],
                         [('wa', 7), ('wb', 7)])
        self.assertFalse(any('also bound to character' in note for note in notes))
        for entity, start, end in ranges:
            ids = np.unique(mesh.parts[start:end]) + 1
            expected = 7 if entity.key in ('wa', 'wb') else 0
            self.assertTrue(np.all(lut[ids] == expected), entity.key)

    def test_picture_shared_with_character_is_ambiguous_and_skipped(self):
        wall_a = wall('wa', 'Wall A', (0, 0, 4), (8, 2.4, .2), picture='<Picture 7>')
        doc = scene(walls=[wall_a],
                    characters=[character('c1', 'Char', (0, 0, 1), picture='<Picture 7>')])
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, bindings, min_count, notes = build_wall_lut(mesh, ranges, analysis['entities'])
        self.assertEqual(bindings, ())
        self.assertEqual(min_count, 7)
        self.assertTrue(np.all(lut == 0))
        self.assertTrue(any('wa: Picture 7 also bound to character, skipped' in note for note in notes))

    def test_duplicate_entity_key_is_diagnosed_not_last_write_wins(self):
        e1 = SimpleNamespace(key='dup', name='A', label='A', kind='wall', picture='<Picture 7>', present=True)
        e2 = SimpleNamespace(key='dup', name='B', label='B', kind='wall', picture='<Picture 8>', present=True)
        mesh = SimpleNamespace(parts=np.array([0, 0, 1, 1], dtype=np.int32))
        ranges = [(e1, 0, 2), (e2, 2, 4)]
        lut, bindings, min_count, notes = build_wall_lut(mesh, ranges, [e1, e2])
        self.assertEqual(bindings, ())
        self.assertTrue(np.all(lut == 0))
        self.assertEqual(min_count, 8)
        self.assertTrue(any('duplicate entity key' in note for note in notes))

    def test_part_conflict_raises_and_invisible_wall_counts_ordinal(self):
        e1 = SimpleNamespace(key='a', name='A', label='A', kind='wall', picture='<Picture 7>', present=True)
        e2 = SimpleNamespace(key='b', name='B', label='B', kind='wall', picture='<Picture 8>', present=True)
        mesh = SimpleNamespace(parts=np.array([0, 0], dtype=np.int32))
        with self.assertRaisesRegex(ValueError, 'Conflicting wall assignments'):
            build_wall_lut(mesh, [(e1, 0, 1), (e2, 1, 2)], [e1, e2])
        invisible = SimpleNamespace(key='inv', name='Inv', label='Inv', kind='wall',
                                    picture='<Picture 9>', present=False)
        lut, bindings, min_count, notes = build_wall_lut(
            SimpleNamespace(parts=np.zeros(0, dtype=np.int32)), [], [e1, invisible])
        self.assertEqual(bindings, ())
        self.assertEqual(min_count, 9)
        self.assertEqual(lut.tolist(), [0])
        self.assertTrue(any('inv: wall not present in take, skipped' in note for note in notes))

    def test_entity_order_does_not_change_assignments_and_mannequin_parts_stay_zero(self):
        doc = room_scene()
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, bindings, min_count, _ = build_wall_lut(mesh, ranges, analysis['entities'])
        for entity, start, end in ranges:
            ids = np.unique(mesh.parts[start:end]) + 1
            if entity.kind == 'wall' and picture_ordinal(entity.picture):
                self.assertTrue(np.all(lut[ids] == picture_ordinal(entity.picture)))
            else:
                self.assertTrue(np.all(lut[ids] == 0), entity.key)
        # Many part IDs belong to the mannequin; none maps to a wall Picture.
        char_parts = [end - start for entity, start, end in ranges if entity.is_character]
        self.assertGreater(char_parts[0], 1)


class RenderMaskTests(unittest.TestCase):
    width, height = 64, 36

    def test_default_api_is_unchanged_and_capture_rgb_is_identical(self):
        doc = room_scene()
        duration = .25
        cameras = camera_doc([
            shot('s1', 0, .125, [keyframe(0, (0, 1.4, -1), (0, 1.4, 4), 50)]),
            shot('s2', .125, duration, [keyframe(.125, (0, 1.4, -1.5), (0, 1.4, 4), 50)]),
        ], duration)
        analysis = analyze_doc(doc, cameras, duration)
        plain = render_frames(analysis, width=self.width, height=self.height)
        self.assertIsInstance(plain, torch.Tensor)
        captured, packet = render_frames(analysis, width=self.width, height=self.height,
                                         return_spatial_masks=True, source_key='base')
        self.assertIsInstance(packet, SpatialMaskPacket)
        self.assertTrue(torch.equal(plain, captured))
        self.assertEqual(packet.schema, SCHEMA)
        self.assertEqual(packet.authored_count, 6)
        self.assertEqual(packet.aligned_count, 6)
        self.assertEqual((packet.width, packet.height), (self.width, self.height))
        self.assertEqual(packet.source_key, 'base')
        self.assertEqual(packet.codes.dtype, np.uint8)
        self.assertEqual(packet.codes.shape, (6, self.height, self.width))
        self.assertFalse(packet.codes.flags.writeable)
        self.assertEqual(packet.min_picture_count, 9)
        self.assertIn(7, packet.active_pictures)
        self.assertTrue(validate_packet(packet))
        self.assertLess(len(repr(packet)), 260)
        self.assertNotIn('[[[', repr(packet))
        self.assertEqual(len(packet.digest), 64)
        self.assertEqual(len({hash(packet), hash(packet)}), 1)

    def test_codes_match_the_same_surface_and_characters_hide_walls(self):
        doc = room_scene()
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, bindings, _, _ = build_wall_lut(mesh, ranges, analysis['entities'])
        expected = expected_surface_codes(analysis, self.width, self.height, lut)
        captured, packet = render_frames(analysis, width=self.width, height=self.height,
                                         return_spatial_masks=True)
        self.assertTrue(torch.equal(
            render_frames(analysis, width=self.width, height=self.height), captured))
        self.assertEqual(packet.codes.shape[0], 3)
        for index in range(len(analysis['frames'])):
            surface, codes = expected[index]
            np.testing.assert_array_equal(packet.codes[index], codes)
            self.assertEqual(int(codes[0, 0]), 0)  # sky/background is never a wall
            non_wall_ids = {int(v) for entity, start, end in ranges
                            if entity.kind != 'wall'
                            for v in np.unique(mesh.parts[start:end]) + 1}
            if non_wall_ids:
                np.testing.assert_array_equal(codes[np.isin(surface, list(non_wall_ids))], 0)
        # Character pixels occlude the wall in front and never carry its code.
        pose = pose_from_frame(analysis['frames'][0])
        frame = analysis['frames'][0]
        frame_mesh = (renderer.transform_character_mesh(mesh, ranges, frame['scene_entities'])
                      if 'scene_entities' in frame else mesh)
        _, _, surface, _ = renderer._render_buffers(
            pose, frame_mesh, self.width, self.height, renderer._background(self.width, self.height))
        char_ids = [int(v) for entity, start, end in ranges if entity.is_character
                    for v in np.unique(mesh.parts[start:end]) + 1]
        self.assertTrue(np.isin(surface, char_ids).any())
        self.assertTrue(np.all(packet.codes[0][np.isin(surface, char_ids)] == 0))

    def test_frame_without_camera_returns_background_and_zero_codes(self):
        doc = room_scene()
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, _, _, _ = build_wall_lut(mesh, ranges, analysis['entities'])
        background = renderer._background(16, 10)
        frame = {'position': None, 'target': None, 'fov_y_deg': 50}
        rgb = render_frame(frame, mesh, 16, 10, background)
        self.assertIsInstance(rgb, np.ndarray)
        self.assertTrue(np.array_equal(rgb, background))
        rgb2, codes = render_frame(frame, mesh, 16, 10, background, wall_lut=lut)
        self.assertTrue(np.array_equal(rgb2, background))
        self.assertEqual(codes.shape, (10, 16))
        self.assertEqual(codes.dtype, np.uint8)
        self.assertTrue(np.all(codes == 0))

    def test_offscreen_wall_has_zero_mask_but_keeps_binding(self):
        doc = scene(walls=[wall('behind', 'Behind', (0, 0, -4), (8, 2.4, .2), picture='<Picture 7>')],
                    characters=[character('c1', 'Char', (0, 0, 2), picture='<Picture 1>')])
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, 0), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        _, packet = render_frames(analysis, width=self.width, height=self.height,
                                  return_spatial_masks=True)
        self.assertEqual([(b.entity_key, b.picture_index) for b in packet.bindings],
                         [('behind', 7)])
        self.assertEqual(packet.active_pictures, ())
        self.assertTrue(np.all(packet.codes == 0))
        self.assertEqual(packet.min_picture_count, 7)
        # With no explicit wall Picture at all the packet is still valid zeros with notes.
        no_picture = scene(walls=[wall('plain', 'Plain', (0, 0, 4), (8, 2.4, .2), picture='')],
                           characters=[character('c1', 'Char', (0, 0, 2), picture='<Picture 1>')])
        analysis_plain = analyze_doc(no_picture, cameras, .125)
        _, zero = render_frames(analysis_plain, width=self.width, height=self.height,
                                return_spatial_masks=True)
        self.assertEqual(zero.bindings, ())
        self.assertEqual(zero.active_pictures, ())
        self.assertTrue(np.all(zero.codes == 0))
        self.assertTrue(any('no explicit native Picture' in note for note in zero.diagnostics))

    def test_perspective_distortion_and_moving_character(self):
        doc = room_scene()
        duration = .125
        cameras = camera_doc([
            shot('s', 0, duration, [
                keyframe(0, (0, 1.4, -1.5), (0, 1.4, 4), 60),
                keyframe(duration, (.5, 1.4, -1.5), (.5, 1.4, 4), 60),
            ])
        ], duration)
        analysis = analyze_doc(doc, cameras, duration, perspective=70)
        mesh, ranges = build_mesh(analysis['entities'], with_ranges=True)
        lut, _, _, _ = build_wall_lut(mesh, ranges, analysis['entities'])
        expected = expected_surface_codes(analysis, self.width, self.height, lut)
        captured, packet = render_frames(analysis, width=self.width, height=self.height,
                                         return_spatial_masks=True)
        plain = render_frames(analysis, width=self.width, height=self.height)
        self.assertTrue(torch.equal(plain, captured))
        for index in range(len(analysis['frames'])):
            np.testing.assert_array_equal(packet.codes[index], expected[index][1])

    def test_proxy_cover_is_excluded_and_rgb_unchanged(self):
        proxy = box('proxy', 'Rack', (0, 0, 2), (2.2, 2.4, .5), orientation_deg=20)
        proxy['occlusion_geometry'] = {'mode': 'open'}
        doc = room_scene(extra_objects=[proxy])
        cameras = camera_doc([shot('s', 0, .125, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], .125)
        analysis = analyze_doc(doc, cameras, .125)
        for contrast in (False, True):
            for opacity, edge_width in ((75, 4), (0, 4), (60, 2)):
                with self.subTest(contrast=contrast, opacity=opacity):
                    plain = render_frames(analysis, width=96, height=54, contrast_previs=contrast,
                                          proxy_opacity=opacity, proxy_edge_width=edge_width)
                    captured, packet = render_frames(
                        analysis, width=96, height=54, contrast_previs=contrast,
                        proxy_opacity=opacity, proxy_edge_width=edge_width,
                        return_spatial_masks=True)
                    self.assertTrue(torch.equal(plain, captured))
        # The proxy covers the north wall center; wall code must be zero there.
        captured, packet = render_frames(analysis, width=96, height=54,
                                         proxy_opacity=75, proxy_edge_width=4,
                                         return_spatial_masks=True)
        center = packet.codes[0, 27, 48]
        self.assertEqual(int(center), 0)
        # Without the open proxy the same center pixel is the wall Picture 7.
        doc_no_proxy = room_scene()
        analysis_no = analyze_doc(doc_no_proxy, cameras, .125)
        _, bare = render_frames(analysis_no, width=96, height=54, return_spatial_masks=True)
        self.assertEqual(int(bare.codes[0, 27, 48]), 7)
        self.assertIn(7, packet.active_pictures)

    def test_two_shots_cut_and_h3_tail_copy_masks(self):
        doc = room_scene()
        duration = .25
        cameras = camera_doc([
            shot('s1', 0, .125, [keyframe(0, (0, 1.4, 0), (3, 1.4, 0), 50)]),
            shot('s2', .125, duration, [keyframe(.125, (0, 1.4, 0), (0, 1.4, 4), 50)]),
        ], duration)
        analysis = analyze_doc(doc, cameras, duration)
        with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
            frames, packet = render_frames(analysis, width=self.width, height=self.height,
                                           align_h3_grid=True, return_spatial_masks=True)
        self.assertEqual(draw.call_count, 2)
        self.assertEqual(packet.authored_count, 6)
        self.assertEqual(packet.aligned_count, 22)
        self.assertEqual(packet.codes.shape, (22, self.height, self.width))
        # First shot sees the east wall (Picture 9), second sees the north wall (Picture 7).
        self.assertEqual(int(packet.codes[0, 18, 32]), 9)
        self.assertEqual(int(packet.codes[2, 18, 32]), 9)
        self.assertEqual(int(packet.codes[3, 18, 32]), 7)
        self.assertEqual(int(packet.codes[5, 18, 32]), 7)
        self.assertNotEqual(int(packet.codes[0, 18, 32]), int(packet.codes[3, 18, 32]))
        np.testing.assert_array_equal(packet.codes[6:], packet.codes[5:6].repeat(16, axis=0))
        np.testing.assert_array_equal(packet.codes[3:6], packet.codes[3:4].repeat(3, axis=0))
        # RGB tail is still the last authored frame.
        self.assertTrue(torch.equal(frames[6:], frames[5:6].expand(16, -1, -1, -1)))
        self.assertTrue(torch.equal(frames[3:6], frames[3:4].expand(3, -1, -1, -1)))

    def test_aligned_counts_and_padding_match_rgb_without_extra_render(self):
        doc = room_scene()
        for authored, expected in ((1, 5), (2, 5), (3, 5), (4, 5), (6, 22), (22, 22)):
            with self.subTest(authored=authored):
                duration = authored / 24
                cameras = camera_doc([
                    shot('s', 0, duration, [
                        keyframe(0, (0, 1.4, -1), (0, 1.4, 4), 50),
                        keyframe(duration, (.2, 1.4, -1), (.2, 1.4, 4), 50),
                    ])
                ], duration)
                analysis = analyze_doc(doc, cameras, duration)
                if len(analysis['frames']) != authored:
                    # Short durations quantize to the requested frame count.
                    self.assertEqual(len(analysis['frames']), authored)
                with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
                    raw = render_frames(analysis, width=self.width, height=self.height)
                    raw_calls = draw.call_count
                with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
                    aligned = render_frames(analysis, width=self.width, height=self.height,
                                            align_h3_grid=True)
                    aligned_calls = draw.call_count
                with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
                    frames, packet = render_frames(
                        analysis, width=self.width, height=self.height,
                        align_h3_grid=True, return_spatial_masks=True)
                    capture_calls = draw.call_count
                self.assertEqual(capture_calls, raw_calls)
                self.assertEqual(capture_calls, aligned_calls)
                self.assertEqual(tuple(frames.shape), (expected, self.height, self.width, 3))
                self.assertTrue(torch.equal(frames, aligned))
                self.assertEqual(packet.authored_count, authored)
                self.assertEqual(packet.aligned_count, expected)
                self.assertEqual(packet.codes.shape, (expected, self.height, self.width))
                if expected > authored:
                    np.testing.assert_array_equal(
                        packet.codes[authored:], packet.codes[authored - 1:authored].repeat(expected - authored, axis=0))

    def test_240_frames_pad_to_243_without_extra_render_and_cut_expands(self):
        doc = room_scene()
        duration = 10.0
        cameras = camera_doc([shot('s', 0, duration, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))], duration)
        analysis = analyze_doc(doc, cameras, duration)
        self.assertEqual(len(analysis['frames']), 240)
        with patch.object(renderer, 'render_frame', wraps=renderer.render_frame) as draw:
            frames, packet = render_frames(analysis, width=self.width, height=self.height,
                                           align_h3_grid=True, return_spatial_masks=True)
        self.assertEqual(draw.call_count, 1)
        self.assertEqual(packet.aligned_count, 243)
        self.assertEqual(packet.authored_count, 240)
        np.testing.assert_array_equal(packet.codes[240:], packet.codes[239:240].repeat(3, axis=0))
        self.assertTrue(torch.equal(frames[240:], frames[239:240].expand(3, -1, -1, -1)))


class RenderNodeMaskTests(unittest.TestCase):
    def setUp(self):
        import spatial_director.nodes as nodes
        self.nodes = nodes
        self.previous = nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION
        nodes.PREVIS_RESULT, nodes.PREVIS_BASE, nodes.PREVIS_DESCRIPTION = (
            ResultCache() for _ in range(3))
        self.doc = room_scene()
        self.scene_json = json.dumps(self.doc)

    def tearDown(self):
        (self.nodes.PREVIS_RESULT, self.nodes.PREVIS_BASE,
         self.nodes.PREVIS_DESCRIPTION) = self.previous

    def story(self, duration):
        cameras = camera_doc([shot('s', 0, duration, static_camera((0, 1.4, -1), (0, 1.4, 4), 50))],
                             duration)
        return storyboard(cameras)

    def test_render_has_ten_outputs_and_stores_immutable_packet(self):
        result = self.nodes.SpatialDirectorRender.execute(
            self.story(.125), self.scene_json, .125)
        self.assertEqual(len(result.args), 11)
        packet = result.args[9]
        self.assertIsInstance(packet, SpatialMaskPacket)
        self.assertEqual(packet.authored_count, 3)
        self.assertEqual(packet.aligned_count, 5)
        self.assertEqual(tuple(packet.codes.shape), (5, 360, 640))
        self.assertEqual(packet.codes.dtype, np.uint8)
        self.assertFalse(packet.codes.flags.writeable)
        self.assertTrue(packet.source_key)
        self.assertEqual(packet.fps, 24)
        self.assertIn(7, packet.active_pictures)
        self.assertEqual(packet.min_picture_count, 9)
        self.assertTrue(validate_packet(packet))
        # RGB tail and the authored debug timeline remain unchanged.
        self.assertTrue(torch.equal(result.args[4][3:], result.args[4][2:3].expand(2, -1, -1, -1)))
        debug = json.loads(result.args[6])
        self.assertEqual(len(debug['frames']), 3)

    def test_schema_and_debug_output_name(self):
        schema = self.nodes.SpatialDirectorRender.define_schema()
        self.assertEqual(len(schema.outputs), 11)
        self.assertEqual(schema.outputs[9].display_name, 'SPATIAL_MASKS')
        self.assertEqual(schema.outputs[9].get_io_type(), 'SPATIALDIRECTOR_SPATIAL_MASKS')
        self.assertEqual(OUTPUT_NAMES[9], 'SPATIAL_MASKS')
        self.assertEqual(schema.outputs[10].display_name, 'JIT_WORLD_DATA')
        self.assertEqual(schema.outputs[10].get_io_type(), 'SPATIALDIRECTOR_JIT_WORLD_DATA')

    def test_debug_log_summary_never_contains_array_repr(self):
        result = self.nodes.SpatialDirectorRender.execute(
            self.story(.125), self.scene_json, .125)
        packet = result.args[9]
        summary = _value_summary(packet)
        self.assertIn('active=', summary)
        self.assertIn('(5, 360, 640)', summary)
        self.assertIn('spatial_masks', summary.lower())
        self.assertLess(len(summary), 260)
        self.assertNotIn('array([', summary)
        with patch('spatial_director.debug_log._emit') as emit:
            self.nodes.SpatialDirectorRender.execute(
                self.story(.125), self.scene_json, .125, debug_log=True)
        lines = '\n'.join('\n'.join(call.args[0]) for call in emit.call_args_list)
        self.assertIn('SPATIAL_MASKS', lines)
        self.assertIn('active=', lines)
        self.assertNotIn('array([', lines)


if __name__ == '__main__':
    unittest.main()
