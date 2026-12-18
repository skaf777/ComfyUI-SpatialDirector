"""SpatialDirector H3 Spatial Binding: packet validation, native preflight, BFS adapter."""

import asyncio
import copy
import dataclasses
import importlib
import importlib.util
import math
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
COMFY = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tests'))
if str(COMFY) not in sys.path:
    sys.path.insert(0, str(COMFY))

from spatial_director.spatial_masks import (SCHEMA, SpatialMaskPacket, WallBinding,
                                            finalize_packet, validate_packet)
import spatial_director.spatial_binding as binding_module
from spatial_director.spatial_binding import (apply_wall_bindings, validate_native_inputs)


def make_packet(codes=None, bindings=None, authored=6, aligned=22, width=8, height=8,
                min_count=9, diagnostics=(), source_key='test-source'):
    if codes is None:
        codes = np.zeros((aligned, height, width), dtype=np.uint8)
        codes[:, 0:2, 0:2] = 7
    if bindings is None:
        bindings = (WallBinding('w7', 'Wall Seven', 7),
                    WallBinding('w8', 'Wall Eight', 8),
                    WallBinding('w9', 'Wall Nine', 9))
    return finalize_packet(codes, bindings, authored_count=authored, aligned_count=aligned,
                           width=width, height=height, min_picture_count=min_count,
                           source_key=source_key, diagnostics=diagnostics)


def make_latent(frames=22, height=1, width=1):
    from comfy.nested_tensor import NestedTensor
    from comfy_extras.nodes_minimax_h3 import temporal_shape
    aligned, latent_t, audio_t = temporal_shape(frames)
    if aligned != frames:
        latent_t = max(2, ((frames - 5) // 17) * 5 + 2) if frames >= 5 else 2
    video = torch.zeros(1, 24, latent_t, height, width)
    audio = torch.zeros(1, 32, 2, max(1, audio_t))
    return {'samples': NestedTensor((video, audio))}


def image_ref(index=0):
    return {'kind': 'image', 'latent_h': 4, 'latent_w': 4, 'latent': None}


def video_ref(latent_t=7, latent_h=22, latent_w=40):
    return {'kind': 'video', 'latent_t': latent_t, 'latent_h': latent_h,
            'latent_w': latent_w, 'ref_audio_t': 0, 'latent': None}


def audio_ref():
    return {'kind': 'audio', 'ref_audio_t': 10, 'audio_latent': None}


def refs(images=9, video=True, video_t=7, audio=False, interleave=False):
    items = [image_ref(i) for i in range(images)]
    if interleave:
        extra = []
        if audio:
            extra.append(audio_ref())
        if video:
            extra.append(video_ref(video_t))
        for offset, item in enumerate(extra):
            items.insert(min(len(items), 2 + offset), item)
        return items
    if video:
        items.append(video_ref(video_t))
    if audio:
        items.append(audio_ref())
    return items


def positive(items=None, keyframes=None):
    metadata = {'minimax_refs': refs() if items is None else items}
    if keyframes is not None:
        metadata['minimax_keyframes'] = keyframes
    return [[torch.zeros(1, 4, 8), metadata]]


class FakeModel:
    def __init__(self, options=None):
        self.model_options = options if options is not None else {
            'bfs_h3_native_temporal_v1': True,
            'transformer_options': {},
        }

    def clone(self):
        return FakeModel(copy.deepcopy(self.model_options))


class FakeBinder:
    calls = []

    def apply(self, model, enabled=True, picture_index=1, reference_strength=1.25,
              other_reference_strength=1.0, target_mask=None):
        type(self).calls.append({
            'model': model, 'enabled': enabled, 'picture_index': picture_index,
            'reference_strength': reference_strength,
            'other_reference_strength': other_reference_strength,
            'target_mask': target_mask,
        })
        result = model.clone()
        options = dict(result.model_options.get('transformer_options', {}))
        options['bfs_h3_reference_binding'] = list(options.get('bfs_h3_reference_binding', [])) + [{
            'picture': picture_index, 'strength': float(reference_strength),
            'other_strength': float(other_reference_strength), 'mask': target_mask}]
        result.model_options['transformer_options'] = options
        return (result,)


def load_real_bfs():
    path = COMFY / 'custom_nodes' / 'bfsnodes' / 'minimax_h3_reference_binding.py'
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location('test_real_bfs_binding', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PacketValidationTests(unittest.TestCase):
    def test_valid_packet_and_summary(self):
        codes = np.zeros((22, 8, 8), dtype=np.uint8)
        codes[:, 1:3, 2:4] = 7
        packet = make_packet(codes=codes, diagnostics=('note',))
        self.assertTrue(validate_packet(packet))
        self.assertEqual(packet.active_pictures, (7,))
        self.assertFalse(packet.codes.flags.writeable)
        self.assertIn('active=7', packet.summary())
        self.assertIn('(22, 8, 8)', packet.summary())
        self.assertNotIn('array(', repr(packet))
        self.assertEqual(packet.digest, packet.sha256)
        self.assertEqual(len(packet.digest), 64)
        # Same content gives same digest and hash; one changed code changes it.
        again = make_packet(codes=codes.copy(), diagnostics=('note',))
        self.assertEqual(packet.digest, again.digest)
        self.assertEqual(hash(packet), hash(again))
        changed = codes.copy()
        changed[0, 0, 0] = 7
        self.assertNotEqual(packet.digest, make_packet(codes=changed, diagnostics=('note',)).digest)

    def test_malformed_packets_are_rejected(self):
        base = make_packet(codes=np.zeros((22, 8, 8), dtype=np.uint8))
        cases = {
            'not packet': None,
            'schema': dataclasses.replace(base, schema='other/1'),
            'dtype': dataclasses.replace(base, codes=np.zeros((22, 8, 8), dtype=np.float32)),
            'ndim': dataclasses.replace(base, codes=np.zeros((22, 8), dtype=np.uint8)),
            'shape': dataclasses.replace(base, width=9),
            'fps': dataclasses.replace(base, fps=25),
            'schema_counters': dataclasses.replace(base, authored_count=23),
            'active mismatch': dataclasses.replace(base, active_pictures=(7,)),
            'unsorted active': dataclasses.replace(base, active_pictures=(8, 7)),
            'invalid binding picture': dataclasses.replace(
                base, bindings=(WallBinding('x', 'X', 0),)),
            'empty entity key': dataclasses.replace(
                base, bindings=(WallBinding('', 'X', 7),)),
            'min below binding': dataclasses.replace(base, min_picture_count=2),
            'diagnostics type': dataclasses.replace(base, diagnostics=['note']),
            'source key': dataclasses.replace(base, source_key=7),
        }
        for name, packet in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    validate_packet(packet)
        codes = np.zeros((22, 8, 8), dtype=np.uint8)
        codes[0, 0, 0] = 6
        with self.assertRaisesRegex(ValueError, 'unbound Picture'):
            make_packet(codes=codes)
        with self.assertRaises(ValueError):
            finalize_packet(np.zeros((22, 8, 8), dtype=np.float32),
                            (), 6, 22, 8, 8, 0)
        with self.assertRaises(ValueError):
            finalize_packet(np.zeros((22, 8, 8), dtype=np.uint8),
                            (), 0, 22, 8, 8, 0)


class PassthroughAndModelTests(unittest.TestCase):
    def test_off_and_neutral_return_same_model_without_any_lookup(self):
        model = FakeModel()
        before = copy.deepcopy(model.model_options)
        bad_packet = object()
        with patch.object(binding_module.importlib, 'import_module',
                          side_effect=AssertionError('registry must not be read')):
            for enabled, strength in ((False, 1.25), (True, 1.0), (False, 99.0)):
                result, report = apply_wall_bindings(
                    model, bad_packet, None, None, enabled=enabled, strength=strength)
                self.assertIs(result, model)
                self.assertIn('DISABLED / neutral', report)
        self.assertEqual(model.model_options, before)

    def test_invalid_strength_is_rejected(self):
        packet = make_packet()
        model = FakeModel()
        for strength in (0.5, 4.05, float('nan'), float('inf'), '1.25'):
            with self.subTest(strength=strength):
                with self.assertRaisesRegex(ValueError, 'strength'):
                    apply_wall_bindings(model, packet, None, None, True, strength)

    def test_all_zero_packet_is_passthrough_with_diagnostic(self):
        packet = make_packet(codes=np.zeros((22, 8, 8), dtype=np.uint8),
                             diagnostics=('w_plain: no explicit native Picture for wall',))
        model = FakeModel()
        before = copy.deepcopy(model.model_options)
        with patch.object(binding_module.importlib, 'import_module',
                          side_effect=AssertionError('registries must not be read')):
            result, report = apply_wall_bindings(model, packet, None, None, True, 1.25)
        self.assertIs(result, model)
        self.assertIn('NO VISIBLE EXPLICIT WALL BINDINGS', report)
        self.assertIn('w_plain: no explicit native Picture for wall', report)
        self.assertEqual(model.model_options, before)

    def test_malformed_active_packet_is_rejected_before_model_checks(self):
        codes = np.zeros((22, 8, 8), dtype=np.uint8)
        codes[:, 0, 0] = 7
        packet = make_packet(codes=codes)
        broken = dataclasses.replace(packet, active_pictures=(8,))
        with self.assertRaises(ValueError):
            apply_wall_bindings(FakeModel(), broken, positive(), make_latent(), True, 1.25)

    def test_missing_tara_marker_and_duplicate_binding_fail_without_side_effects(self):
        model = FakeModel({'transformer_options': {}})
        before = copy.deepcopy(model.model_options)
        with patch.object(binding_module.importlib, 'import_module',
                          side_effect=AssertionError('registry must not be read')):
            with self.assertRaisesRegex(ValueError, 'AFTER BFS MiniMax H3 TARA'):
                apply_wall_bindings(model, make_packet(), positive(), make_latent(), True, 1.25)
        self.assertEqual(model.model_options, before)
        duplicate = FakeModel({
            'bfs_h3_native_temporal_v1': True,
            'transformer_options': {'bfs_h3_reference_binding': [{'picture': 1}]},
        })
        before = copy.deepcopy(duplicate.model_options)
        with patch.object(binding_module.importlib, 'import_module',
                          side_effect=AssertionError('registry must not be read')):
            with self.assertRaisesRegex(ValueError, 'no other BFS reference binding'):
                apply_wall_bindings(duplicate, make_packet(), positive(), make_latent(), True, 1.25)
        self.assertEqual(duplicate.model_options, before)

    def test_missing_bfs_registry_and_incompatible_class_fail(self):
        model = FakeModel()
        before = copy.deepcopy(model.model_options)
        with patch.object(binding_module.importlib, 'import_module',
                          return_value=SimpleNamespace(NODE_CLASS_MAPPINGS={})):
            with self.assertRaisesRegex(ValueError, 'BFS H3 Reference Attention Binding unavailable'):
                apply_wall_bindings(model, make_packet(), positive(), make_latent(), True, 1.25)
        with patch.object(binding_module.importlib, 'import_module',
                          return_value=SimpleNamespace(NODE_CLASS_MAPPINGS={
                              'BFSMiniMaxH3ReferenceBinding': object})):
            with self.assertRaisesRegex(ValueError, 'BFS H3 Reference Attention Binding unavailable'):
                apply_wall_bindings(model, make_packet(), positive(), make_latent(), True, 1.25)
        self.assertEqual(model.model_options, before)


class NativePreflightTests(unittest.TestCase):
    def run_apply(self, packet=None, pos=None, latent=None):
        packet = packet or make_packet()
        pos = positive() if pos is None else pos
        latent = make_latent() if latent is None else latent
        return apply_wall_bindings(FakeModel(), packet, pos, latent, True, 1.25)

    def test_native_picture_count_and_video1(self):
        with patch.object(binding_module.importlib, 'import_module',
                          side_effect=AssertionError('must fail before BFS')):
            with self.assertRaisesRegex(ValueError, 'Native Picture count differs'):
                self.run_apply(pos=positive(refs(images=8, video=True)))
            with self.assertRaisesRegex(ValueError, 'Native Picture count differs'):
                self.run_apply(pos=positive(refs(images=10, video=True)))
            with self.assertRaisesRegex(ValueError, 'Video 1 must be'):
                self.run_apply(pos=positive(refs(images=9, video=False)))
            with self.assertRaisesRegex(ValueError, 'Video 1 must be'):
                self.run_apply(pos=positive(refs(images=9, video=True, video_t=2)))
            # Interleaved audio/video: ordinals count only kind=image.
            size = validate_native_inputs(
                make_packet(), positive(refs(images=9, video=True, audio=True, interleave=True)),
                make_latent())
            self.assertEqual(size['frames'], 22)

    def test_active_picture_must_exist_and_layout_must_match(self):
        base = make_packet()
        broken_active = dataclasses.replace(base, active_pictures=(9,), min_picture_count=7)
        with self.assertRaisesRegex(ValueError, 'unavailable native Picture'):
            validate_native_inputs(broken_active, positive(refs(images=8, video=True)), make_latent())
        second = positive(refs(images=9, video=True))[0]
        second[1]['minimax_refs'] = refs(images=9, video=True) + [audio_ref()]
        with self.assertRaisesRegex(ValueError, 'Inconsistent native ref layout'):
            self.run_apply(pos=[positive(refs())[0], second])

    def test_invalid_conditioning_and_guide_conflict(self):
        packet = make_packet()
        latent = make_latent()
        with self.assertRaisesRegex(ValueError, 'Connect positive'):
            self.run_apply(pos=[])
        with self.assertRaisesRegex(ValueError, 'Invalid native H3 conditioning entry'):
            self.run_apply(pos=[[torch.zeros(1, 2, 2)]])
        with self.assertRaisesRegex(ValueError, 'Invalid native H3 conditioning entry'):
            self.run_apply(pos=[[torch.zeros(1, 2, 2), 'meta']])
        with self.assertRaisesRegex(ValueError, 'minimax_refs missing'):
            self.run_apply(pos=[[torch.zeros(1, 2, 2), {}]])
        with self.assertRaisesRegex(ValueError, 'minimax_refs missing'):
            self.run_apply(pos=[[torch.zeros(1, 2, 2), {'minimax_refs': []}]])
        with self.assertRaisesRegex(ValueError, 'Unknown native H3 reference kind'):
            self.run_apply(pos=positive([{'kind': 'bogus'}]))
        with self.assertRaisesRegex(ValueError, 'Invalid native H3 reference metadata'):
            self.run_apply(pos=positive(['not a dict']))
        guides = [{'resolved_frame_index': 0, 'latent': None}]
        pos = positive(keyframes=guides)
        with self.assertRaisesRegex(ValueError, 'Disable Cinematic Keyframes'):
            self.run_apply(pos=pos)
        self.assertIs(pos[0][1]['minimax_keyframes'], guides)
        self.assertEqual(len(pos[0][1]['minimax_keyframes']), 1)

    def test_latent_length_layout_and_target_size(self):
        packet = make_packet()
        with self.assertRaisesRegex(ValueError, 'need 5 frames, got 22'):
            self.run_apply(packet=packet, latent=make_latent(frames=5))
        with self.assertRaisesRegex(ValueError, 'need 243 frames, got 240'):
            stale_codes = np.zeros((240, 8, 8), dtype=np.uint8)
            stale_codes[:, 0, 0] = 7
            unaligned = make_packet(aligned=240, authored=240, codes=stale_codes)
            self.run_apply(packet=unaligned, latent=make_latent(frames=243))
        with self.assertRaises(ValueError):
            self.run_apply(packet=packet, latent={'samples': torch.zeros(1, 24, 7, 22, 40)})
        # A different target aspect is a full-viewport resize, not an adapter crop:
        # it is reported, never silently cropped or padded here.
        root = importlib.import_module('nodes')
        previous = root.NODE_CLASS_MAPPINGS.get('BFSMiniMaxH3ReferenceBinding')
        root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = FakeBinder
        FakeBinder.calls = []
        try:
            _, report = self.run_apply(packet=packet, latent=make_latent(frames=22, height=4, width=100))
            self.assertIn('aspect difference', report)
            self.assertIn('no crop, pad or flip', report)
        finally:
            if previous is None:
                root.NODE_CLASS_MAPPINGS.pop('BFSMiniMaxH3ReferenceBinding', None)
            else:
                root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = previous
        # 640x360 previs to 864x480 target is a normal full-viewport resize (1.25%).
        big_codes = np.zeros((22, 360, 640), dtype=np.uint8)
        big_codes[:, 20:40, 30:60] = 7
        big_packet = make_packet(codes=big_codes, authored=6, aligned=22, width=640, height=360)
        size = validate_native_inputs(big_packet, positive(), make_latent(frames=22, height=30, width=54))
        self.assertEqual(size['frames'], 22)
        self.assertEqual(size['height'], 480)
        self.assertEqual(size['width'], 864)

    def test_mixed_audio_and_video_between_images_keeps_image_ordinals(self):
        FakeBinder.calls = []
        root = importlib.import_module('nodes')
        previous = root.NODE_CLASS_MAPPINGS.get('BFSMiniMaxH3ReferenceBinding')
        root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = FakeBinder
        try:
            packet = make_packet()
            pos = positive(refs(images=9, video=True, audio=True, interleave=True))
            result, report = apply_wall_bindings(FakeModel(), packet, pos, make_latent(), True, 1.25)
            self.assertEqual([call['picture_index'] for call in FakeBinder.calls], [7])
            self.assertIn('Picture 7:', report)
        finally:
            if previous is None:
                root.NODE_CLASS_MAPPINGS.pop('BFSMiniMaxH3ReferenceBinding', None)
            else:
                root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = previous


class FakeBinderAdapterTests(unittest.TestCase):
    def setUp(self):
        FakeBinder.calls = []
        self.root = importlib.import_module('nodes')
        self.previous = self.root.NODE_CLASS_MAPPINGS.get('BFSMiniMaxH3ReferenceBinding')
        self.root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = FakeBinder

    def tearDown(self):
        if self.previous is None:
            self.root.NODE_CLASS_MAPPINGS.pop('BFSMiniMaxH3ReferenceBinding', None)
        else:
            self.root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = self.previous

    def test_sorted_calls_static_collapse_and_model_isolation(self):
        codes = np.zeros((22, 8, 8), dtype=np.uint8)
        codes[:, 0:2, 0:2] = 7  # identical across the whole take -> [1,H,W]
        codes[0:11, 2:4, 2:4] = 8
        codes[11:22, 4:6, 4:6] = 8  # changes across the take -> [M,H,W]
        codes[0:11, 6:8, 6:8] = 9
        packet = make_packet(codes=codes, authored=6, aligned=22,
                             diagnostics=('w_plain: no explicit native Picture for wall',))
        model = FakeModel()
        before = copy.deepcopy(model.model_options)
        result, report = apply_wall_bindings(
            model, packet, positive(), make_latent(frames=22, height=40, width=41), True, 1.25)
        self.assertEqual([call['picture_index'] for call in FakeBinder.calls], [7, 8, 9])
        shapes = [tuple(call['target_mask'].shape) for call in FakeBinder.calls]
        self.assertEqual(shapes, [(1, 8, 8), (22, 8, 8), (22, 8, 8)])
        for call in FakeBinder.calls:
            mask = call['target_mask']
            self.assertEqual(mask.dtype, torch.float32)
            self.assertEqual(mask.device.type, 'cpu')
            self.assertEqual(set(torch.unique(mask).tolist()), {0.0, 1.0})
            self.assertTrue(call['enabled'])
            self.assertEqual(call['reference_strength'], 1.25)
            self.assertEqual(call['other_reference_strength'], 1.0)
        self.assertEqual(int(FakeBinder.calls[0]['target_mask'].sum()), 4)
        self.assertEqual(int(FakeBinder.calls[1]['target_mask'].sum()), 4 * 22)
        self.assertEqual(int(FakeBinder.calls[2]['target_mask'].sum()), 4 * 11)
        # Incoming model options are untouched; the local result has all three controls.
        self.assertEqual(model.model_options, before)
        controls = result.model_options['transformer_options']['bfs_h3_reference_binding']
        self.assertEqual([item['picture'] for item in controls], [7, 8, 9])
        self.assertTrue(all(item['other_strength'] == 1.0 for item in controls))
        # A second run from the original does not accumulate controls.
        FakeBinder.calls = []
        second, _ = apply_wall_bindings(model, packet, positive(), make_latent(), True, 1.25)
        self.assertEqual(len(second.model_options['transformer_options']['bfs_h3_reference_binding']), 3)
        self.assertEqual(model.model_options, before)
        # Diagnostics include ids/labels, nonzero frames, coverage, notes and aspect note.
        self.assertIn('Wall mask batch 22x8x8', report)
        self.assertIn('H3 22 frames; gain 1.25; others 1', report)
        self.assertIn('Picture 7:', report)
        self.assertIn('w7 (Wall Seven)', report)
        self.assertIn('nonzero_frames', report)
        self.assertIn('coverage min', report)
        self.assertIn('mean', report)
        self.assertIn('w_plain: no explicit native Picture for wall', report)
        self.assertIn('full-frame resize assumed', report)

    def test_cut_does_not_collapse_and_padding_keeps_cut_mask(self):
        codes = np.zeros((22, 8, 8), dtype=np.uint8)
        codes[0:3, 0:4, :] = 8
        codes[3:, 0:4, :] = 7
        cuts = make_packet(codes=codes, authored=6, aligned=22)
        FakeBinder.calls = []
        apply_wall_bindings(FakeModel(), cuts, positive(), make_latent(frames=22), True, 1.25)
        self.assertEqual([call['picture_index'] for call in FakeBinder.calls], [7, 8])
        mask7 = FakeBinder.calls[0]['target_mask']
        mask8 = FakeBinder.calls[1]['target_mask']
        self.assertEqual(tuple(mask7.shape), (22, 8, 8))
        self.assertEqual(tuple(mask8.shape), (22, 8, 8))
        self.assertEqual(float(mask7[0:3].sum()), 0.0)
        self.assertEqual(float(mask7[3:].sum()), 19 * 32)
        self.assertEqual(float(mask8[0:3].sum()), 3 * 32)
        self.assertEqual(float(mask8[3:].sum()), 0.0)
        # Static whole take collapses to one frame.
        static = np.zeros((22, 8, 8), dtype=np.uint8)
        static[:, 0:2, 0:2] = 7
        FakeBinder.calls = []
        apply_wall_bindings(FakeModel(), make_packet(codes=static), positive(),
                            make_latent(frames=22), True, 1.25)
        self.assertEqual(tuple(FakeBinder.calls[0]['target_mask'].shape), (1, 8, 8))

    def test_real_bfs_apply_clones_without_mutating_input(self):
        module = load_real_bfs()
        if module is None:
            self.skipTest('BFSNodes is not installed')
        root = importlib.import_module('nodes')
        previous = root.NODE_CLASS_MAPPINGS.get('BFSMiniMaxH3ReferenceBinding')
        root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = module.BFSMiniMaxH3ReferenceBinding
        try:
            codes = np.zeros((22, 8, 8), dtype=np.uint8)
            codes[:, 0:2, 0:2] = 7
            codes[0:11, 2:4, 2:4] = 8
            codes[11:22, 4:6, 4:6] = 8
            packet = make_packet(codes=codes, authored=6, aligned=22)
            model = FakeModel()
            before = copy.deepcopy(model.model_options)
            result, report = apply_wall_bindings(model, packet, positive(), make_latent(frames=22),
                                                 True, 1.5)
            self.assertEqual(model.model_options, before)
            self.assertIsNot(result, model)
            controls = result.model_options['transformer_options']['bfs_h3_reference_binding']
            self.assertEqual(len(controls), 2)
            self.assertEqual([item['picture'] for item in controls], [7, 8])
            self.assertEqual([item['strength'] for item in controls], [1.5, 1.5])
            self.assertEqual([item['other_strength'] for item in controls], [1.0, 1.0])
            self.assertEqual([tuple(item['mask'].shape) for item in controls],
                             [(1, 8, 8), (22, 8, 8)])
            self.assertTrue(all(item['mask'].dtype == torch.float32 for item in controls))
            # Result masks are BFS-owned clones, not our temporaries.
            self.assertIn('Picture 7:', report)
            second, _ = apply_wall_bindings(model, packet, positive(), make_latent(frames=22),
                                            True, 1.5)
            controls2 = second.model_options['transformer_options']['bfs_h3_reference_binding']
            self.assertEqual(len(controls2), 2)
            self.assertIsNot(controls[0]['mask'], controls2[0]['mask'])
            self.assertEqual(model.model_options, before)
        finally:
            if previous is None:
                root.NODE_CLASS_MAPPINGS.pop('BFSMiniMaxH3ReferenceBinding', None)
            else:
                root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = previous


class BFSCpuOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = load_real_bfs()
        if cls.module is None:
            raise unittest.SkipTest('BFSNodes is not installed')

    def layout(self, frames=7, height=2, width=2, image_refs=()):
        rows = frames * height * width
        positions = torch.zeros((10 + rows, 3), dtype=torch.long)
        cursor = 10
        for _ in range(frames):
            for y in range(height):
                for x in range(width):
                    positions[cursor, 1] = y
                    positions[cursor, 2] = x
                    cursor += 1
        obj = SimpleNamespace()
        obj.position_ids = positions
        obj.segments = [(0, 10, 'text')]
        return obj, SimpleNamespace(target_start=10, target_stop=10 + rows,
                                    target_frame_rows=height * width, frames=frames)

    def test_target_mask_temporal_spans_and_static_collapse(self):
        layout, plan = self.layout(frames=7, height=2, width=2)
        mask = torch.zeros(22, 16, 8)
        mask[1:5] = 1.0  # exactly the second temporal span (4 pixel frames)
        flat = self.module.target_mask(mask, layout, plan)
        self.assertEqual(tuple(flat.shape), (7 * 4,))
        grid = flat.reshape(7, 2, 2)
        self.assertTrue(torch.equal(grid[1], torch.ones(2, 2)))
        for index in (0, 2, 3, 4, 5, 6):
            self.assertEqual(float(grid[index].abs().sum()), 0.0)
        static = self.module.target_mask(torch.ones(1, 16, 8), layout, plan)
        self.assertEqual(tuple(static.shape), (7 * 4,))
        self.assertTrue(torch.allclose(static, torch.ones(28)))

    def test_243_frames_accepted_and_240_rejected(self):
        layout, plan = self.layout(frames=72, height=2, width=2)
        mask = torch.ones(243, 16, 8)
        flat = self.module.target_mask(mask, layout, plan)
        self.assertEqual(tuple(flat.shape), (72 * 4,))
        with self.assertRaisesRegex(ValueError, 'one static frame or 243 frames'):
            self.module.target_mask(torch.ones(240, 16, 8), layout, plan)

    def test_build_biases_only_amplifies_the_selected_image_span(self):
        layout, plan = self.layout(frames=7, height=2, width=2)
        refs_list = [image_ref(i) for i in range(3)]
        spans = self.module.image_spans(layout, refs_list)
        self.assertEqual(spans, [(10, 14), (14, 18), (18, 22)])
        mask = torch.ones(22, 8, 8)
        controls = [{'picture': 2, 'strength': 1.25, 'other_strength': 1.0, 'mask': mask}]
        biases = self.module.build_biases(layout, refs_list, plan, controls, torch.device('cpu'))
        self.assertEqual(len(biases), 1)
        start, stop, gain = biases[0]
        self.assertEqual((start, stop), spans[1])
        expected = torch.full_like(gain, math.log(1.25))
        self.assertTrue(torch.allclose(gain, expected))
        # Non-neutral other_strength explicitly reaches the other Picture spans.
        controls = [{'picture': 2, 'strength': 1.25, 'other_strength': 0.75, 'mask': mask}]
        biases = self.module.build_biases(layout, refs_list, plan, controls, torch.device('cpu'))
        self.assertEqual([(a, b) for a, b, _ in biases], spans)
        self.assertTrue(torch.allclose(biases[0][2], torch.full_like(biases[0][2], math.log(0.75))))
        self.assertTrue(torch.allclose(biases[1][2], torch.full_like(biases[1][2], math.log(1.25))))
        self.assertTrue(torch.allclose(biases[2][2], torch.full_like(biases[2][2], math.log(0.75))))


class SpatialBindingNodeTests(unittest.TestCase):
    def test_schema_and_registration(self):
        from spatial_director import nodes as sd_nodes
        schema = sd_nodes.SpatialDirectorH3SpatialBinding.define_schema()
        self.assertEqual(schema.node_id, 'SpatialDirectorH3SpatialBinding')
        self.assertEqual(schema.display_name, 'SpatialDirector H3 Spatial Binding')
        self.assertEqual(schema.category, 'SpatialDirector')
        self.assertEqual([item.id for item in schema.inputs],
                         ['model', 'spatial_masks', 'positive', 'latent', 'enabled', 'strength'])
        self.assertEqual(schema.inputs[1].get_io_type(), 'SPATIALDIRECTOR_SPATIAL_MASKS')
        self.assertEqual(schema.inputs[0].get_io_type(), 'MODEL')
        self.assertEqual(schema.inputs[2].get_io_type(), 'CONDITIONING')
        self.assertEqual(schema.inputs[3].get_io_type(), 'LATENT')
        self.assertEqual(schema.inputs[4].io_type if hasattr(schema.inputs[4], 'io_type') else schema.inputs[4].get_io_type(), 'BOOLEAN')
        self.assertEqual(schema.inputs[5].io_type if hasattr(schema.inputs[5], 'io_type') else schema.inputs[5].get_io_type(), 'FLOAT')
        self.assertEqual([out.display_name for out in schema.outputs], ['MODEL', 'DIAGNOSTICS'])
        self.assertEqual(schema.outputs[0].get_io_type(), 'MODEL')
        self.assertEqual(schema.outputs[1].get_io_type(), 'STRING')
        render = sd_nodes.SpatialDirectorRender.define_schema()
        self.assertEqual(render.outputs[9].get_io_type(), 'SPATIALDIRECTOR_SPATIAL_MASKS')
        from spatial_director.nodes import SpatialDirectorExtension
        classes = asyncio.run(SpatialDirectorExtension().get_node_list())
        identifiers = [item.define_schema().node_id for item in classes]
        self.assertIn('SpatialDirectorH3SpatialBinding', identifiers)
        self.assertIn('SpatialDirectorRender', identifiers)
        self.assertEqual(len(identifiers), len(set(identifiers)))

    def test_execute_off_and_on(self):
        from spatial_director import nodes as sd_nodes
        model = FakeModel()
        result = sd_nodes.SpatialDirectorH3SpatialBinding.execute(
            model, make_packet(), positive(), make_latent(), enabled=False, strength=1.25)
        self.assertIs(result.args[0], model)
        self.assertIn('DISABLED / neutral', result.args[1])
        root = importlib.import_module('nodes')
        previous = root.NODE_CLASS_MAPPINGS.get('BFSMiniMaxH3ReferenceBinding')
        FakeBinder.calls = []
        root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = FakeBinder
        try:
            codes = np.zeros((22, 8, 8), dtype=np.uint8)
            codes[:, 0:2, 0:2] = 7
            packet = make_packet(codes=codes, authored=6, aligned=22)
            result = sd_nodes.SpatialDirectorH3SpatialBinding.execute(
                model, packet, positive(), make_latent(), enabled=True, strength=1.25)
            self.assertIsNot(result.args[0], model)
            self.assertIn('Picture 7:', result.args[1])
            self.assertEqual(len(FakeBinder.calls), 1)
        finally:
            if previous is None:
                root.NODE_CLASS_MAPPINGS.pop('BFSMiniMaxH3ReferenceBinding', None)
            else:
                root.NODE_CLASS_MAPPINGS['BFSMiniMaxH3ReferenceBinding'] = previous


if __name__ == '__main__':
    unittest.main()
