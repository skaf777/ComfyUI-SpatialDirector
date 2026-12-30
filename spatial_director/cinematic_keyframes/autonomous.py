"""Standalone, frame-exact timeline transport for native H3 guides."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import uuid
from collections import Counter

from ..packet import split_packet
from . import h3_adapter, library
from .contracts import canonical_json
from .validator import GuidePlan

TIMELINE_SCHEMA = 'spatialdirector.autonomous_timeline/1'
DATA_SCHEMA = 'spatialdirector.keyframe_data/2'


def _hash(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f'{label} must be a finite number')
    return float(value)


def _frame(value):
    return math.floor(value * 24 + 0.5)


def parse_take_packet(text):
    lock, take, body = split_packet(text)
    if not body:
        raise ValueError('STORYBOARD_INPUT must contain a [TAKE PACKET JSON] block')
    try:
        packet = json.loads(body)
    except (ValueError, TypeError) as error:
        raise ValueError(f'Take Packet JSON is invalid: {error}') from error
    if not isinstance(packet, dict):
        raise ValueError('Take Packet JSON must be an object')
    scene = packet.get('resolved_spatial_scene') or {}
    scene = scene if isinstance(scene, dict) else {}
    characters = packet.get('characters', scene.get('characters', []))
    characters = [{'char_id': c.get('char_id'), 'name': c.get('name')} for c in characters
                  if isinstance(c, dict)] if isinstance(characters, list) else []
    return {**{k: packet.get(k) for k in ('project_id', 'scene_id', 'take_id', 'duration_s', 'reference_bindings')},
            'scene_lock': lock, 'take_prompt': take, 'characters': characters}


def parse_autonomous_timeline(text):
    if not str(text or '').strip():
        raise ValueError('AUTONOMOUS_TIMELINE is missing; automatic directing is not implemented')
    try:
        document = json.loads(text) if isinstance(text, str) else copy.deepcopy(text)
    except (TypeError, ValueError) as error:
        raise ValueError(f'AUTONOMOUS_TIMELINE is invalid JSON: {error}') from error
    if not isinstance(document, dict) or document.get('schema') != TIMELINE_SCHEMA:
        raise ValueError(f'AUTONOMOUS_TIMELINE schema must be {TIMELINE_SCHEMA}')
    return document


def validate_autonomous_timeline(document, take=None):
    doc = parse_autonomous_timeline(document)
    if isinstance(doc.get('fps'), bool) or doc.get('fps') != 24:
        raise ValueError('AUTONOMOUS_TIMELINE fps must be 24')
    duration = _number(doc.get('duration_s'), 'duration_s')
    if duration <= 0 or _frame(duration) < 1:
        raise ValueError('duration_s must contain at least one frame')
    if take is not None:
        take_duration = _number(take.get('duration_s'), 'Take Packet duration_s')
        if abs(duration - take_duration) > 1 / 24 + 1e-9:
            raise ValueError('timeline duration_s differs from Take Packet by more than one frame')
    if not isinstance(doc.get('prompt'), str) or not doc['prompt'].strip():
        raise ValueError('timeline prompt must be nonempty text')
    shots = doc.get('shots')
    if not isinstance(shots, list) or not shots:
        raise ValueError('timeline must contain shots')
    end = 0
    ids, frames = set(), set()
    for shot in shots:
        if not isinstance(shot, dict):
            raise ValueError('each shot must be an object')
        sid = shot.get('shot_id')
        if not isinstance(sid, str) or not sid.strip() or sid in ids:
            raise ValueError(f'invalid or duplicate shot_id: {sid!r}')
        ids.add(sid)
        start_s = _number(shot.get('start_s'), f'{sid} start_s')
        end_s = _number(shot.get('end_s'), f'{sid} end_s')
        start, stop = _frame(start_s), _frame(end_s)
        if start_s < 0 or end_s > duration + 1e-9 or start != end or stop <= start:
            raise ValueError(f'{sid} has an invalid boundary, gap or overlap')
        keys = shot.get('keyframes')
        if not isinstance(keys, list) or not keys:
            raise ValueError(f'{sid} must contain at least one keyframe')
        previous_time = -1.0
        for index, key in enumerate(keys):
            if not isinstance(key, dict) or not isinstance(key.get('card_id'), str) or not re.fullmatch(r'K\d+', key['card_id']):
                raise ValueError(f'{sid} has an invalid card code')
            if key.get('role') not in ('START', 'ACTION', 'END'):
                raise ValueError(f'{sid} has an invalid keyframe role')
            value = _number(key.get('time_s'), f'{sid} keyframe time_s')
            frame = _frame(value)
            if value < start_s or value >= end_s or not start <= frame < stop or value < previous_time:
                raise ValueError(f'{sid} keyframe {key["card_id"]} is outside the shot or out of order')
            if index == 0 and frame != start:
                raise ValueError(f'{sid} first keyframe must be at its first frame')
            if frame in frames:
                raise ValueError(f'multiple keyframes resolve to frame {frame}')
            frames.add(frame)
            previous_time = value
        end = stop
    if end != _frame(duration):
        raise ValueError('last shot must end at authored duration')
    return doc


def resolve_autonomous_cards(document, manifest):
    name = library.resolve_library_name(manifest.get('library_id'))
    if manifest.get('enabled') is not True or not manifest.get('present'):
        raise ValueError('active gallery is missing or disabled')
    active = {library.card_code(card): card for card in library.enabled_cards(manifest)}
    guides = []
    for shot in document['shots']:
        for key in shot['keyframes']:
            code = key['card_id']
            card = active.get(code)
            if not card:
                raise ValueError(f'{code} is not in the active gallery')
            try:
                uuid.UUID(str(card.get('card_id') or ''))
            except ValueError as error:
                raise ValueError(f'{code} has invalid UUID') from error
            digest = str(card.get('sha256') or '')
            if not re.fullmatch(r'[0-9a-f]{64}', digest):
                raise ValueError(f'{code} has invalid SHA-256')
            ok, reason = library.verify_card_file(name, card)
            if not ok:
                raise ValueError(f'{code}: {reason}')
            library._decode_image(library.image_path(name, card).read_bytes())
            guides.append({'shot_id': shot['shot_id'], 'card_id': code,
                           'card_uuid': card['card_id'], 'image_sha256': digest,
                           'frame_index': _frame(key['time_s']), 'time_s': key['time_s'],
                           'role': key['role']})
    return guides


def _check_gallery(manifest):
    current = library.copy_manifest_for_runtime(manifest.get('library_id'))
    def files(value):
        return [(card.get('card_id'), card.get('image_file')) for card in library.enabled_cards(value)]
    if library.content_signature(current) != library.content_signature(manifest) or files(current) != files(manifest):
        raise ValueError('gallery changed since timeline was resolved')


def build_autonomous_keyframe_data(document, manifest, take, photo_plan=None):
    doc = validate_autonomous_timeline(document, take)
    _check_gallery(manifest)
    guides = resolve_autonomous_cards(doc, manifest)
    _check_gallery(manifest)
    packet = {'schema': DATA_SCHEMA, 'mode': 'AUTONOMOUS', 'enabled': True,
              'fps': 24, 'duration_s': doc['duration_s'], 'authored_frames': _frame(doc['duration_s']),
              'take_id': take.get('take_id'), 'take_context': take, 'manifest': copy.deepcopy(manifest),
              'shots': copy.deepcopy(doc['shots']), 'guides': guides, 'prompt': doc['prompt'], 'timeline': doc,
              'prompt_sha256': _hash(doc['prompt']), 'timeline_sha256': _hash(canonical_json(doc))}
    if photo_plan is not None:
        packet['photo_plan'] = photo_plan
    return json.dumps(packet, ensure_ascii=False, indent=2)


def load_autonomous_keyframe_data(text):
    try:
        packet = json.loads(text)
    except (ValueError, TypeError) as error:
        raise ValueError(f'KEYFRAME_DATA invalid JSON: {error}') from error
    if not isinstance(packet, dict) or packet.get('schema') != DATA_SCHEMA or packet.get('mode') != 'AUTONOMOUS' or packet.get('enabled') is not True:
        raise ValueError('invalid autonomous KEYFRAME_DATA schema, mode or enabled flag')
    doc = packet.get('timeline')
    if not isinstance(doc, dict) or any(packet.get(k) != doc.get(k) for k in ('fps', 'duration_s', 'prompt', 'shots')):
        raise ValueError('KEYFRAME_DATA timeline fields disagree')
    take = packet.get('take_context')
    if not isinstance(take, dict) or packet.get('take_id') != take.get('take_id'):
        raise ValueError('KEYFRAME_DATA take context is missing or inconsistent')
    validate_autonomous_timeline(doc, take)
    if packet.get('authored_frames') != _frame(doc['duration_s']) or packet.get('prompt_sha256') != _hash(doc['prompt']) or packet.get('timeline_sha256') != _hash(canonical_json(doc)):
        raise ValueError('KEYFRAME_DATA timeline or prompt integrity mismatch')
    manifest = packet.get('manifest')
    if not isinstance(manifest, dict):
        raise ValueError('KEYFRAME_DATA manifest is missing')
    _check_gallery(manifest)
    if resolve_autonomous_cards(doc, manifest) != packet.get('guides'):
        raise ValueError('KEYFRAME_DATA guide UUID, hash or timeline mismatch')
    return packet


def build_autonomous_guide_plans(packet):
    manifest = packet['manifest']
    plans = []
    for guide in packet['guides']:
        card = library.find_card(manifest, guide['card_uuid'])
        if not card or card.get('code') != guide['card_id']:
            raise ValueError(f"{guide['card_id']} UUID mismatch")
        plans.append(GuidePlan(shot_id=guide['shot_id'], card_key=guide['card_id'],
            code=guide['card_id'], card_id=guide['card_uuid'], card=card,
            frame_index=guide['frame_index'], start_s=guide['time_s'],
            image_file=card.get('image_file', ''), sha256=guide['image_sha256'],
            description=card.get('description', '')))
    return plans


def execute_autonomous(positive, latent, vae, packet):
    from .nodes import _timeline
    size = h3_adapter.latent_size(latent)
    if size['frames'] < packet['authored_frames']:
        raise ValueError('H3 latent is shorter than the authored timeline')
    plans = build_autonomous_guide_plans(packet)
    existing = h3_adapter.existing_guides(positive)
    for plan in plans:
        for guide in existing:
            start = guide['resolved_frame_index']
            if start <= plan.frame_index < start + guide['frames']:
                raise ValueError(f'frame {plan.frame_index} conflicts with an existing guide')
    before = h3_adapter.conditioning_signature(positive)
    # Copy containers so a failed native invocation cannot mutate the caller's conditioning.
    isolated = [[entry[0], {k: (list(v) if k == 'minimax_keyframes' else v)
                           for k, v in entry[1].items()}] for entry in positive]
    result, applied, notes = h3_adapter.attach_guides(isolated, latent, vae, plans,
        library_name=library.resolve_library_name(packet['manifest']['library_id']))
    requested = [p.frame_index for p in plans]
    # Each conditioning entry carries the same guides; inspect each independently.
    if len(result) != len(positive):
        raise ValueError('native Add Guide changed conditioning entry count')
    for entry, original in zip(result, positive):
        indexes = [g.get('resolved_frame_index') for g in entry[1].get('minimax_keyframes', [])]
        old = [g.get('resolved_frame_index') for g in original[1].get('minimax_keyframes', [])]
        if Counter(indexes) != Counter(old + requested):
            raise ValueError('native Add Guide returned unexpected resolved frame indexes')
    if len(applied) != len(plans) or [p.frame_index for p in applied] != requested:
        raise ValueError('native Add Guide applied only part of the timeline: ' + '; '.join(notes))
    preserved = h3_adapter.preservation(result, before)
    if preserved['references'] != 'preserved' or preserved['audio'] != 'preserved':
        raise ValueError('native Add Guide changed conditioning outside minimax_keyframes')
    _check_gallery(packet['manifest'])
    if resolve_autonomous_cards(packet['timeline'], packet['manifest']) != packet['guides']:
        raise ValueError('gallery images changed during guide attachment')
    document = _timeline(packet['manifest'], plans, enabled=True, applied=applied, h3=size,
        preservation=preserved, take={'fps': 24, 'frame_count': packet['authored_frames'], 'duration_s': packet['duration_s']})
    document.update(mode='AUTONOMOUS', shots=packet['shots'])
    for row, guide in zip(document['guides'], packet['guides']):
        row.update(role=guide['role'], time_s=guide['time_s'])
    lines = ['SPATIALDIRECTOR KEYFRAME CONTROL V2', '', 'MODE: AUTONOMOUS', 'STATUS: SUCCESS', '',
             f"TAKE: {packet.get('take_id') or 'n/a'}", 'FPS: 24', f"DURATION: {packet['duration_s']:.3f} s",
             f"AUTHORED FRAMES: {packet['authored_frames']}", f"H3 LATENT FRAMES: {size['frames']}",
             f"SHOTS: {len(packet['shots'])}", f'REQUESTED GUIDES: {len(plans)}',
             f'APPLIED GUIDES: {len(applied)}', 'REJECTED GUIDES: 0', '', 'TIMELINE', '']
    for shot in packet['shots']:
        if shot.get('transition_in') == 'CUT':
            lines.append(f"CUT | {_frame(shot['start_s']):03d} | {shot['start_s']:.3f} s")
        for guide in packet['guides']:
            if guide['shot_id'] == shot['shot_id']:
                lines.append(f"{guide['shot_id']} | {guide['frame_index']:03d} | {guide['time_s']:.3f} s | {guide['card_id']} | {guide['role']} | APPLIED")
    lines.extend(['', 'REFERENCES: PRESERVED', 'AUDIO: PRESERVED', 'AV LATENT: PRESERVED',
                  'DEBUG_DATA: NOT REQUIRED', 'SPATIAL VALIDATION: NOT USED'])
    return result, document, '\n'.join(lines)
