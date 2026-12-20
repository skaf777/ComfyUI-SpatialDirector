"""Immutable per-frame JiT handoff, collected from the existing raster pass."""
from dataclasses import dataclass
import hashlib
import json
import math

import numpy as np

from .spatial_masks import picture_ordinal
from .display_names import entity_id, scene_records

SCHEMA = 'spatialdirector.jit_world_data/1'


def validate_document(doc):
    json.dumps(doc, allow_nan=False)
    if not isinstance(doc, dict) or doc.get('schema') != SCHEMA:
        raise ValueError('unsupported JiT packet schema')
    if doc.get('status') not in ('ready', 'invalid') or not isinstance(doc.get('source_key'), str):
        raise ValueError('invalid packet status or source key')
    if doc['status'] == 'invalid':
        if not isinstance(doc.get('diagnostics'), list) or not doc['diagnostics']:
            raise ValueError('invalid packet requires diagnostics')
        return
    for name in ('width', 'height', 'authored_count', 'h3_aligned_count'):
        if type(doc.get(name)) is not int or doc[name] < 1:
            raise ValueError('invalid ' + name)
    if doc['h3_aligned_count'] < doc['authored_count'] or type(doc.get('fps')) is not int or doc['fps'] != 24:
        raise ValueError('invalid timeline')
    if not isinstance(doc.get('warnings'), list) or not isinstance(doc.get('diagnostics'), list) or not isinstance(doc.get('coordinate_system'), str):
        raise ValueError('invalid metadata')
    tracks, frames = doc.get('tracks'), doc.get('frames')
    if not isinstance(tracks, list) or not isinstance(frames, list) or len(frames) != doc['authored_count']:
        raise ValueError('invalid tracks or frames')
    ids = [t.get('track_id') for t in tracks if isinstance(t, dict)]
    if len(ids) != len(tracks) or any(not isinstance(k, str) or not k.strip() for k in ids) or len(set(ids)) != len(ids):
        raise ValueError('duplicate or empty track id')
    for track in tracks:
        if any(not isinstance(track.get(k), str) for k in ('kind', 'label', 'description', 'source_id', 'visibility')):
            raise ValueError('invalid track metadata')
        if type(track.get('present')) is not bool or (track.get('picture_index') is not None and (type(track['picture_index']) is not int or not 1 <= track['picture_index'] <= 9)):
            raise ValueError('invalid track binding')
        if track['visibility'] not in ('unresolved', 'metadata_only', 'proxy', 'surface_and_proxy', 'surface'):
            raise ValueError('invalid track visibility')
        if track['visibility'] != 'unresolved':
            for field in ('position', 'size', 'right', 'forward'):
                v = track.get(field)
                if not isinstance(v, (list, tuple)) or len(v) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
                    raise ValueError('invalid track ' + field)
                if field == 'size' and any(x <= 0 for x in v):
                    raise ValueError('invalid track size')
    previous_segment, previous_shot = -1, None
    for i, frame in enumerate(frames):
        if not isinstance(frame, dict) or type(frame.get('frame_index')) is not int or frame['frame_index'] != i or type(frame.get('time_s')) not in (int, float) or frame['time_s'] != i / 24:
            raise ValueError('invalid frame index or time')
        if not isinstance(frame.get('shot_id'), str) or not frame['shot_id'] or type(frame.get('shot_index')) is not int:
            raise ValueError('invalid shot')
        segment = frame['shot_index']
        if segment not in (previous_segment, previous_segment + 1) or segment < 0:
            raise ValueError('invalid shot sequence')
        if segment == previous_segment and frame['shot_id'] != previous_shot:
            raise ValueError('inconsistent shot segment')
        previous_segment, previous_shot = segment, frame['shot_id']
        for field in ('position', 'target'):
            v = frame.get(field)
            if not isinstance(v, (list, tuple)) or len(v) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
                raise ValueError('invalid camera ' + field)
        fov = frame.get('fov_y_deg')
        if type(fov) not in (int, float) or not math.isfinite(fov) or not 0 < fov < 180:
            raise ValueError('invalid fov')
        if not isinstance(frame.get('calibration'), dict) or not isinstance(frame.get('character_poses'), list):
            raise ValueError('invalid frame metadata')
        calibration = frame['calibration']
        if any(type(calibration.get(k)) not in (int, float) or not math.isfinite(calibration[k])
               for k in ('fov_tangent_scale', 'barrel_distortion')) or calibration['fov_tangent_scale'] <= 0:
            raise ValueError('invalid optical calibration')
        char_ids = []
        for pose in frame['character_poses']:
            if not isinstance(pose, dict) or pose.get('track_id') not in ids:
                raise ValueError('invalid character pose')
            char_ids.append(pose['track_id'])
            for field in ('position', 'right', 'forward'):
                v = pose.get(field)
                if not isinstance(v, (list, tuple)) or len(v) != 3 or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
                    raise ValueError('invalid character ' + field)
        if len(char_ids) != len(set(char_ids)):
            raise ValueError('duplicate character pose')
        not_visible = frame.get('not_visible')
        if not isinstance(not_visible, list) or len(not_visible) != len(set(not_visible)) or any(k not in ids for k in not_visible):
            raise ValueError('invalid not_visible list')
        if not isinstance(frame.get('visible'), list):
            raise ValueError('invalid visible list')
        seen = set()
        for item in frame['visible']:
            if not isinstance(item, dict):
                raise ValueError('invalid visible item')
            key = item.get('track_id')
            if key not in ids or key in seen:
                raise ValueError('unknown or repeated track')
            if key in not_visible:
                raise ValueError('track both visible and not visible')
            seen.add(key)
            b = item.get('box_px')
            if not isinstance(b, (tuple, list)) or len(b) != 4 or any(type(n) is not int for n in b):
                raise ValueError('invalid bounds')
            if not (0 <= b[0] < b[2] <= doc['width'] and 0 <= b[1] < b[3] <= doc['height']):
                raise ValueError('out of range bounds')
            if type(item.get('pixels')) is not int or not 0 < item['pixels'] <= (b[2]-b[0])*(b[3]-b[1]):
                raise ValueError('invalid pixel count')
            if item.get('source') not in ('surface', 'proxy', 'union'):
                raise ValueError('invalid visibility source')
    json.dumps(doc, allow_nan=False)


@dataclass(frozen=True, slots=True, repr=False)
class JitWorldPacket:
    payload: bytes

    def __post_init__(self):
        if not isinstance(self.payload, bytes):
            raise TypeError('payload must be bytes')
        self.unpack()

    @property
    def digest(self):
        return hashlib.sha256(self.payload).hexdigest()

    def unpack(self):
        doc = json.loads(self.payload)
        validate_document(doc)
        return doc

    def __repr__(self):
        doc = self.unpack()
        return (f"JitWorldPacket({doc['schema']} {doc['status']} frames={len(doc.get('frames', []))} "
                f"tracks={len(doc.get('tracks', []))} sha256={self.digest[:12]})")


def freeze_packet(document):
    validate_document(document)
    return JitWorldPacket(json.dumps(document, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False, separators=(',', ':')).encode('utf-8'))


def invalid_packet(source_key, code, frame_index=None):
    return freeze_packet(dict(schema=SCHEMA, status='invalid', source_key=source_key,
                              diagnostics=[dict(code=code, frame_index=frame_index)]))


def surface_lookup(mesh, ranges):
    lut = np.zeros(int(mesh.parts.max(initial=-1)) + 2, dtype=np.int32)
    ids = [str(e.key) for e, _, _ in ranges]
    if any(not x.strip() for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('duplicate_entity_id')
    for ordinal, (_, start, end) in enumerate(ranges, 1):
        parts = np.unique(mesh.parts[start:end]) + 1
        if len(parts) and (parts.min() < 1 or np.any(lut[parts])):
            raise ValueError('ambiguous_surface_ownership')
        lut[parts] = ordinal
    lut.flags.writeable = False
    return lut, tuple(ids)


def collect_areas(surface, lut, ids, proxies):
    if surface.size == 0 or surface.min() < 0 or surface.max() >= len(lut):
        raise ValueError('invalid_surface')
    owners = lut[surface]
    if np.any((surface != 0) & (owners == 0)):
        raise ValueError('unmapped_surface')
    areas = []
    proxy_by_id = dict(proxies)
    for i, key in enumerate(ids, 1):
        physical = owners == i
        proxy = proxy_by_id.get(key)
        p = bool(physical.any())
        q = proxy is not None and bool(proxy.any())
        if not p and not q:
            continue
        visible = physical | proxy if q else physical
        ys, xs = np.nonzero(visible)
        areas.append(dict(track_id=key, box_px=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)],
                          pixels=int(xs.size), source='union' if p and q else 'proxy' if q else 'surface'))
    return areas


def make_packet(analysis, areas, width, height, aligned_count, source_key):
    records = list(scene_records(analysis.get('scene', {})))
    if any(not entity_id(kind, raw) for kind, raw in records):
        return invalid_packet(source_key, 'missing_entity_id')
    registry = analysis.get('entity_registry')
    entries = registry.entries if registry else ()
    entities = {str(e.key): e for e in analysis['entities']}
    raw_by_id = {entity_id(kind, raw): raw for kind, raw in records}
    ids = [str(e.id) for e in entries]
    if len(ids) != len(set(ids)) or any(not x.strip() for x in ids):
        return invalid_packet(source_key, 'duplicate_entity_id')
    tracks = []
    for entry in entries:
        e = entities.get(str(entry.id))
        raw = raw_by_id[str(entry.id)]
        mode = (e.occlusion_geometry or {}).get('mode') if e else None
        visibility = ('unresolved' if e is None else 'metadata_only' if entry.kind in ('opening', 'placeholder')
                      else 'proxy' if mode == 'open' else 'surface_and_proxy' if mode == 'components' else 'surface')
        tracks.append(dict(track_id=str(entry.id), source_id=str(entry.id), kind=entry.kind,
                           label=entry.label, description=e.description if e else (raw.get('description') if isinstance(raw.get('description'), str) else ''),
                           picture_index=picture_ordinal(entry.picture), present=e.present if e else raw.get('present_in_take') is not False,
                           position=list(e.center) if e else entry.position,
                           size=[2*x for x in e.half] if e else entry.size,
                           right=list(e.right) if e else None, forward=list(e.forward) if e else None,
                           visibility=visibility))
    controllable = {t['track_id'] for t in tracks if t['visibility'] not in ('unresolved', 'metadata_only')}
    frames = []
    prior = object()
    shot_index = -1
    for i, frame in enumerate(analysis['frames']):
        shot = frame.get('shot')
        if shot is not prior:
            shot_index += 1
            prior = shot
        if frame.get('position') is None or frame.get('target') is None or shot is None:
            return invalid_packet(source_key, 'camera_unavailable', i)
        current = frame.get('scene_entities', analysis['entities'])
        present = {str(e.key) for e in current if e.present}
        chars = [dict(track_id=str(e.key), position=list(e.center), right=list(e.right), forward=list(e.forward))
                 for e in current if e.is_character and e.present]
        delta = [frame['target'][j] - frame['position'][j] for j in range(3)]
        if math.hypot(delta[0], delta[2]) < 1e-8:
            return invalid_packet(source_key, 'unsupported_vertical_camera', i)
        visible = [item for item in areas[i] if item['track_id'] in present]
        not_visible = sorted((present & controllable) - {item['track_id'] for item in visible})
        frames.append(dict(frame_index=i, time_s=i/24, shot_id=frame['shot_id'], shot_index=shot_index,
                           position=frame['position'], target=frame['target'], fov_y_deg=frame['fov_y_deg'],
                           calibration=frame.get('projection') or {},
                           visible=visible, not_visible=not_visible, character_poses=chars))
    check = analysis.get('scene', {}).get('frame_check')
    warnings = [dict(frame_check=check)] if check is not None else []
    for kind, raw in records:
        sync = raw.get('sync')
        if isinstance(sync, dict) and sync.get('applied') is False:
            warnings.append(dict(track_id=entity_id(kind, raw), sync=sync))
    doc = dict(schema=SCHEMA, status='ready', source_key=source_key, width=width, height=height,
               fps=24, authored_count=len(frames), h3_aligned_count=aligned_count,
               coordinate_system='metres; X east, Y up, Z south; screen origin top-left',
               warnings=warnings,
               diagnostics=[dict(code='unresolved_geometry', track_id=t['track_id'])
                            for t in tracks if t['visibility'] == 'unresolved'],
               tracks=tracks, frames=frames)
    try:
        return freeze_packet(doc)
    except (ValueError, TypeError) as error:
        return invalid_packet(source_key, 'invalid_data: ' + str(error))
