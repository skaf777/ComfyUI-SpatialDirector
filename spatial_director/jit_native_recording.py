"""Prepare one JiT recording from resolved SpatialDirector frame data."""
import copy
import math

from .jit_world_data import JitWorldPacket
from .jit_world_export import jit_camera


def _inclusive_axis(a, b, size):
    # Input is a half-open continuous box; output includes the extreme pixels.
    lo = max(0, min(size - 1, math.floor(a + 1e-8)))
    hi = max(0, min(size - 1, math.ceil(b - 1e-8) - 1))
    if hi < lo:
        raise ValueError('JiT visible box does not intersect the target raster')
    return (lo / size, (lo + 1) / size) if lo == hi else (lo / (size - 1), hi / (size - 1))


def prepare_recording(packet, shot_index, prompt, descriptions=None, *, width=832, height=480):
    if not isinstance(packet, JitWorldPacket):
        raise ValueError('Expected JIT_WORLD_DATA')
    doc = packet.unpack()
    if doc['status'] != 'ready':
        raise ValueError('JiT packet is not ready')
    if type(shot_index) is not int or shot_index < 0:
        raise ValueError('Invalid JiT shot index')
    if type(width) is not int or type(height) is not int or min(width, height) < 2:
        raise ValueError('Invalid JiT target size')
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('JiT shot prompt is required')
    descriptions = descriptions or {}
    if not isinstance(descriptions, dict):
        raise ValueError('JiT descriptions must be a mapping')
    frames = [f for f in doc['frames'] if f['shot_index'] == shot_index]
    if not frames:
        raise ValueError('JiT shot was not found')
    known = {t['track_id']: t for t in doc['tracks']}
    if set(descriptions) - known.keys():
        raise ValueError('JiT description references an unknown track')
    selected = sorted({o['track_id'] for f in frames for o in f['visible']})
    if not 1 <= len(selected) <= 512:
        raise ValueError('JiT shot must contain 1..512 visible tracks')
    objects = []
    for key in selected:
        value = descriptions.get(key, {})
        if isinstance(value, str):
            value = {'description': value}
        if not isinstance(value, dict):
            raise ValueError('Invalid JiT track description')
        source = known[key]
        text = value.get('description') or source['description'] or source['label']
        if not isinstance(text, str) or not text.strip():
            raise ValueError('Missing description for JiT track ' + key)
        picture = value.get('picture_index', source['picture_index'])
        if picture != source['picture_index'] and source['picture_index'] is not None:
            raise ValueError('Conflicting Picture binding for JiT track ' + key)
        if picture is not None and (type(picture) is not int or not 1 <= picture <= 9):
            raise ValueError('Invalid Picture binding for JiT track ' + key)
        objects.append(dict(track_id=key, description=text, picture_index=picture,
                            family=value.get('family', source['kind'])))
    w, h = doc['width'], doc['height']
    scale = min(width / w, height / h)
    px, py = (width - scale * w) / 2, (height - scale * h) / 2
    rows = []
    for i, frame in enumerate(frames):
        items = []
        for item in frame['visible']:
            x0, y0, x1, y1 = item['box_px']
            left, right = _inclusive_axis(px + scale * x0, px + scale * x1, width)
            top, bottom = _inclusive_axis(py + scale * y0, py + scale * y1, height)
            items.append(dict(track_id=item['track_id'], xyxy=[left, top, right, bottom]))
        rows.append(dict(frame_index=i, time_seconds=i / 24,
                         camera=jit_camera(frame['position'], frame['target']),
                         objects=sorted(items, key=lambda item: item['track_id'])))
    authored = len(rows)
    video = 17 * ((authored + 16) // 17)
    for i in range(authored, video + 5):
        row = copy.deepcopy(rows[authored - 1])
        row.update(frame_index=i, time_seconds=i / 24)
        if i >= video:
            row['padding'] = True
        rows.append(row)
    return dict(schema='spatialdirector.jit_native_recording/1', source_digest=packet.digest,
                shot_index=shot_index, shot_id=frames[0]['shot_id'], prompt=prompt,
                fps=24, width=width, height=height, authored=authored, video=video,
                blocks=video // 17, trim=video - authored, objects=objects, frames=rows,
                transform=dict(scale=scale, offset_x=px, offset_y=py,
                               source_width=w, source_height=h, target_width=width, target_height=height),
                bounds_method='transformed_half_open_bbox')
