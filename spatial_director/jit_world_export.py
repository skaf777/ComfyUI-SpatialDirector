"""Pure conversion of one continuous SpatialDirector shot to JiT recording data."""
import copy
import math

from .jit_world_data import JitWorldPacket


def jit_camera(position, target):
    x, y, z = position
    tx, ty, tz = target
    dx, dy, dz = tx-x, z-tz, ty-y
    if not all(math.isfinite(v) for v in (*position, *target)) or math.hypot(dx, dy) < 1e-8:
        raise ValueError('invalid or vertical camera')
    return dict(position=[x, -z, y], yaw=math.degrees(math.atan2(dx, dy)),
                pitch=math.degrees(math.atan2(dz, math.hypot(dx, dy))), roll=0)


def export_shot(packet, segment_index, prompt, descriptions, request_id):
    if not isinstance(packet, JitWorldPacket):
        raise ValueError('expected JitWorldPacket')
    doc = packet.unpack()
    if doc['status'] != 'ready':
        raise ValueError('invalid packet cannot be exported')
    if type(segment_index) is not int or segment_index < 0:
        raise ValueError('invalid segment index')
    if not isinstance(prompt, str) or not prompt.strip() or not isinstance(request_id, str) or not request_id.strip():
        raise ValueError('missing prompt or request id')
    if not isinstance(descriptions, dict):
        raise ValueError('descriptions must be a mapping')
    frames = [f for f in doc['frames'] if f['shot_index'] == segment_index]
    if not frames:
        raise ValueError('shot segment not found')
    if any(f['frame_index'] != frames[0]['frame_index'] + i for i, f in enumerate(frames)):
        raise ValueError('non-contiguous shot')
    w, h = doc['width'], doc['height']
    scale = min(832/w, 480/h)
    px, py = (832-scale*w)/2, (480-scale*h)/2
    rows, selected, mapping_frames = [], set(), []
    for i, f in enumerate(frames):
        objects = []
        for item in f['visible']:
            key = item['track_id']
            if key not in descriptions:
                continue
            x0,y0,x1,y1 = item['box_px']
            objects.append(dict(track_id=key, xyxy=[(px+scale*x0)/832, (py+scale*y0)/480,
                                                     (px+scale*x1)/832, (py+scale*y1)/480]))
            selected.add(key)
        rows.append(dict(frame_index=i, time_seconds=i/24, camera=jit_camera(f['position'], f['target']),
                         objects=sorted(objects, key=lambda x:x['track_id'])))
        mapping_frames.append(dict(index=i, source_frame=f['frame_index'], kind='authored', padding=False,
                                   fov_y_deg=f['fov_y_deg'], calibration=f['calibration']))
    if not rows[0]['objects'] or not 1 <= len(selected) <= 512:
        raise ValueError('empty first frame or invalid track count')
    if any(not isinstance(descriptions[k], str) or not descriptions[k].strip() for k in selected):
        raise ValueError('missing track description')
    n = len(frames)
    count = 17*((n+16)//17)
    for i in range(n, count+5):
        row = copy.deepcopy(rows[n-1])
        row.update(frame_index=i, time_seconds=i/24)
        if i >= count:
            row['padding'] = True
        rows.append(row)
        mapping_frames.append(dict(index=i, source_frame=frames[-1]['frame_index'],
                                   kind='annotation_tail' if i >= count else 'block_hold', padding=i >= count,
                                   fov_y_deg=frames[-1]['fov_y_deg'], calibration=frames[-1]['calibration']))
    ids = sorted(selected)
    request = dict(schema='jit-world-request-v1', request_id=request_id, prompt=prompt, seed=42,
                   fps=24, width=832, height=480, video_frames=count, blocks=count//17,
                   annotation='annotation.json', reference_image='reference/reference.png',
                   objects=[dict(track_id=k, description=descriptions[k]) for k in ids])
    annotation = dict(schema='jit-world-live-boxes-v1', width=832, height=480, fps=24,
                      source='spatialdirector', bbox_semantics='visible_pixels_after_depth_test', frames=rows)
    mapping = dict(authored=n, video=count, annotation=count+5, trim_after_decode=count-n,
                   selected_track_ids=ids, omitted_track_ids=sorted(set(t['track_id'] for t in doc['tracks'])-selected),
                   tracks=[t for t in doc['tracks'] if t['track_id'] in selected],
                   frames=mapping_frames, transform=dict(scale=scale, offset_x=px, offset_y=py,
                   source_width=w, source_height=h, target_width=832, target_height=480,
                   inverse='x=(832*x_norm-offset_x)/scale; y=(480*y_norm-offset_y)/scale'))
    return request, annotation, mapping
