"""Deterministic shoulder-camera search using the scene's mannequin geometry."""

import math

from .camera import CameraError, Keyframe, SubjectKeyframe
from .projection import (CameraPose, HEAD_DEPTH, HEAD_HEIGHT, HEAD_WIDTH, _add, _camera_clear,
                         _face_point, _face_visible, _length, _metric_positions_clear, _ray_box,
                         _scale, _search_correction, _shot_times, _sub, _trajectory_valid,
                         _view_angle, face_landmarks, head_layout, interpolate, project_point,
                         subject_camera_keyframe, _Track)
from .camera import CameraShot
from .ray_engine import active_ray_session


def foreground_visibility_samples(foreground):
    """The nine head and fifteen shoulder points checked by the OTS composition."""
    f = head_layout(foreground)
    samples = []
    for x in (-HEAD_WIDTH / 2, 0, HEAD_WIDTH / 2):
        for y in (.86, .91, .96):
            samples.append(_face_point(foreground, x * f['width'], f['base_y'] + y * f['height'],
                                       -HEAD_DEPTH * f['depth'] / 2))
    for x in (-.30, -.15, 0, .15, .30):
        for y in (.70, .76, .80):
            samples.append(_face_point(foreground, x * f['width'], f['base_y'] + y * f['height'],
                                       -.26 * f['depth']))
    return samples


class _OTSContext:
    """Physical checks that do not depend on the candidate's look direction or fov."""

    def __init__(self, foreground, target, entities, aspect):
        self.foreground = foreground
        self.target = target
        self.entities = entities
        self.aspect = aspect
        self.landmarks = face_landmarks(target)
        self.samples = foreground_visibility_samples(foreground)
        self._positions = {}
        self._unobstructed = {}
        self.unique_positions = 0
        self.cache_hits = 0

    def position_state(self, position):
        state = self._positions.get(position)
        if state is not None:
            self.cache_hits += 1
            return state
        clear = _camera_clear(position, self.entities)
        allowed = clear and not (_view_angle(position, self.target.center, self.target.forward) > 75)
        visible = allowed and _face_visible(position, self.landmarks, self.entities, self.target.key)
        state = (clear, allowed, visible)
        self._positions[position] = state
        self.unique_positions += 1
        return state

    def unobstructed(self, position):
        cached = self._unobstructed.get(position)
        if cached is not None:
            return cached
        session = active_ray_session()
        exclude = (self.foreground.key, self.target.key)
        if session is not None and session.mode != 'legacy':
            cached = session.points_unobstructed(position, self.samples, self.entities, exclude)
        else:
            cached = tuple(_legacy_unobstructed(position, point, self.entities, exclude)
                           for point in self.samples)
        self._unobstructed[position] = cached
        return cached


def _legacy_unobstructed(position, point, entities, exclude_keys):
    direction = _sub(point, position)
    for entity in entities:
        if entity.key in exclude_keys or entity.kind in ('opening', 'placeholder'):
            continue
        hit = _ray_box(position, direction, entity)
        if hit is not None and hit < 1 - 1e-4:
            return False
    return True


def anchors(entity):
    layout = head_layout(entity)
    width, height, depth = layout['width'], layout['height'], layout['depth']
    eye = _face_point(entity, 0, layout['eye_y'], HEAD_DEPTH * depth / 2)
    back = _face_point(entity, 0, layout['head_base'] + HEAD_HEIGHT * height / 2, -HEAD_DEPTH * depth / 2)
    shoulders = {side: _face_point(entity, sign * .25 * width, layout['base_y'] + .78 * height, 0)
                 for side, sign in (("left", 1), ("right", -1))}
    return {"eyes": eye, "back_of_head": back, "shoulders": shoulders}


def _fov(distance, target, framing):
    # Approximate vertical coverage of head, head and shoulders, or upper body.
    height = 2 * target.half[1] * {"medium": .78, "medium_closeup": .48, "closeup": .30}[framing]
    return max(8., min(100., math.degrees(2 * math.atan(height / (2 * distance)))))


def _valid(position, look, fov, foreground, target, entities, aspect, prepared=None):
    if prepared is not None:
        clear, allowed, visible = prepared.position_state(position)
        if not clear or not allowed or not visible:
            return None
        landmarks = prepared.landmarks
    else:
        if not _camera_clear(position, entities):
            return None
        landmarks = face_landmarks(target)
        if _view_angle(position, target.center, target.forward) > 75 or not _face_visible(position, landmarks, entities, target.key):
            return None
    pose = CameraPose(position, look, fov, calibrated=False)
    points = [project_point(pose, landmarks[name], aspect) for name in ('left_eye', 'right_eye', 'mouth')]
    if any(p is None or not (.16 <= p[0] <= .84 and .10 <= p[1] <= .90) for p in points):
        return None
    if prepared is not None:
        samples = prepared.samples
        flags = prepared.unobstructed(position)
        projected = [project_point(pose, point, aspect) if flag else None
                     for point, flag in zip(samples, flags)]
    else:
        samples = foreground_visibility_samples(foreground)
        exclude = (foreground.key, target.key)
        projected = [project_point(pose, point, aspect) if _legacy_unobstructed(position, point, entities, exclude)
                     else None for point in samples]
    face_depth = sum(p[2] for p in points) / len(points)
    visible = [p for p in projected if p and p[2] < face_depth and 0 <= p[0] <= 1 and 0 <= p[1] <= 1]
    head = [p for p in projected[:9] if p and p[2] < face_depth and 0 <= p[0] <= 1 and 0 <= p[1] <= 1]
    shoulder = [p for p in projected[9:] if p and p[2] < face_depth and 0 <= p[0] <= 1 and 0 <= p[1] <= 1]
    if not head or not shoulder or len(visible) < 3:
        return None
    if not any(p[0] < .33 or p[0] > .67 for p in visible):
        return None
    center = sum(p[0] for p in points) / len(points)
    face_y = sum(p[1] for p in points) / len(points)
    return abs(center - .5) + .6 * abs(face_y - .42) + .015 * abs(len(visible) - 8)


def _fallback(shot, target, entities, aspect, duration):
    times = _shot_times(shot, duration) or [shot.start_s, shot.end_s]
    for view, side in (("frontal", None), ("three_quarter", "left"), ("three_quarter", "right")):
        subject = {"char_id": target.key, "view": view, "side": side}
        distance = max(1.2, 2 * target.half[1] * 1.4)
        fov = _fov(distance, target, shot.document.get('framing', 'medium_closeup'))
        relative = SubjectKeyframe(shot.start_s, distance, 0., fov, {})
        position, look = subject_camera_keyframe(target, subject, relative)
        keys = [Keyframe(shot.start_s, position, look, fov)]
        if _trajectory_valid(keys, target, entities, subject, times, True):
            return keys, view
        found = _search_correction(shot_proxy(shot, subject), target, entities, keys, times, True)
        if found:
            return found[0], view
    raise CameraError(f"SpatialDirector Render: {shot.shot_id}: OTS and a visible frontal/three-quarter fallback are impossible; adjust the scene.")


def _unit(vector):
    length = _length(vector)
    return _scale(vector, 1 / length) if length > 1e-9 else None


def _pair_camera(shot, foreground, target, entities, aspect, sides, framing):
    """Two characters in one frame from their bounding volumes alone.

    The shoulder search below needs a humanoid body. Any other character (a vessel, an
    animal, a prop that plays a part) is framed here by the same idea: the camera stands
    behind and beside the near character and aims past it at the far one.
    """
    axis = _unit(_sub(target.center, foreground.center))
    if axis is None:
        return None
    up = (0., 1., 0.)
    right = _unit((up[1] * axis[2] - up[2] * axis[1], up[2] * axis[0] - up[0] * axis[2], up[0] * axis[1] - up[1] * axis[0]))
    if right is None:
        right = (1., 0., 0.)
    near_radius = max(_length(foreground.half), 1e-3)
    far_radius = max(_length(target.half), 1e-3)
    tight = {"medium": 1.0, "medium_closeup": .8, "closeup": .65}.get(framing, .8)
    others = [entity for entity in entities
              if entity.key not in (foreground.key, target.key) and entity.kind not in ('opening', 'placeholder')]

    def angle(aim, ray, distance):
        return math.acos(max(-1., min(1., sum(a * b for a, b in zip(aim, ray)) / distance)))

    best = None
    for side in sides:
        sign = 1 if side == 'left' else -1
        for back in (3.0, 4.0, 5.5, 7.5, 10.0):
            for lateral in (1.2, 1.8, 2.6):
                for height in (.5, 1.0, 1.6):
                    position = _add(foreground.center, _add(_scale(axis, -back * tight * near_radius),
                                    _add(_scale(right, sign * lateral * near_radius), _scale(up, height * near_radius))))
                    if not _camera_clear(position, entities):
                        continue
                    to_near, to_far = _sub(foreground.center, position), _sub(target.center, position)
                    near_distance, far_distance = _length(to_near), _length(to_far)
                    if near_distance <= near_radius or far_distance <= far_radius:
                        continue
                    # The near character must not cover the far one, and nothing else may cover either.
                    hit = _ray_box(position, to_far, foreground)
                    if hit is not None and hit < 1:
                        continue
                    blocked = False
                    for entity in others:
                        for ray in (to_near, to_far):
                            other_hit = _ray_box(position, ray, entity)
                            if other_hit is not None and other_hit < 1 - 1e-4:
                                blocked = True
                    if blocked:
                        continue
                    near_size = math.asin(min(1., near_radius / near_distance))
                    far_size = math.asin(min(1., far_radius / far_distance))
                    for weight in (.5, .65, .8):
                        look = _add(_scale(foreground.center, 1 - weight), _scale(target.center, weight))
                        aim = _unit(_sub(look, position))
                        if aim is None:
                            continue
                        half = max(angle(aim, to_near, near_distance) + near_size,
                                   angle(aim, to_far, far_distance) + far_size)
                        fov = math.degrees(2 * half) * 1.12
                        if not 12. <= fov <= 80.:
                            continue
                        score = abs(fov - 42.) + 2. * lateral + (0 if weight == .65 else 1)
                        if best is None or score < best[0]:
                            best = (score, side, position, fov, look)
    return best


def shot_proxy(shot, subject):
    return CameraShot(shot.shot_id, shot.start_s, shot.end_s, 'subject_relative', [], subject)


def solve_ots(shot, characters, entities, aspect, duration):
    raw = shot.document
    fg_id, target_id = raw['foreground_id'].strip(), raw['target_id'].strip()
    fg, target = characters.get(fg_id), characters.get(target_id)
    if fg is None or target is None or not fg.present or not target.present:
        raise CameraError(f"SpatialDirector Render: {shot.shot_id}: OTS characters '{fg_id}' and '{target_id}' must be present in SCENE_JSON with position and size.")
    sides = ('left', 'right') if raw.get('side', 'auto') == 'auto' else (raw['side'],)
    framing, movement = raw.get('framing', 'medium_closeup'), raw.get('movement', 'static')
    if not (fg.is_human and target.is_human):
        best = _pair_camera(shot, fg, target, entities, aspect, sides, framing)
        if best is not None:
            _, side, position, fov, look = best
            note = (f"{shot.shot_id}: two characters framed from behind {fg_id} toward {target_id}, {side} side; "
                    f"camera at ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}) m.")
            return [Keyframe(shot.start_s, position, look, fov)], {
                "status": "ok", "note": note, "authored": [], "foreground_id": fg_id, "target_id": target_id,
                "side": side, "actual_composition": "ots", "movement": "static"}
        keys, view = _fallback(shot, target, entities, aspect, duration)
        return keys, {"status": "fallback", "note": f"{shot.shot_id}: two-character framing unavailable; using {view} view of {target_id}.",
                      "authored": [], "foreground_id": fg_id, "target_id": target_id, "side": None,
                      "actual_composition": view + '_portrait', "movement": "static"}
    f = head_layout(fg)
    snap = anchors(fg)
    target_points = face_landmarks(target)
    look = tuple((target_points['left_eye'][i] + target_points['right_eye'][i] + target_points['mouth'][i]) / 3 for i in range(3))
    prepared = _OTSContext(fg, target, entities, aspect)
    best = None
    eye_look = look
    for aim_drop in (0., .05, .10, .16, .22):
        look = (eye_look[0], eye_look[1] - aim_drop * 2 * target.half[1], eye_look[2])
        for side in sides:
            sign = 1 if side == 'left' else -1
            for back in (.25, .4, .6, .85, 1.15, 1.5, 2.0):
                for lateral in (.18, .27, .36, .46, .58, .72, .9, 1.1, 1.3, 1.5, 1.8, 2.1):
                    for height in (-.12, 0., .12):
                        shoulder = snap['shoulders'][side]
                        offset = _add(_scale(fg.right, sign * f['width'] * (lateral - .25)),
                                      _scale(fg.forward, -back * f['height']))
                        position = _add(shoulder, offset)
                        position = (position[0], snap['eyes'][1] + height * f['height'], position[2])
                        distance = _length(_sub(look, position))
                        fov = _fov(distance, target, framing)
                        score = _valid(position, look, fov, fg, target, entities, aspect, prepared=prepared)
                        if score is not None and (best is None or score < best[0]):
                            best = (score, side, position, fov, look)
    session = active_ray_session()
    if session is not None:
        session.performance.count('OTS_UNIQUE_POSITIONS', prepared.unique_positions)
        session.performance.count('OTS_POSITION_CACHE_HITS', prepared.cache_hits)
    actual_movement = 'static'
    if best is None:
        keys, view = _fallback(shot, target, entities, aspect, duration)
        status, side, composition = 'fallback', None, view + '_portrait'
        note = f"{shot.shot_id}: OTS unavailable; using {view} portrait of {target_id}."
    else:
        _, side, position, fov, look = best
        keys = [Keyframe(shot.start_s, position, look, fov)]
        status, composition = 'ok', 'ots'
        if movement != 'static':
            for amount in (1., .5, .25, .125):
                end_pos = position if movement == 'slow_zoom_in' else _add(position, _scale(_sub(look, position), .08 * amount))
                end_fov = fov * (1 - .08 * amount) if movement == 'slow_zoom_in' else fov
                candidate = [keys[0], Keyframe(shot.end_s, end_pos, look, end_fov)]
                times = sorted(set((_shot_times(shot, duration) or []) + [shot.start_s, shot.end_s]))
                if (_metric_positions_clear(candidate, times, entities) and
                    all(_valid(*interpolate(_Track(candidate), t), fg, target, entities, aspect,
                               prepared=prepared) is not None for t in times)):
                    keys, actual_movement = candidate, movement
                    break
        note = f"{shot.shot_id}: OTS {side} shoulder, {actual_movement}; camera at ({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f}) m."
    return keys, {"status": status, "note": note, "authored": [], "foreground_id": fg_id,
                  "target_id": target_id, "side": side, "actual_composition": composition,
                  "movement": actual_movement}


def _ots_entities_at(motion, time_s, foreground_id, target_id):
    entities = motion.entities_at(time_s)
    characters = {entity.key: entity for entity in entities if entity.is_character}
    return entities, characters.get(foreground_id), characters.get(target_id)


def follow_ots(shot, keyframes, record, motion, duration, aspect):
    """Follow translation while preserving the solved world-space camera track.

    Foreground movement translates the camera; target movement translates its aim.
    Body rotation alone never orbits or re-aims the camera. The original OTS push or
    zoom remains in the interpolated track; collision is checked by the caller.
    """
    if not keyframes or record.get('status') != 'ok' or record.get('side') is None:
        return None
    foreground_id = shot.document['foreground_id'].strip()
    target_id = shot.document['target_id'].strip()
    _, foreground, target = _ots_entities_at(motion, shot.start_s, foreground_id, target_id)
    if foreground is None or target is None:
        return None
    times = sorted(set(_shot_times(shot, duration) + [shot.start_s, shot.end_s] +
                       [key.time_s for key in keyframes]))
    track = _Track(keyframes)
    result = []
    for time_s in times:
        _, current_fg, current_target = _ots_entities_at(motion, time_s, foreground_id, target_id)
        if current_fg is None or current_target is None:
            return None
        position, look, fov = interpolate(track, time_s)
        position = _add(position, _sub(current_fg.center, foreground.center))
        look = _add(look, _sub(current_target.center, target.center))
        result.append(Keyframe(time_s, position, look, fov))
    return result
