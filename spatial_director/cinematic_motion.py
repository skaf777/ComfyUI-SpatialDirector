"""Automatic cinematic camera motion for static, already placed shots.

The module works in resolved world space before the per-frame spatial analysis:
it only moves the camera position, keeps the authored look_at_m and fov_y_deg,
and accepts a trajectory only after the existing ray-engine checks pass.  A shot
that is not truly static, a following camera, an OTS shot with authored motion,
or a shot whose placement failed is never changed.
"""

from collections import OrderedDict
from copy import deepcopy
import hashlib
import json
import math
import random
import threading

from .camera import Keyframe, Camera, CameraShot
from .projection import (
    CameraPose,
    _add,
    _sub,
    _scale,
    _length,
    interpolate,
    _face_visible,
    _metric_positions_clear,
    _metric_visibility_ok,
    _occlusion,
    _shot_times,
    face_landmarks,
    project_entity,
    project_point,
    LEGACY_PROJECTION,
)
from .ots_camera import _OTSContext, _valid, foreground_visibility_samples

MOTION_KEY_COUNT = 17
MAX_CANDIDATES = 8
REDUCTIONS = (1.0, 0.75, 0.5, 0.25)
CONTROL_SAMPLES = 9
OTS_AMPLITUDE_FACTOR = 0.3
MIN_SHOT_DURATION_S = 1.0
STATIC_EPSILON = 1e-6

MAX_ORBIT_DEG = 60.0
MAX_PUSH_FRACTION = 0.35
MAX_SLIDE_M = 1.20
MAX_CRANE_M = 0.60

PREFERENCES = {
    "closeup": ("orbit", "push"),
    "medium": ("orbit", "slide"),
    "wide": ("slide", "crane"),
    "two": ("slide", "push"),
    "ots": ("push", "slide"),
}
ALL_KINDS = ("orbit", "push", "slide", "crane")

_ACCEPTED_CACHE_LIMIT = 64
_ACCEPTED_CACHE = OrderedDict()
_ACCEPTED_LOCK = threading.Lock()


def shot_rng(take_identity, shot_id):
    payload = f"{take_identity}:{shot_id}"
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "little")
    return random.Random(seed)


def clear_motion_cache():
    with _ACCEPTED_LOCK:
        _ACCEPTED_CACHE.clear()


def motion_label(kind, direction):
    if kind == "orbit":
        return "ORBIT LEFT" if direction > 0 else "ORBIT RIGHT"
    if kind == "push":
        return "PUSH IN" if direction > 0 else "PULL OUT"
    if kind == "slide":
        return "SLIDE LEFT" if direction > 0 else "SLIDE RIGHT"
    if kind == "crane":
        return "CRANE UP" if direction > 0 else "CRANE DOWN"
    raise ValueError(kind)


def _normalize_strength(value):
    try:
        value = float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if value > 1.0:
        value /= 100.0
    return max(0.0, min(1.0, value))


def _profile_values(projection):
    if projection is None:
        projection = LEGACY_PROJECTION
    if isinstance(projection, dict):
        return (projection.get("fov_tangent_scale", 1.0),
                projection.get("barrel_distortion", 0.0))
    return (getattr(projection, "fov_tangent_scale", 1.0),
            getattr(projection, "barrel_distortion", 0.0))


def _control_times(first_time, last_time, count=CONTROL_SAMPLES):
    if last_time <= first_time:
        return [first_time]
    count = max(2, min(CONTROL_SAMPLES, int(count)))
    return [first_time + (last_time - first_time) * index / (count - 1)
            for index in range(count)]


def build_motion_keys(shot, first_time, last_time, kind, direction, strength, shot_duration=None):
    """Seventeen slowly eased world-space keyframes with the first frame unchanged."""
    if kind not in ALL_KINDS:
        raise ValueError(kind)
    if last_time <= first_time:
        position, target, fov = interpolate(shot, first_time)
        return [Keyframe(first_time, position, target, fov)]
    strength = _normalize_strength(strength)
    direction = 1 if direction >= 0 else -1
    position, target, fov = interpolate(shot, first_time)
    pose = CameraPose(position, target, fov, calibrated=False)
    distance = _length(_sub(target, position))
    if distance <= 1e-6:
        return [Keyframe(first_time, position, target, fov)]
    forward = pose.forward
    right = pose.right

    duration = last_time - first_time
    amplitude_duration = max(0.0, shot.end_s - shot.start_s if shot_duration is None else shot_duration)
    keys = []
    for index in range(MOTION_KEY_COUNT):
        u = index / (MOTION_KEY_COUNT - 1)
        progress = u * u * (3.0 - 2.0 * u)
        if index == 0:
            new_position = position
        elif kind == "orbit":
            # A positive rotation about world +Y moves the camera along its right
            # vector here, so ORBIT LEFT (direction +1) uses the negative angle.
            angle = -math.radians(min(MAX_ORBIT_DEG, amplitude_duration * 6.0)) * strength * direction * progress
            offset = _sub(position, target)
            cosine, sine = math.cos(angle), math.sin(angle)
            new_position = (
                target[0] + offset[0] * cosine + offset[2] * sine,
                position[1],
                target[2] - offset[0] * sine + offset[2] * cosine,
            )
        elif kind == "push":
            travel = distance * min(MAX_PUSH_FRACTION, amplitude_duration * 0.035) * strength * direction
            new_position = _add(position, _scale(forward, travel * progress))
        elif kind == "slide":
            # direction +1 is SLIDE LEFT, i.e. opposite the camera's right vector.
            amplitude = min(MAX_SLIDE_M, amplitude_duration * 0.12) * strength
            new_position = _add(position, _scale(right, -direction * amplitude * progress))
        elif kind == "crane":
            amplitude = min(MAX_CRANE_M, amplitude_duration * 0.06) * strength
            new_position = _add(position, (0.0, direction * amplitude * progress, 0.0))
        else:
            raise ValueError(kind)
        keys.append(Keyframe(first_time + duration * u, new_position, target, fov))
    return keys


def _is_static_shot(shot):
    keys = shot.keyframes
    if not keys:
        return False
    first = keys[0]
    for key in keys[1:]:
        for axis in range(3):
            if abs(key.position_m[axis] - first.position_m[axis]) > STATIC_EPSILON:
                return False
            if abs(key.look_at_m[axis] - first.look_at_m[axis]) > STATIC_EPSILON:
                return False
        if abs(key.fov_y_deg - first.fov_y_deg) > STATIC_EPSILON:
            return False
    return _length(_sub(first.look_at_m, first.position_m)) > 1e-6


def _eligible_shot(shot, placement, duration_s):
    if shot.mode not in ("metric", "subject_relative", "ots"):
        return False
    if shot.end_s - shot.start_s < MIN_SHOT_DURATION_S - 1e-9:
        return False
    if placement.get("status") == "no_placement":
        return False
    if not _is_static_shot(shot):
        return False
    if shot.mode == "ots":
        if placement.get("status") != "ok":
            return False
        if placement.get("actual_composition") != "ots":
            return False
        if placement.get("movement") != "static":
            return False
        if placement.get("side") not in ("left", "right"):
            return False
    if shot.mode == "subject_relative" and placement.get("follow"):
        return False
    return True


def _axis_side(first, second, point):
    axis_x = second.center[0] - first.center[0]
    axis_z = second.center[2] - first.center[2]
    offset_x = point[0] - first.center[0]
    offset_z = point[2] - first.center[2]
    return axis_x * offset_z - axis_z * offset_x


def _sign(value, epsilon=1e-9):
    if value > epsilon:
        return 1
    if value < -epsilon:
        return -1
    return 0


def _build_state(shot, entities, aspect, motion, projection, first_time):
    position, target, fov = interpolate(shot, first_time)
    tangent_scale, distortion = _profile_values(projection)
    pose = CameraPose(position, target, fov, tangent_scale=tangent_scale,
                      distortion=distortion)
    initial_entities = list(motion.entities_at(first_time)) if motion else list(entities)
    by_key = {entity.key: entity for entity in initial_entities}
    visible_chars = []
    bbox_heights = {}
    for entity in initial_entities:
        if not entity.is_character or not entity.present:
            continue
        record = project_entity(pose, entity, aspect)
        if not record.get("visible"):
            continue
        occluded = _occlusion(pose, entity, aspect, initial_entities)
        if occluded.get("fully_occluded"):
            continue
        visible_chars.append(entity)
        bounds = record.get("bbox")
        if bounds:
            bbox_heights[entity.key] = bounds[3] - bounds[1]
    faces = {}
    for entity in initial_entities:
        if not entity.is_character or not entity.present:
            continue
        landmarks = face_landmarks(entity)
        tracked = {}
        for name in ("left_eye", "right_eye", "nose", "mouth"):
            point = landmarks[name]
            projected = project_point(pose, point, aspect)
            if projected is None:
                continue
            if not (0.0 <= projected[0] <= 1.0 and 0.0 <= projected[1] <= 1.0):
                continue
            if _face_visible(position, {name: point}, initial_entities, entity.key):
                tracked[name] = True
        if tracked:
            faces[entity.key] = tuple(name for name in ("left_eye", "right_eye", "nose", "mouth")
                                      if name in tracked)
    ots = None
    if shot.mode == "ots":
        record = shot.document or {}
        fg_id = str(record.get("foreground_id", "")).strip()
        target_id = str(record.get("target_id", "")).strip()
        fg, target_entity = by_key.get(fg_id), by_key.get(target_id)
        side = None
        axis_sign = 0
        if fg is not None and target_entity is not None:
            axis_sign = _sign(_axis_side(fg, target_entity, position))
            # The solved side is also stored in placement; derive it from the
            # camera's lateral offset along the foreground's right axis here.
            dx = position[0] - fg.center[0]
            dz = position[2] - fg.center[2]
            lateral = dx * fg.right[0] + dz * fg.right[2]
            side = "left" if lateral >= 0 else "right"
        ots = {"foreground_id": fg_id, "target_id": target_id,
               "axis_sign": axis_sign, "side": side}
    axis_pair = None
    if shot.mode != "ots" and len(visible_chars) == 2:
        first, second = sorted(visible_chars, key=lambda entity: entity.key)
        axis_pair = (first.key, second.key, _sign(_axis_side(first, second, position)))
    return {
        "position": position,
        "target": target,
        "fov": fov,
        "pose": pose,
        "visible_chars": visible_chars,
        "bbox_heights": bbox_heights,
        "faces": faces,
        "ots": ots,
        "axis_pair": axis_pair,
        "collision_entities": motion.collision_entities() if motion else list(entities),
    }


def _shot_category(shot, state):
    if shot.mode == "ots":
        return "ots"
    visible = state["visible_chars"]
    if len(visible) >= 2:
        return "two"
    if not visible:
        return "wide"
    heights = state["bbox_heights"]
    subject = (shot.subject or {}).get("char_id") if shot.subject else None
    if subject in heights:
        height = heights[subject]
    else:
        height = max(heights.values()) if heights else 0.0
    if height >= 0.85:
        return "closeup"
    if height >= 0.35:
        return "medium"
    return "wide"


def _candidate_movements(category, rng):
    kinds = list(PREFERENCES[category]) + [kind for kind in ALL_KINDS
                                           if kind not in PREFERENCES[category]]
    pairs = []
    for kind in kinds:
        directions = [1, -1]
        rng.shuffle(directions)
        pairs.extend((kind, direction) for direction in directions)
    return pairs[:MAX_CANDIDATES]


def _shoulder_visible(position, target_point, pose, foreground, target, prepared, aspect, side):
    samples = foreground_visibility_samples(foreground)
    flags = prepared.unobstructed(position)
    if side == "left":
        indices = range(18, 24)
    else:
        indices = range(9, 15)
    target_landmarks = face_landmarks(target)
    depths = []
    for name in ("left_eye", "right_eye", "mouth"):
        projected = project_point(pose, target_landmarks[name], aspect)
        if projected is not None:
            depths.append(projected[2])
    face_depth = sum(depths) / len(depths) if depths else math.inf
    for index in indices:
        if index >= len(flags) or not flags[index]:
            continue
        projected = project_point(pose, samples[index], aspect)
        if projected is None:
            continue
        if projected[2] < face_depth and 0.0 <= projected[0] <= 1.0 and 0.0 <= projected[1] <= 1.0:
            return True
    return False


def validate_candidate(keys, shot, entities, aspect, motion, projection, state, times,
                       path_times=None, failure_reason=None):
    """Adapter over the existing collision, visibility, face and OTS checks."""
    def reject(reason):
        if failure_reason is not None:
            failure_reason.append(reason)
        return False

    if not keys:
        return reject("composition or visibility")
    times = list(times)
    if not times:
        return reject("composition or visibility")
    path_times = list(path_times) if path_times is not None else times
    collision_entities = state["collision_entities"]
    if not _metric_positions_clear(keys, path_times, collision_entities, motion):
        return reject("camera collision")
    if state["visible_chars"]:
        targets = [state["visible_chars"]] * len(times)
        if not _metric_visibility_ok(keys, times, targets, entities, aspect, motion):
            return reject("composition or visibility")
    candidate = CameraShot(shot.shot_id, shot.start_s, shot.end_s, shot.mode, keys,
                           shot.subject, shot.document)
    tangent_scale, distortion = _profile_values(projection)
    for time_s in times:
        position, target_point, fov = interpolate(candidate, time_s)
        try:
            pose = CameraPose(position, target_point, fov,
                              tangent_scale=tangent_scale, distortion=distortion)
        except Exception:
            return reject("composition or visibility")
        actual_entities = list(motion.entities_at(time_s)) if motion else list(entities)
        actual_by_key = {entity.key: entity for entity in actual_entities}
        for key, names in state["faces"].items():
            entity = actual_by_key.get(key)
            if entity is None:
                return reject("composition or visibility")
            landmarks = face_landmarks(entity)
            tracked = {name: landmarks[name] for name in names}
            for point in tracked.values():
                projected = project_point(pose, point, aspect)
                if projected is None:
                    return reject("composition or visibility")
                if not (0.0 <= projected[0] <= 1.0 and 0.0 <= projected[1] <= 1.0):
                    return reject("composition or visibility")
            if not _face_visible(position, tracked, actual_entities, key):
                return reject("composition or visibility")
        axis_pair = state.get("axis_pair")
        if axis_pair:
            first_key, second_key, initial_sign = axis_pair
            first, second = actual_by_key.get(first_key), actual_by_key.get(second_key)
            if first is None or second is None:
                return reject("composition or visibility")
            if initial_sign != 0 and _axis_side(first, second, position) * initial_sign <= 0:
                return reject("180-degree rule")
        ots = state.get("ots")
        if ots:
            foreground = actual_by_key.get(ots["foreground_id"])
            target_entity = actual_by_key.get(ots["target_id"])
            if foreground is None or target_entity is None:
                return reject("composition or visibility")
            if ots["axis_sign"] != 0:
                if _axis_side(foreground, target_entity, position) * ots["axis_sign"] <= 0:
                    return reject("180-degree rule")
            prepared = _OTSContext(foreground, target_entity, actual_entities, aspect)
            side = state.get("ots_side") or ots.get("side")
            if side not in ("left", "right"):
                return reject("composition or visibility")
            if _valid(position, target_point, fov, foreground, target_entity,
                      actual_entities, aspect, prepared=prepared) is None:
                return reject("composition or visibility")
            if not _shoulder_visible(position, target_point, pose, foreground, target_entity,
                                     prepared, aspect, side):
                return reject("composition or visibility")
    return True


def _take_identity(camera, entities, duration_s):
    payload = {
        "duration_s": repr(float(duration_s or 0.0)),
        "document": camera.document,
        "entities": [
            [entity.key, entity.kind, list(entity.center), list(entity.half),
             list(entity.right), list(entity.forward), entity.eye_height,
             bool(entity.present), entity.label]
            for entity in sorted(entities, key=lambda item: item.key)
        ],
    }
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _motion_signature(motion):
    if motion is None:
        return None
    return [repr(motion.results),
            [(str(key), len(track.segments), getattr(track, 'keys', None))
             for key, track in sorted(motion.timelines.items())]]


def _trajectory_cache_key(shot, take_identity, entities, motion, projection, strength,
                          first_time, last_time):
    tangent_scale, distortion = _profile_values(projection)
    return json.dumps([
        "cinematic_motion_v2", take_identity, shot.shot_id, shot.mode, repr(float(strength)),
        repr(float(first_time)), repr(float(last_time)),
        [(key.time_s, key.position_m, key.look_at_m, key.fov_y_deg)
         for key in shot.keyframes],
        _motion_signature(motion),
        [tangent_scale, distortion],
    ], ensure_ascii=False, separators=(",", ":"), default=str)


def _cache_get(key):
    with _ACCEPTED_LOCK:
        value = _ACCEPTED_CACHE.get(key)
        if value is not None:
            _ACCEPTED_CACHE.move_to_end(key)
        return value


def _cache_put(key, value):
    with _ACCEPTED_LOCK:
        _ACCEPTED_CACHE[key] = value
        _ACCEPTED_CACHE.move_to_end(key)
        while len(_ACCEPTED_CACHE) > _ACCEPTED_CACHE_LIMIT:
            _ACCEPTED_CACHE.popitem(last=False)


def _keys_from_cache(record):
    return [Keyframe(time_s, position, look_at, fov)
            for time_s, position, look_at, fov in record["keys"]]


def _keys_to_cache(keys):
    return [(key.time_s, key.position_m, key.look_at_m, key.fov_y_deg) for key in keys]


def apply_cinematic_motion(camera, entities, duration_s, motion=None, projection=None,
                           strength=40):
    """Return a Camera with deterministic automatic motion on eligible static shots."""
    strength_fraction = _normalize_strength(float(strength or 0.0) / 100.0)
    if strength_fraction <= 0:
        return camera
    aspect = camera.aspect
    take_identity = _take_identity(camera, entities, duration_s)
    notes = list(camera.notes)
    placements = dict(camera.placement)
    shots = []
    for shot in camera.shots:
        record = dict(placements.get(shot.shot_id) or {})
        source = shot
        if (shot.mode == "ots" and record.get("status") == "fallback"
                and str(record.get("actual_composition") or "").endswith("_portrait")):
            # The solver replaced this OTS with an ordinary portrait of the target: it has no
            # foreground shoulder to protect, so it moves like any other single portrait.
            shot = CameraShot(shot.shot_id, shot.start_s, shot.end_s, "subject_relative",
                              shot.keyframes, {"char_id": record.get("target_id")}, shot.document)
        if not _eligible_shot(shot, record, duration_s):
            record["cinematic_motion_diagnostics"] = {"reason": "shot is not eligible", "strength": strength_fraction * 100}
            placements[shot.shot_id] = record
            shots.append(source)
            continue
        times = _shot_times(shot, duration_s)
        if len(times) < 2:
            shots.append(source)
            continue
        first_time, last_time = times[0], times[-1]
        if last_time <= first_time:
            shots.append(source)
            continue
        state = _build_state(shot, entities, aspect, motion, projection, first_time)
        if shot.mode == "ots":
            state["ots_side"] = record.get("side")
        category = _shot_category(shot, state)
        rng = shot_rng(take_identity, shot.shot_id)
        candidates = _candidate_movements(category, rng)
        cache_key = _trajectory_cache_key(shot, take_identity, entities, motion,
                                           projection, strength_fraction, first_time, last_time)
        cached = _cache_get(cache_key)
        selected = None
        if cached is not None:
            selected = {
                "keys": _keys_from_cache(cached),
                "kind": cached["kind"],
                "direction": cached["direction"],
                "reduction": cached["reduction"],
                "effective_strength": cached["effective_strength"],
                "category": cached["category"],
                "reduction_reason": cached["reduction_reason"],
            }
        else:
            control_times = _control_times(first_time, last_time)
            full_times = list(times)
            failures = set()
            for reduction in REDUCTIONS:
                higher_failures = set(failures)
                for kind, direction in candidates:
                    ots_factor = OTS_AMPLITUDE_FACTOR if shot.mode == "ots" else 1.0
                    effective = strength_fraction * reduction * ots_factor
                    if effective <= 0:
                        continue
                    shot_duration = max(0.0, min(shot.end_s, duration_s) - max(shot.start_s, 0.0))
                    keys = build_motion_keys(shot, first_time, last_time, kind,
                                             direction, effective, shot_duration)
                    reason = []
                    if not validate_candidate(keys, shot, entities, aspect, motion,
                                              projection, state, control_times,
                                              path_times=control_times, failure_reason=reason):
                        failures.update(reason)
                        continue
                    full_path = sorted(set(full_times + [key.time_s for key in keys]))
                    if not validate_candidate(keys, shot, entities, aspect, motion,
                                              projection, state, full_times,
                                              path_times=full_path, failure_reason=reason):
                        failures.update(reason)
                        continue
                    selected = {
                        "keys": keys,
                        "kind": kind,
                        "direction": direction,
                        "reduction": reduction,
                        "effective_strength": effective,
                        "category": category,
                        "reduction_reason": ", ".join(sorted(higher_failures)) if reduction < 1.0 else "none",
                    }
                    break
                if selected is not None:
                    break
            if selected is not None:
                _cache_put(cache_key, {
                    "keys": _keys_to_cache(selected["keys"]),
                    "kind": selected["kind"],
                    "direction": selected["direction"],
                    "reduction": selected["reduction"],
                    "effective_strength": selected["effective_strength"],
                    "category": selected["category"],
                    "reduction_reason": selected["reduction_reason"],
                })
        if selected is None:
            record["cinematic_motion_diagnostics"] = {"reason": ", ".join(sorted(failures)) or "no valid trajectory", "strength": strength_fraction * 100}
            placements[shot.shot_id] = record
            shots.append(source)
            continue
        label = motion_label(selected["kind"], selected["direction"])
        meta = {
            "applied": True,
            "kind": selected["kind"],
            "direction": selected["direction"],
            "label": label,
            "category": selected["category"],
            "strength": round(strength_fraction * 100.0, 6),
            "reduction": selected["reduction"],
            "effective_strength": round(selected["effective_strength"], 6),
            "ots": shot.mode == "ots",
            "reduction_reason": ("OTS safety limit" + (", " + selected["reduction_reason"] if selected["reduction_reason"] != "none" else "") if shot.mode == "ots" else selected["reduction_reason"]),
            "requested_angle": (min(MAX_ORBIT_DEG, max(0.0, min(shot.end_s, duration_s) - max(shot.start_s, 0.0)) * 6.0) * strength_fraction if selected["kind"] == "orbit" else None),
            "actual_angle": (min(MAX_ORBIT_DEG, max(0.0, min(shot.end_s, duration_s) - max(shot.start_s, 0.0)) * 6.0) * selected["effective_strength"] if selected["kind"] == "orbit" else None),
        }
        record["cinematic_motion"] = meta
        placements[shot.shot_id] = record
        shots.append(CameraShot(source.shot_id, source.start_s, source.end_s, source.mode,
                                selected["keys"], source.subject, source.document))
        notes.append(f"{shot.shot_id}: automatic cinematic camera motion {label}.")
    if placements != camera.placement:
        return Camera(camera.document, camera.schema, camera.duration_s, camera.aspect,
                      camera.aspect_text, shots, notes, placements)
    return camera


def export_camera_document(camera):
    """Copy the camera document, exporting modified shots as world metric keyframes.

    Internal CameraShot.mode, subject and OTS placement data stay untouched; only
    the output CAMERA_JSON representation becomes a metric shot with the resolved
    world trajectory.
    """
    document = deepcopy(camera.document)
    raw_shots = document.get("shots")
    if not isinstance(raw_shots, list):
        return document
    for index, shot in enumerate(camera.shots):
        record = camera.placement.get(shot.shot_id) or {}
        changed = record.get("cinematic_motion") or record.get("wide_dolly")
        if not changed or index >= len(raw_shots) or not isinstance(raw_shots[index], dict):
            continue
        raw = raw_shots[index]
        metric = {key: deepcopy(value) for key, value in raw.items()
                  if key not in ("mode", "keyframes", "subject", "foreground_id",
                                 "target_id", "side", "framing", "movement")}
        metric["mode"] = "metric"
        metric["keyframes"] = [
            {"time_s": key.time_s,
             "position_m": list(key.position_m),
             "look_at_m": list(key.look_at_m),
             "fov_y_deg": key.fov_y_deg}
            for key in shot.keyframes
        ]
        raw_shots[index] = metric
    return document
