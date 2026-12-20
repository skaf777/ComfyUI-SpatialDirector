"""The storyboarder's camera block and the spatialdirector.camera/1 contract.

A shot either carries world keyframes (`metric`) or a subject block plus relative keyframes
(`subject_relative`), which SpatialDirector turns into world keyframes from the character in SCENE_JSON.
The block sits between [CAMERA JSON] and [/CAMERA JSON] in the storyboard result; everything outside it is
the artistic prompt and is passed on unchanged.
"""

import json

CAMERA_SCHEMA = "spatialdirector.camera/1"
CAMERA_OPEN = "[CAMERA JSON]"
CAMERA_CLOSE = "[/CAMERA JSON]"
DEFAULT_ASPECT = 16 / 9
FPS = 24
SUPPORTED_MODES = ("metric", "subject_relative", "ots")
SUBJECT_VIEWS = ("frontal", "three_quarter", "profile", "back")
SUBJECT_SIDES = ("left", "right")

DOCUMENT_FIELDS = {"schema", "duration_s", "aspect_ratio", "shots", "character_actions", "object_tracks"}
SHOT_FIELDS = {"shot_id", "start_s", "end_s", "mode", "subject", "keyframes", "foreground_id", "target_id", "side", "framing", "movement"}
KEYFRAME_FIELDS = {"time_s", "position_m", "look_at_m", "fov_y_deg"}
SUBJECT_FIELDS = {"char_id", "view", "side"}
SUBJECT_KEYFRAME_FIELDS = {"time_s", "distance_m", "vertical_angle_deg", "fov_y_deg"}


class CameraError(ValueError):
    """The storyboard result has no camera block the renderer can read."""


class Keyframe:
    __slots__ = ("time_s", "position_m", "look_at_m", "fov_y_deg")

    def __init__(self, time_s, position_m, look_at_m, fov_y_deg):
        self.time_s = time_s
        self.position_m = position_m
        self.look_at_m = look_at_m
        self.fov_y_deg = fov_y_deg


class SubjectKeyframe:
    __slots__ = ("time_s", "distance_m", "vertical_angle_deg", "fov_y_deg", "document")

    def __init__(self, time_s, distance_m, vertical_angle_deg, fov_y_deg, document):
        self.time_s = time_s
        self.distance_m = distance_m
        self.vertical_angle_deg = vertical_angle_deg
        self.fov_y_deg = fov_y_deg
        self.document = document


class CameraShot:
    __slots__ = ("shot_id", "start_s", "end_s", "mode", "keyframes", "subject", "document")

    def __init__(self, shot_id, start_s, end_s, mode, keyframes, subject=None, document=None):
        self.shot_id = shot_id
        self.start_s = start_s
        self.end_s = end_s
        self.mode = mode
        self.keyframes = keyframes
        self.subject = subject
        self.document = document

    @property
    def fov_range(self):
        values = [key.fov_y_deg for key in self.keyframes]
        return min(values), max(values)


class Camera:
    __slots__ = ("document", "schema", "duration_s", "aspect", "aspect_text", "shots", "notes", "placement")

    def __init__(self, document, schema, duration_s, aspect, aspect_text, shots, notes, placement=None):
        self.document = document
        self.schema = schema
        self.duration_s = duration_s
        self.aspect = aspect
        self.aspect_text = aspect_text
        self.shots = shots
        self.notes = notes
        # Per subject_relative shot: the Smart Camera Placement outcome and the authored keyframes it started
        # from. Empty when no shot was placed, so a reader can tell "not checked" from "checked and fine".
        self.placement = placement if placement is not None else {}


# --- reading the block -----------------------------------------------------------------------------------------------

def _trim(text):
    lines = text.splitlines()
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    return "\n".join(lines)


def split_camera(text):
    """(artistic prompt, camera JSON text) of the storyboard result."""
    text = text or ""
    start = text.find(CAMERA_OPEN)
    end = text.find(CAMERA_CLOSE, start + len(CAMERA_OPEN)) if start >= 0 else -1
    if start < 0 or end < 0:
        return _trim(text), ""
    before = text[:start].rstrip()
    after = text[end + len(CAMERA_CLOSE):].lstrip()
    prompt = before + ("\n\n" if before and after else "") + after
    return _trim(prompt), text[start + len(CAMERA_OPEN):end].strip()


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _point(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    values = [_number(item) for item in value]
    return None if any(item is None for item in values) else tuple(values)


def _extra_fields(value, known, where, notes):
    extra = sorted(set(value) - known)
    if extra:
        notes.append(f"{where}: unsupported field(s) ignored: {', '.join(extra)}.")


def _aspect(value, notes):
    if value is None:
        notes.append("camera aspect_ratio is missing; 16:9 is used.")
        return DEFAULT_ASPECT, "16:9"
    text = str(value)
    parts = text.split(":")
    if len(parts) == 2:
        try:
            width, height = float(parts[0]), float(parts[1])
        except ValueError:
            width = height = 0.0
        if width > 0 and height > 0:
            if abs(width / height - DEFAULT_ASPECT) > 1e-6:
                notes.append(f"camera aspect_ratio is {text}, not 16:9; camera placement uses it, while final projection uses 16:9.")
            return width / height, text
    notes.append(f"camera aspect_ratio {text!r} is not a W:H ratio; 16:9 is used.")
    return DEFAULT_ASPECT, "16:9"


def _read_keyframe(raw, shot_id, index, notes):
    where = f"{shot_id} keyframe {index}"
    if not isinstance(raw, dict):
        raise CameraError(f"SpatialDirector Render: {where} is not an object.")
    _extra_fields(raw, KEYFRAME_FIELDS, where, notes)
    time_s = _number(raw.get("time_s"))
    position = _point(raw.get("position_m"))
    look_at = _point(raw.get("look_at_m"))
    fov = _number(raw.get("fov_y_deg"))
    if time_s is None:
        raise CameraError(f"SpatialDirector Render: {where} needs a numeric time_s.")
    if position is None:
        raise CameraError(f"SpatialDirector Render: {where} needs position_m as [x, y, z] metres.")
    if look_at is None:
        raise CameraError(f"SpatialDirector Render: {where} needs look_at_m as [x, y, z] metres.")
    if fov is None or not 0 < fov < 180:
        raise CameraError(f"SpatialDirector Render: {where} needs fov_y_deg between 0 and 180.")
    return Keyframe(time_s, position, look_at, fov)


def _read_subject(raw, shot_id, notes):
    where = f"{shot_id} subject"
    if not isinstance(raw, dict):
        raise CameraError(f"SpatialDirector Render: {shot_id} uses subject_relative but has no subject object.")
    _extra_fields(raw, SUBJECT_FIELDS, where, notes)
    char_id = raw.get("char_id")
    if not isinstance(char_id, str) or not char_id.strip():
        raise CameraError(f"SpatialDirector Render: {where} needs char_id of a character in SCENE_JSON.")
    view = raw.get("view")
    if view not in SUBJECT_VIEWS:
        raise CameraError(f"SpatialDirector Render: {where} view must be one of {', '.join(SUBJECT_VIEWS)}.")
    side = raw.get("side")
    if side is not None and side not in SUBJECT_SIDES:
        raise CameraError(f"SpatialDirector Render: {where} side must be left or right.")
    if view in ("three_quarter", "profile"):
        if side is None:
            raise CameraError(f"SpatialDirector Render: {where} needs side left or right for a {view} view.")
    elif side is not None:
        notes.append(f"{shot_id}: subject.side '{side}' has no effect on a {view} view.")
    return {"char_id": char_id.strip(), "view": view, "side": side}


def _read_subject_keyframe(raw, shot_id, index, notes):
    where = f"{shot_id} keyframe {index}"
    if not isinstance(raw, dict):
        raise CameraError(f"SpatialDirector Render: {where} is not an object.")
    _extra_fields(raw, SUBJECT_KEYFRAME_FIELDS, where, notes)
    time_s = _number(raw.get("time_s"))
    distance = _number(raw.get("distance_m"))
    angle = _number(raw.get("vertical_angle_deg"))
    fov = _number(raw.get("fov_y_deg"))
    if time_s is None:
        raise CameraError(f"SpatialDirector Render: {where} needs a numeric time_s.")
    if distance is None or distance <= 0:
        raise CameraError(f"SpatialDirector Render: {where} needs a positive distance_m.")
    if angle is None or not -90 < angle < 90:
        raise CameraError(f"SpatialDirector Render: {where} needs vertical_angle_deg between -90 and 90.")
    if fov is None or not 0 < fov < 180:
        raise CameraError(f"SpatialDirector Render: {where} needs fov_y_deg between 0 and 180.")
    return SubjectKeyframe(time_s, distance, angle, fov, raw)


def _read_shot(raw, index, notes):
    if not isinstance(raw, dict):
        raise CameraError(f"SpatialDirector Render: camera shot {index} is not an object.")
    where = f"camera shot {index}"
    _extra_fields(raw, SHOT_FIELDS, where, notes)
    shot_id = raw.get("shot_id")
    if not (isinstance(shot_id, str) and shot_id.strip()):
        shot_id = f"shot_{index:02d}"
        notes.append(f"{where}: shot_id is missing; named {shot_id}.")
    start = _number(raw.get("start_s"))
    end = _number(raw.get("end_s"))
    if start is None or end is None:
        raise CameraError(f"SpatialDirector Render: {shot_id} needs numeric start_s and end_s.")
    if end <= start:
        raise CameraError(f"SpatialDirector Render: {shot_id} ends at {end:g} s, at or before its start {start:g} s.")
    mode = raw.get("mode")
    if mode is None:
        notes.append(f"{shot_id}: mode is missing; metric is used.")
        mode = "metric"
    elif mode not in SUPPORTED_MODES:
        notes.append(f"{shot_id}: mode '{mode}' is not supported; the shot is not evaluated.")
    if mode == "ots":
        for field in ("foreground_id", "target_id"):
            if not isinstance(raw.get(field), str) or not raw[field].strip():
                raise CameraError(f"SpatialDirector Render: {shot_id} needs {field} of a character in SCENE_JSON.")
        if raw["foreground_id"].strip() == raw["target_id"].strip():
            raise CameraError(f"SpatialDirector Render: {shot_id} needs two distinct characters.")
        for field, choices, default in (("side", ("auto", "left", "right"), "auto"),
                                        ("framing", ("medium", "medium_closeup", "closeup"), "medium_closeup"),
                                        ("movement", ("static", "slow_zoom_in", "slow_push_in"), "static")):
            if raw.get(field, default) not in choices:
                raise CameraError(f"SpatialDirector Render: {shot_id} {field} must be one of {', '.join(choices)}.")
        if "keyframes" in raw:
            raise CameraError(f"SpatialDirector Render: {shot_id} ots does not accept keyframes.")
        return CameraShot(str(shot_id), start, end, mode, [], None, raw)
    raw_keys = raw.get("keyframes")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise CameraError(f"SpatialDirector Render: {shot_id} has no keyframes.")
    if mode == "subject_relative":
        subject = _read_subject(raw.get("subject"), shot_id, notes)
        keyframes = [_read_subject_keyframe(key, shot_id, key_index, notes)
                     for key_index, key in enumerate(raw_keys, 1)]
    else:
        subject = None
        if raw.get("subject") is not None:
            notes.append(f"{shot_id}: subject is ignored in {mode} mode.")
        keyframes = [_read_keyframe(key, shot_id, key_index, notes)
                     for key_index, key in enumerate(raw_keys, 1)]
    times = [key.time_s for key in keyframes]
    if times != sorted(times):
        notes.append(f"{shot_id}: keyframes are out of order; sorted by time.")
        keyframes.sort(key=lambda key: key.time_s)
    unique = []
    for key in keyframes:
        if unique and abs(key.time_s - unique[-1].time_s) < 1e-9:
            notes.append(f"{shot_id}: duplicate keyframe at {key.time_s:g} s; the later one is ignored.")
            continue
        unique.append(key)
    if unique[0].time_s > start + 1e-9 or unique[-1].time_s < end - 1e-9:
        notes.append(f"{shot_id}: keyframes span {unique[0].time_s:g}-{unique[-1].time_s:g} s inside "
                     f"{start:g}-{end:g} s; the camera is held beyond them.")
    for key in unique:
        if key.time_s < start - 1e-9 or key.time_s > end + 1e-9:
            notes.append(f"{shot_id}: keyframe at {key.time_s:g} s is outside the shot; "
                         "it is used for interpolation only.")
    return CameraShot(str(shot_id), start, end, str(mode), unique, subject, raw)


def read_camera(text):
    """(camera, artistic prompt) for the storyboard result."""
    if not (text or "").strip():
        raise CameraError("SpatialDirector Render: storyboard_result is empty; connect the storyboarder's text.")
    prompt, body = split_camera(text)
    if not body:
        if CAMERA_OPEN in text and CAMERA_CLOSE not in text:
            raise CameraError("SpatialDirector Render: the [CAMERA JSON] block in storyboard_result is not closed "
                              "with [/CAMERA JSON].")
        raise CameraError("SpatialDirector Render: no [CAMERA JSON] ... [/CAMERA JSON] block in storyboard_result.")
    try:
        document = json.loads(body)
    except json.JSONDecodeError as error:
        raise CameraError(f"SpatialDirector Render: [CAMERA JSON] is not valid JSON "
                          f"(line {error.lineno}, column {error.colno}: {error.msg}).") from error
    if not isinstance(document, dict):
        raise CameraError("SpatialDirector Render: [CAMERA JSON] does not hold a JSON object.")
    notes = []
    _extra_fields(document, DOCUMENT_FIELDS, "camera", notes)
    schema = document.get("schema")
    if schema != CAMERA_SCHEMA:
        notes.append("camera schema is " + (str(schema) if schema else "missing") + ", expected " + CAMERA_SCHEMA + ".")
    duration_s = _number(document.get("duration_s"))
    if duration_s is None:
        notes.append("camera duration_s is missing or not a number.")
    aspect, aspect_text = _aspect(document.get("aspect_ratio"), notes)
    raw_shots = document.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise CameraError("SpatialDirector Render: [CAMERA JSON] has no shots.")
    shots = [_read_shot(raw, index, notes) for index, raw in enumerate(raw_shots, 1)]
    return Camera(document, schema, duration_s, aspect, aspect_text, shots, notes), prompt
