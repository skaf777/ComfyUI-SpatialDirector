"""TAKE_PACKET parsing and the text SpatialDirector passes on.

The packet is the block SceneForge puts on the clipboard: the scene lock, the take prompt and the take
packet JSON. The metric staging inside it was already agreed in SceneForge, so this module only reads
`resolved_spatial_scene` and splits the packet; it never merges or re-resolves geometry.
"""

import json
import math
import re

PACKET_SCHEMA = "sceneforge.take_packet/1"
SCENE_SCHEMA = "sceneforge.resolved_spatial_scene/1"

SCENE_LOCK = "[SCENE LOCK]"
TAKE_PROMPT = "[TAKE PROMPT]"
JSON_OPEN = "[TAKE PACKET JSON]"
JSON_CLOSE = "[/TAKE PACKET JSON]"

AXES = ("x", "y", "z")


class PacketError(ValueError):
    """The pasted text is not a TAKE_PACKET that can be read."""


def _validate_scene_types(scene, scene_id):
    scene_type = scene.get("scene_type", "INTERIOR")
    if scene_type not in ("INTERIOR", "SPACE", "SURFACE"):
        raise PacketError(f"SpatialDirector Packet: scene {scene_id!r} has invalid scene_type {scene_type!r}.")
    characters = scene.get("characters", [])
    if not isinstance(characters, list):
        raise PacketError(f"SpatialDirector Packet: scene {scene_id!r} characters must be a list.")
    ids = set()
    for item in characters:
        if not isinstance(item, dict):
            raise PacketError(f"SpatialDirector Packet: scene {scene_id!r} characters must contain objects.")
        char_id = item.get("char_id")
        if not isinstance(char_id, str) or not char_id.strip():
            raise PacketError(f"SpatialDirector Packet: scene {scene_id!r} has an empty char_id.")
        if char_id in ids:
            raise PacketError(f"SpatialDirector Packet: scene {scene_id!r} has duplicate char_id {char_id!r}.")
        ids.add(char_id)
        subject_type = item.get("subject_type", "HUMAN")
        if subject_type not in ("HUMAN", "OBJECT"):
            raise PacketError(f"SpatialDirector Packet: scene {scene_id!r}, char_id {char_id!r}: invalid subject_type {subject_type!r}.")
        if subject_type != "OBJECT":
            continue
        for field in ("position", "size"):
            value = item.get(field)
            for axis in AXES:
                number = value.get(axis) if isinstance(value, dict) else None
                if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number) or (field == "size" and number <= 0):
                    raise PacketError(f"SpatialDirector Packet: scene {scene_id!r}, char_id {char_id!r}: invalid {field}.{axis} {number!r}.")
        for field in ("orientation_deg", "pitch_deg", "roll_deg", "base_y"):
            if field in item:
                number = item[field]
                if isinstance(number, bool) or not isinstance(number, (int, float)) or not math.isfinite(number):
                    raise PacketError(f"SpatialDirector Packet: scene {scene_id!r}, char_id {char_id!r}: invalid {field} {number!r}.")
        if "base_y" in item and abs(item["base_y"] - item["position"]["y"]) > 0.001:
            raise PacketError(f"SpatialDirector Packet: scene {scene_id!r}, char_id {char_id!r}: base_y disagrees with position.y.")
        if scene_type in ("SPACE", "SURFACE") and item.get("object_id"):
            geometry = scene.get("geometry") if isinstance(scene.get("geometry"), dict) else {}
            raw_objects = geometry.get("objects")
            matches = [obj for obj in raw_objects if isinstance(obj, dict) and obj.get("id") == item["object_id"]] if isinstance(raw_objects, list) else []
            if len(matches) > 1:
                raise PacketError(f"SpatialDirector Packet: char_id {char_id!r} has repeated geometry id {item['object_id']!r}.")
            if matches:
                other = matches[0]
                for field in ("position", "size"):
                    values = other.get(field)
                    if not isinstance(values, dict):
                        raise PacketError(f"SpatialDirector Packet: char_id {char_id!r} and geometry {item['object_id']!r} disagree on {field}.")
                    for axis in AXES:
                        value = values.get(axis)
                        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                            raise PacketError(f"SpatialDirector Packet: char_id {char_id!r} and geometry {item['object_id']!r} have invalid {field}.{axis}.")
                        expected = item[field][axis]
                        candidates = [expected]
                        if field == "position" and axis == "y":
                            candidates.append(expected + item["size"]["y"] / 2)
                        if not any(abs(value - candidate) <= .001 for candidate in candidates):
                            raise PacketError(f"SpatialDirector Packet: char_id {char_id!r} and geometry {item['object_id']!r} disagree on {field}.{axis}.")
                if "orientation_deg" in other:
                    value = other["orientation_deg"]
                    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or abs((value - item.get("orientation_deg", 0) + 180) % 360 - 180) > .01:
                        raise PacketError(f"SpatialDirector Packet: char_id {char_id!r} and geometry {item['object_id']!r} disagree on orientation_deg.")


# --- reading the pasted packet ---------------------------------------------------------------------------------------

def _marker(lines, marker, start=0):
    for index in range(start, len(lines)):
        if lines[index].strip() == marker:
            return index
    return -1


def _section(lines, start, end):
    body = lines[start + 1:end]
    while body and not body[0].strip():
        body.pop(0)
    while body and not body[-1].strip():
        body.pop()
    return "\n".join(body)


def split_packet(text):
    """(scene lock, take prompt, packet JSON text). A section SceneForge did not write comes back as ""."""
    lines = (text or "").splitlines()
    lock_at = _marker(lines, SCENE_LOCK)
    take_at = _marker(lines, TAKE_PROMPT, lock_at + 1 if lock_at >= 0 else 0)
    open_at = _marker(lines, JSON_OPEN, max(lock_at, take_at) + 1)
    close_at = _marker(lines, JSON_CLOSE, open_at + 1 if open_at >= 0 else 0)

    lock_end = take_at if take_at >= 0 else (open_at if open_at >= 0 else len(lines))
    lock = _section(lines, lock_at, lock_end) if 0 <= lock_at < lock_end else ""

    take_end = open_at if open_at >= 0 else len(lines)
    take = _section(lines, take_at, take_end) if 0 <= take_at < take_end else ""

    body = _section(lines, open_at, close_at) if 0 <= open_at < close_at else ""
    return lock, take, body


def parse_packet(text):
    """(packet, resolved scene, {"lock": ..., "take": ...}) for the pasted text."""
    if not (text or "").strip():
        raise PacketError("SpatialDirector Packet: take_packet is empty; paste the TAKE_PACKET copied from SceneForge.")
    lock, take, body = split_packet(text)
    if not body:
        raise PacketError("SpatialDirector Packet: no [TAKE PACKET JSON] ... [/TAKE PACKET JSON] block in the text; "
                          "copy the packet again with COPY TAKE PACKET in SceneForge.")
    try:
        packet = json.loads(body)
    except json.JSONDecodeError as error:
        raise PacketError(f"SpatialDirector Packet: [TAKE PACKET JSON] is not valid JSON "
                          f"(line {error.lineno}, column {error.colno}: {error.msg}).") from error
    if not isinstance(packet, dict):
        raise PacketError("SpatialDirector Packet: [TAKE PACKET JSON] does not hold a JSON object.")
    scene = packet.get("resolved_spatial_scene")
    if not isinstance(scene, dict):
        raise PacketError("SpatialDirector Packet: the packet has no resolved_spatial_scene object; "
                          "copy the packet again with COPY TAKE PACKET in SceneForge.")
    _validate_scene_types(scene, packet.get("scene_id", "?"))
    return packet, scene, {"lock": lock, "take": take}


# --- writing the halves out ------------------------------------------------------------------------------------------

def artistic_prompt(lock, take):
    """Scene lock and take prompt with their headers, and nothing of the machine JSON."""
    parts = []
    if lock:
        parts.append(f"{SCENE_LOCK}\n\n{lock}")
    if take:
        parts.append(f"{TAKE_PROMPT}\n\n{take}")
    return "\n\n".join(parts)


def resolved_scene_json(scene):
    return json.dumps(scene, ensure_ascii=False, indent=2)


_SPEECH_BLOCK = re.compile(
    r'SPEAKER:\s*<Picture\s+(?P<picture>\d+)>\s*[—–-]\s*(?P<name>.+?)\.\s*'
    r'DIALOGUE\s*\|\s*(?P<start>[\d.]+)\s*[–-]\s*(?P<end>[\d.]+)\s*s:\s*'
    r'["“](?P<text>[^"”]*)["”]'
    r'(?:\s*ADDRESSEE:\s*<Picture\s+(?P<addressee_picture>\d+)>\s*[—–-]\s*'
    r'(?P<addressee>.+?)\.)?',
    re.S | re.I)


def _speech_slug(name):
    return re.sub(r'[^a-z0-9]+', '_', (name or '').strip().lower()).strip('_') or 'speaker'


def speech_events(take):
    """Structured dialogue blocks already present in the take packet."""
    events = []
    for match in _SPEECH_BLOCK.finditer(take or ''):
        try:
            start = f'{float(match["start"]):.3f}'
            end = f'{float(match["end"]):.3f}'
        except ValueError:
            continue
        events.append({
            'event_id': f'speech_{len(events) + 1:02d}',
            'actor_id': _speech_slug(match['name']),
            'actor_name': match['name'].strip(),
            'picture': int(match['picture']),
            'language': '<language>',
            'start_s': '<adapted_start_s>',
            'end_s': '<adapted_end_s>',
            'original_start_s': start,
            'original_end_s': end,
            'text': match['text'],
            'addressee': (match['addressee'] or '').strip(),
        })
    return events


def speech_contract(take):
    """A machine-readable speech handoff for the adapted-storyboard stage."""
    events = speech_events(take)
    payload = {'schema': 'spatialdirector.speech/1',
               'source': 'take_packet', 'events': events}
    return '\n'.join([
        '[SPEECH EVENTS CONTRACT]',
        'The adapted storyboard must include exactly one [SPEECH EVENTS] JSON block '
        'after [TAKE PROMPT] and before [CAMERA JSON].',
        'Copy event_id, actor_id, actor_name, picture and the exact text. '
        'Set language to the spoken language.',
        'Set start_s and end_s to the adapted edit in decimal seconds. The '
        'original_start_s/original_end_s below are the take-packet source only and '
        'must not be copied as the adapted timing.',
        'If there is no dialogue, output "events": [].',
        json.dumps(payload, ensure_ascii=False, indent=2),
        '[/SPEECH EVENTS CONTRACT]',
    ])


def storyboard_input(prompt, brief, take=""):
    """The artistic prompt, the spatial brief and the speech handoff."""
    base = f"{prompt}\n\n[SPATIAL BRIEF]\n\n{brief}\n[/SPATIAL BRIEF]"
    if "\nscene_type: SPACE\n" in brief or "\nscene_type: SURFACE\n" in brief:
        base += ("\n\n[OPEN SCENE GUIDANCE]\n"
                 "Use each supplied char_id. OBJECT is a rigid body: frame its centre and do not assign "
                 "speech, face, gait, human speed limits or a camera wearer. SPACE uses world coordinates; SURFACE uses Y=0. "
                 "Use metric for a fixed world camera or subject_relative for a subject's centre. "
                 "Keep static objects stationary. For scripted rigid motion write object_tracks at the root "
                 "of CAMERA JSON, using the real char_id and starting pose. Example: "
                 '[{"char_id":"ship01","keyframes":[{"time_s":0,"center_m":[0,10,-40],'
                 '"yaw_deg":0,"pitch_deg":0,"roll_deg":0},{"time_s":2,"center_m":[0,10,-5],'
                 '"yaw_deg":0,"pitch_deg":0,"roll_deg":0}]}]. '
                 "Times are absolute seconds; use character_actions only for HUMAN. No extra subjects.\n"
                 "[/OPEN SCENE GUIDANCE]")
    return base if not take else base + '\n\n' + speech_contract(take)


def packet_duration(packet):
    value = packet.get("duration_s")
    if isinstance(value, bool):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


# --- values as brief text --------------------------------------------------------------------------------------------

def _text(value):
    return value if isinstance(value, str) and value else "n/a"


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "n/a"
    return str(value)


def _flag(value):
    return "n/a" if not isinstance(value, bool) else ("true" if value else "false")


def _point(value):
    if not isinstance(value, dict):
        return "n/a"
    return "(" + ", ".join(_number(value.get(axis)) for axis in AXES) + ")"


def _size(value):
    if not isinstance(value, dict):
        return "n/a"
    return " x ".join(_number(value.get(axis)) for axis in AXES)


def _dict(value):
    return value if isinstance(value, dict) else {}


def _items(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _strings(value):
    return [str(item) for item in value] if isinstance(value, list) else []


def _geometry(scene):
    geometry = _dict(scene.get("geometry"))
    return _items(geometry.get("walls")), _items(geometry.get("openings")), _items(geometry.get("objects"))


def _placement_line(item):
    line = " | ".join([
        _text(item.get("id")),
        _text(item.get("name")),
        _text(item.get("primitive_type")),
        "position " + _point(item.get("position")),
        "size " + _size(item.get("size")),
        "base_y " + _number(item.get("base_y")),
        "top_y " + _number(item.get("top_y")),
        "orientation_deg " + _number(item.get("orientation_deg")),
    ])
    if "wall_id" in item:
        line += " | wall_id " + _text(item.get("wall_id"))
    return line


def eye_above_base(item):
    """Eye line of a character in metres above the base of its body box, or None.

    eye_height_m is measured from the level the character stands or sits on in the take.
    A seated body box starts above that level, so the value is re-based onto the box;
    position.y + this value is then the eye level for every posture.
    """
    def real(value):
        return None if isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)
    eye = real(item.get("eye_height_m"))
    base = real(_dict(item.get("position")).get("y"))
    height = real(_dict(item.get("size")).get("y"))
    if eye is None or eye <= 0 or base is None or height is None or height <= 0:
        return eye
    sync = _dict(item.get("sync"))
    ground = next((value for value in (real(_dict(sync.get(name)).get("y"))
                                       for name in ("storyboard_take_start", "storyboard_initial"))
                   if value is not None), None)
    if ground is not None and abs(ground - base) > 1e-6:
        rebased = ground + eye - base
        if 0.5 * height <= rebased <= height:
            eye = rebased
    if eye > height:
        eye = 0.92 * height
    return round(eye, 4)


def _character_line(item):
    if item.get("subject_type", "HUMAN") == "OBJECT":
        position, size = item["position"], item["size"]
        center = {"x": position["x"], "y": position["y"] + size["y"] / 2, "z": position["z"]}
        return " | ".join([_text(item.get("char_id")), _text(item.get("name")), "OBJECT",
                           _text(item.get("picture")), "size " + _size(size), "center " + _point(center),
                           "orientation_deg " + _number(item.get("orientation_deg", 0)),
                           "present_in_take " + _flag(item.get("present_in_take"))])
    return " | ".join([
        _text(item.get("char_id")),
        _text(item.get("name")),
        _text(item.get("picture")),
        "position " + _point(item.get("position")),
        "size " + _size(item.get("size")),
        "height_m " + _number(item.get("height_m")),
        "eye_height_m " + _number(eye_above_base(item)),
        "posture " + _text(item.get("posture")),
        "orientation_deg " + _number(item.get("orientation_deg")),
        "present_in_take " + _flag(item.get("present_in_take")),
        "moves_during_take " + _flag(item.get("moves_during_take")),
    ])


def _state(value):
    if not isinstance(value, dict):
        return "n/a"
    return _point(value.get("position")) + " orientation_deg " + _number(value.get("orientation_deg"))


def _movement_line(item):
    return " | ".join([
        _text(item.get("char_id")),
        "moved_position " + _flag(item.get("moved_position")),
        "turned " + _flag(item.get("turned")),
        "start " + _state(item.get("state_start_resolved")),
        "end " + _state(item.get("state_end_resolved")),
        "resolution " + _text(item.get("resolution")),
    ])


def _rows(items, render):
    return [render(item) for item in items] or ["(none)"]


def spatial_brief(packet, scene):
    """The agreed geometry as compact text for the storyboarder. Every value comes from the packet."""
    coordinate = _dict(scene.get("coordinate_system"))
    axes = _dict(coordinate.get("axes"))
    walls, openings, objects = _geometry(scene)
    characters = _items(scene.get("characters"))
    movements = _items(scene.get("movement_in_take"))
    lines = [
        "SPATIAL BRIEF",
        "schema: " + _text(scene.get("schema")),
        "take: " + " / ".join(_text(packet.get(key)) for key in ("project_id", "scene_id", "shot_id", "take_id")),
        "duration_s: " + _number(packet.get("duration_s")),
        "state_reference: " + _text(scene.get("state_reference")),
        "units: " + _text(coordinate.get("units")),
        "axes: x = " + _text(axes.get("x")) + "; y = " + _text(axes.get("y")) + "; z = " + _text(axes.get("z")),
        "y_origin: " + _text(coordinate.get("y_origin")),
        "position_semantics: " + _text(coordinate.get("position_semantics")),
        "facing: " + _text(coordinate.get("facing")),
        f"counts: walls {len(walls)}, openings {len(openings)}, objects {len(objects)}, "
        f"characters {len(characters)}, movement_in_take {len(movements)}",
        "",
        f"WALLS ({len(walls)})",
        *_rows(walls, _placement_line),
        "",
        f"OPENINGS ({len(openings)})",
        *_rows(openings, _placement_line),
        "",
        f"OBJECTS ({len(objects)})",
        *_rows(objects, _placement_line),
        "",
        f"CHARACTERS ({len(characters)})",
        *_rows(characters, _character_line),
        "",
        f"MOVEMENT IN TAKE ({len(movements)})",
        *_rows(movements, _movement_line),
    ]
    if scene.get('scene_type') == 'SPACE':
        if not walls:
            wall_header = lines.index('WALLS (0)')
            del lines[wall_header:wall_header + 2]
            for i, line in enumerate(lines):
                if line.startswith('counts:'):
                    lines[i] = (f'counts: openings {len(openings)}, objects {len(objects)}, '
                                f'subjects {len(characters)}, movement_in_take {len(movements)}')
                    break
        lines = [('y_origin: world Y=0' if line.startswith('y_origin:') else line) for line in lines]
    if scene.get("scene_type") in ("SPACE", "SURFACE") or any(item.get("subject_type") == "OBJECT" for item in characters):
        lines[lines.index(f'CHARACTERS ({len(characters)})')] = f'SUBJECTS ({len(characters)})' 
        humans = sum(item.get("subject_type", "HUMAN") == "HUMAN" for item in characters)
        lines[2:2] = ["scene_type: " + scene.get("scene_type", "INTERIOR"),
                      f"subjects: HUMAN {humans}, OBJECT {len(characters) - humans}"]
    placeholders = _items(_dict(scene.get("geometry")).get("placeholders"))
    if placeholders:
        lines.extend(["", f"PLACEHOLDERS ({len(placeholders)})"])
        lines.extend(_placement_line(item) + " | description " + _text(item.get("description"))
                     + " | non-obstacle; position.y is centre" for item in placeholders)
    return "\n".join(lines)


# --- diagnostics -----------------------------------------------------------------------------------------------------

def _frame_check(frame):
    if not frame:
        return "n/a"
    return " ".join([
        "verified=" + _flag(frame.get("verified")),
        "units=" + _flag(frame.get("units_match")),
        "facing=" + _flag(frame.get("facing_convention_match")),
        "vertical_axis=" + _flag(frame.get("vertical_axis_match")),
        "numeric_anchors=" + _number(frame.get("numeric_anchors")),
        "x_samples=" + _number(frame.get("x_axis_samples")),
        "z_samples=" + _number(frame.get("z_axis_samples")),
    ])


def _pictures(characters):
    if not characters:
        return "n/a"
    return ", ".join(_text(item.get("picture")) + " " + _text(item.get("name")) for item in characters)


def _char_ids(characters, keep):
    return [str(item.get("char_id") or item.get("name") or "?") for item in characters if keep(item)]


def staging_notes(packet, scene):
    """What the packet itself lacks. Field values only, no reading of the scene."""
    notes = []
    if packet.get("schema") != PACKET_SCHEMA:
        notes.append("take_packet schema is " + _text(packet.get("schema")) + ", expected " + PACKET_SCHEMA + ".")
    if scene.get("schema") != SCENE_SCHEMA:
        notes.append("resolved scene schema is " + _text(scene.get("schema")) + ", expected " + SCENE_SCHEMA + ".")
    if packet_duration(packet) <= 0:
        notes.append("duration_s is missing or not positive; DURATION is 0.0.")

    walls, openings, objects = _geometry(scene)
    characters = _items(scene.get("characters"))
    movements = _items(scene.get("movement_in_take"))
    if not walls and scene.get("scene_type", "INTERIOR") == "INTERIOR":
        notes.append("walls: no wall primitives in the resolved scene.")
    if not openings and scene.get('scene_type', 'INTERIOR') == 'INTERIOR':
        notes.append("openings: no opening primitives in the resolved scene.")
    if not objects:
        notes.append("objects: no object primitives in the resolved scene.")
    if not characters:
        notes.append("characters: none in the resolved scene.")

    unknown = _strings(scene.get("unknown_anchor_object_ids"))
    if unknown:
        notes.append("base height unknown: " + ", ".join(unknown) + ".")

    no_eye = _char_ids(characters, lambda item: item.get("subject_type", "HUMAN") == "HUMAN" and item.get("eye_height_m") is None)
    if no_eye:
        notes.append("eye height not set: " + ", ".join(no_eye) + ".")
    no_picture = _char_ids(characters, lambda item: item.get("subject_type", "HUMAN") == "HUMAN" and not item.get("picture"))
    if no_picture:
        notes.append("picture binding missing: " + ", ".join(no_picture) + ".")
    absent = _char_ids(characters, lambda item: item.get("present_in_take") is False)
    if absent:
        notes.append("not present in the take: " + ", ".join(absent) + ".")

    with_movement = {str(item.get("char_id")) for item in movements}
    flagged = _char_ids(characters, lambda item: item.get("moves_during_take") is True
                        and str(item.get("char_id")) not in with_movement)
    if flagged:
        notes.append("moves_during_take is set with no movement_in_take entry: " + ", ".join(flagged) + ".")
    unresolved = [str(item.get("char_id") or "?") for item in movements if not item.get("state_end_resolved")]
    if unresolved:
        notes.append("movement end position unresolved: " + ", ".join(unresolved) + ".")
    return notes


def diagnostics(packet, scene, sections):
    """Technical state of the packet: identifiers, frame check, SceneForge limitations, staging gaps."""
    walls, openings, objects = _geometry(scene)
    characters = _items(scene.get("characters"))
    movements = _items(scene.get("movement_in_take"))
    limitations = scene.get("limitations") if isinstance(scene.get("limitations"), list) else []
    notes = staging_notes(packet, scene)
    present = sum(1 for item in characters if item.get("present_in_take") is True)
    moving = sum(1 for item in characters if item.get("moves_during_take") is True)
    lock_state = f"{len(sections['lock'])} chars" if sections["lock"] else "missing"
    take_state = f"{len(sections['take'])} chars" if sections["take"] else "missing"
    limitation_lines = [f"- {item}" for item in limitations] or ["none"]
    note_lines = [f"- {item}" for item in notes] or ["none"]
    lines = [
        "SPATIALDIRECTOR PACKET DIAGNOSTICS",
        "take_packet_schema: " + _text(packet.get("schema")),
        "project_id: " + _text(packet.get("project_id")),
        "scene_id: " + _text(packet.get("scene_id")),
        "shot_id: " + _text(packet.get("shot_id")),
        "take_id: " + _text(packet.get("take_id")),
        "duration_s: " + _number(packet.get("duration_s")),
        "blocking_map_revision: " + _number(packet.get("blocking_map_revision")),
        f"prompt: scene_lock {lock_state}; take_prompt {take_state}",
        "",
        "resolved_schema: " + _text(scene.get("schema")),
        "state_reference: " + _text(scene.get("state_reference")),
        "frame_check: " + _frame_check(scene.get("frame_check")),
        f"geometry: walls {len(walls)}, openings {len(openings)}, objects {len(objects)}",
        f"characters: {len(characters)} total, {present} present, {moving} moving",
        "pictures: " + _pictures(characters),
        f"movement_in_take: {len(movements)}",
        "",
        f"LIMITATIONS ({len(limitations)})",
        *limitation_lines,
        "",
        f"STAGING NOTES ({len(notes)})",
        *note_lines,
    ]
    return "\n".join(lines)
