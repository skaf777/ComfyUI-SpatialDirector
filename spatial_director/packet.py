"""TAKE_PACKET parsing and the text SpatialDirector passes on.

The packet is the block SceneForge puts on the clipboard: the scene lock, the take prompt and the take
packet JSON. The metric staging inside it was already agreed in SceneForge, so this module only reads
`resolved_spatial_scene` and splits the packet; it never merges or re-resolves geometry.
"""

import json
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


def _character_line(item):
    return " | ".join([
        _text(item.get("char_id")),
        _text(item.get("name")),
        _text(item.get("picture")),
        "position " + _point(item.get("position")),
        "size " + _size(item.get("size")),
        "height_m " + _number(item.get("height_m")),
        "eye_height_m " + _number(item.get("eye_height_m")),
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
    if not walls:
        notes.append("walls: no wall primitives in the resolved scene.")
    if not openings:
        notes.append("openings: no opening primitives in the resolved scene.")
    if not objects:
        notes.append("objects: no object primitives in the resolved scene.")
    if not characters:
        notes.append("characters: none in the resolved scene.")

    unknown = _strings(scene.get("unknown_anchor_object_ids"))
    if unknown:
        notes.append("base height unknown: " + ", ".join(unknown) + ".")

    no_eye = _char_ids(characters, lambda item: item.get("eye_height_m") is None)
    if no_eye:
        notes.append("eye height not set: " + ", ".join(no_eye) + ".")
    no_picture = _char_ids(characters, lambda item: not item.get("picture"))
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
