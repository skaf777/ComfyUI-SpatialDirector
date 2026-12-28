"""The DEBUG_DATA payload of SpatialDirector Render and the reader of SpatialDirector Debug Map.

The payload carries the staging and the cameras that Render has already computed: the boxes of SCENE_JSON with
the character colours of the previs, every shot's keyframes before and after Smart Camera Placement, the camera
pose of every take frame and the placement status of each shot. Nothing is measured, corrected or interpolated
here; the interface only draws these values.
"""

import json
import math

from .camera import SUPPORTED_MODES
from .render import character_colors

DEBUG_SCHEMA = "spatialdirector.debug_map/1"

# Smart Camera Placement outcomes of one shot.
STATUS_OK = "ok"
STATUS_CORRECTED = "corrected"
STATUS_NO_PLACEMENT = "no_placement"
STATUS_NOT_CHECKED = "not_checked"
STATUS_NOT_EVALUATED = "not_evaluated"
STATUSES = (STATUS_OK, STATUS_CORRECTED, STATUS_NO_PLACEMENT, STATUS_NOT_CHECKED, STATUS_NOT_EVALUATED)


class DebugDataError(ValueError):
    """DEBUG_DATA is not the payload SpatialDirector Render wrote."""


def _point(values):
    return [round(float(value), 4) for value in values]


def _keyframes(keys):
    return [{"time_s": key.time_s,
             "position_m": _point(key.position_m),
             "look_at_m": _point(key.look_at_m),
             "fov_y_deg": round(key.fov_y_deg, 2)} for key in keys]


def _entity_entry(entity, color, open_scene=False):
    """One box of the staging exactly as the projection and the renderer read it."""
    entry = {
        "key": entity.key,
        "name": entity.name,
        "label": entity.label,
        "kind": entity.kind,
        "primitive": entity.primitive,
        "picture": entity.picture or None,
        "present": entity.present,
        "center": _point(entity.center),
        "half": _point(entity.half),
        "right": _point(entity.right),
        "forward": _point(entity.forward),
        "eye_height": round(entity.eye_height, 4),
    }
    if entity.is_character and (open_scene or entity.is_rigid):
        entry["subject_type"] = entity.subject_type
    if entity.is_rigid:
        entry.pop("eye_height", None)
        entry.update(orientation_deg=entity.orientation_deg, pitch_deg=entity.pitch_deg, roll_deg=entity.roll_deg)
    if color is not None and not entity.is_rigid:
        name, rgb = color
        base_y = entity.center[1] - entity.half[1]
        entry["color_name"] = name
        entry["rgb"] = [round(channel, 4) for channel in rgb]
        entry["eye_point"] = _point((entity.center[0], base_y + entity.eye_height, entity.center[2]))
    return entry


def _status(shot, record):
    if shot.mode not in SUPPORTED_MODES:
        return STATUS_NOT_EVALUATED
    return record.get("status", STATUS_NOT_CHECKED)


def _shot_entry(index, view, placement):
    shot = view["shot"]
    record = placement.get(shot.shot_id) or {}
    frame_count = len(view["frames"])
    evaluated = shot.mode in SUPPORTED_MODES
    status = _status(shot, record)
    authored = record.get("authored")
    return {
        "shot_id": shot.shot_id,
        "index": index,
        "start_s": shot.start_s,
        "end_s": shot.end_s,
        "mode": shot.mode,
        "status": status,
        "evaluated": evaluated,
        "frame_start": view["frames"][0]["frame_index"] if frame_count else None,
        "frame_end_exclusive": view["frames"][-1]["frame_index"] + 1 if frame_count else None,
        "subject": dict(shot.subject) if shot.subject else None,
        "authored_keyframes": _keyframes(authored if authored is not None else shot.keyframes) if evaluated else [],
        "actual_keyframes": _keyframes(shot.keyframes) if evaluated else [],
        "corrected": status == STATUS_CORRECTED,
        "placement_note": record.get("note"),
        "ots": ({key: record.get(key) for key in ("foreground_id", "target_id", "side", "actual_composition", "movement")}
                if shot.mode == "ots" else None),
    }


def _frame_slots(analysis, shot_index):
    """One entry per take frame: [shot index, x, y, z, look x, y, z, fov_y] or None in a gap."""
    slots = []
    for frame in analysis["frames"]:
        if frame["position"] is None:
            slots.append(None)
            continue
        slots.append([shot_index[frame["shot_id"]], *_point(frame["position"]),
                      *_point(frame["target"]), round(frame["fov_y_deg"], 2)])
    return slots


def _character_states(analysis):
    """Per-frame actual character positions and orientations, plus one trajectory per character."""
    states = []
    trajectories = {}
    for frame in analysis["frames"]:
        entries = {}
        for entity in frame.get("scene_entities", analysis["entities"]):
            if not entity.is_human or not entity.present:
                continue
            angle = math.degrees(math.atan2(entity.forward[0], entity.forward[2])) % 360.0
            entries[entity.key] = {"position_m": _point(entity.center),
                                   "orientation_deg": round(angle, 4)}
            trajectories.setdefault(entity.key, []).append(
                [round(frame["time_s"], 4), round(entity.center[0], 4), round(entity.center[2], 4)])
        states.append(entries)
    return states, trajectories


def debug_payload(analysis, scene_json):
    """The DEBUG_DATA document of one Render result."""
    entities = analysis["entities"]
    colors = character_colors(entities)
    shots = [_shot_entry(index, view, analysis["placement"])
             for index, view in enumerate(analysis["shots"], 1)]
    states, trajectories = _character_states(analysis)
    # A person carried by a moving object has no action of their own, yet moves.
    animated = analysis.get("animated_object_ids", [])
    acted = bool(analysis.get("character_motion") or animated)
    payload = {
        "schema": DEBUG_SCHEMA,
        "scene_schema": analysis["scene_schema"],
        "camera_schema": analysis["camera_schema"],
        "fps": analysis["fps"],
        "duration_s": analysis["duration_s"],
        "frame_count": analysis["frame_count"],
        "aspect_ratio": analysis["aspect"],
        "aspect_text": analysis["aspect_text"],
        "scene_json": scene_json or "",
        "entities": [_entity_entry(entity, colors.get(entity.key), analysis.get("scene", {}).get("scene_type") == "SPACE") for entity in entities],
        "shots": shots,
        "frames": _frame_slots(analysis, {entry["shot_id"]: entry["index"] for entry in shots}),
        "character_orientations": [{key: value["orientation_deg"] for key, value in frame.items()}
                                   for frame in states] if acted else [],
        "character_states": states if acted else [],
        "character_trajectories": trajectories if acted else {},
        "character_motion": analysis.get("character_motion", []),
    }
    if analysis.get("scene", {}).get("scene_type") in ("SPACE", "SURFACE"):
        payload["scene_type"] = analysis["scene"]["scene_type"]
        payload["projection"] = analysis["projection"]
    if animated or analysis.get("scene", {}).get("scene_type") in ("SPACE", "SURFACE"):
        payload["animated_object_ids"] = animated
        payload["object_states"] = [{entity.key: {"center_m": _point(entity.center),
                                    "yaw_deg": entity.orientation_deg,
                                    "pitch_deg": entity.pitch_deg, "roll_deg": entity.roll_deg}
                                   for entity in frame.get("scene_entities", analysis["entities"]) if entity.is_rigid and entity.present}
                                  for frame in analysis["frames"]]
    return payload


def debug_json(analysis, scene_json):
    return json.dumps(debug_payload(analysis, scene_json), ensure_ascii=False, separators=(",", ":"))


def read_debug_data(text):
    """The payload of a DEBUG_DATA string, or a DebugDataError naming what is wrong with it."""
    if not (text or "").strip():
        raise DebugDataError("SpatialDirector Debug Map: DEBUG_DATA is empty; connect SpatialDirector Render's "
                             "DEBUG_DATA.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise DebugDataError(f"SpatialDirector Debug Map: DEBUG_DATA is not valid JSON "
                             f"(line {error.lineno}, column {error.colno}: {error.msg}).") from error
    if not isinstance(payload, dict):
        raise DebugDataError("SpatialDirector Debug Map: DEBUG_DATA does not hold a JSON object.")
    schema = payload.get("schema")
    if schema != DEBUG_SCHEMA:
        raise DebugDataError(f"SpatialDirector Debug Map: DEBUG_DATA schema is {schema or 'missing'}, "
                             f"expected {DEBUG_SCHEMA}.")
    return payload
