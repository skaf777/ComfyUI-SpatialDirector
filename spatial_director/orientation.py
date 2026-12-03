"""Camera-relative orientation of characters and the objects around them.

A signed horizontal view angle puts the camera on the character's anatomical left or right, which the unsigned
view angle in the rendered composition cannot do. Every value is read from the metric scene and from the
camera that was actually rendered, that is the keyframes after Smart Camera projected at each frame time.
Only body orientation is used; the previs models no head turn, gaze or expression.
"""

import math

from .projection import CameraPose, _band, _length, _sub, _to_camera
from .rendered_composition import _quoted, _time

FRONTAL_LIMIT = 22.5
THREE_QUARTER_LIMIT = 67.5
PROFILE_LIMIT = 112.5
REAR_LIMIT = 157.5
# The longitudinal axis reads as toward or away from the camera inside the frontal and rear view cones.
AXIS_LIMIT = FRONTAL_LIMIT
SIDE_MARGIN_M = 0.20
CAMERA_LATERAL_M = 0.05
SCREEN_EPSILON = 0.01
ANGLE_STEP_DEG = 5.0
DEPTH_STEP_M = 0.5
SCREEN_SECTORS = ("right", "lower-right", "below", "lower-left",
                  "left", "upper-left", "above", "upper-right")

METHOD = ("Method: body orientation only, from SCENE_JSON and the camera that was rendered; the previs models "
          "no head turn, gaze or expression. Signed angles and character-local left/right use the character's "
          "anatomical axes, + degrees placing the camera on the anatomical left. Every wall, opening and object "
          "is related to each character visible in the shot; its own visibility and camera placement is listed "
          "once under SCENE OBJECTS. Changes are reported at "
          f"{ANGLE_STEP_DEG:g} deg, {DEPTH_STEP_M:g} m and 45-degree screen-direction steps.")

METHOD_NO_OCCLUSION = ("Method: body orientation only, from SCENE_JSON and the camera that was rendered; the previs "
                       "models no head turn, gaze or expression. Signed angles and character-local left/right use "
                       "the character's anatomical axes, + degrees placing the camera on the anatomical left. "
                       "Every object whose projected bounds intersect the camera frame is related to each "
                       "character visible in the shot; its camera placement is listed once under SCENE OBJECTS. "
                       "Object occlusion, visible-pixel counts and occluders are not evaluated. Changes are "
                       f"reported at {ANGLE_STEP_DEG:g} deg, {DEPTH_STEP_M:g} m and 45-degree screen-direction steps.")

SIDES = ("front", "left", "right", "rear")
VIEW_TYPES = ("frontal", "front three-quarter", "profile", "rear three-quarter", "rear")
BODY_DIRECTIONS = ("screen-left", "screen-right", "toward camera", "away from camera")

_BODY_PHRASES = {"screen-left": "toward screen-left", "screen-right": "toward screen-right",
                 "toward camera": "toward the camera", "away from camera": "away from the camera"}


# --- character orientation -------------------------------------------------------------------------------------------

def _rounded(value, digits=3):
    return round(value, digits) + 0.0


def _eye(entity):
    return (entity.center[0], entity.center[1] - entity.half[1] + entity.eye_height, entity.center[2])


def _horizontal(pose):
    length = math.hypot(pose.forward[0], pose.forward[2])
    if length < 1e-6:
        return pose.forward[0], pose.forward[2]
    return pose.forward[0] / length, pose.forward[2] / length


def signed_view_angle(pose, entity):
    """Horizontal angle from the character's facing direction to the camera, + on the anatomical left."""
    eye = _eye(entity)
    dx, dz = pose.position[0] - eye[0], pose.position[2] - eye[2]
    if math.hypot(dx, dz) < 1e-6:
        return 0.0
    lateral = dx * entity.right[0] + dz * entity.right[2]
    facing = dx * entity.forward[0] + dz * entity.forward[2]
    return math.degrees(math.atan2(lateral, facing))


def view_type(angle_deg):
    magnitude = abs(angle_deg)
    if magnitude < FRONTAL_LIMIT:
        return "frontal"
    if magnitude < THREE_QUARTER_LIMIT:
        return "front three-quarter"
    if magnitude < PROFILE_LIMIT:
        return "profile"
    if magnitude < REAR_LIMIT:
        return "rear three-quarter"
    return "rear"


def anatomical_side(angle_deg):
    magnitude = abs(angle_deg)
    if magnitude < FRONTAL_LIMIT:
        return "front"
    if magnitude < PROFILE_LIMIT:
        return "left" if angle_deg > 0 else "right"
    return "rear"


def body_direction(pose, entity):
    """(screen direction of the longitudinal axis, signed angle from the camera's view direction)."""
    lateral = entity.forward[0] * pose.right[0] + entity.forward[2] * pose.right[2]
    forward_x, forward_z = _horizontal(pose)
    depth = entity.forward[0] * forward_x + entity.forward[2] * forward_z
    angle = math.degrees(math.atan2(lateral, depth))
    if abs(angle) <= AXIS_LIMIT:
        return "away from camera", angle
    if abs(angle) >= 180.0 - AXIS_LIMIT:
        return "toward camera", angle
    return ("screen-right" if angle > 0 else "screen-left"), angle


def _orientation(pose, entity):
    eye = _eye(entity)
    angle = signed_view_angle(pose, entity)
    direction, axis_angle = body_direction(pose, entity)
    distance = _length(_sub(pose.position, eye))
    return {
        "signed_view_angle_deg": _rounded(angle, 4),
        "anatomical_side": anatomical_side(angle),
        "view_type": view_type(angle),
        "body_screen_direction": direction,
        "body_axis_angle_deg": _rounded(axis_angle, 4),
        "camera_distance_m": _rounded(distance),
        "camera_rise_m": _rounded(pose.position[1] - eye[1]),
    }


# --- relations around a character ------------------------------------------------------------------------------------

def _clipped_edges(box):
    edges = []
    if box[0] < 0.0:
        edges.append("left")
    if box[2] > 1.0:
        edges.append("right")
    if box[1] < 0.0:
        edges.append("top")
    if box[3] > 1.0:
        edges.append("bottom")
    return edges


def _exit_direction(box):
    center_x = (box[0] + box[2]) / 2
    center_y = (box[1] + box[3]) / 2
    vertical = "upper" if center_y < 0.0 else "lower" if center_y > 1.0 else ""
    horizontal = "left" if center_x < 0.0 else "right" if center_x > 1.0 else ""
    return "-".join(part for part in (vertical, horizontal) if part)


def _screen_center(record):
    if record["state"] in ("behind", "near_clip") or "bbox" not in record:
        return None
    box = record["bbox"]
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _link(character, character_record, entity, record):
    """One object in the character's anatomical frame and on screen, or None screen when not projectable."""
    offset = _sub(entity.center, character.center)
    forward_m = offset[0] * character.forward[0] + offset[2] * character.forward[2]
    left_m = offset[0] * character.right[0] + offset[2] * character.right[2]
    behind = record["state"] in ("behind", "near_clip")
    screen = None
    if not behind:
        entity_screen = _screen_center(record)
        character_screen = _screen_center(character_record)
        if entity_screen is not None and character_screen is not None:
            screen = (round(entity_screen[0] - character_screen[0], 4),
                      round(entity_screen[1] - character_screen[1], 4))
    return {
        "screen": screen,
        "visibility": record["state"],
        "character_depth": ("front" if forward_m > SIDE_MARGIN_M else
                            "behind" if forward_m < -SIDE_MARGIN_M else "level"),
        "character_side": ("left" if left_m > SIDE_MARGIN_M else
                           "right" if left_m < -SIDE_MARGIN_M else "level"),
        "character_left_m": _rounded(left_m),
        "character_forward_m": _rounded(forward_m),
        "character_distance_m": _rounded(math.hypot(offset[0], offset[2])),
    }


def _object_state(pose, entity, record, report_object_occlusion=True):
    """Visibility, camera placement and frame exit of one object, independent of any character."""
    view = _to_camera(pose, entity.center)
    # A box around the camera has no centre depth; project_entity then reports its nearest visible depth.
    depth = record.get("depth", view[2])
    visibility = record["state"]
    if not report_object_occlusion and visibility in ("visible", "occluded"):
        visibility = "in_frame"
    behind = record["state"] in ("behind", "near_clip")
    return {
        "visibility": visibility,
        "camera_depth_m": _rounded(depth),
        "camera_lateral_m": _rounded(view[0]),
        "camera_band": _band(depth),
        "exit_direction": _exit_direction(record["bbox"]) if record["state"] == "outside" and "bbox" in record else "",
        "clipped_edges": _clipped_edges(record["bbox"]) if "bbox" in record and not behind else [],
    }


def screen_sector(screen):
    if screen is None:
        return None
    dx, dy = screen
    if abs(dx) < SCREEN_EPSILON and abs(dy) < SCREEN_EPSILON:
        return "same"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    return SCREEN_SECTORS[int((angle + 22.5) // 45) % 8]


def _link_signature(link):
    return (link["visibility"], link.get("not_visible", False), screen_sector(link["screen"]), link["character_depth"], link["character_side"],
            round(link["character_distance_m"] / DEPTH_STEP_M))


def _object_signature(state):
    return (state["visibility"], state["exit_direction"], tuple(state["clipped_edges"]),
            state["camera_band"], round(state["camera_depth_m"] / DEPTH_STEP_M),
            round(state["camera_lateral_m"] / DEPTH_STEP_M))


def _camera_signature(orientation):
    return (orientation["anatomical_side"], orientation["view_type"],
            round(orientation["signed_view_angle_deg"] / ANGLE_STEP_DEG),
            round(orientation["camera_distance_m"] / DEPTH_STEP_M),
            round(orientation["camera_rise_m"] / DEPTH_STEP_M))


def _body_signature(orientation):
    return (orientation["body_screen_direction"],
            round(orientation["body_axis_angle_deg"] / ANGLE_STEP_DEG))


def _pose(frame, cache):
    key = (frame["position"], frame["target"], frame["fov_y_deg"])
    if key not in cache:
        cache[key] = CameraPose(*key)
    return cache[key]


def orientation_records(view, entities, timeline, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
    """Per present character: orientation and links to every object at the first visible frame, then every change.

    Orientation and links are reported only while the character is visible in the shot, using the visibility
    already evaluated for every frame. An object's own visibility and camera placement is reported once per
    shot by object_records, so a visible group does not repeat it under each character.
    """
    frames = view["frames"]
    characters = [entity for entity in entities if entity.is_character and entity.present]
    targets = [entity for entity in entities if not entity.is_character]
    cache = {}
    records = []
    for character in characters:
        seen = sum(character.key in values for values, _, _ in timeline)
        entries = []
        if seen:
            previous_camera = previous_body = None
            previous_links = {}
            for frame, (values, _, _) in zip(frames, timeline):
                character_record = dict(frame["entities"][character.key])
                if character.key in values and "bounds" in values[character.key]:
                    character_record["bbox"] = values[character.key]["bounds"]
                if character.key not in values:
                    previous_camera = previous_body = None
                    previous_links = {}
                    continue
                pose = _pose(frame, cache)
                actual = next((e for e in frame.get("scene_entities", entities) if e.key == character.key), character)
                orientation = _orientation(pose, actual)
                frame_targets = [entity for entity in targets
                                 if full_spatial_context or (frame["entities"][entity.key]["state"] in ("visible", "occluded")
                                 and "bbox" in frame["entities"][entity.key])]
                current_targets = {e.key: e for e in frame.get("scene_entities", entities)}
                links = {entity.key: _link(actual, character_record, current_targets.get(entity.key, entity),
                                           {**frame["entities"][entity.key],
                                            **({"bbox": values[entity.key]["bounds"]}
                                               if entity.key in values and "bounds" in values[entity.key] else {})})
                         for entity in frame_targets}
                if report_object_occlusion or strict_visibility:
                    for entity in frame_targets:
                        if entity.kind not in ("opening", "placeholder") and (
                                entity.key not in values
                                or values[entity.key].get("visibility") == "fully_occluded"):
                            links[entity.key]["not_visible"] = True
                camera_signature = _camera_signature(orientation)
                body_signature = _body_signature(orientation)
                changed_links = [key for key, link in links.items()
                                 if previous_links.get(key) != _link_signature(link)]
                if previous_camera is None or (camera_signature != previous_camera or
                                               body_signature != previous_body or changed_links):
                    entries.append({"frame": frame, "orientation": orientation, "links": links,
                                    "camera_changed": previous_camera is None or camera_signature != previous_camera,
                                    "body_changed": previous_body is None or body_signature != previous_body,
                                    "links_changed": changed_links})
                previous_camera, previous_body = camera_signature, body_signature
                previous_links = {key: _link_signature(link) for key, link in links.items()}
        records.append({"entity": character, "visible_frames": seen, "frames": len(frames), "entries": entries})
    return records


def object_records(view, entities, timeline, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
    """Per non-character entity: camera placement at the first in-frame occurrence, then every change."""
    frames = view["frames"]
    cache = {}
    records = []
    for entity in entities:
        if entity.is_character:
            continue
        entries = []
        previous = None
        for frame, (values, _, _) in zip(frames, timeline):
            record = frame["entities"][entity.key]
            if not full_spatial_context and entity.kind not in ("opening", "placeholder"):
                if record["state"] not in ("visible", "occluded") or "bbox" not in record:
                    previous = None
                    continue
            pose = _pose(frame, cache)
            actual = next((e for e in frame.get("scene_entities", entities) if e.key == entity.key), entity)
            state = _object_state(pose, actual, record, report_object_occlusion)
            if strict_visibility and not report_object_occlusion and record['state'] in ('visible', 'occluded') and entity.kind not in ('opening', 'placeholder') and entity.key not in values:
                state['visibility'] = 'not_visible'
            if report_object_occlusion and record["state"] in ("visible", "occluded") and entity.kind not in ("opening", "placeholder"):
                if entity.key in values:
                    state["visibility"] = ("occluded"
                                           if values[entity.key].get("visibility") == "fully_occluded"
                                           else "visible")
                else:
                    state["visibility"] = "occluded"
            signature = _object_signature(state)
            if previous is None or signature != previous:
                entries.append({"frame": frame, "state": state})
            previous = signature
        records.append({"entity": entity, "entries": entries})
    return records


# --- text ------------------------------------------------------------------------------------------------------------

def _label(entity):
    return _quoted(entity.name) + " [" + _quoted(entity.key) + "]"


def _camera_line(orientation):
    side = orientation["anatomical_side"]
    if side == "front":
        view = "Camera views the front"
    elif side == "rear":
        view = "Camera views the rear"
    else:
        view = "Camera views the anatomical " + side + " side"
    rise = orientation["camera_rise_m"]
    if abs(rise) < 0.005:
        height = "level with the eye"
    else:
        height = f"{abs(rise):.2f} m {'above' if rise > 0 else 'below'} the eye"
    magnitude = abs(orientation["signed_view_angle_deg"])
    if magnitude < 1.0:
        label = "frontal view"
    elif magnitude > 179.0:
        label = "rear view"
    else:
        label = f"{magnitude:.0f}-degree {orientation['view_type']} view"
    return (f"{view}; signed horizontal view angle {orientation['signed_view_angle_deg']:.1f} deg from the "
            f"character facing; {label}; the camera is {orientation['camera_distance_m']:.2f} m from "
            f"the eye, {height}.")


def _body_line(orientation):
    return (f"The body faces {_BODY_PHRASES[orientation['body_screen_direction']]}; the body axis is "
            f"{abs(orientation['body_axis_angle_deg']):.1f} deg from the camera's view direction.")


def _screen_phrase(character_label, link):
    if link["screen"] is None:
        reason = {"near_clip": "at the near clip", "behind": "behind the camera",
                  "outside": "outside the frame"}.get(link["visibility"], "not projected")
        return "no screen position, " + reason
    dx, dy = link["screen"]
    horizontal = "" if abs(dx) < SCREEN_EPSILON else ("screen-right" if dx > 0 else "screen-left")
    vertical = "" if abs(dy) < SCREEN_EPSILON else ("below" if dy > 0 else "above")
    if horizontal and vertical:
        return f"to the {horizontal} of and {vertical} {character_label}"
    if horizontal:
        return f"to the {horizontal} of {character_label}"
    if vertical:
        return f"{vertical} {character_label} on screen"
    return f"at the same screen position as {character_label}"


def _character_phrase(link):
    parts = []
    if link["character_depth"] != "level":
        parts.append("in front of" if link["character_depth"] == "front" else "behind")
    if link["character_side"] != "level":
        parts.append("to the anatomical left of" if link["character_side"] == "left"
                     else "to the anatomical right of")
    phrase = " and ".join(parts) + " the character" if parts else "level with the character"
    return (f"object centre {phrase} (anatomical left {link['character_left_m']:.2f} m, forward "
            f"{link['character_forward_m']:.2f} m, {link['character_distance_m']:.2f} m away)")


def _camera_phrase(state):
    phrase = f"{state['camera_band']}, centre {state['camera_depth_m']:.2f} m in front of the camera"
    if abs(state["camera_lateral_m"]) >= CAMERA_LATERAL_M:
        phrase += (f", {abs(state['camera_lateral_m']):.2f} m to the camera's "
                   f"{'right' if state['camera_lateral_m'] > 0 else 'left'}")
    return phrase


def _edges_phrase(edges):
    return " and ".join(edges) + " edge" + ("s" if len(edges) > 1 else "")


def _object_line(entity, state, report_object_occlusion=True):
    visibility = state["visibility"]
    if not report_object_occlusion:
        if visibility == 'not_visible':
            return f"{_label(entity)}: not visible; projected in frame; {_camera_phrase(state)}."
        if visibility == "in_frame":
            return f"{_label(entity)}: in frame; {_camera_phrase(state)}."
        if visibility == "behind":
            return f"{_label(entity)}: outside the camera view, {abs(state['camera_depth_m']):.2f} m behind the camera."
        if visibility == "near_clip":
            return f"{_label(entity)}: outside the camera view, at the near clip."
        text = "outside the camera view"
        if state["exit_direction"]:
            text += " toward the " + state["exit_direction"]
        return f"{_label(entity)}: {text}; {_camera_phrase(state)}."
    if visibility == "behind":
        return f"{_label(entity)}: not visible, {abs(state['camera_depth_m']):.2f} m behind the camera."
    if visibility == "near_clip":
        return f"{_label(entity)}: not visible, at the near clip."
    if visibility == "occluded":
        return f"{_label(entity)}: not visible; projected in frame; {_camera_phrase(state)}."
    text = "in-frame spatial landmark" if entity.kind in ("opening", "placeholder") else "in frame"
    if visibility == "outside":
        text = "outside the frame"
        if state["exit_direction"]:
            text += " toward the " + state["exit_direction"]
    elif state["clipped_edges"]:
        text += " but cropped by the " + _edges_phrase(state["clipped_edges"])
    return f"{_label(entity)}: {text}; {_camera_phrase(state)}."


def _link_line(entity, link, report_object_occlusion=True, strict_visibility=True):
    visibility = (f" ({link['visibility']}; outside frame)" if link["visibility"] == "outside" else
                  " (not visible; projected position)"
                  if (report_object_occlusion or strict_visibility) and link.get("not_visible") and link["screen"] is not None else "")
    return (f"{_label(entity)}: {_screen_phrase('the character', link)}{visibility}; "
            f"{_character_phrase(link)}.")


def orientation_lines(view, entities, timeline, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
    """The compact CAMERA-RELATIVE ORIENTATION block of one shot."""
    if not view["evaluated"] or not view["frames"] or view["frames"][0]["position"] is None:
        return []
    lines = ["CAMERA-RELATIVE ORIENTATION:",
             METHOD if report_object_occlusion else METHOD_NO_OCCLUSION]
    if full_spatial_context:
        lines[1] = lines[1].replace("Every object whose projected bounds intersect the camera frame", "Every scene object, including objects outside the frame")
    else:
        lines[1] = lines[1].replace("Every wall, opening and object", "Every wall, opening and object whose projected bounds intersect the camera frame")
    lines.append("Spatial context: " + ("all scene objects, including outside the frame." if full_spatial_context else "objects in the camera field of view."))
    records = orientation_records(view, entities, timeline, report_object_occlusion, full_spatial_context, strict_visibility)
    if not records:
        lines.append("No present character in SCENE_JSON.")
    previous_visible = None
    for frame, (values, _, _) in zip(view["frames"], timeline):
        visible = tuple(record["entity"] for record in records if record["entity"].key in values)
        if visible != previous_visible:
            names = ", ".join(_label(entity) for entity in visible) if visible else "none"
            lines.append(f"At {_time(frame['time_s'])}: visible characters: {len(visible)} ({names}).")
            previous_visible = visible
    by_key = {entity.key: entity for entity in entities}
    for record in records:
        character = record["entity"]
        if not record["visible_frames"]:
            lines.append(_label(character) + ": not visible in the shot, so no camera-relative orientation "
                                           "or object relation is reported.")
            continue
        lines.append(f"{_label(character)} (visible in {record['visible_frames']}/{record['frames']} frames):")
        for entry in record["entries"]:
            lines.append("At " + _time(entry["frame"]["time_s"]) + ":")
            if entry["camera_changed"]:
                lines.append("- " + _camera_line(entry["orientation"]))
            if entry["body_changed"]:
                lines.append("- " + _body_line(entry["orientation"]))
            for key in entry["links_changed"]:
                lines.append("- " + _link_line(by_key[key], entry["links"][key], report_object_occlusion, strict_visibility))
    changes = {}
    for record in object_records(view, entities, timeline, report_object_occlusion, full_spatial_context, strict_visibility):
        for entry in record["entries"]:
            changes.setdefault(entry["frame"]["time_s"], {})[record["entity"].key] = (record["entity"],
                                                                                     entry["state"])
    if changes:
        header = ("SCENE OBJECTS (visibility and camera placement; each object is listed once):"
                  if report_object_occlusion else
                  ("SCENE OBJECTS (camera placement; all scene objects are listed):" if full_spatial_context else
                   "SCENE OBJECTS (camera placement; each object inside the camera field of view is listed once):"))
        lines.append(header)
        for time_s in sorted(changes):
            lines.append("At " + _time(time_s) + ":")
            for entity in entities:
                item = changes[time_s].get(entity.key)
                if item is not None:
                    lines.append("- " + _object_line(*item, report_object_occlusion))
    return lines
