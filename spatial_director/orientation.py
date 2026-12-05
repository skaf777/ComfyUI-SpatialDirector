"""Camera-relative orientation of characters and the objects around them.

A signed horizontal view angle puts the camera on the character's anatomical left or right, which the unsigned
view angle in the rendered composition cannot do. Every value is read from the metric scene and from the
camera that was actually rendered, that is the keyframes after Smart Camera projected at each frame time.
Only body orientation is used; the previs models no head turn, gaze or expression.
"""

from .projection import pose_from_frame
from .rendered_composition import _quoted, _time
from .text_numbers import metres as _metres, quantity as _quantity
from .unified_spatial_facts import (camera_anatomical_side as anatomical_side,
                                    camera_body_orientation, camera_view_type as view_type,
                                    character_object_relation, projected_object_state,
                                    screen_exit_direction as _exit_direction, screen_offset_sector)

SCREEN_EPSILON = 0.01
ANGLE_STEP_DEG = 5.0
DEPTH_STEP_M = 0.5

METHOD = ("Method: body orientation only, from SCENE_JSON and the camera that was rendered; the previs models "
          "no head turn, gaze or expression. Signed angles and character-local left/right use the character's "
          "anatomical axes, + degrees placing the camera on the anatomical left. Every wall, opening and object "
          "is related to each character visible in the shot; each object's own visibility, screen coverage and "
          "camera placement are in SCENE PROJECTION JSON and RENDERED SHOT COMPOSITION. Changes are reported at "
          f"{ANGLE_STEP_DEG:g} deg, {DEPTH_STEP_M:g} m and 45-degree screen-direction steps.")

METHOD_NO_OCCLUSION = ("Method: body orientation only, from SCENE_JSON and the camera that was rendered; the previs "
                       "models no head turn, gaze or expression. Signed angles and character-local left/right use "
                       "the character's anatomical axes, + degrees placing the camera on the anatomical left. "
                       "Every object whose projected bounds intersect the camera frame is related to each "
                       "character visible in the shot; each object's camera placement is in SCENE PROJECTION JSON. "
                       "Object occlusion, visible-pixel counts and occluders are not evaluated. Changes are "
                       f"reported at {ANGLE_STEP_DEG:g} deg, {DEPTH_STEP_M:g} m and 45-degree screen-direction steps.")

SIDES = ("front", "left", "right", "rear")
VIEW_TYPES = ("frontal", "front three-quarter", "profile", "rear three-quarter", "rear")
BODY_DIRECTIONS = ("screen-left", "screen-right", "toward camera", "away from camera")

BODY_PHRASES = {"screen-left": "toward screen-left", "screen-right": "toward screen-right",
                "toward camera": "toward the camera", "away from camera": "away from the camera"}
_BODY_PHRASES = BODY_PHRASES


# --- character orientation -------------------------------------------------------------------------------------------

def signed_view_angle(pose, entity):
    """Horizontal angle from the character's facing direction to the camera, + on the anatomical left."""
    return camera_body_orientation(pose, entity).value['signed_view_angle_deg']


def body_direction(pose, entity):
    """(screen direction of the longitudinal axis, signed angle from the camera's view direction)."""
    fact = camera_body_orientation(pose, entity)
    return fact.value['body_screen_direction'], fact.value['body_axis_angle_deg']


def _orientation(pose, entity, time_scope='sampled state'):
    return camera_body_orientation(pose, entity, time_scope).value


# --- relations around a character ------------------------------------------------------------------------------------

def _link(character, character_record, entity, record, time_scope='sampled state'):
    """One object in the character's anatomical frame and on screen, or None screen when not projectable."""
    return character_object_relation(character, character_record, entity, record, time_scope).value


def _object_state(pose, entity, record, report_object_occlusion=True):
    """Visibility, camera placement and frame exit of one object, independent of any character."""
    return projected_object_state(pose, entity, record, report_object_occlusion).value


def screen_sector(screen):
    return screen_offset_sector(screen).value


def _link_signature(link):
    return (link["visibility"], link.get("not_visible", False), screen_sector(link["screen"]), link["character_depth"], link["character_side"],
            round(link["character_distance_m"] / DEPTH_STEP_M))


def _object_signature(state):
    return (state["visibility"], state["exit_direction"], tuple(state["clipped_edges"]),
            state["camera_band"], round(state["camera_depth_m"] / DEPTH_STEP_M),
            round(state["camera_lateral_m"] / DEPTH_STEP_M))


def _camera_signature(orientation):
    return (orientation["anatomical_side"], orientation["view_type"],
            (round(orientation["signed_view_angle_deg"] / ANGLE_STEP_DEG)
             if orientation["signed_view_angle_deg"] is not None else None),
            round(orientation["camera_distance_m"] / DEPTH_STEP_M),
            round(orientation["camera_rise_m"] / DEPTH_STEP_M))


def _body_signature(orientation):
    return (orientation["body_screen_direction"],
            round(orientation["body_axis_angle_deg"] / ANGLE_STEP_DEG))


def _pose(frame, cache):
    projection = frame.get("projection") or {}
    key = (frame["position"], frame["target"], frame["fov_y_deg"],
           projection.get("fov_tangent_scale"), projection.get("barrel_distortion"))
    if key not in cache:
        cache[key] = pose_from_frame(frame)
    return cache[key]


def orientation_records(view, entities, timeline, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True):
    """Per present character: orientation and links to every object at the first visible frame, then every change.

    Orientation and links are reported only while the character is visible in the shot, using the visibility
    already evaluated for every frame. An object's own visibility and camera placement stay in the projection
    and rendered composition blocks, so a visible character group does not repeat them here.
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
                time_scope = f'frame {frame["frame_index"]} at {frame["time_s"]} s'
                orientation = _orientation(pose, actual, time_scope)
                frame_targets = [entity for entity in targets
                                 if full_spatial_context or (frame["entities"][entity.key]["state"] in ("visible", "occluded")
                                 and "bbox" in frame["entities"][entity.key])]
                current_targets = {e.key: e for e in frame.get("scene_entities", entities)}
                links = {entity.key: _link(actual, character_record, current_targets.get(entity.key, entity),
                                           {**frame["entities"][entity.key],
                                            **({"bbox": values[entity.key]["bounds"]}
                                               if entity.key in values and "bounds" in values[entity.key] else {})}, time_scope)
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
    return _quoted(entity.label or entity.name or entity.key)


def _camera_line(orientation):
    side = orientation["anatomical_side"]
    if side == 'unresolved':
        return (f"Camera side relative to the character is unresolved because the camera and eye "
                f"have the same horizontal position; eye distance {_metres(orientation['camera_distance_m'])}.")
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
        height = f"{_metres(abs(rise))} {'above' if rise > 0 else 'below'} the eye"
    magnitude = abs(orientation["signed_view_angle_deg"])
    if magnitude < 1.0:
        label = "frontal view"
    elif magnitude > 179.0:
        label = "rear view"
    else:
        label = f"{magnitude:.0f}-degree {orientation['view_type']} view"
    return (f"{view}; signed horizontal view angle "
            f"{_quantity(orientation['signed_view_angle_deg'], 1, ' deg')} from the "
            f"character facing; {label}; the camera is {_metres(orientation['camera_distance_m'])} from "
            f"the eye, {height}.")


def _body_line(orientation):
    return (f"The body faces {_BODY_PHRASES[orientation['body_screen_direction']]}; the body axis is "
            f"{_quantity(abs(orientation['body_axis_angle_deg']), 1, ' deg')} from the camera's view direction.")


def _screen_phrase(character_label, link):
    if link["screen"] is None:
        reason = {"near_clip": "at the near clip", "behind": "at or behind the camera near plane",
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
    return (f"object centre {phrase} (anatomical left {_metres(link['character_left_m'])}, forward "
            f"{_metres(link['character_forward_m'])}, {_metres(link['character_distance_m'])} away)")


def _link_line(entity, link, report_object_occlusion=True, strict_visibility=True):
    visibility = (f" ({link['visibility']}; outside frame)" if link["visibility"] == "outside" else
                  " (not visible; projected position)"
                  if (report_object_occlusion or strict_visibility) and link.get("not_visible") and link["screen"] is not None else "")
    return (f"{_label(entity)}: {_screen_phrase('the character', link)}{visibility} (projected bounds centres); "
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
    return lines
