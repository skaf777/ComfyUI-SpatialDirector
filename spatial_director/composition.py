"""The computed composition of each shot, written for the prompt compiler."""

import json

from .camera import FPS
from .projection import (BAND_ORDER, DEPTH_BANDS, NEAR_CLIP, REGION_ORDER, SAMPLE_COLUMNS, SAMPLE_ROWS,
                         summarize_shot, _entity, pose_from_frame)
from .scene_projection import _registered, _visibility
from .text_numbers import metre_range as _metre_range_text, metres as _metres_text
from .text_numbers import number as _text_number, percent as _percent
from .unified_spatial_facts import anatomical_offset


def _number(value):
    return _text_number(value, 2)


def _metres(value):
    return ", ".join(_text_number(item, 2) for item in value)


def _point(value):
    return "(" + _metres(value) + ")"


def _sequence(values, order):
    if not values:
        return "n/a"
    indexes = sorted(order.index(value) for value in values)
    if len(indexes) == 1:
        return order[indexes[0]]
    if indexes == list(range(indexes[0], indexes[-1] + 1)):
        return f"{order[indexes[0]]} to {order[indexes[-1]]}"
    return ", ".join(order[index] for index in indexes)


def _screen(box):
    return (f"screen x {_number(box[0])}-{_number(box[2])} "
            f"y {_number(box[1])}-{_number(box[3])}")


def _names(values, labels=None):
    if not values:
        return "unknown"
    if labels:
        values = [labels.get(value, value) for value in values]
    return ", ".join(values)


def _entity_text(entity):
    if entity.is_character and entity.picture:
        return f"{entity.label} {entity.picture}"
    return entity.label


def _absent(summary, labels=None):
    clauses = []
    if summary["occluded"]:
        clauses.append(f"fully occluded by {_names(summary['occluders'], labels)} "
                       f"in {summary['occluded']}/{summary['frames']} frames")
    if summary["outside"]:
        clauses.append(f"outside the frame in {summary['outside']}/{summary['frames']} frames")
    if summary["near_clip"]:
        clauses.append(f"inside the near clip in {summary['near_clip']}/{summary['frames']} frames")
    if summary["behind"]:
        clauses.append(f"behind the camera in {summary['behind']}/{summary['frames']} frames")
    return "; ".join(clauses) or "not projected"


def _character_line(summary, labels=None):
    entity = summary["entity"]
    label = _entity_text(entity)
    if not entity.present:
        return f"- {label}: not present in the take"
    total = summary["frames"]
    if not summary["visible"]:
        return f"- {label}: not visible: {_absent(summary, labels)}"
    line = (f"- {label}: {_sequence(summary['regions'], REGION_ORDER)}, "
            f"{_sequence(summary['bands'], BAND_ORDER)}, {_screen(summary['bbox'])}, "
            f"visible in {summary['visible']}/{total} frames")
    if summary["occluded"]:
        line += (f"; fully occluded in {summary['occluded']}/{total} frames "
                 f"by {_names(summary['occluders'], labels)}")
    elif summary["blocked"]:
        line += (f"; partly occluded in {summary['blocked']}/{total} frames "
                 f"(up to {_percent(100 * summary['max_blocked'], 0)} of the sampled body)")
    return line


def _static_line(summary):
    return (f"- {summary['entity'].label}: geometric projection {_sequence(summary['regions'], REGION_ORDER)}, "
            f"{_sequence(summary['bands'], BAND_ORDER)}, {_screen(summary['bbox'])}, "
            f"in frame in {summary['visible']}/{summary['frames']} frames")


def _relation(entity, character):
    fact = anatomical_offset(character, entity)
    forward = fact.value['forward_m']
    left = fact.value['left_m']
    position = "in front of" if forward > 1e-9 else "behind" if forward < -1e-9 else "level with"
    return position, forward, left, fact.value['distance_m']


def _relations_not_in_view(entity, characters):
    relations = []
    for character in characters:
        if not character.present:
            continue
        position, forward, left, distance = _relation(entity, character)
        relations.append(f"{_entity_text(character)} {position} forward {_metres_text(forward)} "
                         f"left {_metres_text(left)} distance {_metres_text(distance)}")
    return relations


def _shot_lines(analysis, aspect, report_object_occlusion=True, full_spatial_context=True):
    shot = analysis["shot"]
    frames = analysis["frames"]
    header = (f"SHOT {shot.shot_id} | mode {shot.mode} | "
              f"{shot.start_s:.2f}-{shot.end_s:.2f} s")
    if not analysis["evaluated"]:
        return [header + " | not evaluated: mode not supported"]
    if not frames:
        return [header + " | no frames inside the take"]
    header += f" | {len(frames)} frames at {FPS} fps"
    low, high = shot.fov_range
    fov = f"{low:g} deg" if abs(low - high) < 1e-9 else f"{low:g}-{high:g} deg"
    first, last = frames[0], frames[-1]
    lines = [header + f" | fov_y {fov}",
             "camera: " + _point(first["position"]) + " -> " + _point(last["position"]),
             "aim: " + _point(first["target"]) + " -> " + _point(last["target"])]
    if shot.mode == "metric":
        placement = analysis.get("placement", {})
        lines.append("metric camera placement: " + placement.get("status", "not_checked") +
                     ("; " + placement["note"] if placement.get("note") else ""))
    summaries = summarize_shot(analysis)
    labels = {entity.key: entity.label for entity in analysis["entities"]}
    characters = [summary for summary in summaries if summary["entity"].is_character]
    statics = [summary for summary in summaries if not summary["entity"].is_character]
    if not summaries:
        lines.append("- no geometry in SCENE_JSON")
        return lines
    first_entities = first.get("scene_entities", analysis["entities"])
    first_characters = [entity for entity in first_entities if entity.is_character and entity.present]
    lines.extend(_character_line(summary, labels) for summary in characters)
    visible_characters = {summary["entity"].key for summary in characters if summary["visible"]}
    hidden_keys = {entity.key for entity in first_characters if entity.key not in visible_characters}
    hidden_characters = [entity for entity in first_characters if entity.key in hidden_keys]
    last_entities = last.get("scene_entities", analysis["entities"])
    hidden_last_characters = [entity for entity in last_entities
                              if entity.is_character and entity.present and entity.key in hidden_keys]
    for summary in statics:
        entity = summary["entity"]
        label = (f"{entity.label} ({entity.kind}, non-obstacle)"
                 if entity.kind in ("opening", "placeholder") else entity.label)
        if not full_spatial_context and entity.kind not in ("opening", "placeholder") and not summary["visible"]:
            continue
        if summary["visible"]:
            line = _static_line(summary).replace(f"- {entity.label}:", f"- {label}:", 1)
            if entity.kind not in ("opening", "placeholder") and summary["depth_min"] is not None:
                line += f"; camera depth {_metre_range_text(summary['depth_min'], summary['depth_max'])}"
            if summary["outside"] or summary["behind"] or summary["near_clip"]:
                line += "; " + _absent(summary, labels)
        else:
            line = f"- not in frame: {label}: {_absent(summary, labels)}"
        if entity.kind == "placeholder":
            line += f"; id {entity.key}; description: {entity.description or 'unknown'}"
            if report_object_occlusion:
                visibility_counts = {}
                blockers = set()
                depths = []
                for frame in frames:
                    record = frame["entities"][entity.key]
                    if record["state"] not in ("visible", "occluded"):
                        continue
                    pose = pose_from_frame(frame)
                    result = _visibility(pose, entity, frame.get("scene_entities", analysis["entities"]), aspect)
                    state = result["state"]
                    visibility_counts[state] = visibility_counts.get(state, 0) + 1
                    blockers.update(item["name"] for item in result["occluders"])
                    depths.append(record["depth"])
                if visibility_counts:
                    line += "; sampled visibility of reference bounds: " + ", ".join(
                        f"{state} {count}/{len(frames)} frames" for state, count in sorted(visibility_counts.items()))
                    if blockers:
                        line += "; occluders: " + ", ".join(sorted(blockers))
                    line += f"; camera depth {_metre_range_text(min(depths), max(depths))}"
        actual = next((item for item in first_entities if item.key == entity.key), entity)
        hidden_relations = _relations_not_in_view(actual, hidden_characters)
        if hidden_relations:
            line += f"; not-visible characters at {first['time_s']:.3f}s: " + "; ".join(hidden_relations)
            actual_last = next((item for item in last_entities if item.key == entity.key), entity)
            final_relations = _relations_not_in_view(actual_last, hidden_last_characters)
            if final_relations != hidden_relations:
                line += f"; at {last['time_s']:.3f}s: " + "; ".join(final_relations)
        lines.append(line)
    return lines


def spatial_text(analysis, report_object_occlusion=True, full_spatial_context=True):
    shots = analysis["shots"]
    lines = [
        "SPATIAL COMPOSITION (computed from SCENE_JSON at 24 fps)",
        f"aspect: {analysis['aspect_text']} | take duration {analysis['duration_s']:.2f} s | "
        f"frames: {analysis['frame_count']} at {FPS} fps | shots: {len(shots)}",
        "screen coordinates are frame fractions from the top-left corner; ranges cover every frame of the shot "
        "and may leave 0-1 past a frame edge",
        "the near clip and the camera plane are distinct: geometry wholly in front of the near plane is reported "
        "as inside the near clip, while a behind-camera classification requires the complete bounding range at "
        "nonpositive camera Z; frame counts use the same classification as the rendered composition",
        "character visibility samples opaque previs geometry; static boxes are reported by "
        "frame coverage",
        ("interior objects: every object whose projected bounds intersect the camera frame is reported with its "
         "projected screen bounds and camera depth; object occlusion is reported."
         if report_object_occlusion else
         "interior objects: every object whose projected bounds intersect the camera frame is reported with its "
         "projected screen bounds and camera depth; object occlusion, visible-pixel counts and occluders are "
         "suppressed."),
        "object-to-character relations for characters visible in the shot, screen directions and their changes "
        "are reported per shot under CAMERA-RELATIVE ORIENTATION in SHOT COMPOSITION DESCRIPTION; a not-visible "
        "characters appendix on each object line gives depth and character-local forward, anatomical left and "
        "distance in metres at the first frame and again at the last frame when it changes; camera and frame "
        "states are measured separately",
    ]
    if full_spatial_context:
        lines.append("Full spatial context includes objects outside the frame and their physical relations.")
    cuts = [shot["shot"].start_s for shot in shots[1:]]
    if cuts:
        lines.append("cuts at " + ", ".join(f"{value:.2f} s" for value in cuts))
    for index, shot in enumerate(shots):
        lines.append("")
        if index:
            lines.append(f"CUT at {shot['shot'].start_s:.2f} s")
            lines.append("")
        lines.extend(_shot_lines(shot, analysis["aspect"], report_object_occlusion, full_spatial_context))
    scene = analysis["scene"]
    registry = analysis.get("entity_registry")
    unresolved = []
    for kind, item, key in _registered(scene):
        if _entity(item, kind, []) is None:
            name = (registry.label(key) if registry is not None
                    else item.get("name") or key)
            unresolved.append((kind, key, name, item))
    if unresolved:
        lines.extend(["", "UNPROJECTED SPATIAL DATA (original map; coordinates or size unavailable):"])
        lines.extend(f"- {name} ({kind}, id {key}): {json.dumps(item, ensure_ascii=False)}"
                     for kind, key, name, item in unresolved)
    return "\n".join(lines)


def diagnostics(analysis, storyboard_chars, prompt_chars, camera_chars):
    shots = analysis["shots"]
    entities = analysis["entities"]
    kinds = {kind: sum(1 for entity in entities if entity.kind == kind)
             for kind in ("object", "wall", "opening", "placeholder", "character")}
    frames = analysis["frame_count"]
    assigned = sum(len(shot["frames"]) for shot in shots)
    schema = analysis["scene_schema"]
    camera_schema = analysis["camera_schema"]
    camera_duration = analysis["camera_duration_s"]
    lines = [
        "SPATIALDIRECTOR RENDER DIAGNOSTICS",
        f"storyboard_result: {storyboard_chars} chars | prompt {prompt_chars} chars | "
        f"camera json {camera_chars} chars",
        "scene_schema: " + (str(schema) if schema else "missing"),
        f"duration_s: {analysis['duration_s']:g}",
        "camera_schema: " + (str(camera_schema) if camera_schema else "missing"),
        "camera_duration_s: " + ("n/a" if camera_duration is None else f"{camera_duration:g}"),
        f"aspect: {analysis['aspect_text']} ({analysis['aspect']:.4f}) | fps: {analysis['fps']}",
        f"frames: {frames} at {analysis['fps']} fps | assigned to shots: {assigned}",
        f"geometry: objects {kinds['object']}, walls {kinds['wall']}, openings {kinds['opening']}, "
        f"characters {kinds['character']}, placeholders {kinds['placeholder']}",
        f"engine: near clip {NEAR_CLIP:g} m | depth bands: foreground < {DEPTH_BANDS[0]:g} m, "
        f"midground {DEPTH_BANDS[0]:g}-{DEPTH_BANDS[1]:g} m, background > {DEPTH_BANDS[1]:g} m | "
        f"regions: thirds of the frame width | occlusion samples "
        f"{len(SAMPLE_ROWS) * len(SAMPLE_COLUMNS)} per character",
        "",
        f"SHOTS ({len(shots)})",
    ]
    for shot in shots:
        info = shot["shot"]
        state = "evaluated" if shot["evaluated"] else "not evaluated"
        line = (f"- {info.shot_id}: mode {info.mode}, {info.start_s:g}-{info.end_s:g} s, "
                f"{len(shot['frames'])} frames, keyframes {len(info.keyframes)}, {state}")
        if info.subject:
            line += f", subject {info.subject['char_id']} {info.subject['view']}"
            if info.subject["side"]:
                line += f" from the {info.subject['side']}"
        lines.append(line)
        placement = analysis.get("placement", {}).get(info.shot_id) or {}
        motion = placement.get("cinematic_motion")
        if motion and motion.get("applied"):
            lines.append(f"  CINEMATIC MOTION: {motion['label']}")
            lines.append(f"  REQUESTED STRENGTH: {motion['strength']:g}%")
            if motion.get("requested_angle") is not None:
                lines.append(f"  REQUESTED ANGLE: {motion['requested_angle']:g}°")
                lines.append(f"  ACTUAL ANGLE: {motion['actual_angle']:g}°")
            lines.append(f"  ACTUAL STRENGTH: {motion['effective_strength'] * 100:g}%")
            lines.append(f"  REDUCTION REASON: {motion['reduction_reason']}")
        elif placement.get("cinematic_motion_diagnostics"):
            detail = placement["cinematic_motion_diagnostics"]
            lines.append("  CINEMATIC MOTION: NOT APPLIED")
            lines.append(f"  REQUESTED STRENGTH: {detail['strength']:g}%")
            lines.append("  ACTUAL STRENGTH: 0%")
            lines.append(f"  REDUCTION REASON: {detail['reason']}")
    lines.append("")
    notes = analysis["notes"]
    lines.append(f"NOTES ({len(notes)})")
    if notes:
        lines.extend(f"- {note}" for note in notes)
    else:
        lines.append("none")
    return "\n".join(lines)
