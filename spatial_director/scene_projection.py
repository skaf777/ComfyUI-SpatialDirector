"""Frame-by-frame scene projection, compacted into per-object shot changes.

Visibility is a finite box-surface ray sample, not an exact hidden-surface solution.
"""
from .projection import (CameraPose, NEAR_CLIP, HIT_EPSILON, _dict, _items, _entity,
                         _ray_box, _screen, _sub, _to_camera)

SCHEMA = "spatialdirector.scene_projection/2"
BBOX_CHANGE = 0.1  # fraction of frame width or height
DEPTH_CHANGE_M = 0.5


def _surface(entity):
    # Sample all six oriented box faces, including their centres and edges.
    for axis in range(3):
        other = [i for i in range(3) if i != axis]
        for sign in (-1, 1):
            for a in (-1, 0, 1):
                for b in (-1, 0, 1):
                    local = [0.0, 0.0, 0.0]
                    local[axis] = sign * entity.half[axis]
                    local[other[0]] = a * entity.half[other[0]]
                    local[other[1]] = b * entity.half[other[1]]
                    yield (entity.center[0] + local[0] * entity.right[0] + local[2] * entity.forward[0],
                           entity.center[1] + local[1],
                           entity.center[2] + local[0] * entity.right[2] + local[2] * entity.forward[2])


def _visibility(pose, entity, entities, aspect):
    count = blocked = 0
    blockers = set()
    for point in _surface(entity):
        view = _to_camera(pose, point)
        if view[2] <= NEAR_CLIP:
            continue
        x, y = _screen(pose, view, aspect)
        if not (0 <= x <= 1 and 0 <= y <= 1):
            continue
        direction = _sub(point, pose.position)
        own_hit = _ray_box(pose.position, direction, entity)
        if own_hit is None:
            continue
        count += 1
        nearest, blocker = own_hit - HIT_EPSILON, None
        for other in entities:
            if other is entity or other.kind in ("opening", "placeholder"):
                continue
            hit = _ray_box(pose.position, direction, other)
            if hit is not None and hit < nearest:
                nearest, blocker = hit, other
        if blocker is not None:
            blocked += 1
            blockers.add((blocker.kind, blocker.key, blocker.name))
    return {"state": ("unknown" if not count else "fully_occluded_sampled" if count == blocked
                      else "partly_occluded_sampled" if blocked else "visible_sampled"),
            "samples_in_frame": count, "samples_blocked": blocked,
            "occluders": [{"kind": kind, "id": key, "name": name} for kind, key, name in sorted(blockers)]}


def _registered(scene):
    geometry = _dict(scene.get("geometry"))
    for kind, items in (("wall", geometry.get("walls")), ("opening", geometry.get("openings")),
                        ("placeholder", geometry.get("placeholders")), ("object", geometry.get("objects")),
                        ("character", scene.get("characters"))):
        for item in _items(items):
            key = (item.get("char_id") or item.get("object_id")) if kind == "character" else item.get("id")
            yield kind, item, str(key) if key else None


def scene_projection(analysis, report_object_occlusion=True, full_spatial_context=True):
    entities = analysis["entities"]
    unresolved = []
    for kind, item, key in _registered(analysis["scene"]):
        if _entity(item, kind, []) is None:
            unresolved.append({"id": key, "name": item.get("name") or key, "kind": kind,
                               "projection": "unknown", "visibility": "unknown",
                               "reason": "missing_id_or_invalid_position_size_or_bounds",
                               **({"description": item.get("description", "")} if kind == "placeholder" else {})})
    shots = []
    for view in analysis["shots"]:
        shot = view["shot"]
        objects = []
        by_entity = []
        for entity in entities:
            entry = {"id": entity.key, "name": entity.name, "kind": entity.kind,
                     "initial": None, "changes": []}
            if not entity.is_character and entity.description:
                entry["description"] = entity.description
            objects.append(entry)
            by_entity.append((entity, entry, None))
        seen = set()
        evaluated_frames = 0
        last_key, last_records, last_states = None, None, None
        for frame in view["frames"]:
            if not view["evaluated"] or frame["position"] is None:
                continue
            evaluated_frames += 1
            pose = CameraPose(frame["position"], frame["target"], frame["fov_y_deg"])
            current_entities = frame.get("scene_entities", entities)
            current_by_id = {e.key: e for e in current_entities}
            characters = [e for e in current_entities if e.is_character and e.present]
            key = (frame["position"], frame["target"], frame["fov_y_deg"], frame.get("character_signature"))
            reuse = key == last_key and frame["entities"] == last_records
            states = last_states if reuse else []
            for index, (entity, entry, previous) in enumerate(by_entity):
                actual_entity = current_by_id[entity.key]
                if reuse:
                    state = states[index]
                    projected = state["projection"] == "in_frame"
                else:
                    record = frame["entities"][entity.key]
                    projected = record["state"] in ("visible", "occluded")
                    is_character = actual_entity.is_character
                    state = {"projection": "in_frame" if projected else record["state"],
                             "bbox": None, "region": None, "depth_m": None, "depth_band": None}
                    if report_object_occlusion or is_character:
                        state["visibility"] = {"state": "outside_projection", "occluders": []}
                    if "bbox" in record:
                        state.update(bbox=[round(x, 3) for x in record["bbox"]], region=record["region"],
                                     depth_m=round(record["depth"], 3), depth_band=record["band"])
                    if projected and (report_object_occlusion or is_character):
                        visibility = _visibility(pose, actual_entity, current_entities, analysis["aspect"])
                        state["visibility"] = {"state": visibility["state"], "occluders": visibility["occluders"]}
                    depth = _to_camera(pose, actual_entity.center)[2]
                    state["relative_to_characters"] = [
                        {"id": other.key, "name": other.name,
                         "depth_relation_basis": "entity and character centres",
                         "depth_relation": ("in_front_of" if depth < other_depth - 1e-9 else
                                            "behind" if depth > other_depth + 1e-9 else "same_depth")}
                        for other in characters if other.key != entity.key
                        for other_depth in [_to_camera(pose, other.center)[2]]]
                    states.append(state)
                when = {"frame_index": frame["frame_index"], "time_s": frame["time_s"]}
                if entity.is_character or entity.kind in ("opening", "placeholder"):
                    include = True
                else:
                    include = projected or full_spatial_context
                    if include:
                        seen.add(entity.key)
                if not include:
                    if previous is not None and previous.get("projection") == "in_frame":
                        entry["changes"].append({**when, "projection": "outside"})
                        previous["projection"] = "outside"
                    continue
                if previous is None:
                    entry["initial"] = {**when, **state}
                    by_entity[index] = (entity, entry, state.copy())
                    continue
                changes = {}
                for field, value in state.items():
                    old = previous.get(field)
                    if field == "bbox" and value is not None and old is not None:
                        changed = any(abs(a - b) >= BBOX_CHANGE for a, b in zip(value, old))
                    elif field == "depth_m" and value is not None and old is not None:
                        changed = abs(value - old) >= DEPTH_CHANGE_M
                    else:
                        changed = value != old
                    if changed:
                        changes[field] = value
                if changes:
                    entry["changes"].append({**when, **changes})
                    previous.update(changes)
            last_key, last_records, last_states = key, frame["entities"], states
        objects = [entry for entity, entry in zip(entities, objects)
                   if full_spatial_context or entity.is_character or entity.kind in ("opening", "placeholder") or entity.key in seen]
        shots.append({"shot_id": shot.shot_id, "start_s": shot.start_s, "end_s": shot.end_s,
                      "status": "not_evaluated" if not view["evaluated"] else "rendered" if evaluated_frames else "outside_take",
                      "objects": objects if evaluated_frames else [],
                      **({"camera_placement": {"status": view.get("placement", {}).get("status", "not_checked"),
                                               "note": view.get("placement", {}).get("note")}}
                         if shot.mode == "metric" else {})})
    method = {"depth": "camera-forward centre depth; foreground < 2.5 m, background > 6 m",
              "region": "projected bounding-box centre in frame thirds",
              "uncertainty": "unprojected geometry may also obstruct; relationships use static Blocking Map",
              "object_occlusion": "reported" if report_object_occlusion else "suppressed",
              "changes": "every frame is evaluated; categorical changes are immediate; bbox changes at >= 0.1 frame fraction and depth at >= 0.5 m since last reported value; values rounded to 0.001; unchanged fields retain their previous values; time_s is take time"}
    if report_object_occlusion:
        method["visibility"] = ("sampled oriented box surfaces and box-ray blockers; openings and placeholders do "
                                "not block; placeholder visibility describes its reference bounds, not a physical "
                                "surface; not exact visibility")
    else:
        method["visibility"] = ("interior object occlusion is not evaluated; every object whose projected bounds "
                                "intersect the frame is reported with its projected bounds, screen region and "
                                "camera depth. Character visibility is still sampled against oriented box surfaces.")
    return {"schema": SCHEMA, "fps": analysis["fps"],
            "method": method,
            "unresolved_objects": unresolved, "shots": shots}
