"""The compiler input: the artistic prompt, the rendered edit and the spatial report in one string.

The rendered edit comes from the analysis that was actually drawn: corrected camera keyframes, the frame
slots each shot owns and the exact mannequin colours of the renderer.
"""

import json

from .render import character_colors
from .scene_projection import scene_projection
from .render_context import RenderContext, descriptions

RENDERED_SCHEMA = "spatialdirector.rendered_edit/1"


def _status(view):
    if not view["evaluated"]:
        return "not_evaluated"
    if not view["frames"]:
        return "outside_take"
    return "rendered"


def rendered_edit(analysis):
    shots = []
    for view in analysis["shots"]:
        shot = view["shot"]
        frames = view["frames"]
        entry = {
            "shot_id": shot.shot_id,
            "start_s": shot.start_s,
            "end_s": shot.end_s,
            "frame_start": frames[0]["frame_index"] if frames else None,
            "frame_end_exclusive": frames[-1]["frame_index"] + 1 if frames else None,
            "mode": shot.mode,
            "status": _status(view),
            "keyframes": [],
        }
        if shot.mode == "ots":
            placement = view.get("placement", {})
            entry["camera_placement"] = {key: placement.get(key) for key in
                                         ("status", "actual_composition", "foreground_id", "target_id", "side", "movement", "note")}
        if shot.mode == "metric":
            placement = view.get("placement", {})
            entry["camera_placement"] = {"status": placement.get("status", "not_checked"),
                                         "note": placement.get("note")}
        if entry["status"] == "rendered":
            entry["keyframes"] = [
                {"time_s": key.time_s,
                 "position_m": list(key.position_m),
                 "look_at_m": list(key.look_at_m),
                 "fov_y_deg": key.fov_y_deg}
                for key in shot.keyframes
            ]
        shots.append(entry)
    colors = character_colors(analysis["entities"])
    proxies = []
    for entity in analysis["entities"]:
        if not entity.is_character or entity.key not in colors:
            continue
        name, rgb = colors[entity.key]
        proxies.append({
            "char_id": entity.key,
            "name": entity.name,
            "picture_label": entity.picture or None,
            "color_name": name,
            "rgb": [rgb[0], rgb[1], rgb[2]],
        })
    return {
        "schema": RENDERED_SCHEMA,
        "duration_s": analysis["duration_s"],
        "fps": analysis["fps"],
        "frame_count": analysis["frame_count"],
        "shots": shots,
        "proxy_map": proxies,
    }


def compiler_input(prompt, analysis, spatial, context=None):
    document = json.dumps(rendered_edit(analysis), ensure_ascii=False, indent=2)
    scene = json.dumps(analysis["scene"], ensure_ascii=False, indent=2)
    projection = json.dumps(scene_projection(analysis), ensure_ascii=False, separators=(",", ":"))
    context = context or RenderContext(analysis)
    composition, description = descriptions(analysis, context)
    return (f"{prompt}\n\n[RENDERED EDIT JSON]\n\n{document}\n\n[/RENDERED EDIT JSON]\n\n"
            f"[SCENE JSON]\n\n{scene}\n\n[/SCENE JSON]\n\n"
            f"[SCENE PROJECTION JSON]\n\n{projection}\n\n[/SCENE PROJECTION JSON]\n\n"
            f"[RENDERED SHOT COMPOSITION]\n\n{composition}\n\n[/RENDERED SHOT COMPOSITION]\n\n"
            f"[SHOT COMPOSITION DESCRIPTION]\n\n{description}\n\n[/SHOT COMPOSITION DESCRIPTION]\n\n"
            f"[SPATIAL_TEXT]\n\n{spatial}\n[/SPATIAL_TEXT]")
