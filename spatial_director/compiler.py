"""The compiler input: the artistic prompt, the rendered edit and the spatial report in one string.

The rendered edit comes from the analysis that was actually drawn: corrected camera keyframes, the frame
slots each shot owns and the exact mannequin colours of the renderer.
"""

import json
import threading

from .render import character_colors
from .composition import spatial_text
from .scene_projection import scene_projection
from .projection import projection_profile, PERSPECTIVE_DEFAULT
from .render_context import BoundedBufferCache, RenderContext, descriptions
from .peripheral_context import peripheral_context, DEFAULT_PERIPHERAL_HORIZONTAL, DEFAULT_PERIPHERAL_VERTICAL

RENDERED_SCHEMA = "spatialdirector.rendered_edit/1"


def compact_peripheral_data(prepared, analysis, enabled, horizontal, vertical, left, right):
    return peripheral_context(analysis, prepared['context'], horizontal if enabled else 0,
                              vertical if enabled else 0, left if enabled else 0,
                              right if enabled else 0, character_only=not enabled,
                              peripheral_enabled=enabled,
                              store=prepared.get('compact', {}).get('facts'))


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
        motion_meta = (view.get("placement") or {}).get("cinematic_motion")
        if motion_meta:
            entry["cinematic_motion"] = dict(motion_meta)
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
            "name": entity.label or entity.name or entity.key,
            "picture_label": entity.picture or None,
            "color_name": name,
            "rgb": [rgb[0], rgb[1], rgb[2]],
        })
    return {
        "schema": RENDERED_SCHEMA,
        "duration_s": analysis["duration_s"],
        "fps": analysis["fps"],
        "projection": {**(analysis.get("projection")
                        or projection_profile(PERSPECTIVE_DEFAULT)._asdict()),
                       "model": "source_ndc = output_ndc * (1 + barrel_distortion * output_radius_squared)",
                       "keyframe_fov": "vertical FOV before projection calibration"},
        "frame_count": analysis["frame_count"],
        "shots": shots,
        "proxy_map": proxies,
    }


def compiler_scene(analysis, full_spatial_context=True):
    """Return the complete scene, or a filtered copy when full context is disabled."""
    scene = analysis["scene"]
    if full_spatial_context:
        return scene
    geometry = scene.get("geometry")
    if not isinstance(geometry, dict) or not isinstance(geometry.get("objects"), list):
        return scene
    frames = [frame for frame in analysis["frames"] if frame.get("position") is not None]
    if not frames:
        return scene
    in_view = set()
    for frame in frames:
        for key, record in frame.get("entities", {}).items():
            if record.get("state") in ("visible", "occluded") and "bbox" in record:
                in_view.add(key)
    objects = [item for item in geometry["objects"]
               if isinstance(item, dict) and str(item.get("id")) in in_view]
    result = dict(scene)
    result["geometry"] = dict(geometry)
    result["geometry"]["objects"] = objects
    unknown = scene.get("unknown_anchor_object_ids")
    if isinstance(unknown, list):
        kept = {str(item.get("id")) for item in objects}
        result["unknown_anchor_object_ids"] = [value for value in unknown if str(value) in kept]
    return result


def prepare_compiler_input(prompt, analysis, spatial=None, context=None, report_object_occlusion=True,
                           full_spatial_context=True, strict_visibility=True, cache_peripheral_data=True,
                           collect_compact=False):
    """Compute all text independent of peripheral angles, retaining reusable frame data."""
    document = json.dumps(rendered_edit(analysis), ensure_ascii=False, separators=(",", ":"))
    scene = json.dumps(compiler_scene(analysis, full_spatial_context), ensure_ascii=False, separators=(",", ":"))
    from .raster_backend import active_performance
    performance = active_performance()
    if performance is None:
        projection = json.dumps(scene_projection(analysis, report_object_occlusion, full_spatial_context),
                                ensure_ascii=False, separators=(",", ":"))
    else:
        with performance.measure('SCENE_PROJECTION'):
            projection = json.dumps(scene_projection(analysis, report_object_occlusion, full_spatial_context),
                                    ensure_ascii=False, separators=(",", ":"))
    context = context or RenderContext(analysis)
    if cache_peripheral_data:
        context.saved_buffers = BoundedBufferCache()
        context.peripheral_status = {}
    from .spatial_facts import collect_frame_extras, collector, pose_key
    from .unified_spatial_facts import SpatialFactStore
    compact = {'entities': analysis['entities'], 'states': {}, 'extras': {},
               'facts': SpatialFactStore(),
               'cardinal': (analysis['scene'].get('coordinate_system') or {}).get('cardinal_directions') or {}}
    if spatial is None:
        # SPATIAL_TEXT is serialized through the same fact scope as PROMPT, so both branches
        # reuse identical measurements for the relations they share.
        from .unified_spatial_facts import facts_scope
        with facts_scope(compact['facts']):
            spatial = spatial_text(analysis, report_object_occlusion, full_spatial_context)
    observer = collector(compact)
    context.frame_extras = collect_frame_extras
    try:
        if performance is None:
            composition, description = descriptions(analysis, context, report_object_occlusion, full_spatial_context, strict_visibility, compact_camera=True, state_observer=observer)
        else:
            with performance.measure('RENDERED_DESCRIPTIONS'):
                composition, description = descriptions(analysis, context, report_object_occlusion, full_spatial_context, strict_visibility, compact_camera=True, state_observer=observer)
    finally:
        context.frame_extras = None
    # A cached pose can serve multiple frame times. Retain the membership separately
    # from the compact measurements so a sampled frame is not mistaken for an interval.
    for frame in analysis['frames']:
        compact['facts'].bind(frame['frame_index'], pose_key(frame))
    motion = json.dumps(analysis.get("character_motion", []), ensure_ascii=False, separators=(",", ":"))
    motion_section = f"[RENDERED CHARACTER MOTION JSON]\n\n{motion}\n\n[/RENDERED CHARACTER MOTION JSON]\n\n" if analysis.get("character_motion") else ""
    prefix = (f"{prompt}\n\n[RENDERED EDIT JSON]\n\n{document}\n\n[/RENDERED EDIT JSON]\n\n"
              f"[SCENE JSON]\n\n{scene}\n\n[/SCENE JSON]\n\n{motion_section}")
    suffix = (f"[SCENE PROJECTION JSON]\n\n{projection}\n\n[/SCENE PROJECTION JSON]\n\n"
              f"[RENDERED SHOT COMPOSITION]\n\n{composition}\n\n[/RENDERED SHOT COMPOSITION]\n\n"
              f"[SHOT COMPOSITION DESCRIPTION]\n\n{description}\n\n[/SHOT COMPOSITION DESCRIPTION]\n\n"
              f"[SPATIAL_TEXT]\n\n{spatial}\n[/SPATIAL_TEXT]")
    return {"prefix": prefix, "suffix": suffix, "context": context, "spatial": spatial, "lock": threading.RLock(), "compact": compact}


def finish_compiler_input(prepared, analysis, peripheral_vision=False,
                          peripheral_horizontal=DEFAULT_PERIPHERAL_HORIZONTAL,
                          peripheral_vertical=DEFAULT_PERIPHERAL_VERTICAL,
                          peripheral_left=None, peripheral_right=None, peripheral_data=None):
    with prepared["lock"]:
        peripheral = ("[PERIPHERAL SPATIAL CONTEXT]\n\n" + json.dumps(
            peripheral_data if peripheral_data is not None else peripheral_context(
                               analysis, prepared["context"], peripheral_horizontal, peripheral_vertical,
                               peripheral_left, peripheral_right,
                               store=prepared.get('compact', {}).get('facts')), ensure_ascii=False,
            separators=(",", ":"))
            + "\n\n[/PERIPHERAL SPATIAL CONTEXT]\n\n") if peripheral_vision else ""
        if not peripheral_vision and analysis['scene'].get('characters'):
            visibility = peripheral_data if peripheral_data is not None else peripheral_context(
                                            analysis, prepared['context'], 0, 0, 0, 0,
                                            character_only=True, peripheral_enabled=False,
                                            store=prepared.get('compact', {}).get('facts'))
            visibility = {'schema': 'spatialdirector.character_visibility/1',
                          'peripheral_enabled': False, 'characters': visibility['characters'],
                          'shots': [{'shot_id': shot['shot_id'], 'start_s': shot['start_s'], 'end_s': shot['end_s'],
                                     'initial': ({'frame_index': shot['initial']['frame_index'],
                                                  'time_s': shot['initial']['time_s'],
                                                  'characters': shot['initial']['characters']} if shot['initial'] else None),
                                     'changes': [{k: v for k, v in change.items() if k in ('frame_index', 'time_s', 'characters')}
                                                 for change in shot['changes'] if 'characters' in change]}
                                    for shot in visibility['shots']],
                          'method': visibility['method']['character_visibility']}
            peripheral = '[CHARACTER VISIBILITY]\n\n' + json.dumps(visibility, ensure_ascii=False, separators=(',', ':')) + '\n\n[/CHARACTER VISIBILITY]\n\n'
        return prepared["prefix"] + peripheral + prepared["suffix"]


def compiler_input(prompt, analysis, spatial=None, context=None, report_object_occlusion=True, full_spatial_context=True, strict_visibility=True, peripheral_vision=False, peripheral_horizontal=DEFAULT_PERIPHERAL_HORIZONTAL, peripheral_vertical=DEFAULT_PERIPHERAL_VERTICAL, peripheral_left=None, peripheral_right=None):
    prepared = prepare_compiler_input(prompt, analysis, spatial, context, report_object_occlusion,
                                      full_spatial_context, strict_visibility,
                                      peripheral_vision or bool(analysis["scene"].get("characters")))
    try:
        return finish_compiler_input(prepared, analysis, peripheral_vision, peripheral_horizontal,
                                     peripheral_vertical, peripheral_left, peripheral_right)
    finally:
        prepared["context"].saved_buffers = None
        prepared["context"].peripheral_status = None
