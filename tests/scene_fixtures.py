"""Scene, camera and storyboard builders shared by the SpatialDirector tests."""

import json

from spatial_director.camera import CAMERA_SCHEMA, read_camera
from spatial_director.projection import analyze_scene, summarize_shot

SCENE_SCHEMA = "sceneforge.resolved_spatial_scene/1"


def box(object_id, name, position, size, orientation_deg=0, primitive_type="box"):
    return {"id": object_id, "name": name, "primitive_type": primitive_type,
            "occlusion_geometry": {"mode": "solid"},
            "position": {"x": position[0], "y": position[1], "z": position[2]},
            "size": {"x": size[0], "y": size[1], "z": size[2]},
            "orientation_deg": orientation_deg}


def character(char_id, name, position, size=(0.5, 1.68, 0.4), orientation_deg=0, picture="", present=True):
    return {"char_id": char_id, "object_id": "obj_" + char_id, "name": name, "picture": picture,
            "height_m": size[1], "eye_height_m": size[1] - 0.1, "posture": "standing",
            "position": {"x": position[0], "y": position[1], "z": position[2]},
            "base_y": position[1], "size": {"x": size[0], "y": size[1], "z": size[2]},
            "orientation_deg": orientation_deg, "present_in_take": present, "moves_during_take": False}


def scene(objects=(), characters=(), walls=(), openings=()):
    return {"schema": SCENE_SCHEMA, "coordinate_system": {}, "frame_check": {},
            "geometry": {"walls": list(walls), "openings": list(openings), "objects": list(objects)},
            "characters": list(characters), "movement_in_take": [], "limitations": [],
            "unknown_anchor_object_ids": []}


def keyframe(time_s, position, look_at, fov=34.0):
    return {"time_s": time_s, "position_m": list(position), "look_at_m": list(look_at), "fov_y_deg": fov}


def shot(shot_id, start, end, keyframes, mode="metric"):
    return {"shot_id": shot_id, "start_s": start, "end_s": end, "mode": mode, "keyframes": keyframes}


def camera_doc(shots, duration=10, aspect="16:9", schema=CAMERA_SCHEMA):
    document = {"schema": schema, "duration_s": duration, "shots": shots}
    if aspect is not None:
        document["aspect_ratio"] = aspect
    return document


def storyboard(camera, prompt="A room with four people."):
    return (prompt + "\n\n[CAMERA JSON]\n\n" + json.dumps(camera, indent=2) + "\n\n[/CAMERA JSON]\n")


def static_camera(position, target, fov=34.0):
    return [keyframe(0, position, target, fov)]


def analyze(scene_doc, camera, duration=10):
    parsed, prompt = read_camera(storyboard(camera))
    return analyze_scene(scene_doc, parsed, duration), prompt


def summaries(shot_analysis):
    return {summary["entity"].key: summary for summary in summarize_shot(shot_analysis)}
