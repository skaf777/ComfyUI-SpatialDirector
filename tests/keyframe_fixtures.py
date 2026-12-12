"""Fixtures for the cinematic keyframe tests.

The debug payload and the fact contract below are the shapes the real nodes write; they are
built here so the routing, validation and native attachment can be tested without a Render,
a language model or a GPU. Nothing in this file is a substitute for a real take.
"""

import base64
import json

from spatial_director.debug_map import DEBUG_SCHEMA

# 4x3 PNG, a plain tan card image.
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAQAAAADCAIAAAA7ljmRAAAAE0lEQVR4nGO8tKWHAQaY4Cx0DgBNfAIYUNEqqwAAAABJRU5ErkJggg==")

FPS = 24

# The LAB-03 take described in the task: three shots, 0-239 of 240 frames at 24 fps.
LAB03_SHOTS = (
    {"shot_id": "shot_01", "index": 1, "start_s": 0.0, "end_s": 3.333,
     "frame_start": 0, "frame_end_exclusive": 79, "mode": "ots",
     "subject": {"char_id": "chara", "view": "three_quarter", "side": "left"},
     "ots": {"foreground_id": "chara", "target_id": "irma", "side": "left"}},
    {"shot_id": "shot_02", "index": 2, "start_s": 3.333, "end_s": 7.0,
     "frame_start": 80, "frame_end_exclusive": 167, "mode": "subject_relative",
     "subject": {"char_id": "chara", "view": "three_quarter", "side": "left"},
     "ots": None},
    {"shot_id": "shot_03", "index": 3, "start_s": 7.0, "end_s": 10.0,
     "frame_start": 168, "frame_end_exclusive": 239, "mode": "metric",
     "subject": None, "ots": None},
)

LAB03_ENTITIES = (
    {"key": "chara", "name": "Chara", "label": "Chara", "kind": "character",
     "center": [0.0, 0.9, 0.0], "half": [0.25, 0.9, 0.2], "present": True},
    {"key": "irma", "name": "Irma", "label": "Irma", "kind": "character",
     "center": [1.2, 0.9, 0.0], "half": [0.25, 0.9, 0.2], "present": True},
    {"key": "niza", "name": "Niza", "label": "Niza", "kind": "character",
     "center": [-1.2, 0.9, 0.0], "half": [0.25, 0.9, 0.2], "present": True},
    {"key": "tair", "name": "Tair", "label": "Tair", "kind": "character",
     "center": [0.0, 0.9, 1.4], "half": [0.25, 0.9, 0.2], "present": True},
    {"key": "table", "name": "worktop", "label": "worktop", "kind": "object",
     "center": [0.0, 0.75, 0.6], "half": [0.8, 0.03, 0.4], "present": True},
)


def debug_payload(shots=LAB03_SHOTS, entities=LAB03_ENTITIES, frame_count=240):
    return {
        "schema": DEBUG_SCHEMA,
        "scene_schema": "spatialdirector.scene/1",
        "camera_schema": "spatialdirector.camera/1",
        "fps": FPS,
        "duration_s": frame_count / FPS,
        "frame_count": frame_count,
        "aspect_ratio": 16 / 9,
        "aspect_text": "16:9",
        "scene_json": "",
        "entities": [dict(entity) for entity in entities],
        "shots": [dict(shot) for shot in shots],
        "frames": [],
        "character_orientations": [],
        "character_states": [],
        "character_trajectories": {},
        "character_motion": [],
    }


def debug_json(**kwargs) -> str:
    return json.dumps(debug_payload(**kwargs), ensure_ascii=False)


def library_document(cards, library_id="LAB03", revision=4):
    return {"schema": "spatialdirector.shot_library/1", "library_id": library_id,
            "revision": revision, "cards": list(cards), "present": True}


def card(code, description, *, enabled=True, card_id=None, sha256=None, metadata=None):
    entry = {
        "card_id": card_id or (code.lower() + "-id"),
        "code": code,
        "image_file": (card_id or (code.lower() + "-id")) + ".png",
        "description": description,
        "enabled": enabled,
        "sha256": sha256 or "",
    }
    if metadata is not None:
        entry["metadata"] = metadata
    return entry


def library_json(cards, **kwargs) -> str:
    return json.dumps(library_document(cards, **kwargs), ensure_ascii=False)


def storyboard(bindings, *, camera=True, body="Chara watches Irma across the worktop."):
    """A storyboard answer in the shape the storyboarder returns."""
    parts = [body]
    if camera:
        parts.append("[CAMERA JSON]")
        parts.append(json.dumps({
            "schema": "spatialdirector.camera/1",
            "duration_s": 10.0,
            "aspect_ratio": "16:9",
            "shots": [
                {"shot_id": "shot_01", "start_s": 0.0, "end_s": 3.333, "mode": "ots",
                 "subject": {"char_id": "chara", "view": "three_quarter", "side": "left"},
                 "foreground_id": "chara", "target_id": "irma",
                 "keyframes": [{"time_s": 0.0, "position_m": [0, 1.5, -2], "look_at_m": [1, 1, 0],
                                "fov_y_deg": 40}]},
                {"shot_id": "shot_02", "start_s": 3.333, "end_s": 7.0, "mode": "subject_relative",
                 "subject": {"char_id": "chara", "view": "three_quarter", "side": "left"},
                 "keyframes": [{"time_s": 3.333, "distance_m": 1.2, "vertical_angle_deg": 3.0,
                                "fov_y_deg": 45}]},
                {"shot_id": "shot_03", "start_s": 7.0, "end_s": 10.0, "mode": "metric",
                 "keyframes": [{"time_s": 7.0, "position_m": [0, 1.6, -3], "look_at_m": [0, 1, 0],
                                "fov_y_deg": 55}]},
            ],
            "character_actions": [],
        }, ensure_ascii=False))
        parts.append("[/CAMERA JSON]")
    if bindings is not None:
        parts.append("[KEYFRAME BINDINGS]")
        parts.append(json.dumps({
            "schema": "spatialdirector.keyframe_bindings/1",
            "bindings": bindings,
        }, ensure_ascii=False, indent=2))
        parts.append("[/KEYFRAME BINDINGS]")
    return "\n\n".join(parts)


def binding(shot_id, card_id, anchor="shot_start", reason="fit"):
    return {"shot_id": shot_id, "card_id": card_id, "anchor": anchor, "reason": reason}
