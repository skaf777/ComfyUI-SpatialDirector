"""An opaque semantic proxy in the camera and world frame of a resolved JiT shot."""

from copy import copy
import numpy as np
import torch

from .. import projection, render
from ..display_names import entity_id, scene_records
from ..jit_world_data import surface_lookup
from ..spatial_masks import picture_ordinal

# Mundo proxy/renderer.py, revision cacb2cf.
PALETTE = {
    k: tuple(bytes.fromhex(v))
    for k, v in {
        "unknown": "30343b",
        "object": "eeeeee",
        "human": "f39442",
        "new_object": "f39442",
        "vehicle": "c66b63",
        "floor": "707070",
        "wall": "a9b6c6",
        "ceiling": "bba2dc",
        "window": "56c8d8",
        "door": "ad7756",
        "door_leaf": "ad7756",
        "glass_panel": "eeeeee",
        "glass_door": "ad7756",
        "sky": "6495ed",
        "water": "237dbe",
        "terrain": "a58b68",
        "road_paved": "707070",
        "vegetation": "509650",
        "building_structure": "8798ad",
        "infrastructure": "eb871e",
        "animal": "cd964b",
    }.items()
}


def category(entity, raw):
    if entity.is_character:
        return "new_object" if entity.is_rigid else "human"
    for value in (raw.get("category"), raw.get("type"), entity.primitive, entity.kind):
        if str(value).lower() in PALETTE:
            return str(value).lower()
    return "unknown"


def render_shot(scene_json, packet, shot_index):
    scene = projection.read_scene(scene_json)
    doc = packet.unpack()
    if doc["status"] != "ready":
        raise ValueError(f"JiT world data unavailable: {doc['diagnostics']}")
    frames = doc["frames"]
    if shot_index:
        frames = [f for f in frames if f["shot_index"] >= shot_index]
    if not frames:
        raise ValueError(f"No Mundo previs frames available starting at shot {shot_index}.")
    cuts = [i for i in range(1, len(frames)) if frames[i]["shot_index"] != frames[i-1]["shot_index"]]
    tracks = {t["track_id"]: t for t in doc["tracks"]}
    records = {entity_id(k, r): (k, r) for k, r in scene_records(scene)}
    if tracks.keys() != records.keys():
        raise ValueError("SCENE_JSON and JIT_WORLD_DATA describe different tracks")
    entities = []
    for e in projection.scene_entities(scene, []):
        track = tracks[e.key]
        if (
            track["kind"] != e.kind
            or picture_ordinal(e.picture) != track["picture_index"]
            or not np.allclose(e.center, track["position"])
            or not np.allclose(np.array(e.half) * 2, track["size"])
            or not np.allclose(e.right, track["right"])
            or not np.allclose(e.forward, track["forward"])
        ):
            raise ValueError(f"Scene geometry or binding differs from JiT track {e.key}")
        if not track["present"]:
            continue
        # An open prop has a declared proxy volume. A passage marker has no material.
        raw = records[e.key][1]
        is_passage = any(
            str(value).lower() in {"opening", "door", "door_leaf", "glass_door", "window"}
            for value in (e.primitive, raw.get("type"), raw.get("category"))
        )
        if (e.occlusion_geometry or {}).get("mode") == "open" and e.kind == "object" and not is_passage:
            e = copy(e)
            e.occlusion_geometry = {"mode": "solid"}
        entities.append(e)
    mesh, ranges = render.build_mesh(entities, with_ranges=True)
    lut, owners = surface_lookup(mesh, ranges)
    backdrop = "sky" if scene.get("open_sky") is True else "unknown"
    colors = (
        np.array(
            [PALETTE[backdrop]] + [PALETTE[category(e, records[e.key][1])] for e, _, _ in ranges], np.float32
        )
        / 255
    )
    h, w = 480, 640
    background = np.zeros((h, w, 3), np.float32)
    rgb = np.empty((len(frames), h, w, 3), np.float32)
    ids = np.empty(rgb.shape[:-1], np.min_scalar_type(len(owners)))
    actors = {e.key: e for e in entities if e.is_character}
    for i, f in enumerate(frames):
        poses = {p["track_id"]: p for p in f["character_poses"]}
        if poses.keys() != actors.keys():
            raise ValueError("Per-frame character membership differs from scene geometry")
        moved = []
        for key, p in poses.items():
            actor = copy(actors[key])
            actor.center, actor.right, actor.forward = (tuple(p[k]) for k in ("position", "right", "forward"))
            if actor.is_rigid:
                actor.up = tuple(np.cross(actor.forward, actor.right))
            moved.append(actor)
        pose = projection.pose_from_frame(dict(f, projection=f["calibration"]))
        actual = render.transform_character_mesh(mesh, ranges, moved)
        _, depth, surfaces, normals = render._render_buffers(
            pose, actual, w, h, background, floor=scene.get("scene_type") != "SPACE"
        )
        ids[i] = lut[surfaces]
        rgb[i] = colors[ids[i]]
        rgb[i][(surfaces == 0) & (depth > 0)] = np.array(PALETTE["floor"]) / 255
        render._outline(rgb[i], depth, surfaces, normals)
    bindings = [
        dict(
            track_id=k,
            picture_index=t["picture_index"],
            kind=t["kind"],
            present=t["present"],
            role="reference" if t["kind"] == "character" else "context",
        )
        for k, t in tracks.items()
    ]
    return torch.from_numpy(rgb), dict(
        ids=ids,
        owners=owners,
        tracks=bindings,
        shot_index=shot_index,
        cut_frames=cuts,
        first_frame=frames[0]["frame_index"],
        fps=24,
    )
