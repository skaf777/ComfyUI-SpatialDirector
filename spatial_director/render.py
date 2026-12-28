"""Software graybox renderer for the previs frames.

The mesh is built once from the entities of SCENE_JSON: scene primitives as boxes, cylinders or ellipsoids,
characters as static mannequins of boxes. Every frame is a z-buffered raster of that mesh through the camera
pose of its global frame slot, over an analytic floor plane. No textures, no lighting animation, no video file.
"""

import math
from collections import OrderedDict
from copy import copy
from functools import lru_cache
import zlib

import numpy as np

from .projection import (HEAD_BASE, HEAD_DEPTH, HEAD_HEIGHT, HEAD_WIDTH, NEAR_CLIP, CameraPose, face_parts, _to_camera)
from .parallel import ordered_map
from .jit_world_data import collect_areas, invalid_packet, make_packet, surface_lookup
from .spatial_masks import build_wall_lut, finalize_packet

WIDTH = 640
HEIGHT = 360
AMBIENT = 0.48
LIGHT = np.array([-0.42, 0.82, 0.39], dtype=np.float32)
LIGHT = LIGHT / np.linalg.norm(LIGHT)
WALL_COLOR = (0.78, 0.80, 0.82)
OPENING_COLOR = (0.34, 0.35, 0.38)
FLOOR_COLOR = np.array([0.30, 0.32, 0.35], dtype=np.float32)
CONTRAST_AMBIENT = 0.35
SKY_TOP = np.array([0.17, 0.18, 0.21], dtype=np.float32)
SKY_BOTTOM = np.array([0.09, 0.09, 0.11], dtype=np.float32)
CHARACTER_PALETTE = (
    ("red", (0.86, 0.36, 0.32)),
    ("blue", (0.30, 0.55, 0.86)),
    ("green", (0.38, 0.76, 0.46)),
    ("gold", (0.90, 0.74, 0.28)),
    ("violet", (0.66, 0.45, 0.82)),
    ("teal", (0.34, 0.76, 0.78)),
    ("pink", (0.88, 0.55, 0.72)),
    ("orange", (0.92, 0.52, 0.20)),
)

# Box corners in the local frame, then faces as quads wound outwards.
# Surfaces sharing one plane (a deck on the floor, two box tops at one height) are ordered for the picture only.
COINCIDENT_GAP_M = 0.001
COINCIDENT_MIN_AREA = 1e-3
COINCIDENT_STEP = 3e-4  # relative depth; rounding in the depth buffer stays below it
COINCIDENT_MAX_RANK = 8
BOX_CORNERS = ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
               (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))
BOX_QUADS = ((4, 5, 6, 7), (1, 0, 3, 2), (5, 1, 2, 6), (0, 4, 7, 3), (3, 7, 6, 2), (0, 1, 5, 4))


class Mesh:
    __slots__ = ("vertices", "triangles", "normals", "centers", "colors", "parts")

    def __init__(self, vertices, triangles, colors, parts):
        self.parts = np.asarray(parts, dtype=np.int32)
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.triangles = np.asarray(triangles, dtype=np.int32)
        if len(self.triangles) == 0:
            self.normals = np.zeros((0, 3), dtype=np.float32)
            self.centers = np.zeros((0, 3), dtype=np.float32)
            self.colors = np.zeros((0, 3), dtype=np.float32)
            return
        corners = self.vertices[self.triangles]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        lengths = np.linalg.norm(normals, axis=1)
        lengths[lengths == 0] = 1.0
        self.normals = normals / lengths[:, None]
        self.centers = corners.mean(axis=1)
        shade = AMBIENT + (1.0 - AMBIENT) * np.clip(self.normals @ LIGHT, 0.0, None)
        self.colors = np.asarray(colors, dtype=np.float32) * shade[:, None]


# --- mesh building ---------------------------------------------------------------------------------------------------

def _append_quad(out, a, b, c, d, color):
    vertices, triangles, colors = out
    start = len(vertices)
    vertices.extend((a, b, c, d))
    triangles.extend(((start, start + 1, start + 2), (start, start + 2, start + 3)))
    colors.extend((color, color))


def _append_box(out, center, right, forward, size, color, up=(0, 1, 0)):
    half_x, half_y, half_z = size[0] / 2, size[1] / 2, size[2] / 2
    corners = []
    for sign_x, sign_y, sign_z in BOX_CORNERS:
        corners.append(tuple(center[i] + right[i] * sign_x * half_x + up[i] * sign_y * half_y + forward[i] * sign_z * half_z for i in range(3)))
    for quad in BOX_QUADS:
        _append_quad(out, corners[quad[0]], corners[quad[1]], corners[quad[2]], corners[quad[3]], color)


def _append_cylinder(out, center, right, forward, half_x, half_y, half_z, color, segments=16):
    vertices, triangles, colors = out
    rings = []
    for level in (-1, 1):
        ring = []
        for step in range(segments):
            angle = 2 * math.pi * step / segments
            ring.append((center[0] + right[0] * math.cos(angle) * half_x
                         + forward[0] * math.sin(angle) * half_z,
                         center[1] + level * half_y,
                         center[2] + right[2] * math.cos(angle) * half_x
                         + forward[2] * math.sin(angle) * half_z))
        rings.append(ring)
    bottom, top = rings
    for step in range(segments):
        nxt = (step + 1) % segments
        _append_quad(out, bottom[step], top[step], top[nxt], bottom[nxt], color)
    for level, ring in ((-1, bottom), (1, top)):
        middle = (center[0], center[1] + level * half_y, center[2])
        start = len(vertices)
        vertices.append(middle)
        vertices.extend(ring)
        for step in range(segments):
            nxt = (step + 1) % segments
            if level < 0:
                triangles.append((start, start + 1 + step, start + 1 + nxt))
            else:
                triangles.append((start, start + 1 + nxt, start + 1 + step))
            colors.append(color)


def _append_sphere(out, center, half, color, segments=16, rings=8, right=(1, 0, 0), forward=(0, 0, 1)):
    vertices, triangles, colors = out
    grid = []
    for ring in range(rings + 1):
        lat = -math.pi / 2 + math.pi * ring / rings
        row = []
        for step in range(segments):
            lon = 2 * math.pi * step / segments
            local_x = math.cos(lat) * math.cos(lon) * half[0]
            local_z = math.cos(lat) * math.sin(lon) * half[2]
            row.append((center[0] + local_x * right[0] + local_z * forward[0],
                        center[1] + math.sin(lat) * half[1],
                        center[2] + local_x * right[2] + local_z * forward[2]))
        grid.append(row)
    base = len(vertices)
    for row in grid:
        vertices.extend(row)
    for ring in range(rings):
        for step in range(segments):
            nxt = (step + 1) % segments
            first = base + ring * segments + step
            second = base + ring * segments + nxt
            third = base + (ring + 1) * segments + nxt
            fourth = base + (ring + 1) * segments + step
            triangles.append((first, fourth, third))
            triangles.append((first, third, second))
            colors.extend((color, color))


def character_colors(entities):
    """Stable (name, rgb) per character: crc32 of its id, moved on when two ids land on the same colour."""
    colors = {}
    used = set()
    for entity in sorted((item for item in entities if item.is_character), key=lambda item: item.key):
        start = zlib.crc32(entity.key.encode("utf-8")) % len(CHARACTER_PALETTE)
        for offset in range(len(CHARACTER_PALETTE)):
            index = (start + offset) % len(CHARACTER_PALETTE)
            if index not in used:
                used.add(index)
                colors[entity.key] = CHARACTER_PALETTE[index]
                break
    return colors


def character_palette(entities):
    return {key: rgb for key, (name, rgb) in character_colors(entities).items()}


def _tint(color, factor):
    return tuple(channel * factor for channel in color)


def _mannequin(out, entity, color):
    base = (entity.center[0], entity.center[1] - entity.half[1], entity.center[2])
    right, forward = entity.right, entity.forward
    width, height, depth = entity.half[0] * 2, entity.half[1] * 2, entity.half[2] * 2
    dark = _tint(color, 0.35)
    legs = _tint(color, 0.82)

    def part(local_x, local_y, local_z, size, part_color):
        center = (base[0] + right[0] * local_x + forward[0] * local_z,
                  base[1] + local_y,
                  base[2] + right[2] * local_x + forward[2] * local_z)
        _append_box(out, center, right, forward, size, part_color)

    for side in (-1, 1):
        part(side * 0.22 * width, 0.23 * height, 0.0, (0.14 * width, 0.46 * height, 0.36 * depth), legs)
    part(0.0, 0.63 * height, 0.0, (0.60 * width, 0.34 * height, 0.52 * depth), color)
    part(0.0, 0.455 * height, 0.0, (0.62 * width, 0.035 * height, 0.54 * depth), dark)
    for side in (-1, 1):
        part(side * 0.395 * width, 0.62 * height, 0.0, (0.13 * width, 0.36 * height, 0.30 * depth), color)
    part(0.0, 0.82 * height, 0.0, (0.10 * width, 0.04 * height, 0.20 * depth), color)
    part(0.0, (HEAD_BASE + HEAD_HEIGHT / 2) * height, 0.0,
         (HEAD_WIDTH * width, HEAD_HEIGHT * height, HEAD_DEPTH * depth), color)
    part(0.0, 0.63 * height, 0.27 * depth, (0.24 * width, 0.10 * height, 0.02 * depth), dark)
    for kind, local_x, local_y, local_z, size in face_parts(entity):
        part(local_x, local_y, local_z, size,
             _tint(color, 0.82) if kind == "nose" else (0.05, 0.05, 0.06))


def _entity_color(entity, index):
    if entity.kind == "wall":
        return WALL_COLOR
    if entity.kind == "opening":
        return OPENING_COLOR
    shade = 0.55 + 0.07 * (index % 4)
    return (shade, shade * 0.985, shade * 0.95)


def occlusion_mode(geometry):
    """Canonical occlusion mode: solid, open, components or None when unspecified."""
    mode = geometry.get("mode") if isinstance(geometry, dict) else None
    if isinstance(mode, str):
        mode = mode.strip().lower()
    if mode in ("custom", "compound", "parts"):
        return "components"
    return mode if mode in ("solid", "open", "components") else None


def opaque_components(entity):
    """Opaque solids in world coordinates; placement bounds are never implicit object solids."""
    geometry = entity.occlusion_geometry
    mode = occlusion_mode(geometry)
    if mode == "solid":
        # Any primitive without its own surface (door, window, untyped object) occupies
        # its bounds as a box; box, cylinder and sphere keep their measured shape.
        primitive = entity.primitive if entity.primitive in ("box", "cylinder", "sphere") else "box"
        return [(primitive, entity.center, entity.half, entity.right, entity.forward)]
    if mode != "components" or not isinstance(geometry.get("components"), list):
        return []
    result = []
    for component in geometry["components"]:
        if not isinstance(component, dict) or component.get("primitive_type") not in ("box", "cylinder", "sphere"):
            continue
        offset, size = component.get("center"), component.get("size")
        if not isinstance(offset, dict) or not isinstance(size, dict):
            continue
        values = [offset.get(a) for a in "xyz"] + [size.get(a) for a in "xyz"]
        angle = component.get("orientation_deg", 0)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in values + [angle]) or min(values[3:]) <= 0:
            continue
        x, y, z = values[:3]
        center = (entity.center[0] + x * entity.right[0] + z * entity.forward[0],
                  entity.center[1] + y,
                  entity.center[2] + x * entity.right[2] + z * entity.forward[2])
        yaw = math.radians(angle)
        right = (math.cos(yaw) * entity.right[0] - math.sin(yaw) * entity.forward[0], 0,
                 math.cos(yaw) * entity.right[2] - math.sin(yaw) * entity.forward[2])
        forward = (math.sin(yaw) * entity.right[0] + math.cos(yaw) * entity.forward[0], 0,
                   math.sin(yaw) * entity.right[2] + math.cos(yaw) * entity.forward[2])
        result.append((component["primitive_type"], center, tuple(v / 2 for v in values[3:]), right, forward))
    return result


def uses_visual_proxy(entity):
    """The object has placement bounds but no complete authored visual surface."""
    return (not entity.is_character and entity.kind not in ('opening', 'placeholder')
            and occlusion_mode(entity.occlusion_geometry) in ('open', 'components'))


@lru_cache(maxsize=512)
def visual_proxy_mesh(entity):
    """Approximate visual surface from placement bounds; never used as an occluder."""
    out = ([], [], [])
    _append_box(out, entity.center, entity.right, entity.forward,
                tuple(2 * value for value in entity.half), (0.65, 0.65, 0.65))
    return Mesh(out[0], out[1], out[2], [0] * len(out[1]))


def _visual_proxy_layer(pose, entity, width, height, background, depth, ids=None, owner=None):
    """Depth-tested decorative bounds; these never write to the physical buffers."""
    color, proxy_depth, proxy_ids, normals = _render_buffers(
        pose, visual_proxy_mesh(entity), width, height, background, floor=False)
    isolated = proxy_ids != 0
    unobstructed = proxy_depth >= depth - 1e-6
    if ids is not None and owner is not None:
        unobstructed |= ids == owner
    return isolated, isolated & unobstructed, color, normals


def visual_proxy_masks(pose, entity, width, height, background, depth, ids=None, owner=None):
    """Isolated proxy and its visible part, depth-tested only against physical geometry."""
    proxy_ids, proxy_depth = _render_id_depth_buffers(pose, visual_proxy_mesh(entity), width, height, background, floor=False)
    isolated = proxy_ids != 0
    unobstructed = proxy_depth >= depth - 1e-6
    if ids is not None and owner is not None:
        unobstructed |= ids == owner
    visible = isolated & unobstructed
    return isolated, visible


def _proxy_edges(mask, normals, width):
    """Draw silhouette and face creases at the requested width inside the proxy."""
    silhouette = np.zeros(mask.shape, dtype=bool)
    creases = np.zeros(mask.shape, dtype=bool)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        boundary = mask[a] != mask[b]
        silhouette[a] |= boundary & mask[a]
        silhouette[b] |= boundary & mask[b]
        crease = mask[a] & mask[b] & (np.sum(normals[a] * normals[b], axis=-1) < .9)
        creases[a] |= crease

    def expand(edge, offsets):
        horizontal = np.zeros_like(edge)
        expanded = np.zeros_like(edge)
        for dx in offsets:
            xa, xb = max(0, dx), min(mask.shape[1], mask.shape[1] + dx)
            if xa < xb:
                horizontal[:, xa:xb] |= edge[:, xa-dx:xb-dx]
        for dy in offsets:
            ya, yb = max(0, dy), min(mask.shape[0], mask.shape[0] + dy)
            if ya < yb:
                expanded[ya:yb, :] |= horizontal[ya-dy:yb-dy, :]
        return expanded

    width = max(1, int(width))
    before = (width - 1) // 2
    return (expand(silhouette, range(1-width, width)) |
            expand(creases, range(-before, width-before))) & mask


@lru_cache(maxsize=512)
def opaque_triangles(entity):
    mesh = build_mesh([entity])
    return mesh.vertices[mesh.triangles].astype(np.float64)


def build_mesh(entities, with_ranges=False):
    out = ([], [], [])
    palette = character_palette(entities)
    parts = []
    part_id = 0
    ranges = []
    for index, entity in enumerate(entities):
        if entity.kind in ("opening", "placeholder"):
            continue
        if entity.is_rigid and not entity.present:
            continue
        first = len(out[1])
        if entity.is_character and not entity.is_rigid:
            color = np.asarray(palette.get(entity.key, CHARACTER_PALETTE[-1][1]), dtype=np.float32)
            gray = float(np.dot(color, (0.2126, 0.7152, 0.0722)))
            color = tuple(np.clip(gray + (color - gray) * 1.3, 0.0, 1.0))
            start = len(out[1])
            _mannequin(out, entity, color)
            count = len(out[1]) - start
            parts.extend(part_id + i // 12 for i in range(count))
            part_id += (count + 11) // 12
            ranges.append((entity, first, len(out[1])))
            continue
        start = len(out[1])
        color = _entity_color(entity, index)
        for primitive, center, half, right, forward in opaque_components(entity):
            size = tuple(2 * value for value in half)
            if primitive == "cylinder":
                _append_cylinder(out, center, right, forward, *half, color)
            elif primitive == "sphere":
                _append_sphere(out, center, half, color, right=right, forward=forward)
            else:
                _append_box(out, center, right, forward, size, color, up=entity.up if entity.is_rigid else (0, 1, 0))
        parts.extend([part_id] * (len(out[1]) - start))
        part_id += 1
        ranges.append((entity, first, len(out[1])))
    mesh = Mesh(out[0], out[1], out[2], parts)
    return (mesh, ranges) if with_ranges else mesh


def transform_character_mesh(mesh, ranges, entities):
    """Copy and rotate only character vertices; static triangles stay unchanged."""
    actual = {entity.key: entity for entity in entities}
    result = Mesh.__new__(Mesh)
    result.vertices = mesh.vertices.copy()
    result.normals = mesh.normals.copy()
    result.centers = mesh.centers.copy()
    result.colors = mesh.colors.copy()
    result.triangles, result.parts = mesh.triangles, mesh.parts
    for original, start, end in ranges:
        if not original.is_character or original.key not in actual:
            continue
        entity = actual[original.key]
        if original.is_rigid:
            old_basis = np.column_stack((original.right, original.up, original.forward))
            new_basis = np.column_stack((entity.right, entity.up, entity.forward))
            rotation = new_basis @ old_basis.T
            vertices = np.unique(mesh.triangles[start:end])
            result.vertices[vertices] = (mesh.vertices[vertices] - original.center) @ rotation.T + entity.center
            result.normals[start:end] = mesh.normals[start:end] @ rotation.T
            result.centers[start:end] = (mesh.centers[start:end] - original.center) @ rotation.T + entity.center
            old_shade = AMBIENT + (1.0 - AMBIENT) * np.clip(mesh.normals[start:end] @ LIGHT, 0.0, None)
            new_shade = AMBIENT + (1.0 - AMBIENT) * np.clip(result.normals[start:end] @ LIGHT, 0.0, None)
            result.colors[start:end] *= (new_shade / old_shade)[:, None]
            continue
        old = math.atan2(original.forward[0], original.forward[2])
        new = math.atan2(entity.forward[0], entity.forward[2])
        delta = new - old
        if abs(delta) < 1e-12 and entity.center == original.center:
            continue
        co, si = math.cos(delta), math.sin(delta)
        vertices = np.unique(mesh.triangles[start:end])
        coordinates = result.vertices[vertices] - np.asarray(original.center, dtype=np.float32)
        x, z = coordinates[:, 0].copy(), coordinates[:, 2].copy()
        coordinates[:, 0], coordinates[:, 2] = co*x + si*z, -si*x + co*z
        result.vertices[vertices] = coordinates + np.asarray(entity.center, dtype=np.float32)
        normals = result.normals[start:end]
        x, z = normals[:, 0].copy(), normals[:, 2].copy()
        normals[:, 0], normals[:, 2] = co*x + si*z, -si*x + co*z
        centers = result.centers[start:end] - np.asarray(original.center, dtype=np.float32)
        x, z = centers[:, 0].copy(), centers[:, 2].copy()
        centers[:, 0], centers[:, 2] = co*x + si*z, -si*x + co*z
        result.centers[start:end] = centers + np.asarray(entity.center, dtype=np.float32)
        old_shade = AMBIENT + (1.0 - AMBIENT) * np.clip(mesh.normals[start:end] @ LIGHT, 0.0, None)
        new_shade = AMBIENT + (1.0 - AMBIENT) * np.clip(normals @ LIGHT, 0.0, None)
        result.colors[start:end] *= (new_shade / old_shade)[:, None]
    return result


def _contrast_mesh(mesh, ranges):
    """Recolour the environment without modifying the shared analysis mesh."""
    result = Mesh.__new__(Mesh)
    for name in ("vertices", "triangles", "normals", "centers", "parts"):
        setattr(result, name, getattr(mesh, name))
    result.colors = mesh.colors.copy()
    top = np.array((0.82, 0.84, 0.76), dtype=np.float32)
    side = np.array((0.55, 0.60, 0.62), dtype=np.float32)
    end_color = np.array((0.35, 0.43, 0.47), dtype=np.float32)
    bottom = np.array((0.24, 0.28, 0.30), dtype=np.float32)
    for entity, start, end in ranges:
        if entity.is_character:
            continue
        normals = mesh.normals[start:end]
        if entity.kind == "wall":
            x = np.abs(normals[:, 0]) >= np.abs(normals[:, 2])
            colors = np.where(x[:, None],
                              np.where((normals[:, 0] >= 0)[:, None], (0.74, 0.68, 0.52), (0.69, 0.60, 0.48)),
                              np.where((normals[:, 2] >= 0)[:, None], (0.53, 0.65, 0.72), (0.45, 0.57, 0.65)))
            colors = np.where((normals[:, 1] > 0.7)[:, None], top, colors)
            colors = np.where((normals[:, 1] < -0.7)[:, None], bottom, colors)
        else:
            nx = np.abs(normals @ np.asarray(entity.right, dtype=np.float32))
            nz = np.abs(normals @ np.asarray(entity.forward, dtype=np.float32))
            # A normal along the longer axis points at an end face.
            along = nx if entity.half[0] >= entity.half[2] else nz
            across = nz if entity.half[0] >= entity.half[2] else nx
            if entity.primitive in ("sphere", "cylinder"):
                horizontal = along + across
                weight = np.divide(along, horizontal, out=np.zeros_like(along), where=horizontal > 1e-6)
                lateral = side * (1 - weight[:, None]) + end_color * weight[:, None]
                vertical = np.abs(normals[:, 1:2])
                colors = lateral * (1 - vertical) + np.where(normals[:, 1:2] >= 0, top, bottom) * vertical
            else:
                colors = np.where((along >= across)[:, None], end_color, side)
                colors = np.where((normals[:, 1] > 0.7)[:, None], top, colors)
                colors = np.where((normals[:, 1] < -0.7)[:, None], bottom, colors)
        shade = CONTRAST_AMBIENT + (1.0 - CONTRAST_AMBIENT) * np.clip(normals @ LIGHT, 0.0, None)
        result.colors[start:end] = colors * shade[:, None]
    return result


# --- raster ----------------------------------------------------------------------------------------------------------

def _background(width, height):
    rows = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    return (SKY_TOP * (1.0 - rows) + SKY_BOTTOM * rows) * np.ones((1, width, 1), dtype=np.float32)


def _floor_depth(pose, width, height):
    """Inverse depth of the analytic floor, identical to the depth of ``_floor_layer``."""
    ndc_x = ((np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0)[None, :]
    ndc_y = (1.0 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2.0)[:, None]
    tan_half = pose.tan_half
    scale_x = tan_half * (width / height)
    right = np.asarray(pose.right, dtype=np.float32)
    up = np.asarray(pose.up, dtype=np.float32)
    forward = np.asarray(pose.forward, dtype=np.float32)
    direction_y = right[1] * ndc_x * scale_x + up[1] * ndc_y * tan_half + forward[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = -pose.position[1] / direction_y
    hit = np.isfinite(distance) & (distance > NEAR_CLIP)
    distance = np.where(hit, distance, 0.0).astype(np.float32)
    depth = np.zeros((height, width), dtype=np.float32)
    np.divide(1.0, distance, out=depth, where=hit)
    return depth


def _floor_layer(pose, width, height, background, contrast_previs=False):
    ndc_x = ((np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0)[None, :]
    ndc_y = (1.0 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2.0)[:, None]
    tan_half = pose.tan_half
    scale_x = tan_half * (width / height)
    right = np.asarray(pose.right, dtype=np.float32)
    up = np.asarray(pose.up, dtype=np.float32)
    forward = np.asarray(pose.forward, dtype=np.float32)
    direction_y = right[1] * ndc_x * scale_x + up[1] * ndc_y * tan_half + forward[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = -pose.position[1] / direction_y
    hit = np.isfinite(distance) & (distance > NEAR_CLIP)
    distance = np.where(hit, distance, 0.0).astype(np.float32)
    image = background.copy()
    np.copyto(image, FLOOR_COLOR, where=hit[..., None])
    if contrast_previs:
        direction_x = right[0] * ndc_x * scale_x + up[0] * ndc_y * tan_half + forward[0]
        direction_z = right[2] * ndc_x * scale_x + up[2] * ndc_y * tan_half + forward[2]
        world_x = pose.position[0] + distance * direction_x
        world_z = pose.position[2] + distance * direction_z
        # Approximate pixel footprint in metres; filter and fade unresolved grid lines.
        dx_y, dx_x = np.gradient(world_x)
        dz_y, dz_x = np.gradient(world_z)
        footprint = np.maximum(np.maximum(np.abs(dx_x), np.abs(dx_y)),
                               np.maximum(np.abs(dz_x), np.abs(dz_y)))
        footprint = np.maximum(footprint, 1e-5)
        nearest_x = np.abs(world_x - np.rint(world_x * 2.0) * 0.5)
        nearest_z = np.abs(world_z - np.rint(world_z * 2.0) * 0.5)
        coverage = np.clip((0.0075 + footprint * 0.5 - np.minimum(nearest_x, nearest_z)) / footprint, 0, 1)
        coverage *= np.clip((0.25 - footprint) / 0.15, 0, 1)
        floor_rgb = np.array((0.34, 0.36, 0.39), dtype=np.float32) + coverage[..., None] * np.array((0.23, 0.24, 0.24), dtype=np.float32)
        np.copyto(image, floor_rgb, where=hit[..., None])
    depth = np.zeros((height, width), dtype=np.float32)
    np.divide(1.0, distance, out=depth, where=hit)
    return image, depth


def _clip_near(triangle):
    polygon = []
    for index in range(3):
        current = triangle[index]
        following = triangle[(index + 1) % 3]
        current_in = current[2] > NEAR_CLIP
        following_in = following[2] > NEAR_CLIP
        if current_in:
            polygon.append(current)
        if current_in != following_in:
            ratio = (NEAR_CLIP - current[2]) / (following[2] - current[2])
            polygon.append(current + (following - current) * ratio)
    if len(polygon) < 3:
        return []
    if len(polygon) == 3:
        return [np.stack(polygon)]
    return [np.stack((polygon[0], polygon[i], polygon[i + 1])) for i in range(1, len(polygon) - 1)]


def _draw(image, depth, surface, normals, triangle, color, part, normal, tan_half, width, height):
    x_ndc = triangle[:, 0] / (triangle[:, 2] * tan_half * (width / height))
    y_ndc = triangle[:, 1] / (triangle[:, 2] * tan_half)
    screen_x = (x_ndc + 1.0) * 0.5 * width - 0.5
    screen_y = (1.0 - y_ndc) * 0.5 * height - 0.5
    inverse_z = 1.0 / triangle[:, 2]
    x0 = max(0, int(math.floor(screen_x.min())))
    x1 = min(width - 1, int(math.ceil(screen_x.max())))
    y0 = max(0, int(math.floor(screen_y.min())))
    y1 = min(height - 1, int(math.ceil(screen_y.max())))
    if x0 > x1 or y0 > y1:
        return
    area = ((screen_x[1] - screen_x[0]) * (screen_y[2] - screen_y[0])
            - (screen_x[2] - screen_x[0]) * (screen_y[1] - screen_y[0]))
    if abs(area) < 1e-9:
        return
    pixels_x = np.arange(x0, x1 + 1, dtype=np.float32)[None, :]
    pixels_y = np.arange(y0, y1 + 1, dtype=np.float32)[:, None]
    b0 = ((screen_x[1] - pixels_x) * (screen_y[2] - pixels_y)
          - (screen_x[2] - pixels_x) * (screen_y[1] - pixels_y)) / area
    b1 = ((screen_x[2] - pixels_x) * (screen_y[0] - pixels_y)
          - (screen_x[0] - pixels_x) * (screen_y[2] - pixels_y)) / area
    b2 = 1.0 - b0 - b1
    inside = (b0 >= -1e-6) & (b1 >= -1e-6) & (b2 >= -1e-6)
    if not inside.any():
        return
    values = b0 * inverse_z[0] + b1 * inverse_z[1] + b2 * inverse_z[2]
    target_depth = depth[y0:y1 + 1, x0:x1 + 1]
    update = inside & (values > target_depth)
    if not update.any():
        return
    if image is None:
        # Only IDs and depth are wanted: no colour or normal is written.
        np.copyto(target_depth, values, where=update, casting="same_kind")
        np.copyto(surface[y0:y1 + 1, x0:x1 + 1], part + 1, where=update)
        return
    target_depth[update] = values[update]
    image[y0:y1 + 1, x0:x1 + 1][update] = color
    surface[y0:y1 + 1, x0:x1 + 1][update] = part + 1
    normals[y0:y1 + 1, x0:x1 + 1][update] = normal


def _rasterize_cpu(image, depth, surface, normals, pose, mesh, width, height):
    if len(mesh.triangles) == 0:
        return
    offset = mesh.vertices - np.asarray(pose.position, dtype=np.float32)
    camera = np.stack((offset @ np.asarray(pose.right, dtype=np.float32),
                       offset @ np.asarray(pose.up, dtype=np.float32),
                       offset @ np.asarray(pose.forward, dtype=np.float32)), axis=1)
    facing = np.einsum("ij,ij->i", mesh.normals,
                       np.asarray(pose.position, dtype=np.float32) - mesh.centers)
    triangles = camera[mesh.triangles]
    z_values = triangles[:, :, 2]
    visible = (facing > 0) & (z_values.max(axis=1) > NEAR_CLIP)
    for index in np.nonzero(visible)[0]:
        triangle = triangles[index]
        if triangle[:, 2].min() <= NEAR_CLIP:
            for polygon in _clip_near(triangle):
                _draw(image, depth, surface, normals, polygon, mesh.colors[index], mesh.parts[index], mesh.normals[index], pose.tan_half, width, height)
        else:
            _draw(image, depth, surface, normals, triangle, mesh.colors[index], mesh.parts[index], mesh.normals[index], pose.tan_half, width, height)


def _rasterize(image, depth, surface, normals, pose, mesh, width, height):
    from .raster_backend import active_backend, CudaBackendError
    backend = active_backend()
    if backend is None:
        return _rasterize_cpu(image, depth, surface, normals, pose, mesh, width, height)
    try:
        backend.rasterize(image, depth, surface, normals, pose, mesh, width, height)
    except Exception as exc:
        raise CudaBackendError(str(exc)) from exc


@lru_cache(maxsize=16)
def _warp_indices(width, height, distortion):
    # The output corners need source rays up to 1 + 2*k times the nominal extent.
    overscan = 1 + 2 * max(0.0, distortion)
    inner_width = math.ceil(width * overscan) + 2
    inner_height = math.ceil(height * overscan) + 2
    x = ((np.arange(width, dtype=np.float64) + .5) * 2 / width - 1)[None, :]
    y = ((np.arange(height, dtype=np.float64) + .5) * 2 / height - 1)[:, None]
    factor = 1 + distortion * (x * x + y * y)
    source_x = np.rint((inner_width - 1) / 2 + x * factor * width / 2).astype(np.intp)
    source_y = np.rint((inner_height - 1) / 2 + y * factor * height / 2).astype(np.intp)
    return inner_width, inner_height, source_y, source_x


@lru_cache(maxsize=16)
def _warp_window(width, height, distortion):
    """Slices equal to the warp when it is a plain crop (no distortion), else ``None``."""
    _, _, source_y, source_x = _warp_indices(width, height, distortion)
    top, left = int(source_y[0, 0]), int(source_x[0, 0])
    if (np.array_equal(source_y, np.broadcast_to(np.arange(top, top + height)[:, None], source_y.shape))
            and np.array_equal(source_x, np.broadcast_to(np.arange(left, left + width)[None, :], source_x.shape))):
        return np.s_[top:top + height, left:left + width]
    return None


def _warp(buffer, width, height, distortion):
    """Nearest-neighbour sampling keeps ID, depth and colour at exactly the same ray."""
    window = _warp_window(width, height, distortion)
    if window is not None:
        return buffer[window].copy()
    _, _, source_y, source_x = _warp_indices(width, height, distortion)
    return buffer[source_y, source_x]


def coincident_surfaces(mesh, ranges):
    """Nearness factor per mesh part, or None when no two surfaces share one plane.

    Two faces in one plane have equal depth up to rounding, so the picture flips between them in
    stripes. The smaller surface is taken as lying on the larger one. People are left alone.
    """
    chosen = [np.arange(start, end) for entity, start, end in ranges
              if end > start and not (entity.is_character and not entity.is_rigid)]
    if not chosen:
        return None
    chosen = np.concatenate(chosen)
    corners = mesh.vertices[mesh.triangles[chosen]].astype(np.float64)
    size = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2
    keep = size > COINCIDENT_MIN_AREA
    corners, size = corners[keep], size[keep]
    normals, parts = mesh.normals[chosen][keep].astype(np.float64), mesh.parts[chosen][keep]
    low, high, centers = corners.min(axis=1), corners.max(axis=1), corners.mean(axis=1)
    area = np.bincount(parts, weights=size, minlength=int(mesh.parts.max()) + 1)
    below = {}
    for index in range(len(parts)):
        # The smaller part of each pair looks for the larger one under it.
        larger = (area[parts] > area[parts[index]]) | ((area[parts] == area[parts[index]]) & (parts < parts[index]))
        other = np.nonzero(larger & (normals @ normals[index] > 0.99999))[0]
        if not len(other):
            continue
        other = other[np.abs((centers[other] - centers[index]) @ normals[index]) < COINCIDENT_GAP_M]
        overlap = np.minimum(high[other], high[index]) - np.maximum(low[other], low[index])
        shared = (overlap.min(axis=1) > -COINCIDENT_GAP_M) & ((overlap > COINCIDENT_GAP_M).sum(axis=1) >= 2)
        if shared.any():
            below.setdefault(int(parts[index]), set()).update(int(value) for value in parts[other[shared]])
    if not below:
        return None
    rank = np.zeros(len(area), dtype=np.int32)
    for part in sorted(below, key=lambda value: (-area[value], value)):
        rank[part] = min(COINCIDENT_MAX_RANK, 1 + max(rank[value] for value in below[part]))
    return (1.0 + COINCIDENT_STEP * rank).astype(np.float32)


def _nearer_mesh(mesh, position, nearness):
    """Pull parts towards the eye along their own view rays: only the depth order changes, not the outline."""
    result = Mesh.__new__(Mesh)
    for name in ("triangles", "normals", "centers", "colors", "parts"):
        setattr(result, name, getattr(mesh, name))
    factor = np.ones(len(mesh.vertices), dtype=np.float32)
    factor[mesh.triangles] = nearness[mesh.parts][:, None]
    eye = np.asarray(position, dtype=np.float32)
    moved = factor != 1.0
    result.vertices = mesh.vertices.copy()
    result.vertices[moved] = eye + (mesh.vertices[moved] - eye) / factor[moved][:, None]
    return result


def _render_buffers(pose, mesh, width, height, background, floor=True, contrast_previs=False, nearness=None):
    inner_width, inner_height, _, _ = _warp_indices(width, height, pose.distortion)
    inner_pose = copy(pose)
    inner_pose.tan_half *= inner_height / height
    rows = np.minimum((np.arange(inner_height) * height / inner_height).astype(np.intp), height - 1)
    columns = np.minimum((np.arange(inner_width) * width / inner_width).astype(np.intp), width - 1)
    inner_background = background[rows[:, None], columns[None, :]].copy()
    if floor:
        image, depth = _floor_layer(inner_pose, inner_width, inner_height, inner_background, contrast_previs)
    else:
        image = inner_background
        depth = np.zeros((inner_height, inner_width), dtype=np.float32)
    surface = np.zeros((inner_height, inner_width), dtype=np.int32)
    normals = np.zeros((inner_height, inner_width, 3), dtype=np.float32)
    # A surface lying exactly on the floor covers it: the floor is drawn a hair further away.
    floor_depth = depth.copy()
    depth /= 1.0 + COINCIDENT_STEP
    drawn = mesh if nearness is None else _nearer_mesh(mesh, pose.position, nearness)
    _rasterize(image, depth, surface, normals, inner_pose, drawn, inner_width, inner_height)
    empty = surface == 0
    depth[empty] = floor_depth[empty]
    if nearness is not None:
        depth[~empty] /= nearness[surface[~empty] - 1]
    return tuple(_warp(buffer, width, height, pose.distortion)
                 for buffer in (image, depth, surface, normals))


def _render_id_depth_buffers(pose, mesh, width, height, background, floor=True):
    inner_width, inner_height, _, _ = _warp_indices(width, height, pose.distortion)
    inner_pose = copy(pose)
    inner_pose.tan_half *= inner_height / height
    depth = (_floor_depth(inner_pose, inner_width, inner_height) if floor else
             np.zeros((inner_height, inner_width), dtype=np.float32))
    ids = np.zeros((inner_height, inner_width), dtype=np.int32)
    _rasterize(None, depth, ids, None, inner_pose, mesh, inner_width, inner_height)
    return _warp(ids, width, height, pose.distortion), _warp(depth, width, height, pose.distortion)


def _outline(image, depth, surface, normals):
    edge = np.zeros(surface.shape, dtype=bool)
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        different = surface[a] != surface[b]
        crease = (surface[a] == surface[b]) & (surface[a] != 0) & (
            np.sum(normals[a] * normals[b], axis=-1) < 0.90)
        boundary = different | crease
        edge[a] |= boundary & (surface[a] != 0) & (depth[a] >= depth[b])
        edge[b] |= boundary & (surface[b] != 0) & (depth[b] > depth[a])
    image[edge] = (0.045, 0.05, 0.06)


def _fog(image, depth):
    near = 6.0
    far = 42.0
    with np.errstate(divide="ignore"):
        distance = np.where(depth > 0, 1.0 / np.maximum(depth, 1e-6), far)
    amount = np.clip((distance - near) / (far - near), 0.0, 0.35)[..., None]
    fog_color = SKY_BOTTOM
    image *= 1.0 - amount
    image += fog_color * amount


def render_frame(frame, mesh, width, height, background, contrast_previs=False, visual_proxies=(), character_ids=(),
                 proxy_opacity=75, proxy_edge_width=4, *, wall_lut=None, jit_collector=None, floor=True, nearness=None):
    if frame["position"] is None:
        rgb = background.copy()
        if wall_lut is not None:
            return rgb, np.zeros((height, width), dtype=np.uint8)
        return rgb
    projection = frame.get("projection") or {}
    pose = CameraPose(frame["position"], frame["target"], frame["fov_y_deg"],
                      tangent_scale=projection.get("fov_tangent_scale"),
                      distortion=projection.get("barrel_distortion"))
    image, depth, surface, normals = _render_buffers(pose, mesh, width, height, background, floor=floor, contrast_previs=contrast_previs,
                                                     nearness=nearness)
    picture_codes = wall_lut[surface] if wall_lut is not None else None
    jit_proxies = [] if jit_collector is not None else None
    _fog(image, depth)
    _outline(image, depth, surface, normals)
    # Composite decorative proxies back-to-front, without changing physical depth or IDs.
    opacity = max(0.0, min(1.0, float(proxy_opacity) / 100.0))
    character_mask = np.isin(surface, character_ids) if character_ids else None
    ordered_proxies = sorted(visual_proxies, key=lambda item: _to_camera(pose, item[0].center)[2], reverse=True)
    for entity, owner in ordered_proxies:
        isolated, visible, proxy_color, proxy_normals = _visual_proxy_layer(
            pose, entity, width, height, background, depth, surface, owner)
        if character_mask is not None:
            visible &= ~character_mask
        if jit_proxies is not None:
            jit_proxies.append((str(entity.key), visible.copy()))
        if not visible.any():
            continue
        edges = _proxy_edges(isolated, proxy_normals, proxy_edge_width) & visible
        faces = visible & ~edges
        image[faces] = image[faces] * (1.0 - opacity) + proxy_color[faces] * opacity
        image[edges] = (0.0, 0.0, 0.0)
        if picture_codes is not None and entity.kind != "wall":
            # A decorative proxy drawn over a wall hides that wall from the mask:
            # with opacity > 0 faces and edges are painted; at opacity 0 only the
            # actually painted black edge pixels are excluded.
            affected = visible if opacity > 0 else edges
            picture_codes[affected] = 0
    if jit_collector is not None:
        jit_collector(surface, jit_proxies)
    rgb = np.clip(image, 0.0, 1.0)
    if picture_codes is not None:
        return rgb, picture_codes
    return rgb


def h3_aligned_previs_count(frame_count: int) -> int:
    """Smallest valid H3 reference length >= the authored frame count."""
    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise TypeError("frame_count must be an integer")
    if frame_count < 1:
        raise ValueError("Cannot align an empty previs.")
    n = max(5, frame_count)
    return n + ((5 - n) % 17)


class PrevisDrawer:
    """Everything that is constant for one previs, applied to one frame at a time."""

    def __init__(self, analysis, width, height, contrast_previs=False, proxy_opacity=75, proxy_edge_width=4,
                 return_spatial_masks=False, return_jit_data=False, geometry=None):
        mesh, ranges = geometry or build_mesh(analysis["entities"], with_ranges=True)
        if contrast_previs:
            mesh = _contrast_mesh(mesh, ranges)
        self.mesh, self.ranges = mesh, ranges
        self.width, self.height = width, height
        self.background = _background(width, height)
        visual_proxies = tuple((entity, int(mesh.parts[start]) + 1 if start < end else None)
                               for entity, start, end in ranges if uses_visual_proxy(entity) and entity.present)
        character_ids = tuple(int(value) + 1 for entity, start, end in ranges if entity.is_character
                              for value in np.unique(mesh.parts[start:end])) if visual_proxies else ()
        if visual_proxies:
            self.options = dict(contrast_previs=contrast_previs, visual_proxies=visual_proxies,
                                character_ids=character_ids, proxy_opacity=proxy_opacity,
                                proxy_edge_width=proxy_edge_width)
        elif contrast_previs:
            self.options = {"contrast_previs": True}
        else:
            self.options = {}
        if analysis.get("scene", {}).get("scene_type") == "SPACE":
            self.options["floor"] = False
        nearness = coincident_surfaces(mesh, ranges)
        if nearness is not None:
            self.options["nearness"] = nearness
        self.wall_lut = self.bindings = self.min_picture_count = self.wall_notes = None
        if return_spatial_masks:
            registry = analysis.get("entity_registry")
            scene_info = getattr(registry, "entries", None) if registry is not None else None
            self.wall_lut, self.bindings, self.min_picture_count, self.wall_notes = build_wall_lut(
                mesh, ranges, scene_info if scene_info else analysis["entities"])
        self.masks = return_spatial_masks
        self.jit_lut = self.jit_ids = self.owner_lookup = self.jit_error = None
        if return_jit_data:
            from . import h3_av_geometry as geo05
            try:
                self.jit_lut, self.jit_ids = surface_lookup(mesh, ranges)
                self.owner_lookup = geo05.actor_lookup(analysis, self.jit_ids)
            except ValueError as error:
                self.jit_error = str(error)

    def __call__(self, frame):
        """RGB, wall codes, JiT areas (or an error text) and packed Picture owners."""
        frame_mesh = (transform_character_mesh(self.mesh, self.ranges, frame["scene_entities"])
                      if "scene_entities" in frame else self.mesh)
        kwargs = dict(self.options)
        local, owners = [], []
        if self.jit_lut is not None:
            from . import h3_av_geometry as geo05

            def collect(surface, proxies):
                try:
                    local.append(collect_areas(surface, self.jit_lut, self.jit_ids, proxies))
                    owners.append(geo05.capture(surface, self.jit_lut, self.owner_lookup))
                except ValueError as error:
                    local.append(str(error))
            kwargs["jit_collector"] = collect
        if not self.masks:
            return render_frame(frame, frame_mesh, self.width, self.height, self.background, **kwargs), None, None, None
        kwargs["wall_lut"] = self.wall_lut
        rgb, labels = render_frame(frame, frame_mesh, self.width, self.height, self.background, **kwargs)
        packed = geo05.store(owners[0], labels) if owners else None
        return rgb, labels, local[0] if local else None, packed


def _pool_previs(pool, analysis, options, items, local, batch, codes):
    """Draw the unique frames in worker processes straight into one shared block."""
    from multiprocessing import shared_memory
    from .frame_jobs import previs_views
    from .ray_engine import active_ray_session
    shape = (len(items), options["height"], options["width"])
    pixels = shape[0] * shape[1] * shape[2]
    memory = shared_memory.SharedMemory(create=True, size=pixels * 13)
    rgb = labels = None
    try:
        rgb, labels = previs_views(memory, shape)

        def fallback(position):
            image, wall, geometry, owners = local(analysis["frames"][items[position]])
            rgb[position] = image
            if wall is not None:
                labels[position] = wall
            return geometry, owners

        session = active_ray_session()
        payload = {"analysis": {key: analysis.get(key) for key in ("entities", "frames", "scene", "entity_registry")},
                   "options": options, "items": items, "memory": memory.name, "shape": shape,
                   "ray_mode": session.mode if session is not None else None}
        for position, extra in enumerate(pool.map("previs", payload, len(items), fallback)):
            index = items[position]
            batch[index] = rgb[position]
            if codes is not None:
                codes[index] = labels[position]
            yield index, extra
    finally:
        del rgb, labels
        try:
            memory.close()
        except BufferError:
            pass
        try:
            memory.unlink()
        except FileNotFoundError:
            pass


def render_frames(analysis, width=WIDTH, height=HEIGHT, context=None, contrast_previs=False,
                  proxy_opacity=75, proxy_edge_width=4, *, align_h3_grid=False,
                  return_spatial_masks=False, source_key="", return_jit_data=False):
    """The previs as a ComfyUI IMAGE batch: [frames, height, width, 3] float32 in 0-1.

    With ``return_spatial_masks=True`` also returns the immutable ``SpatialMaskPacket``
    filled from the same raster pass (no second 3D render). With ``return_jit_data``
    a third immutable packet is returned; that option requires spatial masks.
    """
    if return_jit_data and not return_spatial_masks:
        raise ValueError("return_jit_data requires return_spatial_masks")
    frames = analysis["frames"]
    authored_count = len(frames)
    output_count = h3_aligned_previs_count(authored_count) if align_h3_grid else authored_count
    options = dict(width=width, height=height, contrast_previs=contrast_previs, proxy_opacity=proxy_opacity,
                   proxy_edge_width=proxy_edge_width, return_spatial_masks=return_spatial_masks,
                   return_jit_data=return_jit_data)
    draw_frame = PrevisDrawer(analysis, **options,
                              geometry=(context.mesh, context.ranges) if context is not None else None)
    jit_error = draw_frame.jit_error
    batch = np.empty((output_count, height, width, 3), dtype=np.float32)
    codes = np.empty((output_count, height, width), dtype=np.uint8) if return_spatial_masks else None
    areas = [None] * authored_count if return_jit_data else None
    owner_maps = [None] * authored_count if return_jit_data else None
    if return_jit_data:
        from . import h3_av_geometry as geo05
    previous = OrderedDict()
    unique = []
    copies = []
    for index, frame in enumerate(frames):
        key = (frame["position"], frame["target"], frame["fov_y_deg"], frame.get("character_signature"))
        if return_jit_data:
            key += (tuple(sorted((frame.get("projection") or {}).items())),)
        if key in previous:
            copies.append((index, previous[key]))
            previous.move_to_end(key)
        else:
            unique.append((index, frame))
            previous[key] = index
            if len(previous) > 256:
                previous.popitem(last=False)

    from .raster_backend import active_performance
    performance = active_performance()
    if performance is not None:
        performance.count('Unique frames', len(unique))

    from .frame_pool import active_pool
    pool = active_pool()
    if pool is not None and pool.usable(len(unique)):
        for index, (geometry, owners) in _pool_previs(pool, analysis, options, [index for index, _ in unique],
                                                      draw_frame, batch, codes):
            if areas is not None:
                areas[index], owner_maps[index] = geometry, owners
    else:
        def draw(item):
            return item[0], draw_frame(item[1])

        workers = context.workers if context is not None else 2
        for index, (image, labels, geometry, owners) in ordered_map(draw, unique, min(workers, len(unique))):
            batch[index] = image
            if areas is not None:
                areas[index], owner_maps[index] = geometry, owners
            if codes is not None:
                codes[index] = labels
    for index, source in copies:
        batch[index] = batch[source]
        if areas is not None:
            areas[index] = areas[source]
            owner_maps[index] = owner_maps[source]
        if codes is not None:
            codes[index] = codes[source]
    if output_count > authored_count:
        # Transport tail only: exact copies of the last authored frame, after all
        # unique renders and deduplicated copies are complete.
        batch[authored_count:output_count] = batch[authored_count - 1]
        if codes is not None:
            codes[authored_count:output_count] = codes[authored_count - 1]
    import torch
    result = torch.from_numpy(batch)
    if codes is None:
        return result
    packet = finalize_packet(
        codes, draw_frame.bindings, authored_count=authored_count, aligned_count=output_count,
        width=width, height=height, min_picture_count=draw_frame.min_picture_count,
        source_key=source_key, diagnostics=draw_frame.wall_notes,
    )
    if return_jit_data:
        if jit_error:
            jit = invalid_packet(source_key, jit_error)
        else:
            failure = next(((i, value) for i, value in enumerate(areas)
                            if not isinstance(value, list)), None)
            jit = invalid_packet(source_key, str(failure[1] or 'camera_unavailable'), failure[0]) if failure else make_packet(
                analysis, areas, width, height, output_count, source_key)
        if not jit_error and failure is None:
            jit = geo05.attach(jit, owner_maps)
        return result, packet, jit
    return result, packet
